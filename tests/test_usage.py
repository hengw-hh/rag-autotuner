"""Tests for run-scoped API call, token, and cost UsageTracker telemetry."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import RunManager, create_app
from src.evaluator.runner import EvaluationRunner
from src.rag_engine.clients import ModelClients
from src.rag_engine.indexer import DualIndexStore
from src.rag_engine.pipeline import RAGPipeline
from src.rag_engine.usage import UsageTracker, record_usage, usage_scope
from src.targets.registry import TargetRegistry


def test_usage_tracker_cost_math_and_mock_vs_cloud_flags() -> None:
    # 1. Mock mode reports reference cost but actual_cost_usd == 0.0
    mock_tracker = UsageTracker(mock_mode=True)
    with usage_scope(mock_tracker):
        record_usage("rag_generation", calls=10, prompt_tokens=100_000, completion_tokens=20_000)
        record_usage("faithfulness_judge", calls=10, prompt_tokens=100_000, completion_tokens=2_000)
        record_usage("rerank", calls=10, prompt_tokens=5_000)
    mock_summary = mock_tracker.summary()
    assert mock_summary.total_calls == 30
    assert mock_summary.total_prompt_tokens == 205_000
    assert mock_summary.total_completion_tokens == 22_000
    assert mock_summary.total_tokens == 227_000
    assert mock_summary.estimated_cost_usd > 0.0
    assert mock_summary.actual_cost_usd == 0.0
    assert len(mock_summary.breakdown) == 3

    # 2. Cloud mode reports non-zero actual_cost_usd matching estimated_cost_usd
    cloud_tracker = UsageTracker(mock_mode=False)
    with usage_scope(cloud_tracker):
        record_usage(
            "rag_generation", calls=1, prompt_tokens=1_000_000, completion_tokens=1_000_000
        )
    cloud_summary = cloud_tracker.summary()
    assert cloud_summary.actual_cost_usd == cloud_summary.estimated_cost_usd
    assert cloud_summary.actual_cost_usd > 0.70

    # 3. Local-only Ollama mode in non-mock reports actual_cost_usd == 0.0
    local_tracker = UsageTracker(mock_mode=False)
    with usage_scope(local_tracker):
        record_usage("embedding", calls=1, prompt_tokens=600, is_local=True)
    local_summary = local_tracker.summary()
    assert local_summary.local_only is True
    assert local_summary.actual_cost_usd == 0.0


def test_builtin_run_populates_full_usage_breakdown_in_report_and_markdown(tmp_path: Path) -> None:
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_usage", clients=clients)
    try:
        runner = EvaluationRunner(pipeline=RAGPipeline(index_store=store, clients=clients))
        registry = TargetRegistry(
            runner=runner,
            registry_path=tmp_path / "targets.json",
            output_config_path=tmp_path / "tuned.yaml",
            auto_discover_saul=False,
        )
        manager = RunManager(
            runner=runner,
            registry=registry,
            checkpoint_db=tmp_path / "cp_usage.sqlite",
            report_dir=tmp_path / "reports",
            output_config_path=tmp_path / "tuned.yaml",
        )
        client = TestClient(create_app(manager=manager))

        r = client.post(
            "/runs",
            json={"target_id": "builtin-enterprise", "max_rounds": 1, "thread_id": "usage-run-1"},
        )
        assert r.status_code == 200
        with client.stream("GET", "/runs/usage-run-1/stream") as sse:
            for _ in sse.iter_lines():
                pass

        rep_json = client.get("/runs/usage-run-1/report").json()
        usage = rep_json["usage"]
        categories = {row["category"] for row in usage["breakdown"]}
        assert usage["total_calls"] > 100
        assert usage["total_tokens"] > 50_000
        assert usage["actual_cost_usd"] == 0.0
        assert {"rag_generation", "faithfulness_judge", "embedding", "rerank"}.issubset(categories)

        rep_md = client.get("/runs/usage-run-1/report?format=markdown").text
        assert "本次审查 API 与 Token 消耗账单" in rep_md
    finally:
        store.close()


def test_usage_scope_isolates_concurrent_runs() -> None:
    t1 = UsageTracker(mock_mode=True)
    t2 = UsageTracker(mock_mode=True)
    with usage_scope(t1):
        record_usage("rag_generation", calls=2, prompt_tokens=100, completion_tokens=20)
        with usage_scope(t2):
            record_usage("embedding", calls=5, prompt_tokens=50)
        record_usage("rerank", calls=1, prompt_tokens=30)

    s1 = t1.summary()
    s2 = t2.summary()
    assert s1.total_calls == 3
    assert s2.total_calls == 5
    assert {r.category for r in s1.breakdown} == {"rag_generation", "rerank"}
    assert {r.category for r in s2.breakdown} == {"embedding"}
