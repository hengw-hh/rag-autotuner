"""Track #2 tests: NDCG@K, paired bootstrap significance, generalization check, and run compare."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import RunManager, create_app
from src.evaluator.metrics import aggregate_metrics, compute_ndcg_at_k
from src.evaluator.runner import EvaluationRunner, load_eval_samples
from src.evaluator.statistics import compute_paired_significance, evaluate_generalization
from src.graph.workflow import create_sqlite_checkpointer
from src.rag_engine.clients import ModelClients
from src.rag_engine.indexer import DualIndexStore
from src.rag_engine.pipeline import RAGPipeline
from src.reporter.generator import build_comparison_report, render_markdown_report
from src.schemas.config import RAGConfig
from src.schemas.eval import EvalMetrics, SampleEvalResult
from src.targets.base import (
    ExternalEvalMetrics,
    ExternalQuerySample,
    ExternalQueryTrace,
    ExternalSearchConfig,
    ExternalTargetAdapter,
    TargetApplyResult,
    TargetHealth,
    TargetLiveQueryResult,
    TargetProfile,
    TargetQueryHit,
)
from src.targets.external_workflow import build_external_target_workflow
from src.targets.registry import TargetRegistry


def test_compute_ndcg_at_k_ordering_dedup_and_edge_cases() -> None:
    assert compute_ndcg_at_k([], []) == 1.0
    assert compute_ndcg_at_k([], ["d1"]) == 0.0
    assert compute_ndcg_at_k(["d1", "d2"], []) == 0.0
    assert compute_ndcg_at_k(["d1", "d2"], ["d3", "d4"]) == 0.0

    # Perfect ranking
    assert compute_ndcg_at_k(["d1", "d2"], ["d1", "d2", "d3"]) == pytest.approx(1.0, abs=1e-6)

    # Displaced ranking: d1 at rank 2, d2 at rank 3
    expected_dcg = (1.0 / math.log2(3)) + (1.0 / math.log2(4))
    expected_idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert compute_ndcg_at_k(["d1", "d2"], ["d9", "d1", "d2"]) == pytest.approx(
        expected_dcg / expected_idcg, abs=1e-6
    )

    # Duplicate retrieved doc_ids must be deduplicated preserving rank order
    # ["d1", "d1", "d2"] -> deduped ["d1", "d2"] -> perfect 1.0
    assert compute_ndcg_at_k(["d1", "d2"], ["d1", "d1", "d2"]) == pytest.approx(1.0, abs=1e-6)
    # ["d1", "d1", "d9"] -> deduped ["d1", "d9"] -> only d1 at rank 1
    assert compute_ndcg_at_k(["d1", "d2"], ["d1", "d1", "d9"]) == pytest.approx(
        1.0 / expected_idcg, abs=1e-6
    )


def test_aggregate_metrics_and_runner_populate_ndcg_at_k(tmp_path: Path) -> None:
    samples = [
        SampleEvalResult(
            sample_id="s1",
            query="q1",
            recall_at_k=1.0,
            mrr=1.0,
            ndcg_at_k=1.0,
            faithfulness=0.9,
        ),
        SampleEvalResult(
            sample_id="s2",
            query="q2",
            recall_at_k=1.0,
            mrr=0.5,
            ndcg_at_k=0.6309,
            faithfulness=0.8,
        ),
        SampleEvalResult(
            sample_id="s3",
            query="q3",
            is_unanswerable=True,
            abstained=True,
            ndcg_at_k=0.0,
            faithfulness=1.0,
        ),
    ]
    agg = aggregate_metrics(samples)
    # Mean over answerable samples only: (1.0 + 0.6309) / 2
    assert agg.ndcg_at_k == pytest.approx(0.8154, abs=1e-4)

    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_ndcg", clients=clients)
    try:
        runner = EvaluationRunner(pipeline=RAGPipeline(index_store=store, clients=clients))
        dev_samples = load_eval_samples(Path("data/eval_sets/dev.jsonl"))
        res = runner.evaluate(dev_samples, RAGConfig.from_yaml(Path("configs/baseline.yaml")))
        assert 0.0 < res.metrics.ndcg_at_k <= 1.0
        assert all(0.0 <= s.ndcg_at_k <= 1.0 for s in res.samples)
    finally:
        store.close()


def test_paired_significance_gain_inconclusive_regression_and_determinism() -> None:
    base = [0.50, 0.55, 0.45, 0.60, 0.52, 0.48, 0.58, 0.50, 0.49, 0.53]
    gain = [0.85, 0.90, 0.80, 0.92, 0.88, 0.84, 0.91, 0.86, 0.82, 0.87]
    sig_gain = compute_paired_significance(base, gain, n_bootstrap=500, seed=42)
    sig_gain_repeat = compute_paired_significance(base, gain, n_bootstrap=500, seed=42)
    assert sig_gain == sig_gain_repeat
    assert sig_gain.sample_count == 10
    assert sig_gain.verdict == "significant_gain"
    assert sig_gain.significant is True
    assert sig_gain.mean_delta > 0.3
    assert sig_gain.ci_low > 0.0
    assert sig_gain.p_value < 0.05
    assert sig_gain.wins == 10 and sig_gain.losses == 0 and sig_gain.ties == 0

    mixed = [0.60, 0.45, 0.55, 0.50, 0.52, 0.48, 0.65, 0.42, 0.51, 0.52]
    sig_inc = compute_paired_significance(base, mixed, n_bootstrap=500, seed=42)
    assert sig_inc.verdict == "inconclusive"
    assert sig_inc.significant is False
    assert sig_inc.ci_low <= 0.0 <= sig_inc.ci_high

    worse = [0.20, 0.25, 0.15, 0.28, 0.22, 0.18, 0.26, 0.20, 0.19, 0.24]
    sig_reg = compute_paired_significance(base, worse, n_bootstrap=500, seed=42)
    assert sig_reg.verdict == "regression"
    assert sig_reg.significant is False
    assert sig_reg.mean_delta < 0.0
    assert sig_reg.ci_high < 0.0
    assert sig_reg.losses == 10

    # Graceful empty and single-sample handling
    empty = compute_paired_significance([], [])
    assert empty.sample_count == 0
    assert empty.verdict == "inconclusive"
    assert empty.significant is False

    single = compute_paired_significance([0.4], [0.9])
    assert single.sample_count == 1
    assert single.wins == 1
    assert single.verdict == "inconclusive"
    assert single.significant is False

    with pytest.raises(ValueError, match="equal length"):
        compute_paired_significance([0.5, 0.6], [0.7])


def test_evaluate_generalization_statuses() -> None:
    healthy = evaluate_generalization(0.75, 0.95, 0.74, 0.92)
    assert healthy.status == "healthy"
    assert healthy.overfit_warning is False
    assert healthy.dev_delta == 0.2
    assert healthy.holdout_delta == 0.18
    assert healthy.generalization_gap == 0.02

    overfit_flat_holdout = evaluate_generalization(0.75, 0.85, 0.74, 0.73)
    assert overfit_flat_holdout.status == "overfit_warning"
    assert overfit_flat_holdout.overfit_warning is True
    assert overfit_flat_holdout.holdout_delta == -0.01

    overfit_large_gap = evaluate_generalization(0.70, 0.90, 0.70, 0.79)
    assert overfit_large_gap.status == "overfit_warning"
    assert overfit_large_gap.overfit_warning is True
    assert overfit_large_gap.generalization_gap == 0.11

    # Material Holdout regression must trigger overfit_warning even when dev_delta < 0.02
    small_dev_holdout_drop = evaluate_generalization(0.9587, 0.9784, 0.9850, 0.8472)
    assert small_dev_holdout_drop.status == "overfit_warning"
    assert small_dev_holdout_drop.overfit_warning is True
    assert small_dev_holdout_drop.dev_delta == 0.0197
    assert small_dev_holdout_drop.holdout_delta == -0.1378

    flat_dev_holdout_drop = evaluate_generalization(0.80, 0.80, 0.80, 0.77)
    assert flat_dev_holdout_drop.status == "overfit_warning"
    assert flat_dev_holdout_drop.overfit_warning is True

    no_gain = evaluate_generalization(0.80, 0.802, 0.79, 0.795)
    assert no_gain.status == "no_gain"
    assert no_gain.overfit_warning is False


def test_report_json_and_markdown_include_rigor_fields() -> None:
    base_cfg = RAGConfig()
    best_cfg = RAGConfig(index_profile="chunk_1024", bm25_weight=0.55, vector_weight=0.45)
    base_dev = EvalMetrics(
        recall_at_k=0.75,
        mrr=0.70,
        ndcg_at_k=0.72,
        faithfulness=0.68,
        abstain_accuracy=0.60,
        p95_latency_ms=90.0,
        avg_total_tokens=500.0,
        composite_score=0.69,
        sample_count=6,
    )
    best_dev = EvalMetrics(
        recall_at_k=0.95,
        mrr=0.92,
        ndcg_at_k=0.94,
        faithfulness=0.91,
        abstain_accuracy=0.95,
        p95_latency_ms=105.0,
        avg_total_tokens=520.0,
        composite_score=0.93,
        sample_count=6,
    )
    base_hold = base_dev.model_copy(update={"composite_score": 0.68})
    best_hold = best_dev.model_copy(update={"composite_score": 0.91})

    base_samples = [
        SampleEvalResult(sample_id=f"s{i}", query=f"q{i}", sample_score=0.55) for i in range(6)
    ]
    best_samples = [
        SampleEvalResult(sample_id=f"s{i}", query=f"q{i}", sample_score=0.92) for i in range(6)
    ]

    report = build_comparison_report(
        thread_id="rigor-rep-001",
        baseline_config=base_cfg,
        best_config=best_cfg,
        baseline_dev_metrics=base_dev,
        best_dev_metrics=best_dev,
        baseline_holdout_metrics=base_hold,
        best_holdout_metrics=best_hold,
        baseline_dev_samples=base_samples,
        best_dev_samples=best_samples,
        round_summaries=[],
        specialist_traces=[],
        arbitration_traces=[],
    )
    assert report.dev_significance is not None
    assert report.dev_significance.verdict == "significant_gain"
    assert report.generalization_check is not None
    assert report.generalization_check.status == "healthy"

    md = render_markdown_report(report)
    assert "| NDCG@K |" in md
    assert "统计显著性与泛化校验" in md
    assert "significant_gain" in md
    assert "healthy" in md


def test_external_workflow_attaches_rigor_fields_in_generate_report(tmp_path: Path) -> None:
    class StubExternalAdapter(ExternalTargetAdapter):
        def inspect(self) -> TargetHealth:
            return TargetHealth(
                target_id=self.profile.target_id,
                name=self.profile.name,
                kind="http_rag",
                available=True,
                dev_count=10,
                holdout_count=8,
            )

        def baseline_config(self) -> ExternalSearchConfig:
            return ExternalSearchConfig(top_k=2, min_score=0.46, min_vector_score=0.47)

        def load_dev_samples(self) -> list[ExternalQuerySample]:
            return [
                ExternalQuerySample(
                    id=f"dev-{i}",
                    category="positive",
                    query=f"query {i}",
                    expected_terms=["term"],
                    split="dev",
                )
                for i in range(10)
            ]

        def load_holdout_samples(self) -> list[ExternalQuerySample]:
            return [
                ExternalQuerySample(
                    id=f"hold-{i}",
                    category="positive",
                    query=f"holdout {i}",
                    expected_terms=["term"],
                    split="holdout",
                )
                for i in range(8)
            ]

        def evaluate_samples(
            self,
            samples: list[ExternalQuerySample],
            config: ExternalSearchConfig,
            baseline_chars: float | None = None,
        ) -> tuple[ExternalEvalMetrics, list[ExternalQueryTrace]]:
            tuned = config.top_k >= 3
            cov = 0.95 if tuned else 0.55
            comp = 0.94 if tuned else 0.62
            traces = [
                ExternalQueryTrace(
                    sample_id=s.id,
                    split=s.split,
                    category=s.category,
                    query=s.query,
                    expected_terms=s.expected_terms,
                    term_coverage=cov,
                    hit_success=True,
                    mrr=1.0,
                    top_raw_vector_score=0.65,
                    hits=[
                        TargetQueryHit(
                            doc_id="d1",
                            title="Doc 1",
                            content="term content",
                            content_preview="term content",
                            score=0.8,
                        )
                    ],
                )
                for s in samples
            ]
            metrics = ExternalEvalMetrics(
                sample_count=len(samples),
                positive_count=len(samples),
                negative_count=0,
                hit_rate=1.0 if tuned else 0.75,
                term_coverage=cov,
                mrr=1.0,
                abstain_accuracy=1.0,
                false_positive_rate=0.0,
                min_pos_vector_score=0.50,
                max_neg_vector_score=0.42,
                score_margin=0.08,
                search_p95_ms=5.0,
                avg_returned_chars=200.0,
                composite_score=comp,
            )
            return metrics, traces

        def run_live_query(
            self,
            query: str,
            baseline_cfg: ExternalSearchConfig | None = None,
            tuned_cfg: ExternalSearchConfig | None = None,
        ) -> TargetLiveQueryResult:
            return TargetLiveQueryResult(
                target_id=self.profile.target_id, query=query, baseline={}, tuned={}
            )

        def apply_config(
            self,
            config: ExternalSearchConfig,
            apply_mode: str = "config_file",
            thread_id: str = "",
            reviewer: str = "",
        ) -> TargetApplyResult:
            return TargetApplyResult(
                target_id=self.profile.target_id,
                applied=True,
                method=apply_mode,
                destination="stub.json",
            )

    profile = TargetProfile(
        target_id="stub-ext",
        name="Stub External",
        kind="http_rag",
    )
    checkpointer = create_sqlite_checkpointer(tmp_path / "ext_rigor.sqlite")
    try:
        wf = build_external_target_workflow(
            adapter=StubExternalAdapter(profile),
            checkpointer=checkpointer,
            clients=ModelClients(mock_mode=True),
        )
        cfg = {"configurable": {"thread_id": "ext-rigor-001"}}
        wf.invoke(
            {
                "thread_id": "ext-rigor-001",
                "target_id": "stub-ext",
                "target_name": "Stub External",
                "target_kind": "http_rag",
                "report_dir": str(tmp_path / "reports"),
                "max_rounds": 1,
                "min_delta": 0.005,
                "specialist_traces": [],
                "arbitration_traces": [],
                "round_experiments": [],
            },
            config=cfg,
        )
        snap = wf.get_state(cfg)
        rep = snap.values["report_data"]
        assert rep["dev_significance"]["verdict"] == "significant_gain"
        assert rep["generalization_check"]["status"] == "healthy"
    finally:
        conn = getattr(checkpointer, "conn", None)
        if conn is not None:
            conn.close()


def test_api_compare_runs_success_and_404(tmp_path: Path) -> None:
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_cmp", clients=clients)
    pipeline = RAGPipeline(index_store=store, clients=clients)
    runner = EvaluationRunner(pipeline=pipeline)
    out_cfg = tmp_path / "tuned.yaml"
    registry = TargetRegistry(
        runner=runner,
        registry_path=tmp_path / "targets.json",
        output_config_path=out_cfg,
        auto_discover_saul=False,
    )
    manager = RunManager(
        runner=runner,
        registry=registry,
        checkpoint_db=tmp_path / "cmp_checkpoints.sqlite",
        report_dir=tmp_path / "reports",
        output_config_path=out_cfg,
    )
    client = TestClient(create_app(manager=manager))
    try:
        # 404 when runs do not exist
        missing = client.get("/runs/compare?base=missing-a&cand=missing-b")
        assert missing.status_code == 404

        r1 = client.post("/runs", json={"max_rounds": 1, "thread_id": "cmp-base-001"})
        assert r1.status_code == 200
        with client.stream("GET", "/runs/cmp-base-001/stream") as sse:
            for _ in sse.iter_lines():
                pass

        # 404 when one side is missing
        half_missing = client.get("/runs/compare?base=cmp-base-001&cand=missing-b")
        assert half_missing.status_code == 404

        r2 = client.post("/runs", json={"max_rounds": 2, "thread_id": "cmp-cand-002"})
        assert r2.status_code == 200
        with client.stream("GET", "/runs/cmp-cand-002/stream") as sse:
            for _ in sse.iter_lines():
                pass

        # Verify report carries rigor fields and NDCG@K
        rep = client.get("/runs/cmp-cand-002/report").json()["report"]
        assert rep["best_dev_metrics"]["ndcg_at_k"] > 0.0
        assert rep["dev_significance"]["verdict"] in {
            "significant_gain",
            "inconclusive",
            "regression",
        }
        assert rep["generalization_check"]["status"] in {
            "healthy",
            "overfit_warning",
            "no_gain",
        }

        # Cross-run comparison endpoint
        cmp_resp = client.get("/runs/compare?base=cmp-base-001&cand=cmp-cand-002")
        assert cmp_resp.status_code == 200
        data = cmp_resp.json()
        assert data["base"]["thread_id"] == "cmp-base-001"
        assert data["candidate"]["thread_id"] == "cmp-cand-002"
        assert "composite_score" in data["dev_metric_deltas"]
        assert "ndcg_at_k" in data["dev_metric_deltas"]
        assert "composite_score" in data["holdout_metric_deltas"]
        assert isinstance(data["param_diffs"], list)
        assert "total_tokens_delta" in data["usage_deltas"]
        assert "estimated_cost_usd_delta" in data["usage_deltas"]
        assert "cmp-base-001 -> cmp-cand-002" in data["summary"]
    finally:
        manager.close()
        store.close()
