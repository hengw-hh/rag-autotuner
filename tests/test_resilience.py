"""Production resilience tests: restart-safe HITL, API retries, concurrent eval, budget cap."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APITimeoutError, AuthenticationError, BadRequestError, RateLimitError

from src.api.main import RunManager, create_app
from src.evaluator.runner import EvaluationRunner, load_eval_samples
from src.rag_engine.clients import ModelClients, is_retryable_api_error
from src.rag_engine.indexer import DualIndexStore
from src.rag_engine.pipeline import PipelineResult, RAGPipeline
from src.rag_engine.usage import UsageTracker, record_usage, usage_scope
from src.schemas.config import RAGConfig
from src.schemas.eval import RetrievedChunk
from src.targets.registry import TargetRegistry


def _make_manager(
    tmp_path: Path,
    store: DualIndexStore,
    clients: ModelClients,
) -> tuple[RunManager, TestClient, Path]:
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
        checkpoint_db=tmp_path / "resilience_checkpoints.sqlite",
        report_dir=tmp_path / "reports",
        output_config_path=out_cfg,
    )
    return manager, TestClient(create_app(manager=manager)), out_cfg


def test_restart_safe_hitl_recovery_and_run_history(tmp_path: Path) -> None:
    """An awaiting_approval run survives full RunManager restart and resumes HITL publish."""
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_restart", clients=clients)
    mgr1: RunManager | None = None
    mgr2: RunManager | None = None
    mgr3: RunManager | None = None
    try:
        # Process 1: run to awaiting_approval, then shut down manager completely
        mgr1, client1, out_cfg = _make_manager(tmp_path, store, clients)
        start = client1.post(
            "/runs",
            json={"target_id": "builtin-enterprise", "max_rounds": 1, "thread_id": "restart-001"},
        )
        assert start.status_code == 200
        with client1.stream("GET", "/runs/restart-001/stream") as sse:
            for _ in sse.iter_lines():
                pass

        runs_before = client1.get("/runs").json()["runs"]
        assert len(runs_before) == 1
        assert runs_before[0]["thread_id"] == "restart-001"
        assert runs_before[0]["status"] == "awaiting_approval"
        assert runs_before[0]["total_tokens"] > 0
        assert not out_cfg.exists()

        mgr1.close()
        mgr1 = None

        # Process 2: brand-new RunManager with empty in-memory dict recovers state from SQLite
        mgr2, client2, _ = _make_manager(tmp_path, store, clients)
        assert mgr2._runs == {}

        # Duplicate thread_id must still be rejected across restarts
        dup = client2.post("/runs", json={"thread_id": "restart-001", "max_rounds": 1})
        assert dup.status_code == 409

        # GET /runs lists the persisted pending run
        runs_after = client2.get("/runs").json()["runs"]
        assert len(runs_after) == 1
        assert runs_after[0]["thread_id"] == "restart-001"
        assert runs_after[0]["status"] == "awaiting_approval"

        # GET /runs/{id}/report recovers full report and persisted billing snapshot
        rep = client2.get("/runs/restart-001/report")
        assert rep.status_code == 200
        rep_body = rep.json()
        assert rep_body["status"] == "awaiting_approval"
        assert rep_body["usage"]["total_calls"] > 0
        assert rep_body["usage"]["total_tokens"] > 0
        assert len(rep_body["report"]["specialist_traces"]) >= 1

        # POST /runs/{id}/approve resumes SqliteSaver interrupt() and publishes configs/tuned.yaml
        approved = client2.post(
            "/runs/restart-001/approve",
            json={"approved": True, "reviewer": "restart-reviewer"},
        )
        assert approved.status_code == 200
        app_body = approved.json()
        assert app_body["status"] == "approved"
        assert app_body["published_config_path"] == str(out_cfg)
        assert out_cfg.exists()
        assert app_body["usage"]["total_tokens"] > 0

        mgr2.close()
        mgr2 = None

        # Process 3: persisted approved status survives another restart
        mgr3, client3, _ = _make_manager(tmp_path, store, clients)
        runs_final = client3.get("/runs?target_id=builtin-enterprise").json()["runs"]
        assert len(runs_final) == 1
        assert runs_final[0]["status"] == "approved"
        assert runs_final[0]["published_config_path"] == str(out_cfg)
    finally:
        if mgr1 is not None:
            mgr1.close()
        if mgr2 is not None:
            mgr2.close()
        if mgr3 is not None:
            mgr3.close()
        store.close()


def _fake_httpx_response(status_code: int) -> httpx.Response:
    req = httpx.Request("POST", "https://api.example.test/v1/test")
    return httpx.Response(status_code=status_code, request=req)


def test_retry_classifier_and_sync_async_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Transient 429/5xx/timeouts retry with backoff; 400/401 fail fast without retrying."""
    req = httpx.Request("POST", "https://api.example.test/v1/chat")
    assert is_retryable_api_error(APITimeoutError(request=req)) is True
    assert (
        is_retryable_api_error(
            RateLimitError("rate limited", response=_fake_httpx_response(429), body=None)
        )
        is True
    )
    assert (
        is_retryable_api_error(
            httpx.HTTPStatusError("503", request=req, response=_fake_httpx_response(503))
        )
        is True
    )
    assert (
        is_retryable_api_error(
            AuthenticationError("bad key", response=_fake_httpx_response(401), body=None)
        )
        is False
    )
    assert (
        is_retryable_api_error(
            BadRequestError("bad req", response=_fake_httpx_response(400), body=None)
        )
        is False
    )

    clients = ModelClients(
        mock_mode=False,
        timeout_sec=5.0,
        max_retries=3,
        retry_min_wait=0.001,
        retry_max_wait=0.005,
    )

    # 1. Sync embed_texts retries twice on RateLimitError and succeeds on 3rd attempt
    embed_attempts = {"n": 0}

    def _flaky_embed(**kwargs: Any) -> Any:
        embed_attempts["n"] += 1
        if embed_attempts["n"] < 3:
            raise RateLimitError("429", response=_fake_httpx_response(429), body=None)
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])],
            usage=SimpleNamespace(prompt_tokens=12),
        )

    # 2. Sync generate_answer fails fast on AuthenticationError (401 -> 1 attempt only)
    auth_attempts = {"n": 0}

    def _auth_fail(**kwargs: Any) -> Any:
        auth_attempts["n"] += 1
        raise AuthenticationError("invalid key", response=_fake_httpx_response(401), body=None)

    fake_sync_openai = SimpleNamespace(
        embeddings=SimpleNamespace(create=_flaky_embed),
        chat=SimpleNamespace(completions=SimpleNamespace(create=_auth_fail)),
    )
    clients._sync_openai = fake_sync_openai  # type: ignore[assignment]

    vecs = clients.embed_texts(["hello retry"])
    assert embed_attempts["n"] == 3
    assert vecs == [[0.1, 0.2, 0.3]]

    with pytest.raises(AuthenticationError):
        clients.generate_answer("test", ["ctx"])
    assert auth_attempts["n"] == 1

    # 3. Rerank retries httpx 503 and succeeds on 2nd attempt
    rerank_attempts = {"n": 0}

    class _FakeHttpxClient:
        def __init__(self, timeout: float) -> None:
            assert timeout == 5.0

        def __enter__(self) -> _FakeHttpxClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> httpx.Response:
            rerank_attempts["n"] += 1
            if rerank_attempts["n"] == 1:
                return _fake_httpx_response(503)
            return httpx.Response(
                200,
                request=httpx.Request("POST", url),
                json={"results": [{"index": 0, "relevance_score": 0.91}]},
            )

    monkeypatch.setattr(httpx, "Client", _FakeHttpxClient)
    scores = clients.rerank("query", ["doc"])
    assert rerank_attempts["n"] == 2
    assert scores == [0.91]


@pytest.mark.asyncio
async def test_async_judge_retries_transient_timeout() -> None:
    """Async judge_faithfulness retries APITimeoutError and succeeds once upstream recovers."""
    clients = ModelClients(
        mock_mode=False,
        timeout_sec=5.0,
        max_retries=3,
        retry_min_wait=0.001,
        retry_max_wait=0.005,
    )
    attempts = {"n": 0}

    async def _flaky_async_chat(**kwargs: Any) -> Any:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise APITimeoutError(request=httpx.Request("POST", "https://api.example.test/v1/chat"))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"faithfulness": 0.87}'))],
            usage=SimpleNamespace(prompt_tokens=40, completion_tokens=10),
        )

    clients._async_openai = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_flaky_async_chat))
    )  # type: ignore[assignment]

    score = await clients.judge_faithfulness("q", "a", ["ctx"])
    assert attempts["n"] == 3
    assert score == pytest.approx(0.87)


def test_concurrent_evaluation_respects_semaphore_and_preserves_order_and_usage() -> None:
    """EvaluationRunner executes samples concurrently up to max_concurrency preserving order."""
    samples = load_eval_samples("data/eval_sets/dev.jsonl")[:8]
    mock_clients = ModelClients(mock_mode=True)

    lock = threading.Lock()
    state = {"active": 0, "peak": 0}

    class _SlowPipelineDouble:
        def __init__(self) -> None:
            self.clients = mock_clients

        def run(self, query: str, config: RAGConfig) -> PipelineResult:
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            try:
                time.sleep(0.04)
                record_usage("rag_generation", calls=1, prompt_tokens=120, completion_tokens=30)
                chunk = RetrievedChunk(
                    chunk_id="doc_x::0",
                    doc_id="doc_x",
                    title="Doc X",
                    content=f"Evidence for {query}",
                    bm25_score=0.8,
                    vector_score=0.8,
                    fused_score=0.8,
                    rerank_score=0.9,
                    chunk_index=0,
                    total_chunks=1,
                )
                return PipelineResult(
                    query=query,
                    answer=f"Answer for {query}",
                    abstained=False,
                    retrieved_doc_ids=["doc_x"],
                    retrieved_chunks=[chunk],
                    latency_ms=40.0,
                    prompt_tokens=120,
                    completion_tokens=30,
                )
            finally:
                with lock:
                    state["active"] -= 1

    runner = EvaluationRunner(
        pipeline=_SlowPipelineDouble(),  # type: ignore[arg-type]
        max_concurrency=4,
    )
    tracker = UsageTracker(mock_mode=True)
    with usage_scope(tracker):
        result = runner.evaluate(samples, RAGConfig())

    assert [r.sample_id for r in result.samples] == [s.id for s in samples]
    assert 2 <= state["peak"] <= 4
    summary = tracker.summary()
    cats = {b.category: b.calls for b in summary.breakdown}
    assert cats["rag_generation"] == 8
    assert cats["faithfulness_judge"] == 8


def test_budget_cap_circuit_breaker_halts_tuning_loop_early(tmp_path: Path) -> None:
    """Hard token/USD budget caps trip decide_next after Round 1 instead of running 3 rounds."""
    # Direct UsageTracker unit check
    tracker = UsageTracker(mock_mode=True, max_budget_usd=0.001, max_total_tokens=5000)
    assert tracker.check_budget() == (False, "")
    tracker.record("rag_generation", calls=5, prompt_tokens=6000, completion_tokens=500)
    exceeded, reason = tracker.check_budget()
    assert exceeded is True
    assert "max_total_tokens" in reason
    assert "max_budget_usd" in reason
    assert tracker.summary().budget_exceeded is True

    # End-to-end API workflow run requesting max_rounds=3 but capped at max_total_tokens=1000
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_budget", clients=clients)
    mgr: RunManager | None = None
    try:
        mgr, client, _ = _make_manager(tmp_path, store, clients)
        resp = client.post(
            "/runs",
            json={
                "target_id": "builtin-enterprise",
                "thread_id": "budget-cap-001",
                "max_rounds": 3,
                "max_total_tokens": 1000,
            },
        )
        assert resp.status_code == 200
        with client.stream("GET", "/runs/budget-cap-001/stream") as sse:
            for _ in sse.iter_lines():
                pass

        rep = client.get("/runs/budget-cap-001/report").json()
        assert rep["status"] == "awaiting_approval"
        assert "Budget circuit breaker" in rep["report"]["stop_reason"]
        # Must stop at Round 1 rather than continuing to Rounds 2 and 3
        assert len(rep["report"]["round_summaries"]) == 1
        assert rep["usage"]["budget_exceeded"] is True
        assert rep["usage"]["max_total_tokens"] == 1000

        md = client.get("/runs/budget-cap-001/report?format=markdown").text
        assert "预算熔断已触发" in md

        history = client.get("/runs").json()["runs"]
        assert history[0]["thread_id"] == "budget-cap-001"
        assert history[0]["budget_exceeded"] is True
    finally:
        if mgr is not None:
            mgr.close()
        store.close()
