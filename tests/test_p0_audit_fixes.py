"""Regression tests covering all four P0 audit fixes (HITL, Security, Real Judge, Indexer)."""

from __future__ import annotations

import concurrent.futures
import json
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.api.main import ApprovalRequest, RunManager, create_app
from src.api.security import REDACTED_SECRET_VALUE, validate_target_url
from src.evaluator.runner import EvaluationRunner
from src.rag_engine.clients import ModelClients
from src.rag_engine.indexer import DualIndexStore
from src.rag_engine.pipeline import RAGPipeline
from src.rag_engine.usage import UsageTracker, usage_scope
from src.targets.base import ExternalSearchConfig, TargetProfile
from src.targets.builtin import BuiltInQdrantTarget
from src.targets.http_rag import HttpRagTarget
from src.targets.registry import TargetRegistry
from src.targets.sqlite_hybrid import SqliteHybridTarget


def _build_manager(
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
        checkpoint_db=tmp_path / "p0_checkpoints.sqlite",
        report_dir=tmp_path / "reports",
        output_config_path=out_cfg,
    )
    return manager, TestClient(create_app(manager=manager)), out_cfg


def _run_to_awaiting_approval(client: TestClient, thread_id: str) -> None:
    resp = client.post("/runs", json={"max_rounds": 1, "thread_id": thread_id})
    assert resp.status_code == 200
    with client.stream("GET", f"/runs/{thread_id}/stream") as sse:
        for _ in sse.iter_lines():
            pass


# ---------------------------------------------------------------------------
# P0-1: HITL approval concurrency race, idempotency, failure rollback, & UI
# ---------------------------------------------------------------------------


def test_p0_1_concurrent_approvals_publish_once_and_idempotency_key_replays(
    tmp_path: Path,
) -> None:
    """Concurrent approve calls invoke workflow exactly once; same key replays idempotently."""
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_p01", clients=clients)
    mgr: RunManager | None = None
    try:
        mgr, client, out_cfg = _build_manager(tmp_path, store, clients)
        _run_to_awaiting_approval(client, "p01-race-001")

        # Spy on workflow.invoke to count actual resume/publish invocations and slow it slightly
        orig_invoke = mgr.builtin_workflow.invoke
        invoke_count = {"n": 0}
        count_lock = threading.Lock()

        def _slow_invoke(*args: Any, **kwargs: Any) -> Any:
            with count_lock:
                invoke_count["n"] += 1
            time.sleep(0.08)
            return orig_invoke(*args, **kwargs)

        mgr.builtin_workflow.invoke = _slow_invoke  # type: ignore[method-assign]

        def _fire_approve(idx: int) -> int:
            resp = client.post(
                "/runs/p01-race-001/approve",
                json={"approved": True, "reviewer": f"rev-{idx}"},
                headers={"Idempotency-Key": f"distinct-key-{idx}"},
            )
            return resp.status_code

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            statuses = list(pool.map(_fire_approve, range(5)))

        assert statuses.count(200) == 1
        assert statuses.count(409) == 4
        assert invoke_count["n"] == 1
        assert out_cfg.exists()

        # Verify idempotent replay with the winning key succeeds without re-invoking workflow
        row = mgr.run_store.get_run("p01-race-001")
        assert row is not None
        winning_key = row["approval_idempotency_key"]
        assert winning_key is not None

        replay = client.post(
            "/runs/p01-race-001/approve",
            json={"approved": True, "reviewer": "retry-client"},
            headers={"Idempotency-Key": winning_key},
        )
        assert replay.status_code == 200
        assert replay.json()["status"] == "approved"
        assert replay.json().get("idempotent_replay") is True
        assert invoke_count["n"] == 1

        # Different key after completion still returns 409 Conflict
        other = client.post(
            "/runs/p01-race-001/approve",
            json={"approved": True, "reviewer": "other-client"},
            headers={"Idempotency-Key": "completely-other-key"},
        )
        assert other.status_code == 409
    finally:
        if mgr is not None:
            mgr.close()
        store.close()


def test_p0_1_failed_publish_releases_claim_records_audit_and_allows_retry(
    tmp_path: Path,
) -> None:
    """When workflow resume/publish throws, status reverts from 'approving' and retry works."""
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_p01_fail", clients=clients)
    mgr: RunManager | None = None
    try:
        mgr, client, out_cfg = _build_manager(tmp_path, store, clients)
        _run_to_awaiting_approval(client, "p01-fail-001")

        orig_invoke = mgr.builtin_workflow.invoke
        should_fail = {"flag": True}

        def _flaky_invoke(*args: Any, **kwargs: Any) -> Any:
            if should_fail["flag"]:
                should_fail["flag"] = False
                raise RuntimeError("simulated webhook 502 outage")
            return orig_invoke(*args, **kwargs)

        mgr.builtin_workflow.invoke = _flaky_invoke  # type: ignore[method-assign]

        # First attempt fails -> returns 500, reverts DB status to awaiting_approval, writes audit
        with pytest.raises(HTTPException) as exc_info:
            mgr.approve_run(
                "p01-fail-001",
                ApprovalRequest(approved=True, reviewer="ops-1"),
                idempotency_key="fail-then-retry",
            )
        assert exc_info.value.status_code == 500

        row_after_fail = mgr.run_store.get_run("p01-fail-001")
        assert row_after_fail is not None
        assert row_after_fail["status"] == "awaiting_approval"
        assert row_after_fail["approval_idempotency_key"] is None

        fail_logs = mgr.run_store.list_audit_logs(thread_id="p01-fail-001")
        assert any(log["event_type"] == "run_approval_failed" for log in fail_logs)

        # Retry succeeds cleanly once transient failure clears
        retry_res = mgr.approve_run(
            "p01-fail-001",
            ApprovalRequest(approved=True, reviewer="ops-1"),
            idempotency_key="fail-then-retry",
        )
        assert retry_res["status"] == "approved"
        assert out_cfg.exists()
    finally:
        if mgr is not None:
            mgr.close()
        store.close()


def test_p0_1_webhook_forwards_idempotency_key_and_dashboard_checks_res_ok(
    tmp_path: Path,
) -> None:
    """HttpRagTarget webhook sends X-Idempotency-Key and web/index.html checks res.ok."""
    captured_headers: list[dict[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(dict(request.headers))
        return httpx.Response(200, json={"applied": True})

    mock_http = httpx.Client(transport=httpx.MockTransport(_handler))
    try:
        ds_path = tmp_path / "eval.jsonl"
        ds_path.write_text("", encoding="utf-8")
        profile = TargetProfile(
            target_id="idem-http",
            name="Idempotent HTTP",
            kind="http_rag",
            settings={
                "query_url": "https://rag.example.com/query",
                "apply_url": "https://rag.example.com/apply",
                "dataset_path": str(ds_path),
                "publish_config_path": str(tmp_path / "idem.tuned.json"),
            },
        )
        target = HttpRagTarget(profile, http_client=mock_http, clients=ModelClients(mock_mode=True))
        target.apply_config(
            ExternalSearchConfig(top_k=3),
            apply_mode="webhook",
            thread_id="idem-run-9",
            reviewer="sre",
            idempotency_key="client-idem-abc",
        )
        assert len(captured_headers) == 1
        assert captured_headers[0].get("x-idempotency-key") == "client-idem-abc"
    finally:
        mock_http.close()

    html = Path("web/index.html").read_text(encoding="utf-8")
    assert "if (!res.ok)" in html
    assert "Idempotency-Key" in html


# ---------------------------------------------------------------------------
# P0-2: Secret redaction, DNS SSRF, sqlite_hybrid SSRF, path whitelist, auth
# ---------------------------------------------------------------------------


def test_p0_2_target_secret_redaction_and_env_var_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET/POST /targets redact secrets; adapters resolve *_env secret references."""
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_p02_sec", clients=clients)
    mgr: RunManager | None = None
    try:
        mgr, client, _ = _build_manager(tmp_path, store, clients)
        ds_path = tmp_path / "eval.jsonl"
        ds_path.write_text(
            json.dumps({"id": "p1", "category": "positive", "query": "test"}) + "\n",
            encoding="utf-8",
        )

        reg = client.post(
            "/targets",
            json={
                "target_id": "secret-http-target",
                "name": "Secret HTTP Target",
                "kind": "http_rag",
                "settings": {
                    "query_url": "https://rag.example.com/query",
                    "apply_url": "https://rag.example.com/apply",
                    "dataset_path": str(ds_path),
                    "api_key": "top-secret-bearer-token",
                    "webhook_secret": "top-secret-hmac-key",
                },
            },
        )
        assert reg.status_code == 200
        reg_settings = reg.json()["profile"]["settings"]
        assert reg_settings["api_key"] == REDACTED_SECRET_VALUE
        assert reg_settings["webhook_secret"] == REDACTED_SECRET_VALUE

        listed = client.get("/targets").json()["targets"]
        entry = next(t for t in listed if t["profile"]["target_id"] == "secret-http-target")
        assert entry["profile"]["settings"]["api_key"] == REDACTED_SECRET_VALUE
        assert entry["profile"]["settings"]["webhook_secret"] == REDACTED_SECRET_VALUE
        assert "top-secret-bearer-token" not in json.dumps(listed)
        assert "top-secret-hmac-key" not in json.dumps(listed)

        # Env-var secret reference works in HttpRagTarget
        monkeypatch.setenv("MY_RAG_API_KEY", "env-resolved-key")
        monkeypatch.setenv("MY_RAG_WH_SECRET", "env-resolved-secret")
        env_profile = TargetProfile(
            target_id="env-ref-http",
            name="Env Ref HTTP",
            kind="http_rag",
            settings={
                "query_url": "https://rag.example.com/query",
                "dataset_path": str(ds_path),
                "api_key_env": "MY_RAG_API_KEY",
                "webhook_secret_env": "MY_RAG_WH_SECRET",
            },
        )
        adapter = HttpRagTarget(env_profile, clients=clients)
        assert adapter.headers["Authorization"] == "Bearer env-resolved-key"
        assert adapter.webhook_secret == "env-resolved-secret"
    finally:
        if mgr is not None:
            mgr.close()
        store.close()


def test_p0_2_dns_ssrf_blocks_metadata_private_and_rebind_and_sqlite_embedding_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """validate_target_url resolves DNS and blocks metadata/private IPs and sqlite embedding URL."""

    def _mock_getaddrinfo(host: str, port: Any, *args: Any, **kwargs: Any) -> list[Any]:
        mapping = {
            "meta-rebind.evil.test": [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 80))
            ],
            "private-rfc1918.evil.test": [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.1.25", 80))
            ],
            "loopback-alias.evil.test": [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80))
            ],
            "public-rag.example.test": [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
            ],
        }
        if host in mapping:
            return mapping[host]
        raise socket.gaierror("offline test domain")

    monkeypatch.setattr(socket, "getaddrinfo", _mock_getaddrinfo)

    # DNS pointing to metadata or RFC1918 private IP is blocked even with allow_local=True
    with pytest.raises(ValueError, match="metadata|link-local"):
        validate_target_url("http://meta-rebind.evil.test/latest/meta-data/", allow_local=True)
    with pytest.raises(ValueError, match="private"):
        validate_target_url("http://private-rfc1918.evil.test/rag/query", allow_local=True)

    # Loopback DNS respects allow_local flag
    assert (
        validate_target_url("http://loopback-alias.evil.test/rag/query", allow_local=True)
        == "http://loopback-alias.evil.test/rag/query"
    )
    with pytest.raises(ValueError, match="loopback"):
        validate_target_url("http://loopback-alias.evil.test/rag/query", allow_local=False)

    # Public IP passes
    assert (
        validate_target_url("https://public-rag.example.test/rag/query", allow_local=False)
        == "https://public-rag.example.test/rag/query"
    )

    # sqlite_hybrid.embedding_base_url SSRF is blocked both at POST /targets and adapter init
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_p02_sql", clients=clients)
    mgr: RunManager | None = None
    try:
        mgr, client, _ = _build_manager(tmp_path, store, clients)
        ds_path = tmp_path / "eval.jsonl"
        ds_path.write_text("", encoding="utf-8")
        db_path = tmp_path / "rag.sqlite"
        db_path.write_bytes(b"")

        bad_sql = client.post(
            "/targets",
            json={
                "target_id": "bad-sqlite-ssrf",
                "name": "Bad SQLite SSRF",
                "kind": "sqlite_hybrid",
                "settings": {
                    "db_path": str(db_path),
                    "dataset_path": str(ds_path),
                    "embedding_base_url": "http://meta-rebind.evil.test/v1",
                },
            },
        )
        assert bad_sql.status_code == 400

        with pytest.raises(ValueError):
            SqliteHybridTarget(
                TargetProfile(
                    target_id="bad-sql-direct",
                    name="Bad SQL Direct",
                    kind="sqlite_hybrid",
                    settings={
                        "db_path": str(db_path),
                        "dataset_path": str(ds_path),
                        "embedding_base_url": "http://private-rfc1918.evil.test/v1",
                    },
                )
            )
    finally:
        if mgr is not None:
            mgr.close()
        store.close()


def test_p0_2_path_traversal_and_js_source_patch_blocked_and_full_api_auth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /targets blocks path traversal and unauthorized js_source_path; auth guards all APIs."""
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_p02_path", clients=clients)
    mgr: RunManager | None = None
    try:
        mgr, client, _ = _build_manager(tmp_path, store, clients)
        ds_path = tmp_path / "eval.jsonl"
        ds_path.write_text(
            json.dumps({"id": "p1", "category": "positive", "query": "test"}) + "\n",
            encoding="utf-8",
        )
        js_path = tmp_path / "rag-store.mjs"
        js_path.write_text("export const DEFAULT_SEARCH_OPTIONS = {};\n", encoding="utf-8")

        # 1. Path traversal '..' rejected
        trav = client.post(
            "/targets",
            json={
                "target_id": "trav-target",
                "name": "Traversal",
                "kind": "http_rag",
                "settings": {
                    "query_url": "https://rag.example.com/query",
                    "dataset_path": "../secret.jsonl",
                },
            },
        )
        assert trav.status_code == 400

        # 2. Out-of-root absolute path rejected
        outside = tmp_path.parent / "outside_rag_autotuner_forbidden.jsonl"
        out_resp = client.post(
            "/targets",
            json={
                "target_id": "outside-target",
                "name": "Outside",
                "kind": "http_rag",
                "settings": {
                    "query_url": "https://rag.example.com/query",
                    "dataset_path": str(outside),
                },
            },
        )
        assert out_resp.status_code == 400

        # 3. js_source_path blocked by default unless ALLOW_JS_SOURCE_PATCH=true
        monkeypatch.delenv("ALLOW_JS_SOURCE_PATCH", raising=False)
        js_resp = client.post(
            "/targets",
            json={
                "target_id": "js-blocked",
                "name": "JS Blocked",
                "kind": "sqlite_hybrid",
                "settings": {
                    "db_path": str(tmp_path / "rag.sqlite"),
                    "dataset_path": str(ds_path),
                    "js_source_path": str(js_path),
                    "mock_embed": True,
                },
            },
        )
        assert js_resp.status_code == 400
        assert "ALLOW_JS_SOURCE_PATCH" in js_resp.json()["detail"]

        # 4. Full API authentication when API_AUTH_TOKEN is configured
        monkeypatch.setenv("API_AUTH_TOKEN", "p02-secret-token")
        assert client.get("/health").status_code == 200
        assert client.get("/").status_code == 200
        assert client.get("/targets").status_code == 401
        assert client.get("/targets/builtin-enterprise/health").status_code == 401
        assert (
            client.post(
                "/targets/builtin-enterprise/query",
                json={"query": "ERR_GW_4291"},
            ).status_code
            == 401
        )
        assert client.get("/runs").status_code == 401
        assert client.get("/runs/nonexistent/report").status_code == 401
        assert client.get("/audit-logs").status_code == 401

        auth_hdr = {"Authorization": "Bearer p02-secret-token"}
        assert client.get("/targets", headers=auth_hdr).status_code == 200
        assert (
            client.post(
                "/targets/builtin-enterprise/query",
                json={"query": "ERR_GW_4291"},
                headers=auth_hdr,
            ).status_code
            == 200
        )
    finally:
        if mgr is not None:
            mgr.close()
        store.close()


# ---------------------------------------------------------------------------
# P0-3: Real-mode judge abstention gate, JUDGE_LLM_MODEL, expected_answer, parse retry
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_3_real_mode_judge_abstention_model_expected_answer_and_parse_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live judge gates abstention, uses JUDGE_LLM_MODEL, and checks expected_answer."""
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("JUDGE_LLM_MODEL", "claude-judge-independent")

    clients = ModelClients(mock_mode=False, max_retries=1)
    assert clients.judge_llm_model == "claude-judge-independent"

    recorded_calls: list[dict[str, Any]] = []
    queued_responses: list[str] = []

    async def _fake_async_create(**kwargs: Any) -> Any:
        recorded_calls.append(kwargs)
        content = queued_responses.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=60, completion_tokens=20),
        )

    clients._async_openai = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_async_create))
    )  # type: ignore[assignment]

    # 1. Unanswerable + abstained -> 1.0 with ZERO LLM calls
    s_unans_ok = await clients.judge_faithfulness(
        query="What is the lunch menu?",
        answer="Insufficient evidence in knowledge base: cannot answer.",
        context_blocks=[],
        is_unanswerable=True,
        abstained=True,
    )
    assert s_unans_ok == 1.0
    assert len(recorded_calls) == 0

    # 2. Unanswerable + hallucinated (not abstained) -> 0.0 with ZERO LLM calls
    s_unans_bad = await clients.judge_faithfulness(
        query="What is the lunch menu?",
        answer="Ramen is served every Tuesday.",
        context_blocks=["Gateway error doc"],
        is_unanswerable=True,
        abstained=False,
    )
    assert s_unans_bad == 0.0
    assert len(recorded_calls) == 0

    # 3. Answerable + false abstention -> 0.0 with ZERO LLM calls
    s_false_abstain = await clients.judge_faithfulness(
        query="What causes ERR_GW_4291?",
        answer="Insufficient evidence in knowledge base.",
        context_blocks=[],
        is_unanswerable=False,
        abstained=True,
    )
    assert s_false_abstain == 0.0
    assert len(recorded_calls) == 0

    # 4. expected_answer catches faithful-but-off-topic answer & uses JUDGE_LLM_MODEL
    queued_responses.append(
        json.dumps(
            {
                "supported_claims": 1,
                "total_claims": 1,
                "faithfulness": 1.0,
                "answer_correctness": 0.1,
                "reason": "Quotes overview header faithfully but omits ERR_GW_4291 remediation.",
            }
        )
    )
    s_offtopic = await clients.judge_faithfulness(
        query="How do we remediate ERR_GW_4291?",
        answer="Edge API Gateway enforces tenant quotas.",
        context_blocks=["Edge API Gateway enforces tenant quotas. ERR_GW_4291: raise burst."],
        is_unanswerable=False,
        abstained=False,
        expected_answer="Increase X-Quota-Burst override or enable adaptive backoff.",
    )
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["model"] == "claude-judge-independent"
    assert "Expected Answer:" in recorded_calls[0]["messages"][0]["content"]
    assert s_offtopic == pytest.approx(0.55, abs=1e-4)

    # 5. Parse failure records judge_parse_errors telemetry and retries once cleanly
    queued_responses.extend(
        [
            "{not-valid-json",
            json.dumps({"faithfulness": 0.9, "answer_correctness": 0.8, "reason": "ok"}),
        ]
    )
    tracker = UsageTracker(mock_mode=False)
    with usage_scope(tracker):
        s_recovered = await clients.judge_faithfulness(
            query="Fix ERR_GW_4291?",
            answer="Increase X-Quota-Burst override.",
            context_blocks=["ERR_GW_4291: Increase X-Quota-Burst override."],
            expected_answer="Increase X-Quota-Burst override.",
        )
    assert s_recovered == pytest.approx(0.85, abs=1e-4)
    assert clients.judge_parse_errors == 1
    assert tracker.summary().judge_parse_errors == 1


# ---------------------------------------------------------------------------
# P0-4: DualIndexStore manifest validation & real embedding_dim inspection
# ---------------------------------------------------------------------------


def test_p0_4_dual_index_store_manifest_rebuilds_on_model_dim_or_doc_change(
    tmp_path: Path,
) -> None:
    """DualIndexStore detects mock->live/dim/model/doc changes via manifest and rebuilds cleanly."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    doc_file = docs_dir / "doc_01_test.md"
    doc_file.write_text("# Gateway Guide\nERR_GW_4291 burst limit exceeded.\n", encoding="utf-8")
    storage_dir = tmp_path / "qdrant_manifest"

    # 1. Build in MOCK_MODE=true (256d)
    mock_clients = ModelClients(mock_mode=True)
    store_mock = DualIndexStore(docs_dir=docs_dir, storage_dir=storage_dir, clients=mock_clients)
    try:
        manifest_512 = store_mock.get_manifest("chunk_512")
        assert manifest_512["mock_mode"] is True
        assert manifest_512["vector_dim"] == 256
        assert (storage_dir / "chunk_512_manifest.json").exists()
        assert store_mock.get_vector_dim("chunk_512") == 256
    finally:
        store_mock.close()

    # 2. Reopen same storage_dir with a 64d "live" embedding client -> MUST rebuild automatically!
    class _StubLiveEmbedClients(ModelClients):
        def __init__(self, model_name: str, dim: int) -> None:
            super().__init__(mock_mode=False)
            self.embedding_model = model_name
            self.embedding_dim = dim
            self.embed_batch_calls = 0

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            self.embed_batch_calls += 1
            return [[0.1] * self.embedding_dim for _ in texts]

    live_64 = _StubLiveEmbedClients("custom-bge-64", dim=64)
    store_live_64 = DualIndexStore(docs_dir=docs_dir, storage_dir=storage_dir, clients=live_64)
    try:
        assert live_64.embed_batch_calls == 2  # rebuilt both chunk_512 and chunk_1024
        assert store_live_64.get_vector_dim("chunk_512") == 64
        # search_vector succeeds with 64d vectors (no Qdrant dimension mismatch crash!)
        hits = store_live_64.search_vector("ERR_GW_4291", "chunk_512", top_k=3)
        assert len(hits) >= 1

        # BuiltInQdrantTarget.inspect() reports real 64d vector_dim instead of hardcoded 1536
        pipeline = RAGPipeline(index_store=store_live_64, clients=live_64)
        runner = EvaluationRunner(pipeline=pipeline)
        target = BuiltInQdrantTarget(
            TargetProfile(
                target_id="builtin-enterprise",
                name="Built-in",
                kind="builtin_qdrant",
                is_builtin=True,
                settings={},
            ),
            runner=runner,
        )
        health = target.inspect()
        assert health.embedding_dim == 64
        assert health.embedding_model == "custom-bge-64"
    finally:
        store_live_64.close()

    # 3. Reloading with identical model/dim/docs hits cache (0 embed_texts calls)
    live_64_reload = _StubLiveEmbedClients("custom-bge-64", dim=64)
    store_cached = DualIndexStore(
        docs_dir=docs_dir, storage_dir=storage_dir, clients=live_64_reload
    )
    try:
        assert live_64_reload.embed_batch_calls == 0
        assert store_cached.get_vector_dim("chunk_512") == 64
    finally:
        store_cached.close()

    # 4. Modifying a document invalidates docs_sha256 manifest and triggers automatic rebuild
    doc_file.write_text(
        "# Gateway Guide\nERR_GW_4291 burst limit exceeded. Added new remediation step.\n",
        encoding="utf-8",
    )
    live_64_changed = _StubLiveEmbedClients("custom-bge-64", dim=64)
    store_rebuilt = DualIndexStore(
        docs_dir=docs_dir, storage_dir=storage_dir, clients=live_64_changed
    )
    try:
        assert live_64_changed.embed_batch_calls == 2
        assert "Added new remediation step" in store_rebuilt.get_chunks("chunk_512")[0].content
    finally:
        store_rebuilt.close()
