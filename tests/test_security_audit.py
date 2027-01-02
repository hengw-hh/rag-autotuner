"""Enterprise security and audit trail tests: SSRF guard, webhook HMAC, API auth, audit logs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from src.api.main import RunManager, create_app
from src.api.security import (
    sign_webhook_payload,
    validate_target_url,
    verify_webhook_signature,
)
from src.evaluator.runner import EvaluationRunner
from src.rag_engine.clients import ModelClients
from src.rag_engine.indexer import DualIndexStore
from src.rag_engine.pipeline import RAGPipeline
from src.targets.base import ExternalSearchConfig, TargetProfile
from src.targets.http_rag import HttpRagTarget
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
        checkpoint_db=tmp_path / "security_checkpoints.sqlite",
        report_dir=tmp_path / "reports",
        output_config_path=out_cfg,
    )
    return manager, TestClient(create_app(manager=manager)), out_cfg


def test_validate_target_url_ssrf_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """validate_target_url blocks unsafe schemes, cloud metadata, and private IPs when locked."""
    for bad_url in (
        "file:///etc/passwd",
        "ftp://example.com/rag",
        "http:///missing-host",
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://metadata.goog/computeMetadata/v1/",
        "http://0.0.0.0:8000/query",
        "http://[fe80::1]/query",
        "http://[::]/query",
    ):
        with pytest.raises(ValueError):
            validate_target_url(bad_url, allow_local=True)

    # Local URLs allowed when allow_local=True
    assert (
        validate_target_url("  http://127.0.0.1:9000/rag/query  ", allow_local=True)
        == "http://127.0.0.1:9000/rag/query"
    )
    assert (
        validate_target_url("http://localhost:9000/rag/query", allow_local=True)
        == "http://localhost:9000/rag/query"
    )

    # Local & RFC1918/ULA private URLs blocked when allow_local=False
    for private_url in (
        "http://127.0.0.1:9000/rag/query",
        "http://localhost:9000/rag/query",
        "http://rag.localhost:9000/query",
        "http://[::1]:9000/query",
        "http://10.0.0.1/rag/query",
        "http://172.16.4.12/rag/query",
        "http://192.168.1.1/rag/query",
        "http://[fd00::1]/rag/query",
    ):
        with pytest.raises(ValueError):
            validate_target_url(private_url, allow_local=False)

    # Env ALLOW_LOCAL_TARGET_URLS=false enforces local blocking by default
    monkeypatch.setenv("ALLOW_LOCAL_TARGET_URLS", "false")
    with pytest.raises(ValueError):
        validate_target_url("http://127.0.0.1:9000/rag/query")
    assert (
        validate_target_url("https://rag.example.com/v1/query")
        == "https://rag.example.com/v1/query"
    )


def test_register_target_rejects_ssrf_without_persisting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /targets returns HTTP 400 on SSRF URLs and never writes them to targets.json."""
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_ssrf", clients=clients)
    mgr: RunManager | None = None
    try:
        mgr, client, _ = _make_manager(tmp_path, store, clients)
        targets_file = tmp_path / "targets.json"
        ds_path = tmp_path / "eval.jsonl"
        ds_path.write_text(
            json.dumps({"id": "p1", "category": "positive", "query": "test"}) + "\n",
            encoding="utf-8",
        )

        # Blocked cloud metadata IP in query_url
        r1 = client.post(
            "/targets",
            json={
                "target_id": "bad-meta-ip",
                "name": "Bad Metadata IP",
                "kind": "http_rag",
                "settings": {
                    "query_url": "http://169.254.169.254/latest/meta-data/",
                    "dataset_path": str(ds_path),
                },
            },
        )
        assert r1.status_code == 400
        assert not targets_file.exists()

        # Blocked metadata hostname in apply_url
        r2 = client.post(
            "/targets",
            json={
                "target_id": "bad-apply-host",
                "name": "Bad Apply Host",
                "kind": "http_rag",
                "settings": {
                    "query_url": "https://rag.example.com/query",
                    "apply_url": "http://metadata.google.internal/apply",
                    "dataset_path": str(ds_path),
                },
            },
        )
        assert r2.status_code == 400
        assert not targets_file.exists()

        # Blocked loopback when ALLOW_LOCAL_TARGET_URLS=false
        monkeypatch.setenv("ALLOW_LOCAL_TARGET_URLS", "false")
        r3 = client.post(
            "/targets",
            json={
                "target_id": "blocked-local",
                "name": "Blocked Local",
                "kind": "http_rag",
                "settings": {
                    "query_url": "http://127.0.0.1:9000/rag/query",
                    "dataset_path": str(ds_path),
                },
            },
        )
        assert r3.status_code == 400
        assert not targets_file.exists()

        ids = {t["profile"]["target_id"] for t in client.get("/targets").json()["targets"]}
        assert "bad-meta-ip" not in ids
        assert "bad-apply-host" not in ids
        assert "blocked-local" not in ids
    finally:
        if mgr is not None:
            mgr.close()
        store.close()


def test_webhook_hmac_signing_and_http_rag_apply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Webhook HMAC helper and HttpRagTarget.apply_config sign exact raw POST bytes."""
    secret = "test-webhook-secret"
    sample_body = b'{"config":{"top_k":3},"target_id":"demo"}'
    headers = sign_webhook_payload(sample_body, secret, timestamp="1700000000")
    assert headers["X-AutoTuner-Timestamp"] == "1700000000"
    assert headers["X-AutoTuner-Signature"].startswith("sha256=")
    assert verify_webhook_signature(
        sample_body,
        secret,
        headers["X-AutoTuner-Signature"],
        headers["X-AutoTuner-Timestamp"],
    )
    assert not verify_webhook_signature(
        sample_body + b"x",
        secret,
        headers["X-AutoTuner-Signature"],
        headers["X-AutoTuner-Timestamp"],
    )
    assert not verify_webhook_signature(
        sample_body,
        "wrong-secret",
        headers["X-AutoTuner-Signature"],
        headers["X-AutoTuner-Timestamp"],
    )
    assert not verify_webhook_signature(
        sample_body,
        secret,
        headers["X-AutoTuner-Signature"],
        "1700000001",
    )

    # End-to-end HttpRagTarget.apply_config with injected MockTransport
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "raw_body": bytes(request.content),
                "signature": request.headers.get("X-AutoTuner-Signature", ""),
                "timestamp": request.headers.get("X-AutoTuner-Timestamp", ""),
                "content_type": request.headers.get("Content-Type", ""),
            }
        )
        return httpx.Response(200, json={"applied": True})

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        ds_path = tmp_path / "eval.jsonl"
        ds_path.write_text("", encoding="utf-8")
        profile = TargetProfile(
            target_id="signed-http-rag",
            name="Signed HTTP RAG",
            kind="http_rag",
            settings={
                "query_url": "https://rag.example.com/query",
                "apply_url": "https://rag.example.com/apply",
                "dataset_path": str(ds_path),
                "publish_config_path": str(tmp_path / "signed.tuned.json"),
                "webhook_secret": secret,
            },
        )
        target = HttpRagTarget(
            profile,
            http_client=mock_http,
            clients=ModelClients(mock_mode=True),
        )
        res = target.apply_config(
            ExternalSearchConfig(top_k=3),
            apply_mode="webhook",
            thread_id="sec-run-1",
            reviewer="sec-ops",
        )
        assert res.applied is True
        assert res.method == "http_webhook"
        assert len(captured) == 1
        req_info = captured[0]
        assert req_info["signature"].startswith("sha256=")
        assert req_info["timestamp"].isdigit()
        assert verify_webhook_signature(
            req_info["raw_body"],
            secret,
            req_info["signature"],
            req_info["timestamp"],
        )
        parsed_body = json.loads(req_info["raw_body"].decode("utf-8"))
        assert parsed_body["target_id"] == "signed-http-rag"
        assert parsed_body["thread_id"] == "sec-run-1"

        # Env WEBHOOK_SIGNING_SECRET fallback when settings.webhook_secret is omitted
        monkeypatch.setenv("WEBHOOK_SIGNING_SECRET", "env-webhook-secret")
        profile_env = TargetProfile(
            target_id="signed-env-rag",
            name="Signed Env RAG",
            kind="http_rag",
            settings={
                "query_url": "https://rag.example.com/query",
                "apply_url": "https://rag.example.com/apply",
                "dataset_path": str(ds_path),
                "publish_config_path": str(tmp_path / "signed_env.tuned.json"),
            },
        )
        target_env = HttpRagTarget(
            profile_env,
            http_client=mock_http,
            clients=ModelClients(mock_mode=True),
        )
        target_env.apply_config(ExternalSearchConfig(top_k=4), apply_mode="webhook")
        assert len(captured) == 2
        assert verify_webhook_signature(
            captured[1]["raw_body"],
            "env-webhook-secret",
            captured[1]["signature"],
            captured[1]["timestamp"],
        )
    finally:
        mock_http.close()


def test_optional_api_auth_enforcement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """API_AUTH_TOKEN protects mutating routes while leaving GET /health open."""
    monkeypatch.setenv("API_AUTH_TOKEN", "test-api-token")
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_auth", clients=clients)
    mgr: RunManager | None = None
    try:
        mgr, client, _ = _make_manager(tmp_path, store, clients)
        ds_path = tmp_path / "auth_eval.jsonl"
        ds_path.write_text(
            json.dumps({"id": "p1", "category": "positive", "query": "err"}) + "\n",
            encoding="utf-8",
        )

        # Read-only health & static dashboard remain open; business APIs require auth
        assert client.get("/health").status_code == 200
        assert client.get("/").status_code == 200
        assert client.get("/audit-logs").status_code == 401
        assert client.get("/targets").status_code == 401
        assert client.get("/runs").status_code == 401
        assert (
            client.post(
                "/targets/builtin-enterprise/query",
                json={"query": "ERR_GW_4291"},
            ).status_code
            == 401
        )
        assert (
            client.get("/audit-logs", headers={"X-API-Key": "test-api-token"}).status_code
            == 200
        )
        assert (
            client.get("/targets", headers={"Authorization": "Bearer test-api-token"}).status_code
            == 200
        )

        target_payload = {
            "target_id": "auth-http-rag",
            "name": "Auth HTTP RAG",
            "kind": "http_rag",
            "settings": {
                "query_url": "https://rag.example.com/query",
                "dataset_path": str(ds_path),
            },
        }

        # Missing or wrong token rejected with 401 on mutating routes
        assert client.post("/targets", json=target_payload).status_code == 401
        assert (
            client.post(
                "/targets",
                json=target_payload,
                headers={"Authorization": "Bearer wrong-token"},
            ).status_code
            == 401
        )
        assert client.post("/runs", json={"max_rounds": 1}).status_code == 401
        assert (
            client.post(
                "/runs/auth-run-1/approve",
                json={"approved": True, "reviewer": "tester"},
            ).status_code
            == 401
        )
        assert client.delete("/targets/auth-http-rag").status_code == 401

        # Valid Authorization: Bearer token succeeds (case-insensitive scheme)
        reg_ok = client.post(
            "/targets",
            json=target_payload,
            headers={"Authorization": "bearer test-api-token"},
        )
        assert reg_ok.status_code == 200

        # Valid X-API-Key header succeeds; SSE stream also enforces auth
        run_ok = client.post(
            "/runs",
            json={"max_rounds": 1, "thread_id": "auth-run-1"},
            headers={"X-API-Key": "test-api-token"},
        )
        assert run_ok.status_code == 200
        assert client.get("/runs/auth-run-1/stream").status_code == 401
        with client.stream(
            "GET",
            "/runs/auth-run-1/stream",
            headers={"X-API-Key": "test-api-token"},
        ) as sse:
            assert sse.status_code == 200
            for _ in sse.iter_lines():
                pass

        # Approve requires auth and succeeds with Bearer token
        assert (
            client.post(
                "/runs/auth-run-1/approve",
                json={"approved": True, "reviewer": "sec-reviewer"},
            ).status_code
            == 401
        )
        approve_ok = client.post(
            "/runs/auth-run-1/approve",
            json={"approved": True, "reviewer": "sec-reviewer"},
            headers={"Authorization": "Bearer test-api-token"},
        )
        assert approve_ok.status_code == 200
        assert approve_ok.json()["status"] == "approved"

        # Delete succeeds with X-API-Key
        del_ok = client.delete(
            "/targets/auth-http-rag",
            headers={"X-API-Key": "test-api-token"},
        )
        assert del_ok.status_code == 200
    finally:
        if mgr is not None:
            mgr.close()
        store.close()


def test_persistent_audit_trail_survives_restart(tmp_path: Path) -> None:
    """Audit trail records register/approve/reject/delete events and survives RunManager restart."""
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_audit", clients=clients)
    mgr1: RunManager | None = None
    mgr2: RunManager | None = None
    try:
        mgr1, client1, out_cfg = _make_manager(tmp_path, store, clients)
        ds_path = tmp_path / "audit_eval.jsonl"
        ds_path.write_text(
            json.dumps({"id": "p1", "category": "positive", "query": "test"}) + "\n",
            encoding="utf-8",
        )

        # 1. Register custom target -> target_registered
        reg = client1.post(
            "/targets",
            json={
                "target_id": "audit-target",
                "name": "Audit Target",
                "kind": "http_rag",
                "settings": {
                    "query_url": "https://rag.example.com/query",
                    "dataset_path": str(ds_path),
                    "publish_config_path": str(tmp_path / "audit_target.tuned.json"),
                },
            },
        )
        assert reg.status_code == 200

        # 2. Run & approve -> run_approved
        r1 = client1.post("/runs", json={"max_rounds": 1, "thread_id": "audit-approve-1"})
        assert r1.status_code == 200
        with client1.stream("GET", "/runs/audit-approve-1/stream") as sse:
            for _ in sse.iter_lines():
                pass
        app_resp = client1.post(
            "/runs/audit-approve-1/approve",
            json={
                "approved": True,
                "reviewer": "alice-sre",
                "comment": "verified holdout gain",
                "apply_mode": "config_file",
            },
        )
        assert app_resp.status_code == 200

        # 3. Run & reject -> run_rejected
        r2 = client1.post("/runs", json={"max_rounds": 1, "thread_id": "audit-reject-1"})
        assert r2.status_code == 200
        with client1.stream("GET", "/runs/audit-reject-1/stream") as sse:
            for _ in sse.iter_lines():
                pass
        rej_resp = client1.post(
            "/runs/audit-reject-1/approve",
            json={"approved": False, "reviewer": "bob-sre", "comment": "latency too high"},
        )
        assert rej_resp.status_code == 200

        # 4. Delete custom target -> target_deleted
        del_resp = client1.delete("/targets/audit-target")
        assert del_resp.status_code == 200

        mgr1.close()
        mgr1 = None

        # Restart RunManager against the same SQLite DB
        mgr2, client2, _ = _make_manager(tmp_path, store, clients)
        all_logs = client2.get("/audit-logs?limit=20").json()["logs"]
        event_types = [entry["event_type"] for entry in all_logs]
        assert event_types == [
            "target_deleted",
            "run_rejected",
            "run_approved",
            "target_registered",
        ]

        # Verify filtering by thread_id and target_id
        approved_logs = client2.get("/audit-logs?thread_id=audit-approve-1").json()["logs"]
        assert len(approved_logs) == 1
        assert approved_logs[0]["event_type"] == "run_approved"
        assert approved_logs[0]["actor"] == "alice-sre"
        assert approved_logs[0]["decision"] == "approved"
        assert approved_logs[0]["apply_mode"] == "config_file"
        assert approved_logs[0]["destination"] == str(out_cfg)
        assert approved_logs[0]["details"]["comment"] == "verified holdout gain"

        target_logs = client2.get("/audit-logs?target_id=audit-target").json()["logs"]
        assert [entry["event_type"] for entry in target_logs] == [
            "target_deleted",
            "target_registered",
        ]
    finally:
        if mgr1 is not None:
            mgr1.close()
        if mgr2 is not None:
            mgr2.close()
        store.close()
