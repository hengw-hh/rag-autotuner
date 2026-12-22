"""Milestone 6 tests: FastAPI SSE endpoints, live stream, report API, and HITL approve/reject."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import RunManager, create_app
from src.evaluator.runner import EvaluationRunner
from src.rag_engine.clients import ModelClients
from src.rag_engine.indexer import DualIndexStore
from src.rag_engine.pipeline import RAGPipeline
from src.targets.registry import TargetRegistry


def _build_test_client(tmp_path: Path) -> tuple[TestClient, DualIndexStore, Path]:
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_api", clients=clients)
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
        checkpoint_db=tmp_path / "api_checkpoints.sqlite",
        report_dir=tmp_path / "reports",
        output_config_path=out_cfg,
    )
    app = create_app(manager=manager)
    return TestClient(app), store, out_cfg


def test_api_full_lifecycle_stream_report_and_approve(tmp_path: Path) -> None:
    client, store, out_cfg = _build_test_client(tmp_path)
    try:
        # 1. Dashboard & health
        dash = client.get("/")
        assert dash.status_code == 200
        assert "Enterprise RAG AutoTuner" in dash.text

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # 2. Launch run
        start_resp = client.post("/runs", json={"max_rounds": 2, "thread_id": "api-run-001"})
        assert start_resp.status_code == 200
        run_info = start_resp.json()
        assert run_info["thread_id"] == "api-run-001"
        assert run_info["stream_url"] == "/runs/api-run-001/stream"

        # 3. Consume SSE stream until awaiting_approval
        events_seen: list[str] = []
        with client.stream("GET", run_info["stream_url"]) as sse:
            assert sse.status_code == 200
            for line in sse.iter_lines():
                if line.startswith("event:"):
                    events_seen.append(line.split(":", 1)[1].strip())

        assert "run_started" in events_seen
        assert "node_progress" in events_seen
        assert "awaiting_approval" in events_seen
        assert not out_cfg.exists()

        # 4. Retrieve JSON and Markdown reports
        rep_json = client.get(run_info["report_url"])
        assert rep_json.status_code == 200
        body = rep_json.json()
        assert body["status"] == "awaiting_approval"
        assert len(body["report"]["specialist_traces"]) >= 2
        assert len(body["report"]["arbitration_traces"]) >= 1

        rep_md = client.get(f"{run_info['report_url']}?format=markdown")
        assert rep_md.status_code == 200
        assert "多 Agent 诊断与仲裁轨迹" in rep_md.text

        # 5. Approve & publish tuned config
        approve_resp = client.post(
            "/runs/api-run-001/approve",
            json={"approved": True, "reviewer": "api-tester", "comment": "Looks great"},
        )
        assert approve_resp.status_code == 200
        approved_data = approve_resp.json()
        assert approved_data["status"] == "approved"
        assert approved_data["published_config_path"] == str(out_cfg)
        assert out_cfg.exists()
    finally:
        store.close()


def test_api_reject_flow_and_404_handling(tmp_path: Path) -> None:
    client, store, out_cfg = _build_test_client(tmp_path)
    try:
        assert client.get("/runs/nonexistent/report").status_code == 404

        start_resp = client.post("/runs", json={"max_rounds": 1, "thread_id": "api-reject-001"})
        assert start_resp.status_code == 200

        with client.stream("GET", "/runs/api-reject-001/stream") as sse:
            for _ in sse.iter_lines():
                pass

        reject_resp = client.post(
            "/runs/api-reject-001/approve",
            json={"approved": False, "reviewer": "api-tester"},
        )
        assert reject_resp.status_code == 200
        assert reject_resp.json()["status"] == "rejected"
        assert reject_resp.json()["published_config_path"] is None
        assert not out_cfg.exists()
    finally:
        store.close()
