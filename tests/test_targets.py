"""Tests for pluggable RAG targets: Registry, SQLite Hybrid (with JS patch+backup), and HTTP RAG."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api.main import RunManager, create_app
from src.evaluator.runner import EvaluationRunner
from src.rag_engine.clients import ModelClients
from src.rag_engine.indexer import DualIndexStore
from src.rag_engine.pipeline import RAGPipeline
from src.targets.base import (
    ExternalSearchConfig,
    TargetProfile,
    build_safe_fts_query,
)
from src.targets.http_rag import HttpRagTarget
from src.targets.registry import TargetRegistry
from src.targets.sqlite_hybrid import SqliteHybridTarget, _deterministic_mock_vector


def _seed_mini_sqlite_rag(db_path: Path, dataset_path: Path, js_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE index_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE documents (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT NOT NULL UNIQUE,
            namespace TEXT NOT NULL,
            doc_type TEXT NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        );
        CREATE VIRTUAL TABLE documents_fts USING fts5(
            title, content, content='documents', content_rowid='rowid', tokenize='unicode61'
        );
        CREATE TRIGGER documents_ai AFTER INSERT ON documents BEGIN
            INSERT INTO documents_fts(rowid, title, content)
            VALUES (new.rowid, new.title, new.content);
        END;
        CREATE TABLE document_vectors (
            doc_rowid INTEGER PRIMARY KEY REFERENCES documents(rowid) ON DELETE CASCADE,
            embedding BLOB NOT NULL
        );
        """
    )
    dim = 64
    conn.executemany(
        "INSERT INTO index_meta(key, value) VALUES (?, ?)",
        [("schema_version", "1"), ("embedding_model", "mock-bge-m3"), ("embedding_dim", str(dim))],
    )
    docs = [
        (
            "canon:scene:chicanery",
            "canon",
            "iconic_scene",
            "Chicanery 听证会 电池 1216",
            "休尔把电池塞进查克口袋，揭穿1261改成1216大宪章文件篡改与电磁过敏崩溃。",
        ),
        (
            "canon:scene:bagman",
            "canon",
            "iconic_scene",
            "Bagman 沙漠 七百万 保释金",
            "吉米去沙漠取七百万保释金，麦克狙击枪救下吉米并徒步穿越沙漠。",
        ),
        (
            "canon:char:ed:01",
            "canon",
            "character_bio",
            "Ed 吸尘器老板 艾德 01",
            "吸尘器老板艾德经营改头换面与隐姓埋名服务。",
        ),
        (
            "canon:char:ed:02",
            "canon",
            "character_bio",
            "Ed 吸尘器老板 艾德 02",
            "艾德安排客户前往奥马哈隐居并更换身份。",
        ),
        (
            "canon:scene:cinnabon",
            "canon",
            "iconic_scene",
            "奥马哈 Cinnabon 肉桂卷 录像带",
            "吉米化名吉恩在奥马哈商场Cinnabon卖肉桂卷，黑白隐居里反复看旧录像带。",
        ),
    ]
    for doc_id, ns, dtype, title, content in docs:
        cur = conn.execute(
            """
            INSERT INTO documents(
                id, namespace, doc_type, title, content,
                metadata_json, content_hash, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, '{}', 'h', 1, 1)
            """,
            (doc_id, ns, dtype, title, content),
        )
        vec = _deterministic_mock_vector(f"{title} {content}", dim=dim)
        conn.execute(
            "INSERT INTO document_vectors(doc_rowid, embedding) VALUES (?, ?)",
            (int(cur.lastrowid), vec.tobytes()),
        )
    conn.commit()
    conn.close()

    samples = [
        {
            "id": "pos-01",
            "category": "positive",
            "query": "Chicanery 听证会 查克 电池 1216 崩溃",
            "expectedTerms": ["chicanery", "1216", "电池"],
        },
        {
            "id": "pos-02",
            "category": "positive",
            "query": "Bagman 沙漠 七百万 保释金 麦克",
            "expectedTerms": ["bagman", "沙漠", "七百万"],
        },
        {
            "id": "pos-03",
            "category": "positive",
            "query": "吸尘器老板 艾德 改头换面 录像带",
            "expectedTerms": ["吸尘器", "艾德", "录像"],
        },
        {
            "id": "pos-04",
            "category": "positive",
            "query": "奥马哈 Cinnabon 肉桂卷 录像带",
            "expectedTerms": ["cinnabon", "奥马哈", "肉桂卷"],
        },
        {
            "id": "pos-05",
            "category": "positive",
            "query": "文件篡改 1261 改成 1216 查克",
            "expectedTerms": ["1261", "1216", "查克"],
        },
        {
            "id": "neg-01",
            "category": "negative",
            "query": "今天中午吃什么外卖比较好，推荐几个清淡的菜",
        },
        {
            "id": "neg-02",
            "category": "negative",
            "query": "帮我用 Python 写一个快速排序算法并分析时间复杂度",
        },
        {
            "id": "neg-03",
            "category": "negative",
            "query": "去海边旅游防晒霜 SPF50 和 PA++++ 分别是什么意思",
        },
    ]
    dataset_path.write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in samples) + "\n",
        encoding="utf-8",
    )

    js_path.write_text(
        "export const DEFAULT_SEARCH_OPTIONS = {\n"
        "  topK: 2,\n"
        "  minScore: 0.46,\n"
        "  minVectorScore: 0.47,\n"
        "  vectorWeight: 0.78,\n"
        "  textWeight: 0.22,\n"
        "};\n",
        encoding="utf-8",
    )


def test_external_config_validation_and_fts_query() -> None:
    q = build_safe_fts_query("Chicanery 听证会 1216")
    assert '"Chicanery"' in q and '"1216"' in q and '"听证"' in q
    with pytest.raises(ValidationError, match="must equal 1.0"):
        ExternalSearchConfig(vector_weight=0.8, text_weight=0.5)


def test_unified_sqlite_target_langgraph_hitl_and_auto_apply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ALLOW_JS_SOURCE_PATCH", "true")
    db_path = tmp_path / "rag.sqlite"
    ds_path = tmp_path / "eval.jsonl"
    js_path = tmp_path / "rag-store.mjs"
    pub_json = tmp_path / "custom-sqlite.tuned.json"
    _seed_mini_sqlite_rag(db_path, ds_path, js_path)

    clients = ModelClients(mock_mode=True)
    dual = DualIndexStore(Path("data/docs"), tmp_path / "qdrant", clients=clients)
    try:
        runner = EvaluationRunner(pipeline=RAGPipeline(index_store=dual, clients=clients))
        registry = TargetRegistry(
            runner=runner,
            registry_path=tmp_path / "targets.json",
            output_config_path=tmp_path / "tuned.yaml",
            auto_discover_saul=False,
        )
        manager = RunManager(
            runner=runner,
            registry=registry,
            checkpoint_db=tmp_path / "cp.sqlite",
            report_dir=tmp_path / "reports",
            output_config_path=tmp_path / "tuned.yaml",
        )
        client = TestClient(create_app(manager=manager))

        # 1. Register custom SQLite target via POST /targets
        reg_resp = client.post(
            "/targets",
            json={
                "target_id": "demo-sqlite",
                "name": "Demo SQLite RAG",
                "kind": "sqlite_hybrid",
                "settings": {
                    "db_path": str(db_path),
                    "dataset_path": str(ds_path),
                    "namespace": "canon",
                    "publish_config_path": str(pub_json),
                    "js_source_path": str(js_path),
                    "mock_embed": True,
                },
            },
        )
        assert reg_resp.status_code == 200
        assert reg_resp.json()["health"]["available"] is True
        assert reg_resp.json()["health"]["supports_source_patch"] is True

        # 2. Live query comparison works for BOTH built-in and custom SQLite target
        q_builtin = client.post(
            "/targets/builtin-enterprise/query",
            json={"query": "What causes ERR_GW_4291?"},
        )
        assert q_builtin.status_code == 200
        assert "baseline" in q_builtin.json() and "tuned" in q_builtin.json()

        q_sqlite = client.post(
            "/targets/demo-sqlite/query",
            json={"query": "Chicanery 听证会 1216"},
        )
        assert q_sqlite.status_code == 200
        assert q_sqlite.json()["target_id"] == "demo-sqlite"

        # 3. Launch LangGraph multi-agent run targeting demo-sqlite
        run_resp = client.post(
            "/runs",
            json={"target_id": "demo-sqlite", "max_rounds": 2, "thread_id": "sqlite-run-1"},
        )
        assert run_resp.status_code == 200
        assert run_resp.json()["target_id"] == "demo-sqlite"

        events: list[str] = []
        with client.stream("GET", "/runs/sqlite-run-1/stream") as sse:
            for line in sse.iter_lines():
                if line.startswith("event:"):
                    events.append(line.split(":", 1)[1].strip())
        assert "run_started" in events and "node_progress" in events
        assert "awaiting_approval" in events

        # 4. Report includes unified metrics + extras (score distribution, patch, traces)
        rep = client.get("/runs/sqlite-run-1/report").json()
        assert rep["target_id"] == "demo-sqlite"
        assert len(rep["extras"]["score_distribution"]) == 8
        assert len(rep["extras"]["optimization_plan"]) >= 1
        assert "DEFAULT_SEARCH_OPTIONS" in rep["extras"]["config_patch"]

        # 5. Approve with apply_mode="patch_source" -> writes JSON, creates .bak, patches JS!
        app_resp = client.post(
            "/runs/sqlite-run-1/approve",
            json={
                "approved": True,
                "reviewer": "pytest",
                "apply_mode": "patch_source",
            },
        )
        assert app_resp.status_code == 200
        app_data = app_resp.json()
        assert app_data["status"] == "approved"
        assert app_data["apply_result"]["method"] == "js_patch_with_backup"
        assert pub_json.exists()
        assert Path(app_data["apply_result"]["backup_path"]).exists()
        assert "maxChunksPerEntity" in js_path.read_text(encoding="utf-8")

        # 6. Delete custom target cleans up registry
        del_resp = client.delete("/targets/demo-sqlite")
        assert del_resp.status_code == 200
    finally:
        dual.close()


def test_generic_http_rag_target_auto_tune_and_webhook_apply(tmp_path: Path) -> None:
    ds_path = tmp_path / "http_eval.jsonl"
    samples = [
        {"id": "p1", "category": "positive", "query": "error 4291", "expected_doc_ids": ["doc_gw"]},
        {
            "id": "p2",
            "category": "positive",
            "query": "kms rotation",
            "expected_doc_ids": ["doc_kms"],
        },
        {
            "id": "p3",
            "category": "positive",
            "query": "etcd quorum",
            "expected_doc_ids": ["doc_etcd"],
        },
        {"id": "n1", "category": "negative", "query": "lunch menu"},
        {"id": "n2", "category": "negative", "query": "weather today"},
    ]
    ds_path.write_text(
        "\n".join(json.dumps(s) for s in samples) + "\n",
        encoding="utf-8",
    )

    applied_webhooks: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True})
        if request.url.path == "/rag/query":
            body = json.loads(request.content.decode("utf-8"))
            q = body["query"].lower()
            cfg = body["config"]
            if "4291" in q:
                hits = [{"doc_id": "doc_gw", "title": "GW", "content": "error 4291", "score": 0.88}]
            elif "kms" in q:
                hits = [{"doc_id": "doc_kms", "title": "KMS", "content": "kms", "score": 0.84}]
            elif "etcd" in q:
                hits = (
                    [{"doc_id": "doc_etcd", "title": "ETCD", "content": "etcd", "score": 0.72}]
                    if cfg.get("top_k", 2) >= 3
                    else []
                )
            else:
                hits = []
            return httpx.Response(200, json={"hits": hits, "latency_ms": 12.0})
        if request.url.path == "/rag/apply":
            applied_webhooks.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"applied": True})
        return httpx.Response(404)

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    profile = TargetProfile(
        target_id="ext-http-rag",
        name="External HTTP RAG",
        kind="http_rag",
        settings={
            "query_url": "http://mock-rag.local/rag/query",
            "apply_url": "http://mock-rag.local/rag/apply",
            "health_url": "http://mock-rag.local/health",
            "dataset_path": str(ds_path),
            "publish_config_path": str(tmp_path / "ext_http.tuned.json"),
        },
    )
    adapter = HttpRagTarget(profile, http_client=mock_http)

    clients = ModelClients(mock_mode=True)
    dual = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_http", clients=clients)
    try:
        runner = EvaluationRunner(pipeline=RAGPipeline(index_store=dual, clients=clients))
        registry = TargetRegistry(
            runner=runner,
            registry_path=tmp_path / "targets.json",
            output_config_path=tmp_path / "tuned.yaml",
            auto_discover_saul=False,
        )
        registry.register_target(profile, adapter_override=adapter, persist=False)
        manager = RunManager(
            runner=runner,
            registry=registry,
            checkpoint_db=tmp_path / "cp_http.sqlite",
            report_dir=tmp_path / "reports_http",
            output_config_path=tmp_path / "tuned.yaml",
        )
        client = TestClient(create_app(manager=manager))

        assert client.get("/targets/ext-http-rag/health").json()["available"] is True
        run = client.post(
            "/runs",
            json={"target_id": "ext-http-rag", "max_rounds": 1, "thread_id": "http-run-1"},
        )
        assert run.status_code == 200
        with client.stream("GET", "/runs/http-run-1/stream") as sse:
            for _ in sse.iter_lines():
                pass

        # Approve with webhook mode -> external /rag/apply receives winning config automatically!
        app_resp = client.post(
            "/runs/http-run-1/approve",
            json={"approved": True, "reviewer": "ops", "apply_mode": "webhook"},
        )
        assert app_resp.status_code == 200
        assert app_resp.json()["apply_result"]["method"] == "http_webhook"
        assert len(applied_webhooks) == 1
        assert applied_webhooks[0]["target_id"] == "ext-http-rag"
    finally:
        mock_http.close()
        dual.close()


def test_sqlite_adapter_readonly_factory_smoke(tmp_path: Path) -> None:
    db_path = tmp_path / "missing.sqlite"
    profile = TargetProfile(
        target_id="missing-db",
        name="Missing DB",
        kind="sqlite_hybrid",
        settings={"db_path": str(db_path), "dataset_path": str(tmp_path / "missing.jsonl")},
    )
    adapter = SqliteHybridTarget(profile, mock_embed=True)
    health = adapter.inspect()
    assert health.available is False


def test_external_targets_e2e_generation_faithfulness_judging(tmp_path: Path) -> None:
    # 1. HTTP RAG returning generated answers -> automatically runs FaithfulnessJudge
    ds_path = tmp_path / "http_e2e.jsonl"
    samples = [
        {"id": "p1", "category": "positive", "query": "error 4291", "expected_doc_ids": ["doc_gw"]},
        {"id": "n1", "category": "negative", "query": "lunch menu"},
    ]
    ds_path.write_text("\n".join(json.dumps(s) for s in samples) + "\n", encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "4291" in body["query"]:
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "doc_id": "doc_gw",
                            "title": "GW",
                            "content": "ERR_GW_4291 token bucket burst exceeded.",
                            "score": 0.9,
                        }
                    ],
                    "answer": "ERR_GW_4291 happens when token bucket burst is exceeded.",
                    "abstained": False,
                    "latency_ms": 15.0,
                },
            )
        return httpx.Response(
            200,
            json={
                "hits": [],
                "answer": "Insufficient evidence in knowledge base: cannot answer.",
                "abstained": True,
                "latency_ms": 10.0,
            },
        )

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        http_profile = TargetProfile(
            target_id="http-e2e",
            name="HTTP E2E RAG",
            kind="http_rag",
            settings={
                "query_url": "http://mock.local/query",
                "dataset_path": str(ds_path),
            },
        )
        http_target = HttpRagTarget(
            http_profile,
            http_client=mock_http,
            clients=ModelClients(mock_mode=True),
        )
        metrics, traces = http_target.evaluate_samples(
            http_target.load_dev_samples() + http_target.load_holdout_samples(),
            ExternalSearchConfig(),
        )
        assert metrics.faithfulness is not None
        assert metrics.faithfulness_evaluated_count == 2
        assert metrics.faithfulness >= 0.7
        assert all(t.faithfulness is not None for t in traces)
    finally:
        mock_http.close()

    # 2. SQLite Hybrid Target with generate_answers=True -> generates & judges E2E faithfulness
    db_path = tmp_path / "rag_gen.sqlite"
    ds_sql = tmp_path / "eval_gen.jsonl"
    js_path = tmp_path / "rag-store.mjs"
    _seed_mini_sqlite_rag(db_path, ds_sql, js_path)
    sql_profile = TargetProfile(
        target_id="sqlite-e2e",
        name="SQLite E2E",
        kind="sqlite_hybrid",
        settings={
            "db_path": str(db_path),
            "dataset_path": str(ds_sql),
            "namespace": "canon",
            "mock_embed": True,
            "generate_answers": True,
        },
    )
    sql_target = SqliteHybridTarget(
        sql_profile, mock_embed=True, clients=ModelClients(mock_mode=True)
    )
    sql_metrics, sql_traces = sql_target.evaluate_samples(
        sql_target.load_dev_samples(),
        ExternalSearchConfig(),
    )
    assert sql_metrics.faithfulness is not None
    assert sql_metrics.faithfulness_evaluated_count == len(sql_traces)
    assert all(t.answer for t in sql_traces)
