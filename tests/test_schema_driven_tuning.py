"""Tests for schema-driven dynamic ParamSpace tuning and dual-track hot-apply vs advice reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api.main import RunManager, create_app
from src.api.security import verify_webhook_signature
from src.evaluator.runner import EvaluationRunner
from src.rag_engine.clients import ModelClients
from src.rag_engine.indexer import DualIndexStore
from src.rag_engine.pipeline import RAGPipeline
from src.targets.base import TargetProfile
from src.targets.http_rag import HttpRagTarget
from src.targets.param_space import ParamSpace, ParamSpec
from src.targets.registry import TargetRegistry


def _sample_param_space_dict() -> dict[str, Any]:
    return {
        "params": [
            {
                "name": "top_k",
                "type": "int",
                "default": 2,
                "min_value": 1,
                "max_value": 8,
                "step": 1,
                "domain": "retrieval",
                "hot_applicable": True,
                "description": "Number of retrieved passages.",
            },
            {
                "name": "rrf_weight",
                "type": "float",
                "default": 0.4,
                "min_value": 0.1,
                "max_value": 0.9,
                "step": 0.1,
                "domain": "retrieval",
                "hot_applicable": True,
                "description": "Reciprocal rank fusion weight.",
            },
            {
                "name": "enable_rerank",
                "type": "bool",
                "default": False,
                "domain": "grounding",
                "hot_applicable": True,
                "description": "Enable cross-encoder reranking.",
            },
            {
                "name": "lexical_threshold",
                "type": "float",
                "default": 0.35,
                "min_value": 0.1,
                "max_value": 0.8,
                "step": 0.05,
                "domain": "grounding",
                "hot_applicable": True,
                "description": "Minimum lexical overlap score.",
            },
            {
                "name": "chunk_size",
                "type": "enum",
                "default": 512,
                "choices": [256, 512, 1024],
                "domain": "retrieval",
                "hot_applicable": False,
                "description": "Requires full offline document re-indexing.",
            },
        ],
        "sum_constraints": [],
    }


def test_param_spec_and_space_validation() -> None:
    with pytest.raises(ValidationError, match="min_value"):
        ParamSpec(name="bad_bounds", type="float", default=0.5, min_value=0.9, max_value=0.2)

    with pytest.raises(ValidationError, match="choices"):
        ParamSpec(name="empty_enum", type="enum", default="a", choices=[])

    with pytest.raises(ValidationError, match="step"):
        ParamSpec(name="bad_step", type="float", default=0.5, step=0.0)

    with pytest.raises(ValidationError, match="Duplicate"):
        ParamSpace(
            params=[
                ParamSpec(name="k", type="int", default=3),
                ParamSpec(name="k", type="int", default=5),
            ]
        )

    with pytest.raises(ValidationError, match="must have type 'float'"):
        ParamSpace(
            params=[
                ParamSpec(name="a", type="int", default=1),
                ParamSpec(name="b", type="float", default=0.5),
            ],
            sum_constraints=[["a", "b"]],
        )


def test_param_space_sanitize_constraints_and_candidates() -> None:
    ps = ParamSpace(
        params=[
            ParamSpec(
                name="top_k",
                type="int",
                default=3,
                min_value=1,
                max_value=8,
                step=2,
                domain="retrieval",
            ),
            ParamSpec(
                name="dense_w",
                type="float",
                default=0.7,
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                domain="retrieval",
            ),
            ParamSpec(
                name="sparse_w",
                type="float",
                default=0.3,
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                domain="retrieval",
            ),
            ParamSpec(
                name="enable_rerank",
                type="bool",
                default=False,
                domain="grounding",
            ),
            ParamSpec(
                name="fusion_mode",
                type="enum",
                default="rrf",
                choices=["rrf", "weighted", "cascade"],
                domain="general",
            ),
            ParamSpec(
                name="chunk_size",
                type="int",
                default=512,
                min_value=256,
                max_value=2048,
                hot_applicable=False,
            ),
        ],
        sum_constraints=[["dense_w", "sparse_w"]],
    )

    assert ps.hot_param_names() == {
        "top_k",
        "dense_w",
        "sparse_w",
        "enable_rerank",
        "fusion_mode",
    }
    assert [s.name for s in ps.non_hot_specs()] == ["chunk_size"]
    assert ps.domain_param_names("retrieval") == {"top_k", "dense_w", "sparse_w"}
    assert ps.domain_param_names("grounding") == {"enable_rerank"}

    # Clamping, step snapping, bool coercion, invalid enum fallback, sum_constraints, hot_only
    clean = ps.sanitize_config(
        {
            "top_k": 100,
            "dense_w": 0.9,
            "sparse_w": 0.9,
            "enable_rerank": "true",
            "fusion_mode": "invalid_choice",
            "chunk_size": 1024,
            "unknown_key": 999,
        },
        hot_only=True,
    )
    assert "chunk_size" not in clean
    assert "unknown_key" not in clean
    assert clean["top_k"] == 7  # min=1, step=2 -> grid {1,3,5,7} <= max=8
    assert clean["enable_rerank"] is True
    assert clean["fusion_mode"] == "rrf"
    assert round(clean["dense_w"] + clean["sparse_w"], 4) == 1.0
    assert clean["dense_w"] == 0.5 and clean["sparse_w"] == 0.5

    # hot_only=False includes non-hot spec
    full = ps.sanitize_config({"chunk_size": 1024}, hot_only=False)
    assert full["chunk_size"] == 1024

    # Fingerprint is key-order independent
    fp1 = ps.fingerprint({"a": 1, "b": 2})
    fp2 = ps.fingerprint({"b": 2, "a": 1})
    assert fp1 == fp2 and len(fp1) == 16

    # Candidate generation is deterministic, hint-aware, and deduplicated across rounds
    base = ps.default_config(hot_only=True)
    tested = {ps.fingerprint(base)}
    r1_cands, r1_dedup = ps.propose_candidates(
        base,
        round_num=1,
        tested_fingerprints=tested,
        proposed_hints={"enable_rerank": True, "chunk_size": 1024},
        max_candidates=3,
    )
    assert len(r1_cands) == 3
    assert r1_cands[0]["config"]["enable_rerank"] is True
    assert all("chunk_size" not in c["config"] for c in r1_cands)
    assert all(c["track"] == "hot_apply" for c in r1_cands)
    assert r1_dedup >= 0

    for c in r1_cands:
        tested.add(ps.fingerprint(c["config"]))

    r2_cands, _ = ps.propose_candidates(
        base,
        round_num=2,
        tested_fingerprints=tested,
        proposed_hints={"enable_rerank": True},
        max_candidates=3,
    )
    assert len(r2_cands) == 3
    for c in r2_cands:
        assert ps.fingerprint(c["config"]) not in tested


def test_http_rag_inline_and_remote_schema_url_and_ssrf_rejection(tmp_path: Path) -> None:
    ds_path = tmp_path / "eval.jsonl"
    ds_path.write_text(
        json.dumps({"id": "p1", "category": "positive", "query": "err 4291"}) + "\n",
        encoding="utf-8",
    )
    schema_dict = _sample_param_space_dict()

    # 1. Remote schema_url with {"param_space": {...}} wrapper
    def schema_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/rag/schema-wrapped":
            return httpx.Response(200, json={"param_space": schema_dict})
        if request.url.path == "/rag/schema-direct":
            return httpx.Response(200, json=schema_dict)
        if request.url.path == "/rag/schema-down":
            return httpx.Response(503, json={"error": "down"})
        if request.url.path == "/rag/query":
            body = json.loads(request.content.decode("utf-8"))
            assert "chunk_size" not in body["config"]
            assert "rrf_weight" in body["config"]
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {"doc_id": "d1", "title": "T", "content": "err 4291", "score": 0.9}
                    ],
                    "latency_ms": 18.0,
                },
            )
        return httpx.Response(404)

    mock_http = httpx.Client(transport=httpx.MockTransport(schema_handler))
    try:
        # Wrapped schema_url
        p_wrap = TargetProfile(
            target_id="remote-wrap",
            name="Remote Wrapped Schema",
            kind="http_rag",
            settings={
                "query_url": "http://mock-schema.local/rag/query",
                "schema_url": "http://mock-schema.local/rag/schema-wrapped",
                "dataset_path": str(ds_path),
            },
        )
        t_wrap = HttpRagTarget(p_wrap, http_client=mock_http, clients=ModelClients(mock_mode=True))
        h_wrap = t_wrap.inspect()
        assert h_wrap.details["has_custom_param_space"] is True
        assert h_wrap.details["schema_url"] == "http://mock-schema.local/rag/schema-wrapped"
        assert "enable_rerank" in h_wrap.details["hot_param_names"]
        assert "chunk_size" not in h_wrap.details["hot_param_names"]

        live = t_wrap.run_live_query(
            "err 4291",
            baseline_cfg={"top_k": 2, "rrf_weight": 0.4, "enable_rerank": False},
            tuned_cfg={"top_k": 4, "rrf_weight": 0.6, "enable_rerank": True, "chunk_size": 1024},
        )
        assert live.tuned["config"]["enable_rerank"] is True
        assert "chunk_size" not in live.tuned["config"]

        # Direct schema_url
        p_dir = TargetProfile(
            target_id="remote-direct",
            name="Remote Direct Schema",
            kind="http_rag",
            settings={
                "query_url": "http://mock-schema.local/rag/query",
                "schema_url": "http://mock-schema.local/rag/schema-direct",
                "dataset_path": str(ds_path),
            },
        )
        t_dir = HttpRagTarget(p_dir, http_client=mock_http, clients=ModelClients(mock_mode=True))
        assert t_dir.param_space() is not None
        assert "rrf_weight" in t_dir.param_space().hot_param_names()

        # Unreachable schema_url degrades gracefully to None during inspect()
        p_down = TargetProfile(
            target_id="remote-down",
            name="Remote Down Schema",
            kind="http_rag",
            settings={
                "query_url": "http://mock-schema.local/rag/query",
                "schema_url": "http://mock-schema.local/rag/schema-down",
                "dataset_path": str(ds_path),
            },
        )
        t_down = HttpRagTarget(p_down, http_client=mock_http, clients=ModelClients(mock_mode=True))
        h_down = t_down.inspect()
        assert h_down.details["has_custom_param_space"] is False
        assert h_down.details["hot_param_names"] == []
    finally:
        mock_http.close()

    # 2. SSRF rejection on schema_url and invalid param_space in POST /targets without persisting
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_ssrf_schema", clients=clients)
    mgr: RunManager | None = None
    try:
        runner = EvaluationRunner(pipeline=RAGPipeline(index_store=store, clients=clients))
        targets_file = tmp_path / "targets.json"
        registry = TargetRegistry(
            runner=runner,
            registry_path=targets_file,
            output_config_path=tmp_path / "tuned.yaml",
            auto_discover_saul=False,
        )
        mgr = RunManager(
            runner=runner,
            registry=registry,
            checkpoint_db=tmp_path / "cp_schema_ssrf.sqlite",
            report_dir=tmp_path / "reports",
            output_config_path=tmp_path / "tuned.yaml",
        )
        client = TestClient(create_app(manager=mgr))

        r_ssrf = client.post(
            "/targets",
            json={
                "target_id": "bad-schema-ssrf",
                "name": "Bad Schema URL",
                "kind": "http_rag",
                "settings": {
                    "query_url": "https://rag.example.com/query",
                    "schema_url": "http://169.254.169.254/latest/meta-data/",
                    "dataset_path": str(ds_path),
                },
            },
        )
        assert r_ssrf.status_code == 400
        assert not targets_file.exists()

        r_bad_ps = client.post(
            "/targets",
            json={
                "target_id": "bad-param-space",
                "name": "Bad Param Space",
                "kind": "http_rag",
                "settings": {
                    "query_url": "https://rag.example.com/query",
                    "dataset_path": str(ds_path),
                    "param_space": {
                        "params": [
                            {
                                "name": "broken",
                                "type": "float",
                                "default": 0.5,
                                "min_value": 0.9,
                                "max_value": 0.1,
                            }
                        ]
                    },
                },
            },
        )
        assert r_bad_ps.status_code == 400
        assert not targets_file.exists()
    finally:
        if mgr is not None:
            mgr.close()
        store.close()


def test_e2e_schema_driven_langgraph_run_dual_track_and_signed_webhook(tmp_path: Path) -> None:
    ds_path = tmp_path / "custom_schema_eval.jsonl"
    samples = [
        {
            "id": "p1",
            "category": "positive",
            "query": "gateway 4291 quota burst",
            "expected_doc_ids": ["doc_gw"],
        },
        {
            "id": "p2",
            "category": "positive",
            "query": "kms key rotation procedure",
            "expected_doc_ids": ["doc_kms"],
        },
        {
            "id": "p3",
            "category": "positive",
            "query": "etcd quorum recovery steps",
            "expected_doc_ids": ["doc_etcd"],
        },
        {
            "id": "p4",
            "category": "positive",
            "query": "tls cert renewal runbook",
            "expected_doc_ids": ["doc_tls"],
        },
        {
            "id": "p5",
            "category": "positive",
            "query": "redis failover sentinel config",
            "expected_doc_ids": ["doc_redis"],
        },
        {
            "id": "p6",
            "category": "positive",
            "query": "kafka consumer lag alert",
            "expected_doc_ids": ["doc_kafka"],
        },
        {"id": "n1", "category": "negative", "query": "best ramen shop near office"},
        {"id": "n2", "category": "negative", "query": "weekend weather forecast"},
        {"id": "n3", "category": "negative", "query": "movie ticket discounts"},
    ]
    ds_path.write_text(
        "\n".join(json.dumps(s) for s in samples) + "\n",
        encoding="utf-8",
    )

    secret = "schema-webhook-secret"
    captured_webhooks: list[dict[str, Any]] = []
    seen_query_configs: list[dict[str, Any]] = []

    doc_map = {
        "4291": ("doc_gw", "Gateway 4291", "gateway 4291 quota burst remediation"),
        "kms": ("doc_kms", "KMS Rotation", "kms key rotation procedure"),
        "etcd": ("doc_etcd", "ETCD Quorum", "etcd quorum recovery steps"),
        "tls": ("doc_tls", "TLS Renewal", "tls cert renewal runbook"),
        "redis": ("doc_redis", "Redis Failover", "redis failover sentinel config"),
        "kafka": ("doc_kafka", "Kafka Lag", "kafka consumer lag alert"),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True})
        if request.url.path == "/rag/schema":
            return httpx.Response(200, json=_sample_param_space_dict())
        if request.url.path == "/rag/query":
            body = json.loads(request.content.decode("utf-8"))
            cfg = body["config"]
            seen_query_configs.append(cfg)
            q = body["query"].lower()
            rerank_on = bool(cfg.get("enable_rerank", False))
            top_k = int(cfg.get("top_k", 2))

            matched_doc = None
            for key, info in doc_map.items():
                if key in q:
                    matched_doc = info
                    break

            if matched_doc is None:
                # Negative queries abstain cleanly
                return httpx.Response(
                    200,
                    json={"hits": [], "raw_top5": [], "latency_ms": 125.0},
                )

            doc_id, title, content = matched_doc
            # Baseline (enable_rerank=False):
            # - doc_kms is dropped below dense vector gate (triggers VECTOR_GATE_DROP advice)
            # - doc_etcd, doc_tls, doc_kafka return a wrong un-reranked noise chunk
            if not rerank_on and doc_id == "doc_kms":
                return httpx.Response(
                    200,
                    json={
                        "hits": [],
                        "raw_top5": [
                            {
                                "doc_id": doc_id,
                                "title": title,
                                "content": content,
                                "score": 0.42,
                                "vector_score": 0.42,
                                "text_score": 0.78,
                            }
                        ],
                        "latency_ms": 140.0,
                    },
                )

            if not rerank_on and doc_id in {"doc_etcd", "doc_tls", "doc_kafka"}:
                wrong_hit = {
                    "doc_id": "doc_generic_overview",
                    "title": "General Operations Overview",
                    "content": "Standard cluster maintenance overview without specific steps.",
                    "score": 0.58,
                    "vector_score": 0.58,
                    "text_score": 0.25,
                }
                return httpx.Response(
                    200,
                    json={
                        "hits": [wrong_hit],
                        "raw_top5": [wrong_hit],
                        "latency_ms": 140.0,
                    },
                )

            score = 0.92 if (rerank_on and top_k >= 2) else 0.76
            hit = {
                "doc_id": doc_id,
                "title": title,
                "content": content,
                "score": score,
                "vector_score": score,
                "text_score": 0.85,
            }
            return httpx.Response(
                200,
                json={"hits": [hit], "raw_top5": [hit], "latency_ms": 142.0},
            )
        if request.url.path == "/rag/apply":
            captured_webhooks.append(
                {
                    "raw_body": bytes(request.content),
                    "signature": request.headers.get("X-AutoTuner-Signature", ""),
                    "timestamp": request.headers.get("X-AutoTuner-Timestamp", ""),
                }
            )
            return httpx.Response(200, json={"applied": True})
        return httpx.Response(404)

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_e2e_schema", clients=clients)
    mgr: RunManager | None = None
    try:
        profile = TargetProfile(
            target_id="custom-schema-rag",
            name="Custom Schema HTTP RAG",
            kind="http_rag",
            settings={
                "query_url": "http://mock-custom.local/rag/query",
                "apply_url": "http://mock-custom.local/rag/apply",
                "health_url": "http://mock-custom.local/health",
                "schema_url": "http://mock-custom.local/rag/schema",
                "dataset_path": str(ds_path),
                "publish_config_path": str(tmp_path / "custom_schema.tuned.json"),
                "webhook_secret": secret,
            },
        )
        adapter = HttpRagTarget(profile, http_client=mock_http, clients=clients)
        runner = EvaluationRunner(pipeline=RAGPipeline(index_store=store, clients=clients))
        registry = TargetRegistry(
            runner=runner,
            registry_path=tmp_path / "targets.json",
            output_config_path=tmp_path / "tuned.yaml",
            auto_discover_saul=False,
        )
        registry.register_target(profile, adapter_override=adapter, persist=False)
        mgr = RunManager(
            runner=runner,
            registry=registry,
            checkpoint_db=tmp_path / "cp_e2e_schema.sqlite",
            report_dir=tmp_path / "reports_e2e_schema",
            output_config_path=tmp_path / "tuned.yaml",
        )
        client = TestClient(create_app(manager=mgr))

        # 1. Start run via POST /runs with custom baseline override
        run_resp = client.post(
            "/runs",
            json={
                "target_id": "custom-schema-rag",
                "max_rounds": 2,
                "thread_id": "schema-run-1",
                "baseline_config": {
                    "top_k": 2,
                    "rrf_weight": 0.4,
                    "enable_rerank": False,
                    "lexical_threshold": 0.35,
                    "chunk_size": 1024,  # non-hot: must be stripped!
                },
            },
        )
        assert run_resp.status_code == 200

        events: list[str] = []
        with client.stream("GET", "/runs/schema-run-1/stream") as sse:
            for line in sse.iter_lines():
                if line.startswith("event:"):
                    events.append(line.split(":", 1)[1].strip())
        assert "awaiting_approval" in events

        # Every HTTP query sent during tuning must exclude non-hot chunk_size
        assert len(seen_query_configs) > 0
        assert all("chunk_size" not in c for c in seen_query_configs)

        # 2. Fetch report and verify Dev/Holdout gains + Dual-Track separation
        rep_resp = client.get("/runs/schema-run-1/report")
        assert rep_resp.status_code == 200
        payload = rep_resp.json()
        report = payload["report"]
        extras = payload["extras"]

        assert (
            report["best_dev_metrics"]["composite_score"]
            > report["baseline_dev_metrics"]["composite_score"]
        )
        assert (
            report["best_holdout_metrics"]["composite_score"]
            > report["baseline_holdout_metrics"]["composite_score"]
        )
        assert report["best_config"]["enable_rerank"] is True
        assert "chunk_size" not in report["best_config"]

        # Track 1: hot_apply_track contains ONLY hot_applicable=True params
        hot_track = extras["hot_apply_track"]
        assert hot_track["supported"] is True
        assert hot_track["schema_driven"] is True
        assert hot_track["ready_to_apply"] is True
        assert set(hot_track["param_names"]) == {
            "top_k",
            "rrf_weight",
            "enable_rerank",
            "lexical_threshold",
        }
        assert "chunk_size" not in hot_track["param_names"]
        assert "chunk_size" not in hot_track["best_config"]
        assert any(
            d["param"] == "enable_rerank" and d["best"] is True
            for d in hot_track["param_diffs"]
        )

        # Track 2: engineering_advice_track flags non-hot param, vector gate drop, & high latency
        advice_track = extras["engineering_advice_track"]
        categories = {item["category"] for item in advice_track}
        assert "NON_HOT_PARAMETER" in categories
        assert "LATENCY_BOTTLENECK" in categories
        assert "VECTOR_GATE_DROP" in categories
        assert any("chunk_size" in item["title"] for item in advice_track)

        # 3. Live query endpoint works with custom ParamSpace configs
        live_resp = client.post(
            "/targets/custom-schema-rag/query",
            json={
                "query": "kms key rotation procedure",
                "baseline_config": {"top_k": 2, "enable_rerank": False},
                "tuned_config": {"top_k": 3, "enable_rerank": True, "chunk_size": 1024},
            },
        )
        assert live_resp.status_code == 200
        live_data = live_resp.json()
        assert live_data["baseline"]["hit_count"] == 0
        assert live_data["tuned"]["hit_count"] == 1
        assert "chunk_size" not in live_data["tuned"]["config"]

        # 4. Approve via HITL webhook -> exact custom config sent with valid HMAC-SHA256 signature
        app_resp = client.post(
            "/runs/schema-run-1/approve",
            json={"approved": True, "reviewer": "sre-lead", "apply_mode": "webhook"},
        )
        assert app_resp.status_code == 200
        assert app_resp.json()["apply_result"]["method"] == "http_webhook"
        assert len(captured_webhooks) == 1

        wh = captured_webhooks[0]
        assert verify_webhook_signature(
            wh["raw_body"], secret, wh["signature"], wh["timestamp"]
        )
        wh_payload = json.loads(wh["raw_body"].decode("utf-8"))
        assert wh_payload["target_id"] == "custom-schema-rag"
        assert wh_payload["config"] == report["best_config"]
        assert wh_payload["config"]["enable_rerank"] is True
        assert "chunk_size" not in wh_payload["config"]
    finally:
        if mgr is not None:
            mgr.close()
        mock_http.close()
        store.close()


def test_dual_track_entity_duplication_and_legacy_http_target(tmp_path: Path) -> None:
    """Verify ENTITY_DUPLICATION advice when max_chunks_per_entity is not hot, and legacy track."""
    ds_path = tmp_path / "dup_eval.jsonl"
    samples = [
        {
            "id": "p1",
            "category": "positive",
            "query": "alpha beta gamma",
            "expectedTerms": ["alpha", "beta", "gamma"],
        },
        {
            "id": "p2",
            "category": "positive",
            "query": "delta epsilon",
            "expectedTerms": ["delta", "epsilon"],
        },
        {
            "id": "p3",
            "category": "positive",
            "query": "zeta eta",
            "expectedTerms": ["zeta", "eta"],
        },
        {"id": "n1", "category": "negative", "query": "unrelated lunch"},
    ]
    ds_path.write_text("\n".join(json.dumps(s) for s in samples) + "\n", encoding="utf-8")

    def dup_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/rag/query":
            body = json.loads(request.content.decode("utf-8"))
            q = body["query"].lower()
            if "lunch" in q:
                return httpx.Response(200, json={"hits": [], "latency_ms": 12.0})
            # Return duplicate entity chunks covering only 1 of 3 terms -> ENTITY_DUPLICATION
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "doc_id": "ent:1:0",
                            "entity_key": "ent:1",
                            "title": "dup1",
                            "content": "alpha delta zeta",
                            "score": 0.85,
                            "vector_score": 0.85,
                        },
                        {
                            "doc_id": "ent:1:1",
                            "entity_key": "ent:1",
                            "title": "dup2",
                            "content": "alpha delta zeta",
                            "score": 0.82,
                            "vector_score": 0.82,
                        },
                    ],
                    "latency_ms": 14.0,
                },
            )
        return httpx.Response(404)

    mock_http = httpx.Client(transport=httpx.MockTransport(dup_handler))
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_dup_track", clients=clients)
    mgr: RunManager | None = None
    try:
        runner = EvaluationRunner(pipeline=RAGPipeline(index_store=store, clients=clients))
        registry = TargetRegistry(
            runner=runner,
            registry_path=tmp_path / "targets.json",
            output_config_path=tmp_path / "tuned.yaml",
            auto_discover_saul=False,
        )
        # Target A: inline param_space WITHOUT max_chunks_per_entity -> flags ENTITY_DUPLICATION
        profile_a = TargetProfile(
            target_id="inline-dup-rag",
            name="Inline Dup RAG",
            kind="http_rag",
            settings={
                "query_url": "http://mock-dup.local/rag/query",
                "dataset_path": str(ds_path),
                "param_space": {
                    "params": [
                        {
                            "name": "top_k",
                            "type": "int",
                            "default": 2,
                            "min_value": 1,
                            "max_value": 5,
                            "domain": "retrieval",
                        }
                    ]
                },
            },
        )
        registry.register_target(
            profile_a,
            adapter_override=HttpRagTarget(profile_a, http_client=mock_http, clients=clients),
            persist=False,
        )

        # Target B: legacy HTTP RAG (no param_space) -> still emits hot_apply_track (schema=False)
        profile_b = TargetProfile(
            target_id="legacy-dual-rag",
            name="Legacy Dual RAG",
            kind="http_rag",
            settings={
                "query_url": "http://mock-dup.local/rag/query",
                "dataset_path": str(ds_path),
            },
        )
        registry.register_target(
            profile_b,
            adapter_override=HttpRagTarget(profile_b, http_client=mock_http, clients=clients),
            persist=False,
        )

        mgr = RunManager(
            runner=runner,
            registry=registry,
            checkpoint_db=tmp_path / "cp_dup_track.sqlite",
            report_dir=tmp_path / "reports_dup_track",
            output_config_path=tmp_path / "tuned.yaml",
        )
        client = TestClient(create_app(manager=mgr))

        for tid, target_id in (
            ("dup-run-a", "inline-dup-rag"),
            ("dup-run-b", "legacy-dual-rag"),
        ):
            r = client.post(
                "/runs",
                json={"target_id": target_id, "max_rounds": 1, "thread_id": tid},
            )
            assert r.status_code == 200
            with client.stream("GET", f"/runs/{tid}/stream") as sse:
                for _ in sse.iter_lines():
                    pass

        rep_a = client.get("/runs/dup-run-a/report").json()
        assert rep_a["extras"]["hot_apply_track"]["schema_driven"] is True
        assert any(
            item["category"] == "ENTITY_DUPLICATION"
            for item in rep_a["extras"]["engineering_advice_track"]
        )

        rep_b = client.get("/runs/dup-run-b/report").json()
        assert rep_b["extras"]["hot_apply_track"]["schema_driven"] is False
        assert "max_chunks_per_entity" in rep_b["extras"]["hot_apply_track"]["param_names"]
        assert isinstance(rep_b["extras"]["engineering_advice_track"], list)
    finally:
        if mgr is not None:
            mgr.close()
        mock_http.close()
        store.close()
