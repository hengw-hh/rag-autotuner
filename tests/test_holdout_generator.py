"""Tests for the Blind Examiner Holdout generator across built-in and external targets."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import RunManager, create_app
from src.evaluator.holdout_generator import (
    CorpusDocument,
    generate_adversarial_holdout,
    generate_corpus_holdout,
    load_markdown_corpus,
)
from src.evaluator.runner import EvaluationRunner, load_eval_samples
from src.rag_engine.clients import ModelClients
from src.rag_engine.indexer import DualIndexStore
from src.rag_engine.pipeline import RAGPipeline
from src.rag_engine.usage import UsageTracker, usage_scope
from src.schemas.eval import EvalCategory, EvalSample
from src.targets.base import TargetProfile
from src.targets.http_rag import HttpRagTarget
from src.targets.registry import TargetRegistry
from src.targets.sqlite_hybrid import SqliteHybridTarget


def _norm(q: str) -> str:
    return " ".join(q.strip().lower().split())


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
        checkpoint_db=tmp_path / "holdout_gen_checkpoints.sqlite",
        report_dir=tmp_path / "reports",
        output_config_path=out_cfg,
    )
    return manager, TestClient(create_app(manager=manager)), out_cfg


def test_generate_corpus_holdout_deterministic_and_grounded(tmp_path: Path) -> None:
    """Corpus-grounded Holdout has 0 Dev overlap, valid doc IDs, all 4 categories, >=25% unans."""
    corpus = load_markdown_corpus(Path("data/docs"))
    assert len(corpus) == 24
    valid_doc_ids = {d.doc_id for d in corpus}

    dev_samples = load_eval_samples(Path("data/eval_sets/dev.jsonl"))
    dev_queries = {s.query for s in dev_samples}
    dev_norm = {_norm(q) for q in dev_queries}

    clients = ModelClients(mock_mode=True)
    snap_path = tmp_path / "corpus_snap.jsonl"

    tracker = UsageTracker(mock_mode=True)
    with usage_scope(tracker):
        samples_a, prov_a = generate_corpus_holdout(
            corpus,
            dev_queries=dev_queries,
            clients=clients,
            target_count=12,
            seed=42,
            snapshot_path=snap_path,
        )
    usage = tracker.summary()
    assert any(b.category == "holdout_examiner" and b.calls == 1 for b in usage.breakdown)

    assert len(samples_a) == 12
    assert prov_a.mode == "llm_corpus"
    assert prov_a.examiner_model == "deterministic_mock"
    assert prov_a.sample_count == 12
    assert prov_a.unanswerable_count >= 3
    assert prov_a.unanswerable_count / len(samples_a) >= 0.25
    assert prov_a.snapshot_path == str(snap_path)

    categories_seen = {s.category for s in samples_a}
    assert categories_seen == {
        EvalCategory.TERMINOLOGY,
        EvalCategory.LONG_TABLE_SOP,
        EvalCategory.DISTRACTOR,
        EvalCategory.UNANSWERABLE,
    }

    for sample in samples_a:
        assert _norm(sample.query) not in dev_norm
        if sample.is_unanswerable:
            assert sample.expected_doc_ids == []
            assert sample.category == EvalCategory.UNANSWERABLE
        else:
            assert sample.expected_doc_ids
            assert set(sample.expected_doc_ids).issubset(valid_doc_ids)

    # Snapshot JSONL is valid and round-trips through EvalSample
    assert snap_path.exists()
    loaded = [
        EvalSample.model_validate(json.loads(line))
        for line in snap_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(loaded) == len(samples_a)
    assert [s.query for s in loaded] == [s.query for s in samples_a]

    # Deterministic with same seed, distinct with a different seed
    samples_b, prov_b = generate_corpus_holdout(
        corpus, dev_queries=dev_queries, clients=clients, target_count=12, seed=42
    )
    samples_c, prov_c = generate_corpus_holdout(
        corpus, dev_queries=dev_queries, clients=clients, target_count=12, seed=99
    )
    assert prov_a.fingerprint == prov_b.fingerprint
    assert [s.query for s in samples_a] == [s.query for s in samples_b]
    assert prov_a.fingerprint != prov_c.fingerprint


def test_generate_adversarial_holdout_disjoint_and_hard_negatives(tmp_path: Path) -> None:
    """Black-box adversarial Holdout avoids Dev overlap, keeps valid doc IDs, >=25% unanswerable."""
    dev_samples = load_eval_samples(Path("data/eval_sets/dev.jsonl"))
    dev_norm = {_norm(s.query) for s in dev_samples}
    valid_dev_docs = {d for s in dev_samples for d in s.expected_doc_ids}

    clients = ModelClients(mock_mode=True)
    snap_path = tmp_path / "adv_snap.jsonl"
    samples, prov = generate_adversarial_holdout(
        dev_samples,
        clients=clients,
        target_count=12,
        seed=42,
        snapshot_path=snap_path,
    )

    assert len(samples) == 12
    assert prov.mode == "llm_adversarial"
    assert prov.examiner_model == "deterministic_mock"
    assert prov.unanswerable_count >= 3
    assert prov.unanswerable_count / len(samples) >= 0.25
    assert snap_path.exists()

    for sample in samples:
        assert _norm(sample.query) not in dev_norm
        if sample.is_unanswerable:
            assert sample.expected_doc_ids == []
        else:
            assert sample.expected_doc_ids
            assert set(sample.expected_doc_ids).issubset(valid_dev_docs)


def test_real_llm_examiner_model_sanitization_and_malformed_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live Examiner uses EXAMINER_LLM_MODEL, tracks usage, sanitizes docs, and handles bad JSON."""
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("EXAMINER_LLM_MODEL", "claude-examiner-test")

    corpus = [
        CorpusDocument(
            doc_id="doc_alpha",
            title="Alpha Gateway Errors",
            content=(
                "ERR_ALPHA_501 happens when upstream TLS pool drains. "
                "Increase pool size to 64."
            ),
        ),
        CorpusDocument(
            doc_id="doc_beta",
            title="Beta Failover SOP",
            content=(
                "Step 1: Pause traffic.\n"
                "Step 2: Run beta-ctl promote --force.\n"
                "Step 5: Verify."
            ),
        ),
    ]

    recorded_models: list[str] = []

    class _FakeCompletions:
        def __init__(self, payload: str) -> None:
            self.payload = payload

        def create(self, **kwargs: Any) -> Any:
            recorded_models.append(str(kwargs.get("model", "")))
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=self.payload))],
                usage=SimpleNamespace(prompt_tokens=180, completion_tokens=95),
            )

    llm_json = json.dumps(
        {
            "samples": [
                {
                    "query": "How do engineers fix ERR_ALPHA_501 in Alpha Gateway?",
                    "expected_doc_ids": ["doc_alpha", "hallucinated_nonexistent_doc"],
                    "expected_answer": "Increase pool size to 64.",
                    "is_unanswerable": False,
                    "category": "terminology",
                },
                {
                    "query": "Question referencing only nonexistent docs?",
                    "expected_doc_ids": ["ghost_doc_999"],
                    "expected_answer": "Should be dropped.",
                    "is_unanswerable": False,
                    "category": "distractor",
                },
                {
                    "query": "What vacation policy applies to Alpha Gateway contractors?",
                    "expected_doc_ids": [],
                    "expected_answer": "Not found.",
                    "is_unanswerable": True,
                    "category": "unanswerable",
                },
            ]
        }
    )

    clients = ModelClients(mock_mode=False)
    assert clients.examiner_llm_model == "claude-examiner-test"
    clients._sync_openai = SimpleNamespace(  # type: ignore[assignment]
        chat=SimpleNamespace(completions=_FakeCompletions(f"```json\n{llm_json}\n```"))
    )

    tracker = UsageTracker(mock_mode=False)
    with usage_scope(tracker):
        samples, prov = generate_corpus_holdout(
            corpus,
            dev_queries=set(),
            clients=clients,
            target_count=4,
            seed=7,
        )

    assert recorded_models == ["claude-examiner-test"]
    assert prov.examiner_model == "claude-examiner-test"
    usage = tracker.summary()
    examiner_rows = [b for b in usage.breakdown if b.category == "holdout_examiner"]
    assert len(examiner_rows) == 1
    assert examiner_rows[0].calls == 1
    assert examiner_rows[0].prompt_tokens == 180
    assert examiner_rows[0].completion_tokens == 95

    # Invalid doc ID was stripped, ghost-only item dropped, and supplemented cleanly
    queries = [s.query for s in samples]
    assert "How do engineers fix ERR_ALPHA_501 in Alpha Gateway?" in queries
    assert "Question referencing only nonexistent docs?" not in queries
    alpha_sample = next(s for s in samples if "ERR_ALPHA_501" in s.query)
    assert alpha_sample.expected_doc_ids == ["doc_alpha"]
    assert all(
        set(s.expected_doc_ids).issubset({"doc_alpha", "doc_beta"})
        for s in samples
        if not s.is_unanswerable
    )

    # Malformed JSON from Examiner LLM falls back deterministically without raising
    clients._sync_openai = SimpleNamespace(  # type: ignore[assignment]
        chat=SimpleNamespace(completions=_FakeCompletions("{not valid json"))
    )
    fallback_samples, fallback_prov = generate_corpus_holdout(
        corpus, dev_queries=set(), clients=clients, target_count=4, seed=7
    )
    assert len(fallback_samples) == 4
    assert "fell back" in fallback_prov.notes.lower()


def test_builtin_api_runs_with_llm_corpus_and_llm_adversarial_modes(tmp_path: Path) -> None:
    """POST /runs supports llm_corpus and llm_adversarial with provenance, MD, usage, snapshots."""
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_api_holdout", clients=clients)
    mgr: RunManager | None = None
    try:
        mgr, client, _ = _make_manager(tmp_path, store, clients)

        for mode in ("llm_corpus", "llm_adversarial"):
            tid = f"api-{mode}-001"
            start_resp = client.post(
                "/runs",
                json={"thread_id": tid, "max_rounds": 1, "holdout_mode": mode},
            )
            assert start_resp.status_code == 200

            with client.stream("GET", f"/runs/{tid}/stream") as stream_resp:
                assert stream_resp.status_code == 200
                body = "".join(stream_resp.iter_text())
                assert "event: awaiting_approval" in body

            rep_resp = client.get(f"/runs/{tid}/report")
            assert rep_resp.status_code == 200
            payload = rep_resp.json()
            prov = payload["report"]["holdout_provenance"]
            assert prov is not None
            assert prov["mode"] == mode
            assert prov["examiner_model"] == "deterministic_mock"
            assert prov["sample_count"] == 12
            assert prov["unanswerable_count"] >= 3
            assert prov["snapshot_path"]
            snap_file = Path(prov["snapshot_path"])
            assert snap_file.exists()
            snap_lines = [ln for ln in snap_file.read_text(encoding="utf-8").splitlines() if ln]
            assert len(snap_lines) == 12

            # Usage breakdown records holdout_examiner category
            usage_cats = {b["category"] for b in payload["usage"]["breakdown"]}
            assert "holdout_examiner" in usage_cats

            # Markdown report renders Blind Examiner provenance block
            md_resp = client.get(f"/runs/{tid}/report?format=markdown")
            assert md_resp.status_code == 200
            assert "盲测来源与考官溯源" in md_resp.text
            assert mode in md_resp.text
            assert prov["fingerprint"] in md_resp.text
    finally:
        if mgr is not None:
            mgr.close()
        store.close()


def test_external_http_rag_corpus_adversarial_fallback_and_ssrf_guard(tmp_path: Path) -> None:
    """External HTTP RAG supports corpus_url, adversarial fallback, and SSRF guard on corpus_url."""
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_ext_holdout", clients=clients)
    mgr: RunManager | None = None
    try:
        mgr, client, _ = _make_manager(tmp_path, store, clients)
        targets_file = tmp_path / "targets.json"
        ds_path = tmp_path / "ext_eval.jsonl"
        ds_samples = [
            {
                "id": "p1",
                "category": "positive",
                "query": "How to resolve ERR_EXT_429 burst throttle?",
                "expectedTerms": ["ERR_EXT_429", "TokenBucket"],
            },
            {
                "id": "p2",
                "category": "positive",
                "query": "What is the Redis failover command?",
                "expectedTerms": ["SENTINEL", "failover"],
            },
            {
                "id": "p3",
                "category": "positive",
                "query": "How to rotate Kafka TLS certificates?",
                "expectedTerms": ["keystore", "mTLS"],
            },
            {
                "id": "n1",
                "category": "negative",
                "query": "What is the office coffee machine warranty?",
                "expectedTerms": [],
            },
            {
                "id": "n2",
                "category": "negative",
                "query": "Who won the 2026 bowling tournament?",
                "expectedTerms": [],
            },
        ]
        ds_path.write_text(
            "\n".join(json.dumps(row) for row in ds_samples) + "\n",
            encoding="utf-8",
        )

        # 1. SSRF guard rejects bad corpus_url without writing targets.json
        bad_resp = client.post(
            "/targets",
            json={
                "target_id": "bad-corpus-ssrf",
                "name": "Bad Corpus Target",
                "kind": "http_rag",
                "settings": {
                    "query_url": "http://127.0.0.1:9911/rag/query",
                    "corpus_url": "http://169.254.169.254/latest/meta-data/",
                    "dataset_path": str(ds_path),
                },
            },
        )
        assert bad_resp.status_code == 400
        assert not targets_file.exists()

        # 2. Mock HTTP RAG transport serving /rag/query and /rag/corpus
        corpus_docs = [
            {
                "doc_id": "ext-doc-1",
                "title": "External Gateway Throttle Reference",
                "content": "ERR_EXT_429 occurs when TokenBucket bursts exceed 500 rps.",
            },
            {
                "doc_id": "ext-doc-2",
                "title": "External Redis Sentinel Runbook",
                "content": "Run SENTINEL failover mymaster to promote standby cleanly.",
            },
            {
                "doc_id": "ext-doc-3",
                "title": "External Kafka mTLS Rotation Guide",
                "content": "Reload keystore via kafka-configs before mTLS expiry.",
            },
        ]
        corpus_call_count = 0

        def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal corpus_call_count
            if request.url.path == "/rag/corpus":
                corpus_call_count += 1
                return httpx.Response(200, json={"documents": corpus_docs})
            if request.url.path == "/rag/query":
                body = json.loads(request.content.decode("utf-8"))
                q_low = str(body.get("query", "")).lower()
                cfg = body.get("config", {})
                top_k = int(cfg.get("top_k", 2))
                min_vec = float(cfg.get("min_vector_score", 0.47))
                hits = []
                for doc in corpus_docs:
                    blob = f"{doc['title']} {doc['content']}".lower()
                    overlap = sum(
                        1
                        for tok in (
                            "err_ext_429",
                            "tokenbucket",
                            "sentinel",
                            "redis",
                            "kafka",
                            "mtls",
                            "keystore",
                            "gateway",
                        )
                        if tok in q_low and tok in blob
                    )
                    if overlap > 0:
                        vscore = 0.62 if overlap >= 1 else 0.30
                        if vscore >= min_vec:
                            hits.append(
                                {
                                    "doc_id": doc["doc_id"],
                                    "title": doc["title"],
                                    "content": doc["content"],
                                    "score": vscore,
                                    "vector_score": vscore,
                                    "text_score": 0.7,
                                }
                            )
                return httpx.Response(200, json={"hits": hits[:top_k], "latency_ms": 5.0})
            return httpx.Response(404)

        mock_http = httpx.Client(transport=httpx.MockTransport(_handler))

        # Target A: with corpus_url
        prof_with_corpus = TargetProfile(
            target_id="http-with-corpus",
            name="HTTP With Corpus",
            kind="http_rag",
            settings={
                "query_url": "http://127.0.0.1:9911/rag/query",
                "corpus_url": "http://127.0.0.1:9911/rag/corpus",
                "dataset_path": str(ds_path),
            },
        )
        adapter_with_corpus = HttpRagTarget(
            prof_with_corpus, http_client=mock_http, clients=clients
        )
        mgr.registry._profiles[prof_with_corpus.target_id] = prof_with_corpus
        mgr.registry._adapters[prof_with_corpus.target_id] = adapter_with_corpus

        r_corpus = client.post(
            "/runs",
            json={
                "target_id": "http-with-corpus",
                "thread_id": "ext-corpus-run",
                "max_rounds": 1,
                "holdout_mode": "llm_corpus",
            },
        )
        assert r_corpus.status_code == 200
        with client.stream("GET", "/runs/ext-corpus-run/stream") as stream_resp:
            assert "event: awaiting_approval" in "".join(stream_resp.iter_text())

        assert corpus_call_count == 1
        rep_corpus = client.get("/runs/ext-corpus-run/report").json()
        prov_corpus = rep_corpus["report"]["holdout_provenance"]
        assert prov_corpus["mode"] == "llm_corpus"
        assert prov_corpus["sample_count"] == 12
        assert prov_corpus["unanswerable_count"] >= 3
        assert Path(prov_corpus["snapshot_path"]).exists()

        md_ext = client.get("/runs/ext-corpus-run/report?format=markdown").text
        assert "盲测来源与考官溯源" in md_ext
        assert "llm_corpus" in md_ext

        # Target B: WITHOUT corpus_url -> test explicit llm_adversarial AND llm_corpus fallback
        prof_no_corpus = TargetProfile(
            target_id="http-no-corpus",
            name="HTTP Without Corpus",
            kind="http_rag",
            settings={
                "query_url": "http://127.0.0.1:9911/rag/query",
                "dataset_path": str(ds_path),
            },
        )
        adapter_no_corpus = HttpRagTarget(prof_no_corpus, http_client=mock_http, clients=clients)
        mgr.registry._profiles[prof_no_corpus.target_id] = prof_no_corpus
        mgr.registry._adapters[prof_no_corpus.target_id] = adapter_no_corpus

        r_adv = client.post(
            "/runs",
            json={
                "target_id": "http-no-corpus",
                "thread_id": "ext-adv-run",
                "max_rounds": 1,
                "holdout_mode": "llm_adversarial",
            },
        )
        assert r_adv.status_code == 200
        with client.stream("GET", "/runs/ext-adv-run/stream") as stream_resp:
            assert "event: awaiting_approval" in "".join(stream_resp.iter_text())
        rep_adv = client.get("/runs/ext-adv-run/report").json()
        assert rep_adv["report"]["holdout_provenance"]["mode"] == "llm_adversarial"

        # Requesting llm_corpus when corpus_url is absent falls back cleanly to llm_adversarial
        r_fb = client.post(
            "/runs",
            json={
                "target_id": "http-no-corpus",
                "thread_id": "ext-fallback-run",
                "max_rounds": 1,
                "holdout_mode": "llm_corpus",
            },
        )
        assert r_fb.status_code == 200
        with client.stream("GET", "/runs/ext-fallback-run/stream") as stream_resp:
            assert "event: awaiting_approval" in "".join(stream_resp.iter_text())
        rep_fb = client.get("/runs/ext-fallback-run/report").json()
        prov_fb = rep_fb["report"]["holdout_provenance"]
        assert prov_fb["mode"] == "llm_adversarial"
        assert "fell back" in prov_fb["notes"].lower()
        mock_http.close()
    finally:
        if mgr is not None:
            mgr.close()
        store.close()


def test_sqlite_hybrid_sample_corpus_docs_readonly(tmp_path: Path) -> None:
    """SqliteHybridTarget.sample_corpus_docs reads namespace documents in read-only mode."""
    db_path = tmp_path / "mini_rag.sqlite"
    ds_path = tmp_path / "mini_eval.jsonl"
    ds_path.write_text(
        json.dumps({"id": "q1", "category": "positive", "query": "test", "expectedTerms": ["a"]})
        + "\n",
        encoding="utf-8",
    )

    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE index_meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute(
        "CREATE TABLE documents ("
        "id TEXT, namespace TEXT, doc_type TEXT, title TEXT, content TEXT)"
    )
    conn.execute("CREATE TABLE document_vectors (doc_rowid INTEGER, embedding BLOB)")
    vec = np.ones(8, dtype=np.float32).tobytes()
    conn.execute(
        "INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
        ("doc-1", "canon", "note", "Canon Doc 1", "Primary canon content about failover."),
    )
    conn.execute("INSERT INTO document_vectors VALUES (1, ?)", (vec,))
    conn.execute(
        "INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
        ("doc-2", "other", "note", "Other NS Doc", "Should not be sampled for canon."),
    )
    conn.execute("INSERT INTO document_vectors VALUES (2, ?)", (vec,))
    conn.commit()
    conn.close()

    profile = TargetProfile(
        target_id="sqlite-mini",
        name="SQLite Mini",
        kind="sqlite_hybrid",
        settings={
            "db_path": str(db_path),
            "dataset_path": str(ds_path),
            "namespace": "canon",
            "mock_embed": True,
        },
    )
    adapter = SqliteHybridTarget(profile, mock_embed=True)
    docs = adapter.sample_corpus_docs(limit=10)
    assert len(docs) == 1
    assert docs[0].doc_id == "doc-1"
    assert docs[0].title == "Canon Doc 1"
    assert "failover" in docs[0].content
