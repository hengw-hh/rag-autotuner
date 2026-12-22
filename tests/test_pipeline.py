"""Milestone 3 tests: dual-index Qdrant+BM25 idempotency and dynamic RAGPipeline config behavior."""

from __future__ import annotations

from pathlib import Path

from src.rag_engine.clients import ModelClients
from src.rag_engine.indexer import DualIndexStore
from src.rag_engine.pipeline import ABSTAIN_MESSAGE, RAGPipeline
from src.schemas.config import RAGConfig


def test_dual_index_store_idempotent_build_and_reload(tmp_path: Path) -> None:
    storage_dir = tmp_path / "qdrant_test"
    clients = ModelClients(mock_mode=True)

    store1 = DualIndexStore(
        docs_dir=Path("data/docs"),
        storage_dir=storage_dir,
        clients=clients,
    )
    chunks_512 = store1.get_chunks("chunk_512")
    chunks_1024 = store1.get_chunks("chunk_1024")
    assert len(chunks_512) > len(chunks_1024) > 0
    assert len(store1.list_doc_ids()) == 24
    store1.close()

    # Reload from existing Qdrant disk + metadata without rebuilding
    store2 = DualIndexStore(
        docs_dir=Path("data/docs"),
        storage_dir=storage_dir,
        clients=clients,
    )
    assert len(store2.get_chunks("chunk_512")) == len(chunks_512)
    assert len(store2.get_chunks("chunk_1024")) == len(chunks_1024)
    store2.close()


def test_pipeline_switches_index_profile_and_returns_full_telemetry(tmp_path: Path) -> None:
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(
        docs_dir=Path("data/docs"),
        storage_dir=tmp_path / "qdrant_profile",
        clients=clients,
    )
    try:
        pipeline = RAGPipeline(index_store=store, clients=clients)
        query = (
            "In the PostgreSQL Primary Failover SOP, what is the Step 5 emergency rollback "
            "command and WAL lag threshold before restoring synchronous_commit=on?"
        )
        cfg_512 = RAGConfig(
            index_profile="chunk_512",
            bm25_weight=0.5,
            vector_weight=0.5,
            recall_top_k=10,
            rerank_top_k=4,
            rerank_threshold=0.25,
            enable_query_rewrite=False,
            max_context_tokens=1500,
        )
        cfg_1024 = cfg_512.model_copy(update={"index_profile": "chunk_1024"})

        res_512 = pipeline.run(query, cfg_512)
        res_1024 = pipeline.run(query, cfg_1024)

        assert res_512.answer and res_1024.answer
        assert res_512.latency_ms > 0
        assert res_512.prompt_tokens > 0
        assert res_512.completion_tokens > 0
        assert all("chunk_512" in c.chunk_id for c in res_512.retrieved_chunks)
        assert all("chunk_1024" in c.chunk_id for c in res_1024.retrieved_chunks)
        assert "doc_09_db_failover_sop" in res_1024.retrieved_doc_ids
    finally:
        store.close()


def test_pipeline_bm25_weight_boosts_terminology_recall(tmp_path: Path) -> None:
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(
        docs_dir=Path("data/docs"),
        storage_dir=tmp_path / "qdrant_bm25",
        clients=clients,
    )
    try:
        pipeline = RAGPipeline(index_store=store, clients=clients)
        query = "What causes error code ERR_GW_4291 and how should we remediate it?"

        cfg_vec_heavy = RAGConfig(
            index_profile="chunk_512",
            bm25_weight=0.05,
            vector_weight=0.95,
            recall_top_k=6,
            rerank_top_k=3,
            rerank_threshold=0.2,
            enable_query_rewrite=False,
            max_context_tokens=1200,
        )
        cfg_bm25_heavy = cfg_vec_heavy.model_copy(
            update={"bm25_weight": 0.65, "vector_weight": 0.35}
        )

        cands_vec = pipeline.retrieve_candidates(query, cfg_vec_heavy)
        cands_bm25 = pipeline.retrieve_candidates(query, cfg_bm25_heavy)

        assert cands_bm25[0].doc_id == "doc_01_gateway_errors"
        # BM25-heavy fused score for the exact-code document should exceed vector-only bias
        bm25_top = next(c for c in cands_bm25 if c.doc_id == "doc_01_gateway_errors")
        vec_match = [c for c in cands_vec if c.doc_id == "doc_01_gateway_errors"]
        assert not vec_match or bm25_top.fused_score > vec_match[0].fused_score
    finally:
        store.close()


def test_pipeline_query_rewrite_and_rerank_threshold_abstention(tmp_path: Path) -> None:
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(
        docs_dir=Path("data/docs"),
        storage_dir=tmp_path / "qdrant_rewrite",
        clients=clients,
    )
    try:
        pipeline = RAGPipeline(index_store=store, clients=clients)

        # Query rewrite toggles rewritten_query and increases latency/tokens
        cfg_no_rw = RAGConfig(
            index_profile="chunk_1024",
            bm25_weight=0.5,
            vector_weight=0.5,
            recall_top_k=10,
            rerank_top_k=4,
            rerank_threshold=0.3,
            enable_query_rewrite=False,
            max_context_tokens=1500,
        )
        cfg_rw = cfg_no_rw.model_copy(update={"enable_query_rewrite": True})
        res_no_rw = pipeline.run("How does HPA handle rollback in DR?", cfg_no_rw)
        res_rw = pipeline.run("How does HPA handle rollback in DR?", cfg_rw)

        assert res_no_rw.rewritten_query is None
        assert res_rw.rewritten_query is not None
        assert "Horizontal Pod Autoscaler" in res_rw.rewritten_query
        assert res_rw.latency_ms > res_no_rw.latency_ms

        # High rerank_threshold triggers conservative abstention on out-of-domain query
        unanswerable_query = (
            "Which catering vendor supplies quarterly town-hall lunches at the Singapore office?"
        )
        cfg_strict = cfg_no_rw.model_copy(update={"rerank_threshold": 0.45})
        res_abstain = pipeline.run(unanswerable_query, cfg_strict)
        assert res_abstain.abstained is True
        assert res_abstain.answer == ABSTAIN_MESSAGE
        assert res_abstain.retrieved_doc_ids == []
    finally:
        store.close()
