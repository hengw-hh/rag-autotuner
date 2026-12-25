"""Track 4 tests: RRF hybrid fusion, arbitrator RRF exploration, and benchmark harness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from scripts.benchmark_live import run_benchmark
from src.graph.arbitrator import arbitrate_proposals
from src.graph.subgraphs.retrieval_specialist import (
    OWNED_RETRIEVAL_PARAMS,
    _sanitize_retrieval_changes,
)
from src.rag_engine.clients import ModelClients
from src.rag_engine.indexer import ChunkRecord
from src.rag_engine.pipeline import RAGPipeline
from src.schemas.config import RAGConfig
from src.schemas.eval import EvalMetrics
from src.schemas.multi_agent import SpecialistProposal


def _make_chunk(chunk_id: str, doc_id: str, content: str) -> ChunkRecord:
    return ChunkRecord(
        point_id=abs(hash(chunk_id)) % 100_000,
        chunk_id=chunk_id,
        doc_id=doc_id,
        title=doc_id,
        content=content,
        chunk_index=0,
        total_chunks=1,
        profile="chunk_512",
    )


class _StubIndexStore:
    """Deterministic in-memory store with controllable BM25 and vector hit lists."""

    def __init__(
        self,
        bm25_hits: list[tuple[ChunkRecord, float]],
        vector_hits: list[tuple[ChunkRecord, float]],
    ) -> None:
        self._bm25_hits = bm25_hits
        self._vector_hits = vector_hits

    def search_bm25(
        self, query: str, profile: str, top_k: int
    ) -> list[tuple[ChunkRecord, float]]:
        return self._bm25_hits[:top_k]

    def search_vector(
        self, query: str, profile: str, top_k: int
    ) -> list[tuple[ChunkRecord, float]]:
        return self._vector_hits[:top_k]


def test_rag_config_fusion_strategy_rrf_k_validation_and_fingerprint() -> None:
    default_cfg = RAGConfig()
    assert default_cfg.fusion_strategy == "weighted"
    assert default_cfg.rrf_k == 60

    baseline_cfg = RAGConfig.from_yaml(Path("configs/baseline.yaml"))
    assert baseline_cfg.fusion_strategy == "weighted"
    assert baseline_cfg.rrf_k == 60

    rrf_cfg = default_cfg.model_copy(update={"fusion_strategy": "rrf", "rrf_k": 60})
    assert rrf_cfg.fusion_strategy == "rrf"
    assert rrf_cfg.fingerprint() != default_cfg.fingerprint()

    rrf_alt_k = rrf_cfg.model_copy(update={"rrf_k": 100})
    assert rrf_alt_k.fingerprint() != rrf_cfg.fingerprint()

    # Valid boundary values
    assert RAGConfig(fusion_strategy="rrf", rrf_k=10).rrf_k == 10
    assert RAGConfig(fusion_strategy="rrf", rrf_k=200).rrf_k == 200

    # Invalid strategy and out-of-bounds rrf_k rejected
    with pytest.raises(ValidationError):
        RAGConfig.model_validate({"fusion_strategy": "harmonic"})
    with pytest.raises(ValidationError):
        RAGConfig.model_validate({"rrf_k": 9})
    with pytest.raises(ValidationError):
        RAGConfig.model_validate({"rrf_k": 201})


def test_pipeline_rrf_exact_normalized_math_and_scale_invariance() -> None:
    c_both_top = _make_chunk("c1", "doc_top", "Both rank 1 chunk")
    c_bm25_only = _make_chunk("c2", "doc_bm25", "BM25 rank 2 only")
    c_vec_only = _make_chunk("c3", "doc_vec", "Vector rank 2 only")

    # Deliberately skewed raw scores: c_vec_only has huge raw vector score while c_both_top
    # has tiny raw scores, yet c_both_top is ranked #1 in both lists.
    bm25_hits = [(c_both_top, 0.05), (c_bm25_only, 0.04)]
    vector_hits = [(c_both_top, 0.05), (c_vec_only, 0.04)]
    store_low_scale = _StubIndexStore(bm25_hits=bm25_hits, vector_hits=vector_hits)
    store_high_scale = _StubIndexStore(
        bm25_hits=[(c_both_top, 1.0), (c_bm25_only, 0.99)],
        vector_hits=[(c_both_top, 1.0), (c_vec_only, 0.99)],
    )

    cfg_rrf = RAGConfig(
        fusion_strategy="rrf",
        rrf_k=60,
        bm25_weight=0.4,
        vector_weight=0.6,
        recall_top_k=5,
        rerank_top_k=3,
    )
    clients = ModelClients(mock_mode=True)
    pipe_low = RAGPipeline(index_store=store_low_scale, clients=clients)  # type: ignore[arg-type]
    pipe_high = RAGPipeline(index_store=store_high_scale, clients=clients)  # type: ignore[arg-type]

    res_low = pipe_low.retrieve_candidates("test query", cfg_rrf)
    res_high = pipe_high.retrieve_candidates("test query", cfg_rrf)

    by_id_low = {c.chunk_id: c for c in res_low}

    # Ranked #1 in both lists -> exact normalized RRF score = 1.0
    assert by_id_low["c1"].fused_score == 1.0
    # Ranked #2 in vector only -> (0.6 / 62) / (1 / 61) = 0.6 * 61 / 62
    expected_vec_only = round((0.6 / 62.0) / (1.0 / 61.0), 4)
    expected_bm25_only = round((0.4 / 62.0) / (1.0 / 61.0), 4)
    assert by_id_low["c3"].fused_score == expected_vec_only
    assert by_id_low["c2"].fused_score == expected_bm25_only

    # All fused scores remain in [0.0, 1.0] and order/scores are invariant to raw score scale skew
    for chunk in res_low:
        assert 0.0 <= chunk.fused_score <= 1.0
    assert [c.chunk_id for c in res_low] == ["c1", "c3", "c2"]
    assert [c.chunk_id for c in res_high] == [c.chunk_id for c in res_low]
    assert [c.fused_score for c in res_high] == [c.fused_score for c in res_low]


def test_arbitrator_respects_rrf_proposal_and_deduplicates_candidates() -> None:
    assert "fusion_strategy" in OWNED_RETRIEVAL_PARAMS
    assert "rrf_k" in OWNED_RETRIEVAL_PARAMS
    sanitized = _sanitize_retrieval_changes(
        {"fusion_strategy": "rrf", "rrf_k": 999, "rerank_threshold": 0.9}
    )
    assert sanitized == {"fusion_strategy": "rrf", "rrf_k": 200}

    baseline_cfg = RAGConfig.from_yaml(Path("configs/baseline.yaml"))
    baseline_metrics = EvalMetrics(
        recall_at_k=0.85,
        mrr=0.80,
        ndcg_at_k=0.82,
        faithfulness=0.68,
        abstain_accuracy=0.50,
        p95_latency_ms=92.0,
        avg_total_tokens=560.0,
        composite_score=0.72,
        sample_count=30,
    )

    ret_rrf_prop = SpecialistProposal(
        specialist="retrieval_specialist",
        round_num=1,
        proposed_changes={
            "index_profile": "chunk_1024",
            "fusion_strategy": "rrf",
            "rrf_k": 50,
            "bm25_weight": 0.55,
            "vector_weight": 0.45,
            "recall_top_k": 10,
        },
        rationale="Switch to RRF rank fusion to eliminate score-scale skew.",
        confidence=0.88,
    )
    grd_prop = SpecialistProposal(
        specialist="grounding_specialist",
        round_num=1,
        proposed_changes={"rerank_top_k": 3, "rerank_threshold": 0.40},
        rationale="Tighten rerank threshold.",
        confidence=0.85,
    )

    arb1 = arbitrate_proposals(
        round_num=1,
        current_best=baseline_cfg,
        baseline_metrics=baseline_metrics,
        retrieval_proposal=ret_rrf_prop,
        grounding_proposal=grd_prop,
        tested_fingerprints={baseline_cfg.fingerprint()},
    )
    assert len(arb1.candidates) == 3
    assert arb1.candidates[0].config.fusion_strategy == "rrf"
    assert arb1.candidates[0].config.rrf_k == 50
    fps_r1 = {c.config.fingerprint() for c in arb1.candidates}
    assert len(fps_r1) == 3

    # Weighted Round 1 -> Round 2 exploration includes an RRF probe deduplicated against history
    ret_weighted_prop = SpecialistProposal(
        specialist="retrieval_specialist",
        round_num=1,
        proposed_changes={
            "index_profile": "chunk_1024",
            "bm25_weight": 0.55,
            "vector_weight": 0.45,
            "recall_top_k": 10,
        },
        rationale="Boost BM25 weight.",
        confidence=0.85,
    )
    arb_w1 = arbitrate_proposals(
        round_num=1,
        current_best=baseline_cfg,
        baseline_metrics=baseline_metrics,
        retrieval_proposal=ret_weighted_prop,
        grounding_proposal=grd_prop,
        tested_fingerprints={baseline_cfg.fingerprint()},
    )
    tested_after_w1 = {baseline_cfg.fingerprint()} | {
        c.config.fingerprint() for c in arb_w1.candidates
    }
    arb_w2 = arbitrate_proposals(
        round_num=2,
        current_best=baseline_cfg,
        baseline_metrics=baseline_metrics,
        retrieval_proposal=ret_weighted_prop,
        grounding_proposal=grd_prop,
        tested_fingerprints=tested_after_w1,
    )
    assert any(c.config.fusion_strategy == "rrf" for c in arb_w2.candidates)
    for cand in arb_w2.candidates:
        assert cand.config.fingerprint() not in tested_after_w1


def test_benchmark_live_mock_mode_writes_json_and_markdown(tmp_path: Path) -> None:
    out_json = tmp_path / "bench.json"
    out_md = tmp_path / "bench.md"
    storage_dir = tmp_path / "qdrant_bench"

    report = run_benchmark(
        mock_mode=True,
        output_json=out_json,
        output_md=out_md,
        storage_dir=storage_dir,
    )

    assert out_json.is_file()
    assert out_md.is_file()

    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["mode"] == "mock"
    assert parsed["mock_mode"] is True
    assert set(parsed["strategies"].keys()) == {
        "baseline_weighted",
        "tuned_weighted",
        "tuned_rrf",
    }

    for name in ("baseline_weighted", "tuned_weighted", "tuned_rrf"):
        entry = parsed["strategies"][name]
        assert "ndcg_at_k" in entry["dev_metrics"]
        assert "ndcg_at_k" in entry["holdout_metrics"]
        assert entry["usage"]["total_calls"] > 0
        assert entry["usage"]["total_tokens"] > 0

    for cand_name in ("tuned_weighted", "tuned_rrf"):
        entry = parsed["strategies"][cand_name]
        assert entry["dev_significance"] is not None
        assert "p_value" in entry["dev_significance"]
        assert entry["generalization_check"] is not None
        assert "status" in entry["generalization_check"]

    assert parsed["strategies"]["tuned_rrf"]["config"]["fusion_strategy"] == "rrf"
    assert parsed["strategies"]["tuned_rrf"]["config"]["rrf_k"] == 60
    assert parsed["strategies"]["tuned_weighted"]["config"]["fusion_strategy"] == "weighted"
    assert report["strategies"]["tuned_rrf"]["dev_metrics"]["composite_score"] >= 0.0

    md_text = out_md.read_text(encoding="utf-8")
    assert "baseline_weighted" in md_text
    assert "tuned_weighted" in md_text
    assert "tuned_rrf" in md_text
    assert "NDCG@K" in md_text
    assert "Statistical Significance" in md_text
