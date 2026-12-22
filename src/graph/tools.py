"""Strictly partitioned, read-only diagnostic tools for Retrieval and Grounding specialists."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.rag_engine.clients import tokenize_for_bm25
from src.rag_engine.indexer import DualIndexStore, get_index_store
from src.rag_engine.pipeline import RAGPipeline
from src.schemas.config import IndexProfile, RAGConfig

RETRIEVAL_TOOL_NAMES: frozenset[str] = frozenset(
    {"inspect_doc_chunks", "inspect_retrieval_scores"}
)
GROUNDING_TOOL_NAMES: frozenset[str] = frozenset(
    {"inspect_rerank_distribution", "inspect_answer_grounding"}
)


def inspect_doc_chunks(
    doc_id: str,
    index_profile: IndexProfile = "chunk_512",
    store: DualIndexStore | None = None,
) -> dict[str, Any]:
    """Read-only tool for Retrieval Specialist: inspect chunk boundaries across index profiles."""
    resolved_store = store or get_index_store()
    chunks_current = resolved_store.get_doc_chunks(doc_id, index_profile)
    alt_profile: IndexProfile = "chunk_1024" if index_profile == "chunk_512" else "chunk_512"
    chunks_alt = resolved_store.get_doc_chunks(doc_id, alt_profile)

    def _summarize(chunks: list[Any]) -> list[dict[str, Any]]:
        summary: list[dict[str, Any]] = []
        for c in chunks:
            has_step5 = "step 5" in c.content.lower()
            has_table = "| --- |" in c.content
            has_title = c.content.lstrip().startswith("# ")
            summary.append(
                {
                    "chunk_id": c.chunk_id,
                    "chunk_index": c.chunk_index,
                    "char_len": len(c.content),
                    "has_title": has_title,
                    "has_table": has_table,
                    "has_step5": has_step5,
                    "preview": c.content[:140].replace("\n", " "),
                }
            )
        return summary

    current_summary = _summarize(chunks_current)
    alt_summary = _summarize(chunks_alt)
    fragmented = any(not item["has_title"] for item in current_summary) and len(current_summary) > 2

    return {
        "doc_id": doc_id,
        "index_profile": index_profile,
        "current_chunk_count": len(current_summary),
        "alt_profile": alt_profile,
        "alt_chunk_count": len(alt_summary),
        "fragmentation_detected": fragmented,
        "current_chunks": current_summary[:4],
        "alt_chunks": alt_summary[:3],
    }


def inspect_retrieval_scores(
    query: str,
    current_config: dict[str, Any],
    expected_doc_ids: list[str] | None = None,
    pipeline: RAGPipeline | None = None,
) -> dict[str, Any]:
    """Read-only tool for Retrieval Specialist: compare BM25 vs Vector ranks and fused scores."""
    resolved_pipeline = pipeline or RAGPipeline()
    cfg = RAGConfig.model_validate(current_config)
    probe_cfg = cfg.model_copy(update={"recall_top_k": max(cfg.recall_top_k, 10)})
    candidates = resolved_pipeline.retrieve_candidates(query, probe_cfg)

    bm25_ranked = sorted(candidates, key=lambda c: c.bm25_score, reverse=True)
    vec_ranked = sorted(candidates, key=lambda c: c.vector_score, reverse=True)
    bm25_rank_map = {c.chunk_id: idx + 1 for idx, c in enumerate(bm25_ranked)}
    vec_rank_map = {c.chunk_id: idx + 1 for idx, c in enumerate(vec_ranked)}

    expected_set = set(expected_doc_ids or [])
    breakdown: list[dict[str, Any]] = []
    expected_bm25_better = False

    for fused_rank, c in enumerate(candidates[:6], start=1):
        b_rank = bm25_rank_map.get(c.chunk_id, 99)
        v_rank = vec_rank_map.get(c.chunk_id, 99)
        is_expected = c.doc_id in expected_set
        if is_expected and b_rank < v_rank:
            expected_bm25_better = True
        breakdown.append(
            {
                "fused_rank": fused_rank,
                "doc_id": c.doc_id,
                "chunk_id": c.chunk_id,
                "is_expected": is_expected,
                "bm25_score": c.bm25_score,
                "bm25_rank": b_rank,
                "vector_score": c.vector_score,
                "vector_rank": v_rank,
                "fused_score": c.fused_score,
            }
        )

    return {
        "query": query,
        "current_bm25_weight": cfg.bm25_weight,
        "current_vector_weight": cfg.vector_weight,
        "current_recall_top_k": cfg.recall_top_k,
        "bm25_outperforms_vector_on_expected": expected_bm25_better,
        "top_candidates": breakdown,
    }


def inspect_rerank_distribution(
    query: str,
    current_config: dict[str, Any],
    is_unanswerable: bool = False,
    pipeline: RAGPipeline | None = None,
) -> dict[str, Any]:
    """Read-only tool for Grounding Specialist: inspect rerank score distribution and cutoff gap."""
    resolved_pipeline = pipeline or RAGPipeline()
    cfg = RAGConfig.model_validate(current_config)
    probe_cfg = cfg.model_copy(update={"recall_top_k": max(cfg.recall_top_k, 10)})
    recalled = resolved_pipeline.retrieve_candidates(query, probe_cfg)
    scores = resolved_pipeline.clients.rerank(query, [c.content for c in recalled])

    scored = sorted(
        [
            {
                "doc_id": c.doc_id,
                "chunk_id": c.chunk_id,
                "rerank_score": round(float(s), 4),
                "passes_current_threshold": float(s) >= cfg.rerank_threshold,
            }
            for c, s in zip(recalled, scores, strict=True)
        ],
        key=lambda item: item["rerank_score"],
        reverse=True,
    )

    top_score = scored[0]["rerank_score"] if scored else 0.0
    second_score = scored[1]["rerank_score"] if len(scored) > 1 else 0.0
    passing_count = sum(1 for item in scored if item["passes_current_threshold"])

    if is_unanswerable:
        suggested_threshold = round(min(0.55, max(0.36, top_score + 0.06)), 2)
    else:
        suggested_threshold = round(
            min(0.48, max(0.32, (top_score + second_score) / 2.0 - 0.04)), 2
        )

    return {
        "query": query,
        "is_unanswerable": is_unanswerable,
        "current_threshold": cfg.rerank_threshold,
        "current_rerank_top_k": cfg.rerank_top_k,
        "top_rerank_score": top_score,
        "second_rerank_score": second_score,
        "score_gap": round(top_score - second_score, 4),
        "passing_count": passing_count,
        "suggested_threshold": suggested_threshold,
        "distribution": scored[:6],
    }


def inspect_answer_grounding(
    query: str,
    answer: str,
    retrieved_chunks: list[dict[str, Any]],
    is_unanswerable: bool = False,
) -> dict[str, Any]:
    """Read-only tool for Grounding Specialist: verify answer coverage vs retrieved evidence."""
    ans_tokens = set(tokenize_for_bm25(answer))
    ctx_text = " ".join(str(c.get("content", c.get("preview", ""))) for c in retrieved_chunks)
    ctx_tokens = set(tokenize_for_bm25(ctx_text))
    q_tokens = set(tokenize_for_bm25(query))

    supported = ans_tokens & ctx_tokens
    unsupported = sorted(ans_tokens - ctx_tokens)
    grounding_ratio = round(len(supported) / max(1, len(ans_tokens)), 4)
    query_overlap = round(len(ans_tokens & q_tokens) / max(1, len(q_tokens)), 4)

    low_relevance_chunks = [
        c.get("doc_id", "unknown")
        for c in retrieved_chunks
        if float(c.get("rerank_score", 0.0)) < 0.38
    ]

    return {
        "is_unanswerable": is_unanswerable,
        "grounding_ratio": grounding_ratio,
        "query_overlap": query_overlap,
        "retrieved_chunk_count": len(retrieved_chunks),
        "low_relevance_chunk_docs": low_relevance_chunks,
        "unsupported_token_sample": unsupported[:8],
        "noise_contamination_detected": len(low_relevance_chunks) >= 2 or (
            is_unanswerable and len(retrieved_chunks) > 0
        ),
    }


RETRIEVAL_TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "inspect_doc_chunks": inspect_doc_chunks,
    "inspect_retrieval_scores": inspect_retrieval_scores,
}

GROUNDING_TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "inspect_rerank_distribution": inspect_rerank_distribution,
    "inspect_answer_grounding": inspect_answer_grounding,
}
