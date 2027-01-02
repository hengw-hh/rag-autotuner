"""Dynamic hybrid RAG pipeline accepting any valid RAGConfig at runtime."""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field

from src.rag_engine.clients import (
    ABSTAIN_PREFIX,
    ModelClients,
    estimate_tokens,
    get_model_clients,
    is_abstention_response,
)
from src.rag_engine.indexer import ChunkRecord, DualIndexStore, get_index_store
from src.schemas.config import RAGConfig
from src.schemas.eval import RetrievedChunk

ABSTAIN_MESSAGE = (
    f"{ABSTAIN_PREFIX} I cannot find sufficiently grounded evidence in the enterprise "
    "knowledge base to answer this question."
)


class PipelineResult(BaseModel):
    """Structured output of a single RAGPipeline.run execution."""

    query: str
    rewritten_query: str | None = None
    answer: str
    abstained: bool = False
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    candidate_rerank_scores: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float = Field(ge=0.0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)


class RAGPipeline:
    """Configurable hybrid retrieval + rerank + context-bounded generation pipeline."""

    def __init__(
        self,
        index_store: DualIndexStore | None = None,
        clients: ModelClients | None = None,
    ) -> None:
        self.clients = clients or get_model_clients()
        self.index_store = index_store or get_index_store(clients=self.clients)

    def retrieve_candidates(
        self,
        query: str,
        config: RAGConfig,
    ) -> list[RetrievedChunk]:
        """Run BM25 + Vector hybrid recall using weighted sum or Reciprocal Rank Fusion (RRF)."""
        pool_k = max(config.recall_top_k * 2, 16)
        bm25_hits = self.index_store.search_bm25(query, config.index_profile, top_k=pool_k)
        vector_hits = self.index_store.search_vector(query, config.index_profile, top_k=pool_k)

        merged: dict[str, dict[str, Any]] = {}
        for bm25_rank, (rec, score) in enumerate(bm25_hits, start=1):
            merged[rec.chunk_id] = {
                "record": rec,
                "bm25": score,
                "vector": 0.0,
                "bm25_rank": bm25_rank,
                "vector_rank": None,
            }
        for vec_rank, (rec, score) in enumerate(vector_hits, start=1):
            if rec.chunk_id not in merged:
                merged[rec.chunk_id] = {
                    "record": rec,
                    "bm25": 0.0,
                    "vector": score,
                    "bm25_rank": None,
                    "vector_rank": vec_rank,
                }
            else:
                merged[rec.chunk_id]["vector"] = score
                merged[rec.chunk_id]["vector_rank"] = vec_rank

        max_rrf = 1.0 / (config.rrf_k + 1)
        ranked: list[RetrievedChunk] = []
        for entry in merged.values():
            rec: ChunkRecord = entry["record"]
            bm25_s = float(entry["bm25"])
            vec_s = float(entry["vector"])
            if config.fusion_strategy == "rrf":
                bm25_rank = entry["bm25_rank"]
                vec_rank = entry["vector_rank"]
                raw_rrf = (
                    (config.bm25_weight / (config.rrf_k + bm25_rank)) if bm25_rank else 0.0
                ) + (
                    (config.vector_weight / (config.rrf_k + vec_rank)) if vec_rank else 0.0
                )
                fused = max(0.0, min(1.0, raw_rrf / max_rrf))
            else:
                fused = (config.bm25_weight * bm25_s) + (config.vector_weight * vec_s)
            ranked.append(
                RetrievedChunk(
                    chunk_id=rec.chunk_id,
                    doc_id=rec.doc_id,
                    title=rec.title,
                    content=rec.content,
                    bm25_score=round(bm25_s, 4),
                    vector_score=round(vec_s, 4),
                    fused_score=round(fused, 4),
                    rerank_score=0.0,
                    chunk_index=rec.chunk_index,
                    total_chunks=rec.total_chunks,
                )
            )

        ranked.sort(key=lambda c: (c.fused_score, c.bm25_score, c.vector_score), reverse=True)
        return ranked[: config.recall_top_k]

    def run(self, query: str, config: RAGConfig) -> PipelineResult:
        """Execute full query-time RAG pipeline under the supplied RAGConfig."""
        t0 = time.perf_counter()
        total_prompt_tokens = 0
        total_completion_tokens = 0

        # 1. Optional query rewrite
        rewritten_query: str | None = None
        effective_query = query
        if config.enable_query_rewrite:
            rewrite_out = self.clients.rewrite_query(query)
            rewritten_query = rewrite_out.text
            effective_query = rewritten_query
            total_prompt_tokens += rewrite_out.prompt_tokens
            total_completion_tokens += rewrite_out.completion_tokens

        # 2. Hybrid BM25 + Vector recall
        recalled = self.retrieve_candidates(effective_query, config)

        # 3. Rerank and filter by rerank_threshold + rerank_top_k
        rerank_scores = self.clients.rerank(
            effective_query, [chunk.content for chunk in recalled]
        )
        scored_candidates: list[RetrievedChunk] = []
        for chunk, r_score in zip(recalled, rerank_scores, strict=True):
            scored_candidates.append(chunk.model_copy(update={"rerank_score": round(r_score, 4)}))

        scored_candidates.sort(key=lambda c: (c.rerank_score, c.fused_score), reverse=True)
        candidate_distribution = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "rerank_score": c.rerank_score,
                "fused_score": c.fused_score,
                "bm25_score": c.bm25_score,
                "vector_score": c.vector_score,
            }
            for c in scored_candidates
        ]

        filtered = [c for c in scored_candidates if c.rerank_score >= config.rerank_threshold]
        selected_chunks = filtered[: config.rerank_top_k]

        # 4. Context truncation by max_context_tokens
        context_blocks: list[str] = []
        kept_chunks: list[RetrievedChunk] = []
        used_context_tokens = 0
        for chunk in selected_chunks:
            chunk_tokens = estimate_tokens(chunk.content)
            if used_context_tokens + chunk_tokens <= config.max_context_tokens:
                context_blocks.append(chunk.content)
                kept_chunks.append(chunk)
                used_context_tokens += chunk_tokens
            elif not context_blocks:
                # Truncate the very first chunk to fit max_context_tokens
                max_chars = max(100, config.max_context_tokens * 4)
                truncated = chunk.content[:max_chars]
                context_blocks.append(truncated)
                kept_chunks.append(chunk.model_copy(update={"content": truncated}))
                used_context_tokens += estimate_tokens(truncated)
                break
            else:
                break

        # 5. Grounded generation or conservative abstention
        if not kept_chunks:
            answer = ABSTAIN_MESSAGE
            abstained = True
            total_prompt_tokens += 40 + estimate_tokens(query)
            total_completion_tokens += estimate_tokens(answer)
        else:
            gen_out = self.clients.generate_answer(query, context_blocks)
            answer = gen_out.text
            abstained = is_abstention_response(answer)
            total_prompt_tokens += gen_out.prompt_tokens
            total_completion_tokens += gen_out.completion_tokens

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if self.clients.mock_mode:
            # Deterministic cost model so latency guardrails behave reproducibly offline
            simulated_ms = (
                45.0
                + (config.recall_top_k * 3.5)
                + (len(kept_chunks) * 4.0)
                + (14.0 if config.index_profile == "chunk_1024" else 0.0)
                + (62.0 if config.enable_query_rewrite else 0.0)
                + (used_context_tokens * 0.015)
            )
            latency_ms = round(simulated_ms, 2)
        else:
            latency_ms = round(elapsed_ms, 2)

        retrieved_doc_ids = list(dict.fromkeys(c.doc_id for c in kept_chunks))
        return PipelineResult(
            query=query,
            rewritten_query=rewritten_query,
            answer=answer,
            abstained=abstained,
            retrieved_doc_ids=retrieved_doc_ids,
            retrieved_chunks=kept_chunks,
            candidate_rerank_scores=candidate_distribution,
            latency_ms=latency_ms,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
        )
