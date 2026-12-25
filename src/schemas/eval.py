"""Evaluation datasets, sample results, metrics, and bad-case diagnosis schemas."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class FailureCategory(StrEnum):
    """Canonical failure taxonomy used by deterministic triage and specialists."""

    TERM_MISS = "TERM_MISS"
    CHUNK_SPLIT = "CHUNK_SPLIT"
    RANKING_NOISE = "RANKING_NOISE"
    HALLUCINATION_OR_ABSTAIN_FAIL = "HALLUCINATION_OR_ABSTAIN_FAIL"


class EvalCategory(StrEnum):
    """Dataset scenario taxonomy covering four core enterprise retrieval challenges."""

    TERMINOLOGY = "terminology"
    LONG_TABLE_SOP = "long_table_sop"
    DISTRACTOR = "distractor"
    UNANSWERABLE = "unanswerable"


class EvalSample(BaseModel):
    """Single item in Dev or Holdout JSONL evaluation sets."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    expected_doc_ids: list[str] = Field(default_factory=list)
    expected_answer: str = Field(min_length=1)
    is_unanswerable: bool = False
    category: EvalCategory


class RetrievedChunk(BaseModel):
    """Chunk returned by hybrid retrieval and reranking."""

    chunk_id: str
    doc_id: str
    title: str = ""
    content: str
    bm25_score: float = 0.0
    vector_score: float = 0.0
    fused_score: float = 0.0
    rerank_score: float = 0.0
    chunk_index: int = 0
    total_chunks: int = 1


class SampleEvalResult(BaseModel):
    """Per-sample evaluation trace and metrics."""

    sample_id: str
    query: str
    category: str = ""
    is_unanswerable: bool = False
    expected_doc_ids: list[str] = Field(default_factory=list)
    expected_answer: str = ""
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    rewritten_query: str | None = None
    answer: str = ""
    recall_at_k: float = Field(default=0.0, ge=0.0, le=1.0)
    mrr: float = Field(default=0.0, ge=0.0, le=1.0)
    ndcg_at_k: float = Field(default=0.0, ge=0.0, le=1.0)
    faithfulness: float = Field(default=0.0, ge=0.0, le=1.0)
    abstained: bool = False
    abstain_correct: bool | None = None
    sample_score: float = Field(default=0.0, ge=0.0, le=1.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    failure_category: FailureCategory | None = None


class EvalMetrics(BaseModel):
    """Aggregated evaluation metrics with composite score and guardrail flags."""

    recall_at_k: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)
    ndcg_at_k: float = Field(default=0.0, ge=0.0, le=1.0)
    faithfulness: float = Field(ge=0.0, le=1.0)
    abstain_accuracy: float = Field(ge=0.0, le=1.0)
    p95_latency_ms: float = Field(ge=0.0)
    avg_total_tokens: float = Field(ge=0.0)
    composite_score: float = 0.0
    guardrail_violated: bool = False
    guardrail_reasons: list[str] = Field(default_factory=list)
    sample_count: int = Field(default=0, ge=0)


class BadCaseDiagnosis(BaseModel):
    """Structured diagnosis produced for a low-scoring evaluation sample."""

    sample_id: str
    query: str
    failure_category: FailureCategory
    root_cause: str
    evidence: str = ""
    suggested_direction: str = ""
