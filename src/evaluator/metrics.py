"""Deterministic retrieval, abstention, latency, and failure-classification metrics."""

from __future__ import annotations

import math

from src.rag_engine.clients import tokenize_for_bm25
from src.schemas.eval import EvalCategory, EvalMetrics, FailureCategory, SampleEvalResult


def compute_recall_at_k(expected_doc_ids: list[str], retrieved_doc_ids: list[str]) -> float:
    """Fraction of expected documents found in retrieved_doc_ids."""
    if not expected_doc_ids:
        return 1.0 if not retrieved_doc_ids else 0.0
    expected_set = set(expected_doc_ids)
    retrieved_set = set(retrieved_doc_ids)
    return len(expected_set & retrieved_set) / len(expected_set)


def compute_mrr(expected_doc_ids: list[str], retrieved_doc_ids: list[str]) -> float:
    """Mean Reciprocal Rank of the first relevant document."""
    if not expected_doc_ids:
        return 1.0 if not retrieved_doc_ids else 0.0
    expected_set = set(expected_doc_ids)
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected_set:
            return 1.0 / rank
    return 0.0


def compute_ndcg_at_k(expected_doc_ids: list[str], retrieved_doc_ids: list[str]) -> float:
    """Binary-relevance Normalized Discounted Cumulative Gain (DCG@K / IDCG@K)."""
    if not expected_doc_ids:
        return 1.0 if not retrieved_doc_ids else 0.0

    expected_set = set(expected_doc_ids)
    seen: set[str] = set()
    unique_retrieved: list[str] = []
    for doc_id in retrieved_doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            unique_retrieved.append(doc_id)

    dcg = 0.0
    for rank, doc_id in enumerate(unique_retrieved, start=1):
        if doc_id in expected_set:
            dcg += 1.0 / math.log2(rank + 1)

    if dcg == 0.0:
        return 0.0

    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, len(expected_set) + 1))
    return min(1.0, dcg / idcg) if idcg > 0.0 else 0.0


def compute_abstain_accuracy(results: list[SampleEvalResult]) -> float:
    """Balanced abstention accuracy over unanswerable and answerable samples."""
    if not results:
        return 1.0

    unanswerable = [r for r in results if r.is_unanswerable]
    answerable = [r for r in results if not r.is_unanswerable]

    if unanswerable and answerable:
        true_abstain_rate = sum(1 for r in unanswerable if r.abstained) / len(unanswerable)
        non_false_abstain_rate = sum(1 for r in answerable if not r.abstained) / len(answerable)
        return round((0.5 * true_abstain_rate) + (0.5 * non_false_abstain_rate), 4)
    if unanswerable:
        return round(sum(1 for r in unanswerable if r.abstained) / len(unanswerable), 4)
    return round(sum(1 for r in answerable if not r.abstained) / len(answerable), 4)


def compute_p95_latency(latencies_ms: list[float]) -> float:
    """Deterministic 95th percentile latency using linear interpolation."""
    if not latencies_ms:
        return 0.0
    ordered = sorted(float(v) for v in latencies_ms)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    idx = 0.95 * (len(ordered) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 2)
    frac = idx - lo
    return round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 2)


def compute_avg_total_tokens(results: list[SampleEvalResult]) -> float:
    """Mean total tokens (prompt + completion) across evaluated samples."""
    if not results:
        return 0.0
    total = sum(r.prompt_tokens + r.completion_tokens for r in results)
    return round(total / len(results), 2)


def _has_chunk_split_signal(result: SampleEvalResult) -> bool:
    """Pure signal-driven CHUNK_SPLIT detection without requiring synthetic category labels.

    Detects when the expected document was hit (doc-level recall) but only a subset of its chunks
    was retrieved and chunk-level token coverage of expected_answer (or query) is deficient.
    """
    expected_set = set(result.expected_doc_ids)
    if not expected_set or not result.retrieved_chunks:
        return False

    expected_chunks = [c for c in result.retrieved_chunks if c.doc_id in expected_set]
    if not expected_chunks:
        return False

    max_total = max(int(c.total_chunks) for c in expected_chunks)
    if max_total <= 1:
        return False

    # Partial document coverage: fewer chunks retrieved than exist in the split document
    unique_indices = {(c.doc_id, c.chunk_index) for c in expected_chunks}
    is_partial_doc = len(unique_indices) < max_total
    if not is_partial_doc:
        return False

    chunk_tokens = set(tokenize_for_bm25(" ".join(c.content for c in expected_chunks)))
    target_text = (result.expected_answer or "").strip() or result.query
    target_tokens = set(tokenize_for_bm25(target_text))
    if not target_tokens:
        return False
    coverage = len(chunk_tokens & target_tokens) / len(target_tokens)
    return coverage < 0.55


def classify_sample_failure(result: SampleEvalResult) -> FailureCategory | None:
    """Deterministically map a low-scoring sample to one of the four failure domains."""
    if result.is_unanswerable:
        return None if result.abstained else FailureCategory.HALLUCINATION_OR_ABSTAIN_FAIL

    if result.abstained:
        return FailureCategory.HALLUCINATION_OR_ABSTAIN_FAIL

    if result.recall_at_k < 1.0:
        if result.category == EvalCategory.LONG_TABLE_SOP.value or _has_chunk_split_signal(result):
            return FailureCategory.CHUNK_SPLIT
        return FailureCategory.TERM_MISS

    # Expected document was recalled, inspect ranking and content completeness
    if result.mrr < 1.0:
        return FailureCategory.RANKING_NOISE

    if result.faithfulness < 0.75:
        if result.category == EvalCategory.LONG_TABLE_SOP.value and any(
            "chunk_512" in c.chunk_id for c in result.retrieved_chunks
        ):
            return FailureCategory.CHUNK_SPLIT
        if _has_chunk_split_signal(result):
            return FailureCategory.CHUNK_SPLIT
        if len(result.retrieved_chunks) >= 4 and result.category == EvalCategory.DISTRACTOR.value:
            return FailureCategory.RANKING_NOISE
        return FailureCategory.HALLUCINATION_OR_ABSTAIN_FAIL

    return None


def compute_sample_score(result: SampleEvalResult) -> float:
    """Per-sample quality score in [0.0, 1.0] used to rank bad cases."""
    if result.is_unanswerable:
        return 1.0 if result.abstained else 0.0
    if result.abstained:
        return 0.1
    score = (0.35 * result.recall_at_k) + (0.25 * result.mrr) + (0.40 * result.faithfulness)
    return round(max(0.0, min(1.0, score)), 4)


def aggregate_metrics(results: list[SampleEvalResult]) -> EvalMetrics:
    """Aggregate per-sample results into raw EvalMetrics (prior to guardrail scoring)."""
    if not results:
        return EvalMetrics(
            recall_at_k=0.0,
            mrr=0.0,
            ndcg_at_k=0.0,
            faithfulness=0.0,
            abstain_accuracy=1.0,
            p95_latency_ms=0.0,
            avg_total_tokens=0.0,
            composite_score=0.0,
            sample_count=0,
        )

    answerable = [r for r in results if not r.is_unanswerable]
    if answerable:
        mean_recall = sum(r.recall_at_k for r in answerable) / len(answerable)
        mean_mrr = sum(r.mrr for r in answerable) / len(answerable)
        mean_ndcg = sum(r.ndcg_at_k for r in answerable) / len(answerable)
    else:
        mean_recall = sum(r.recall_at_k for r in results) / len(results)
        mean_mrr = sum(r.mrr for r in results) / len(results)
        mean_ndcg = sum(r.ndcg_at_k for r in results) / len(results)

    mean_faithfulness = sum(r.faithfulness for r in results) / len(results)
    abstain_acc = compute_abstain_accuracy(results)
    p95_latency = compute_p95_latency([r.latency_ms for r in results])
    avg_tokens = compute_avg_total_tokens(results)

    return EvalMetrics(
        recall_at_k=round(mean_recall, 4),
        mrr=round(mean_mrr, 4),
        ndcg_at_k=round(mean_ndcg, 4),
        faithfulness=round(mean_faithfulness, 4),
        abstain_accuracy=round(abstain_acc, 4),
        p95_latency_ms=p95_latency,
        avg_total_tokens=avg_tokens,
        composite_score=0.0,
        guardrail_violated=False,
        guardrail_reasons=[],
        sample_count=len(results),
    )
