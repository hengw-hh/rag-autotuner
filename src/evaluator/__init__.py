"""Automated RAG evaluator, async faithfulness judge, and guardrail scorer."""

from src.evaluator.judge import FaithfulnessJudge, JudgeItem
from src.evaluator.metrics import (
    aggregate_metrics,
    classify_sample_failure,
    compute_abstain_accuracy,
    compute_avg_total_tokens,
    compute_mrr,
    compute_p95_latency,
    compute_recall_at_k,
)
from src.evaluator.runner import EvaluationResult, EvaluationRunner, load_eval_samples
from src.evaluator.scorer import GuardrailThresholds, score_metrics

__all__ = [
    "EvaluationResult",
    "EvaluationRunner",
    "FaithfulnessJudge",
    "GuardrailThresholds",
    "JudgeItem",
    "aggregate_metrics",
    "classify_sample_failure",
    "compute_abstain_accuracy",
    "compute_avg_total_tokens",
    "compute_mrr",
    "compute_p95_latency",
    "compute_recall_at_k",
    "load_eval_samples",
    "score_metrics",
]
