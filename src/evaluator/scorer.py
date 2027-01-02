"""Multi-objective composite scorer with hard latency and token budget guardrails."""

from __future__ import annotations

from dataclasses import dataclass

from src.schemas.eval import EvalMetrics


@dataclass(frozen=True)
class GuardrailThresholds:
    """Hard guardrail limits relative to baseline metrics and optional retrieval weights."""

    max_latency_ratio: float = 1.5
    max_tokens_ratio: float = 1.4
    latency_violation_penalty: float = 0.22
    tokens_violation_penalty: float = 0.18
    recall_weight: float = 0.55
    mrr_weight: float = 0.45
    ndcg_weight: float = 0.0


def score_metrics(
    metrics: EvalMetrics,
    baseline: EvalMetrics | None = None,
    thresholds: GuardrailThresholds = GuardrailThresholds(),
    *,
    ndcg_weight: float | None = None,
) -> EvalMetrics:
    """Compute composite_score and apply hard guardrail penalties when exceeded."""
    eff_ndcg_w = float(thresholds.ndcg_weight if ndcg_weight is None else ndcg_weight)
    if eff_ndcg_w < 0.0:
        raise ValueError(f"ndcg_weight must be >= 0.0, got {eff_ndcg_w}")
    eff_recall_w = max(0.0, float(thresholds.recall_weight))
    eff_mrr_w = max(0.0, float(thresholds.mrr_weight))
    total_ret_w = eff_recall_w + eff_mrr_w + eff_ndcg_w
    if total_ret_w <= 0.0:
        eff_recall_w, eff_mrr_w, eff_ndcg_w, total_ret_w = 0.55, 0.45, 0.0, 1.0

    retrieval_score = (
        (eff_recall_w * metrics.recall_at_k)
        + (eff_mrr_w * metrics.mrr)
        + (eff_ndcg_w * metrics.ndcg_at_k)
    ) / total_ret_w
    generation_score = (0.60 * metrics.faithfulness) + (0.40 * metrics.abstain_accuracy)
    quality_score = (0.50 * retrieval_score) + (0.50 * generation_score)

    guardrail_violated = False
    reasons: list[str] = []
    penalty = 0.0

    if baseline is not None:
        if baseline.p95_latency_ms > 0:
            latency_limit = baseline.p95_latency_ms * thresholds.max_latency_ratio
            latency_ratio = metrics.p95_latency_ms / baseline.p95_latency_ms
            if metrics.p95_latency_ms > latency_limit:
                guardrail_violated = True
                excess = latency_ratio - thresholds.max_latency_ratio
                penalty += thresholds.latency_violation_penalty + min(0.15, excess * 0.15)
                reasons.append(
                    f"p95_latency_ms ({metrics.p95_latency_ms:.1f}ms) exceeded "
                    f"{thresholds.max_latency_ratio:.2f}x baseline limit ({latency_limit:.1f}ms)"
                )
            elif latency_ratio > 1.0:
                # Mild continuous cost preference within safe band
                penalty += (latency_ratio - 1.0) * 0.015

        if baseline.avg_total_tokens > 0:
            tokens_limit = baseline.avg_total_tokens * thresholds.max_tokens_ratio
            tokens_ratio = metrics.avg_total_tokens / baseline.avg_total_tokens
            if metrics.avg_total_tokens > tokens_limit:
                guardrail_violated = True
                excess = tokens_ratio - thresholds.max_tokens_ratio
                penalty += thresholds.tokens_violation_penalty + min(0.15, excess * 0.15)
                reasons.append(
                    f"avg_total_tokens ({metrics.avg_total_tokens:.1f}) exceeded "
                    f"{thresholds.max_tokens_ratio:.2f}x baseline limit ({tokens_limit:.1f})"
                )
            elif tokens_ratio > 1.0:
                penalty += (tokens_ratio - 1.0) * 0.015

    composite = round(max(0.0, quality_score - penalty), 4)
    return metrics.model_copy(
        update={
            "composite_score": composite,
            "guardrail_violated": guardrail_violated,
            "guardrail_reasons": reasons,
        }
    )
