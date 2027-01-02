"""Comparison report and multi-agent audit trace schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from src.schemas.config import RAGConfig
from src.schemas.eval import EvalMetrics, FailureCategory

HoldoutMode = Literal["user_provided", "llm_corpus", "llm_adversarial"]


class HoldoutProvenance(BaseModel):
    """Audit provenance describing how blind Holdout samples were sourced."""

    mode: HoldoutMode
    examiner_model: str
    sample_count: int = Field(ge=0)
    unanswerable_count: int = Field(ge=0)
    fingerprint: str
    generated_at: str
    snapshot_path: str | None = None
    notes: str = ""


class ParamDiff(BaseModel):
    """Single parameter difference between baseline and tuned configuration."""

    param: str
    baseline: Any
    best: Any


class BadCaseComparison(BaseModel):
    """Before/after comparison for an impactful bad case."""

    sample_id: str
    query: str
    failure_category: FailureCategory | None = None
    baseline_score: float
    best_score: float
    baseline_answer: str
    best_answer: str
    baseline_docs: list[str] = Field(default_factory=list)
    best_docs: list[str] = Field(default_factory=list)
    expected_docs: list[str] = Field(default_factory=list)


class SpecialistTraceEntry(BaseModel):
    """Audit record for a specialist subgraph execution in a round."""

    round_num: int
    specialist: str
    skipped: bool = False
    skip_reason: str = ""
    reasoning_mode: str = "deterministic_mock"
    tool_steps_used: int = 0
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    proposed_changes: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    confidence: float = 0.0


class ArbitrationTraceEntry(BaseModel):
    """Audit record for budget arbitrator decisions in a round."""

    round_num: int
    reasoning_mode: str = "deterministic_mock"
    conflicts: list[dict[str, Any]] = Field(default_factory=list)
    selected_candidates: list[dict[str, Any]] = Field(default_factory=list)
    deduplicated_count: int = 0
    summary: str = ""


class RoundSummary(BaseModel):
    """High-level summary of a single optimization round."""

    round_num: int
    candidate_count: int
    best_dev_score: float
    improved: bool
    best_config: RAGConfig


class PairedSignificanceReport(BaseModel):
    """Paired bootstrap confidence interval and significance verdict on paired samples."""

    sample_count: int = Field(ge=0)
    mean_delta: float
    ci_low: float
    ci_high: float
    p_value: float = Field(ge=0.0, le=1.0)
    adjusted_p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    num_candidates: int = Field(default=1, ge=1)
    wins: int = Field(ge=0)
    losses: int = Field(ge=0)
    ties: int = Field(ge=0)
    significant: bool
    verdict: Literal["significant_gain", "inconclusive", "regression"]
    summary: str


class GeneralizationCheck(BaseModel):
    """Dev-vs-Holdout generalization gap and overfitting risk diagnostic."""

    dev_delta: float
    holdout_delta: float
    generalization_gap: float
    overfit_warning: bool
    status: Literal["healthy", "overfit_warning", "no_gain"]
    summary: str


class ComparisonReport(BaseModel):
    """Complete Markdown/JSON comparison report for human review and audit."""

    thread_id: str
    generated_at: str
    baseline_config: RAGConfig
    best_config: RAGConfig
    param_diffs: list[ParamDiff] = Field(default_factory=list)
    baseline_dev_metrics: EvalMetrics
    best_dev_metrics: EvalMetrics
    baseline_holdout_metrics: EvalMetrics
    best_holdout_metrics: EvalMetrics
    latency_delta_ms: float
    latency_delta_pct: float
    tokens_delta: float
    tokens_delta_pct: float
    top_bad_cases: list[BadCaseComparison] = Field(default_factory=list)
    round_summaries: list[RoundSummary] = Field(default_factory=list)
    specialist_traces: list[SpecialistTraceEntry] = Field(default_factory=list)
    arbitration_traces: list[ArbitrationTraceEntry] = Field(default_factory=list)
    usage_summary: dict[str, Any] | None = None
    dev_significance: PairedSignificanceReport | None = None
    holdout_significance: PairedSignificanceReport | None = None
    generalization_check: GeneralizationCheck | None = None
    holdout_provenance: HoldoutProvenance | None = None
    approval_status: Literal["pending", "approved", "rejected"] = "pending"
    stop_reason: str = ""
