"""Comparison report and multi-agent audit trace schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from src.schemas.config import RAGConfig
from src.schemas.eval import EvalMetrics, FailureCategory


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
    approval_status: Literal["pending", "approved", "rejected"] = "pending"
    stop_reason: str = ""
