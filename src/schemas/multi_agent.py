"""Multi-agent specialist, conflict resolution, arbitration, and private subgraph schemas."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from src.schemas.config import RAGConfig
from src.schemas.eval import BadCaseDiagnosis, FailureCategory

SpecialistName = Literal["retrieval_specialist", "grounding_specialist"]


class BadCaseSummary(BaseModel):
    """Compact bad-case summary handed to a specialist (max 8 per domain)."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    query: str
    category: str
    is_unanswerable: bool
    expected_doc_ids: list[str] = Field(default_factory=list)
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    answer_preview: str = ""
    recall_at_k: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)
    faithfulness: float = Field(ge=0.0, le=1.0)
    abstained: bool = False
    sample_score: float = Field(ge=0.0, le=1.0)
    failure_category: FailureCategory
    top_chunks_preview: list[dict[str, Any]] = Field(default_factory=list)


class ToolCallRecord(BaseModel):
    """Audit record of a single bounded read-only tool invocation by a specialist."""

    step: int = Field(ge=1, le=2)
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_summary: str = ""
    raw_result: dict[str, Any] = Field(default_factory=dict)


class SpecialistProposal(BaseModel):
    """Structured parameter proposal produced by a domain specialist subgraph."""

    model_config = ConfigDict(extra="forbid")

    specialist: SpecialistName
    round_num: int = Field(ge=1)
    skipped: bool = False
    skip_reason: str = ""
    reasoning_mode: Literal["deterministic_mock", "llm", "llm_fallback"] = "deterministic_mock"
    handled_categories: list[FailureCategory] = Field(default_factory=list)
    inspected_sample_count: int = Field(default=0, ge=0, le=8)
    tool_steps_used: int = Field(default=0, ge=0, le=2)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    proposed_changes: dict[str, Any] = Field(default_factory=dict)
    expected_latency_delta_ms: float = 0.0
    expected_token_delta: float = 0.0
    rationale: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    diagnoses: list[BadCaseDiagnosis] = Field(default_factory=list)


class ConflictResolution(BaseModel):
    """Explicit record of how the Budget Arbitrator resolved a multi-agent conflict."""

    conflict_type: str
    description: str
    involved_specialists: list[str] = Field(default_factory=list)
    resolution_strategy: str
    compromise_params: dict[str, Any] = Field(default_factory=dict)


class CandidatePlan(BaseModel):
    """Single deduplicated Pareto candidate configuration selected for parallel experimentation."""

    label: str
    strategy: str
    config: RAGConfig
    expected_tradeoff: str


class ArbitrationResult(BaseModel):
    """Output of the Budget Arbitrator combining specialist proposals under cost guardrails."""

    round_num: int = Field(ge=1)
    reasoning_mode: Literal["deterministic_mock", "llm", "llm_fallback"] = "deterministic_mock"
    conflicts: list[ConflictResolution] = Field(default_factory=list)
    candidates: list[CandidatePlan] = Field(default_factory=list)
    deduplicated_count: int = Field(default=0, ge=0)
    summary: str = ""


class SpecialistState(TypedDict, total=False):
    """Strictly isolated private state for Retrieval and Grounding specialist subgraphs."""

    round_num: int
    specialist_name: str
    current_config: dict[str, Any]
    bad_cases: list[dict[str, Any]]
    tool_steps: int
    max_tool_steps: int
    pending_tool_call: dict[str, Any] | None
    tool_outputs: list[dict[str, Any]]
    proposal: dict[str, Any] | None
