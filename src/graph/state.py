"""Outer LangGraph AutoTunerState with safe reducers for parallel subgraphs and Send fan-out."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


def merge_round_experiments(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Append parallel Send experiment results, or reset at the start of a new round."""
    if right and isinstance(right[0], dict) and right[0].get("__reset__"):
        return []
    return list(left) + list(right)


class AutoTunerState(TypedDict, total=False):
    """Master state for the LangGraph multi-agent RAG auto-tuning state machine."""

    # Configuration & run metadata
    thread_id: str
    dev_dataset_path: str
    holdout_dataset_path: str
    holdout_mode: str
    output_config_path: str
    report_dir: str
    max_rounds: int
    min_delta: float

    # Loop control
    current_round: int
    no_improve_streak: int
    stop_reason: str

    # Baseline & current best Dev snapshots
    baseline_config: dict[str, Any]
    baseline_dev_metrics: dict[str, Any]
    baseline_dev_samples: list[dict[str, Any]]
    best_config: dict[str, Any]
    best_dev_metrics: dict[str, Any]
    best_dev_samples: list[dict[str, Any]]
    tested_fingerprints: list[str]

    # Per-round triage & multi-agent proposals
    triaged_retrieval_cases: list[dict[str, Any]]
    triaged_grounding_cases: list[dict[str, Any]]
    retrieval_proposal: dict[str, Any] | None
    grounding_proposal: dict[str, Any] | None
    arbitration_result: dict[str, Any] | None
    candidate_configs: list[dict[str, Any]]

    # Parallel experiment fan-out & audit trails
    round_experiments: Annotated[list[dict[str, Any]], merge_round_experiments]
    round_summaries: list[dict[str, Any]]
    experiment_history: list[dict[str, Any]]
    specialist_traces: Annotated[list[dict[str, Any]], operator.add]
    arbitration_traces: Annotated[list[dict[str, Any]], operator.add]

    # Final blind Holdout evaluation (populated ONLY by eval_holdout after tuning ends)
    baseline_holdout_metrics: dict[str, Any] | None
    best_holdout_metrics: dict[str, Any] | None
    baseline_holdout_samples: list[dict[str, Any]]
    best_holdout_samples: list[dict[str, Any]]
    holdout_provenance: dict[str, Any] | None

    # Report & HITL approval
    report_json_path: str | None
    report_md_path: str | None
    report_data: dict[str, Any] | None
    approval_decision: dict[str, Any] | None
    published_config_path: str | None
