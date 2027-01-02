"""Shared LangGraph multi-agent auto-tuning workflow for any ExternalTargetAdapter."""

from __future__ import annotations

import hashlib
import json
import operator
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from src.evaluator.holdout_generator import (
    compute_holdout_fingerprint,
    generate_external_adversarial_holdout,
    generate_external_corpus_holdout,
)
from src.evaluator.statistics import compute_paired_significance, evaluate_generalization
from src.graph.state import merge_round_experiments
from src.rag_engine.clients import ModelClients, get_model_clients
from src.rag_engine.usage import BudgetExceededException, get_active_tracker
from src.schemas.report import HoldoutProvenance
from src.targets.base import (
    ExternalEvalMetrics,
    ExternalFailureCategory,
    ExternalQueryTrace,
    ExternalSearchConfig,
    ExternalTargetAdapter,
    OptimizationRecommendation,
)
from src.targets.param_space import ParamSpace

HARD_MAX_ROUNDS = 3


class ExternalTunerState(TypedDict, total=False):
    """LangGraph state mirroring AutoTunerState for external SQLite and HTTP RAG targets."""

    thread_id: str
    target_id: str
    target_name: str
    target_kind: str
    report_dir: str
    holdout_mode: str
    max_rounds: int
    min_delta: float
    current_round: int
    no_improve_streak: int
    stop_reason: str

    baseline_config: dict[str, Any]
    baseline_dev_metrics: dict[str, Any]
    baseline_dev_traces: list[dict[str, Any]]
    best_config: dict[str, Any]
    best_dev_metrics: dict[str, Any]
    best_dev_traces: list[dict[str, Any]]
    best_config_only: dict[str, Any]
    best_config_only_dev_metrics: dict[str, Any]
    tested_fingerprints: list[str]

    triaged_retrieval_cases: list[dict[str, Any]]
    triaged_grounding_cases: list[dict[str, Any]]
    retrieval_proposal: dict[str, Any] | None
    grounding_proposal: dict[str, Any] | None
    arbitration_result: dict[str, Any] | None
    candidate_configs: list[dict[str, Any]]

    round_experiments: Annotated[list[dict[str, Any]], merge_round_experiments]
    round_summaries: list[dict[str, Any]]
    all_candidates: list[dict[str, Any]]
    specialist_traces: Annotated[list[dict[str, Any]], operator.add]
    arbitration_traces: Annotated[list[dict[str, Any]], operator.add]

    baseline_holdout_metrics: dict[str, Any] | None
    baseline_holdout_traces: list[dict[str, Any]]
    best_holdout_metrics: dict[str, Any] | None
    best_holdout_traces: list[dict[str, Any]]
    holdout_provenance: dict[str, Any] | None

    report_json_path: str | None
    report_data: dict[str, Any] | None
    report_extras: dict[str, Any] | None
    approval_decision: dict[str, Any] | None
    apply_result: dict[str, Any] | None
    published_config_path: str | None


def _to_standard_metrics(m: ExternalEvalMetrics) -> dict[str, Any]:
    """Map ExternalEvalMetrics to the unified dashboard EvalMetrics shape."""
    has_e2e_faith = m.faithfulness is not None
    return {
        "recall_at_k": m.hit_rate,
        "mrr": m.mrr,
        "ndcg_at_k": m.ndcg_at_k,
        "faithfulness": m.faithfulness if has_e2e_faith else m.term_coverage,
        "faithfulness_mode": "e2e_judged" if has_e2e_faith else "retrieval_term_coverage",
        "faithfulness_evaluated_count": m.faithfulness_evaluated_count,
        "term_coverage": m.term_coverage,
        "abstain_accuracy": m.abstain_accuracy,
        "p95_latency_ms": m.search_p95_ms,
        "avg_total_tokens": round(m.avg_returned_chars / 2.5, 1),
        "composite_score": m.composite_score,
        "guardrail_violated": m.guardrail_violated,
        "guardrail_reasons": list(m.guardrail_reasons),
        "sample_count": m.sample_count,
        "embed_p95_ms": m.embed_p95_ms,
        "avg_returned_chars": m.avg_returned_chars,
        "false_positive_rate": m.false_positive_rate,
        "min_pos_vector_score": m.min_pos_vector_score,
        "max_neg_vector_score": m.max_neg_vector_score,
        "score_margin": m.score_margin,
    }


_EXT_RETRIEVAL_KEYS = frozenset(
    {"top_k", "min_vector_score", "vector_weight", "text_weight", "fts_rescue_min_vector"}
)
_EXT_GROUNDING_KEYS = frozenset({"min_score", "max_chunks_per_entity"})


def _sanitize_external_search_changes(
    raw_changes: dict[str, Any],
    allowed_keys: frozenset[str] | set[str],
) -> dict[str, Any]:
    """Clamp and validate external LLM proposed_changes against ExternalSearchConfig bounds."""
    cleaned: dict[str, Any] = {}
    if "top_k" in raw_changes and "top_k" in allowed_keys:
        try:
            cleaned["top_k"] = max(1, min(10, int(raw_changes["top_k"])))
        except (TypeError, ValueError):
            pass
    if "min_score" in raw_changes and "min_score" in allowed_keys:
        try:
            cleaned["min_score"] = round(max(0.0, min(0.95, float(raw_changes["min_score"]))), 4)
        except (TypeError, ValueError):
            pass
    if "min_vector_score" in raw_changes and "min_vector_score" in allowed_keys:
        try:
            cleaned["min_vector_score"] = round(
                max(0.0, min(0.95, float(raw_changes["min_vector_score"]))), 4
            )
        except (TypeError, ValueError):
            pass
    if "vector_weight" in raw_changes and "vector_weight" in allowed_keys:
        try:
            vw = round(max(0.0, min(1.0, float(raw_changes["vector_weight"]))), 4)
            cleaned["vector_weight"] = vw
            cleaned["text_weight"] = round(1.0 - vw, 4)
        except (TypeError, ValueError):
            pass
    elif "text_weight" in raw_changes and "text_weight" in allowed_keys:
        try:
            tw = round(max(0.0, min(1.0, float(raw_changes["text_weight"]))), 4)
            cleaned["text_weight"] = tw
            cleaned["vector_weight"] = round(1.0 - tw, 4)
        except (TypeError, ValueError):
            pass
    if "max_chunks_per_entity" in raw_changes and "max_chunks_per_entity" in allowed_keys:
        try:
            cleaned["max_chunks_per_entity"] = max(
                0, min(5, int(raw_changes["max_chunks_per_entity"]))
            )
        except (TypeError, ValueError):
            pass
    if "fts_rescue_min_vector" in raw_changes and "fts_rescue_min_vector" in allowed_keys:
        raw_rescue = raw_changes["fts_rescue_min_vector"]
        if raw_rescue is None:
            cleaned["fts_rescue_min_vector"] = None
        else:
            try:
                cleaned["fts_rescue_min_vector"] = round(
                    max(0.0, min(0.95, float(raw_rescue))), 4
                )
            except (TypeError, ValueError):
                pass
    return cleaned


def _merge_external_search_config(
    base_cfg: ExternalSearchConfig,
    changes: dict[str, Any],
) -> ExternalSearchConfig:
    """Safely merge sanitized proposed changes onto base_cfg preserving weight invariants."""
    merged = base_cfg.normalized_dict()
    merged.update(changes)
    if "vector_weight" in changes or "text_weight" in changes:
        vw = round(max(0.0, min(1.0, float(merged["vector_weight"]))), 4)
        merged["vector_weight"] = vw
        merged["text_weight"] = round(1.0 - vw, 4)
    return ExternalSearchConfig.model_validate(merged)


def _pct_delta(base: float, new: float) -> float:
    return 0.0 if base == 0 else round(((new - base) / base) * 100.0, 2)


def _domain_allowed_names(
    ps: ParamSpace, domain: Literal["retrieval", "grounding"]
) -> set[str]:
    names = ps.domain_param_names(domain)
    if names:
        return names
    general = {p.name for p in ps.params if p.hot_applicable and p.domain == "general"}
    return general or ps.hot_param_names()


def _propose_schema_domain_changes(
    ps: ParamSpace,
    cur_dict: dict[str, Any],
    allowed: set[str],
    domain: Literal["retrieval", "grounding"],
    round_num: int,
    dev_m: ExternalEvalMetrics,
    cases: list[dict[str, Any]],
) -> dict[str, Any]:
    raw_changes: dict[str, Any] = {}
    for spec in ps.params:
        if spec.name not in allowed or not spec.hot_applicable:
            continue
        cur_val = cur_dict[spec.name]
        if spec.type == "bool":
            if domain == "grounding" and not bool(cur_val):
                raw_changes[spec.name] = True
            else:
                raw_changes[spec.name] = not bool(cur_val)
        elif spec.type == "enum" and len(spec.choices) > 1:
            idx = spec.choices.index(cur_val) if cur_val in spec.choices else 0
            raw_changes[spec.name] = spec.choices[(idx + round_num) % len(spec.choices)]
        elif spec.type == "int":
            step = spec.effective_step()
            up_val = float(cur_val) + step
            candidate = (
                up_val
                if (spec.max_value is None or up_val <= spec.max_value)
                else float(cur_val) - step
            )
            raw_changes[spec.name] = candidate
        elif spec.type == "float":
            step = spec.effective_step()
            low_name = spec.name.lower()
            if domain == "grounding" and dev_m.false_positive_rate > 0.0:
                delta = step
            elif ("threshold" in low_name or "min" in low_name) and (
                dev_m.hit_rate < 1.0 or bool(cases)
            ):
                delta = -step
            else:
                delta = step if (round_num % 2 == 1) else -step
            cand = float(cur_val) + delta
            if spec.min_value is not None and cand < spec.min_value:
                cand = float(cur_val) + abs(delta)
            elif spec.max_value is not None and cand > spec.max_value:
                cand = float(cur_val) - abs(delta)
            raw_changes[spec.name] = cand

    if not raw_changes:
        return {}
    sanitized = ps.sanitize_config({**cur_dict, **raw_changes}, hot_only=True)
    return {k: sanitized[k] for k in sorted(raw_changes) if k in allowed}


def build_external_target_workflow(
    adapter: ExternalTargetAdapter,
    checkpointer: Any,
    clients: ModelClients | None = None,
) -> Any:
    """Compile the unified LangGraph multi-agent workflow bound to any ExternalTargetAdapter."""
    resolved_clients = clients or get_model_clients()
    ps = adapter.param_space()

    def eval_baseline(state: ExternalTunerState) -> dict[str, Any]:
        dev_samples = adapter.load_dev_samples()
        if ps is not None:
            raw_base = state.get("baseline_config") or adapter.baseline_config()
            if isinstance(raw_base, ExternalSearchConfig):
                raw_base = raw_base.normalized_dict()
            base_dict = ps.sanitize_config(
                raw_base if isinstance(raw_base, dict) else {}, hot_only=True
            )
            base_fp = ps.fingerprint(base_dict)
            metrics, traces = adapter.evaluate_samples(dev_samples, base_dict)
        else:
            raw_base_cfg = (
                ExternalSearchConfig.model_validate(state["baseline_config"])
                if state.get("baseline_config")
                else adapter.baseline_config()
            )
            base_cfg = (
                raw_base_cfg
                if isinstance(raw_base_cfg, ExternalSearchConfig)
                else ExternalSearchConfig.model_validate(raw_base_cfg)
            )
            base_dict = base_cfg.normalized_dict()
            base_fp = base_cfg.fingerprint()
            metrics, traces = adapter.evaluate_samples(dev_samples, base_cfg)
        m_dict = metrics.model_dump(mode="json")
        t_list = [t.model_dump(mode="json") for t in traces]
        baseline_entry = {
            "round_num": 0,
            "label": "Baseline",
            "track": "baseline",
            "config": base_dict,
            "rationale": "Current target baseline configuration.",
            "dev_metrics": m_dict,
        }
        return {
            "current_round": 0,
            "no_improve_streak": 0,
            "stop_reason": "",
            "baseline_config": base_dict,
            "baseline_dev_metrics": m_dict,
            "baseline_dev_traces": t_list,
            "best_config": base_dict,
            "best_dev_metrics": m_dict,
            "best_dev_traces": t_list,
            "best_config_only": base_dict,
            "best_config_only_dev_metrics": m_dict,
            "tested_fingerprints": [base_fp],
            "round_summaries": [],
            "all_candidates": [baseline_entry],
            "round_experiments": [{"__reset__": True}],
        }

    def triage_bad_cases(state: ExternalTunerState) -> dict[str, Any]:
        next_round = int(state.get("current_round", 0)) + 1
        traces = [ExternalQueryTrace.model_validate(t) for t in state["best_dev_traces"]]

        ret_cats = {
            ExternalFailureCategory.VECTOR_GATE_DROP,
            ExternalFailureCategory.TOP_K_TRUNCATION,
            ExternalFailureCategory.TERM_PARTIAL_COVERAGE,
        }
        grd_cats = {
            ExternalFailureCategory.ENTITY_DUPLICATION,
            ExternalFailureCategory.NEGATIVE_NOISE_LEAK,
            ExternalFailureCategory.HALLUCINATION_OR_ABSTAIN_FAIL,
        }
        ret_cases = [t.model_dump(mode="json") for t in traces if t.failure_category in ret_cats][
            :8
        ]
        grd_cases = [t.model_dump(mode="json") for t in traces if t.failure_category in grd_cats][
            :8
        ]

        return {
            "current_round": next_round,
            "triaged_retrieval_cases": ret_cases,
            "triaged_grounding_cases": grd_cases,
            "retrieval_proposal": None,
            "grounding_proposal": None,
            "arbitration_result": None,
            "candidate_configs": [],
            "round_experiments": [{"__reset__": True}],
        }

    def retrieval_specialist(state: ExternalTunerState) -> dict[str, Any]:
        round_num = int(state["current_round"])
        cases = list(state.get("triaged_retrieval_cases", []))
        dev_m = ExternalEvalMetrics.model_validate(state["best_dev_metrics"])

        if not cases and round_num > 1:
            prop = {
                "specialist": "retrieval_specialist",
                "round_num": round_num,
                "skipped": True,
                "skip_reason": "No remaining retrieval or truncation failures on Dev.",
                "tool_steps_used": 0,
                "tool_calls": [],
                "proposed_changes": {},
                "rationale": "Retrieval recall is converged.",
                "confidence": 1.0,
            }
            return {"retrieval_proposal": prop, "specialist_traces": [prop]}

        if ps is not None:
            cur_dict = ps.sanitize_config(state["best_config"], hot_only=True)
            allowed = _domain_allowed_names(ps, "retrieval")
            proposed = _propose_schema_domain_changes(
                ps, cur_dict, allowed, "retrieval", round_num, dev_m, cases
            )
            tool_calls = [
                {
                    "step": 1,
                    "tool_name": "inspect_vector_margin",
                    "result_summary": (
                        f"hit_rate={dev_m.hit_rate:.1%}, term_cov={dev_m.term_coverage:.1%}, "
                        f"margin={dev_m.score_margin:+.3f}"
                    ),
                },
                {
                    "step": 2,
                    "tool_name": "inspect_retrieval_drops",
                    "result_summary": (
                        f"inspected={len(cases)} retrieval cases; "
                        f"domain_params={sorted(allowed)}"
                    ),
                },
            ]
            rationale = (
                f"Schema-driven retrieval tuning across {sorted(allowed)}: "
                f"proposing {proposed}."
            )
            reasoning_mode = "deterministic_mock"
            if not resolved_clients.mock_mode:
                allowed_specs = [
                    p.model_dump(mode="json") for p in ps.params if p.name in allowed
                ]
                try:
                    llm_out = resolved_clients.structured_chat(
                        (
                            "You are the Retrieval Specialist tuning a schema-driven RAG target. "
                            "Return JSON with keys: proposed_changes (strict subset of allowed "
                            "ParamSpec names respecting min/max/choices) and rationale (string)."
                        ),
                        json.dumps(
                            {
                                "allowed_param_specs": allowed_specs,
                                "current_config": cur_dict,
                                "metrics": dev_m.model_dump(mode="json"),
                                "bad_cases": [
                                    {"id": c.get("sample_id"), "detail": c.get("failure_detail")}
                                    for c in cases[:6]
                                ],
                            },
                            ensure_ascii=False,
                        ),
                    )
                    raw_llm_changes = llm_out.get("proposed_changes")
                    if isinstance(raw_llm_changes, dict):
                        filtered = {
                            k: v for k, v in raw_llm_changes.items() if k in allowed
                        }
                        if filtered:
                            sanitized = ps.sanitize_config(
                                {**cur_dict, **filtered}, hot_only=True
                            )
                            proposed = {k: sanitized[k] for k in sorted(filtered)}
                    if isinstance(llm_out.get("rationale"), str) and llm_out["rationale"].strip():
                        rationale = llm_out["rationale"].strip()
                        reasoning_mode = "llm"
                    else:
                        reasoning_mode = "llm_fallback"
                except Exception:
                    reasoning_mode = "llm_fallback"

            prop = {
                "specialist": "retrieval_specialist",
                "round_num": round_num,
                "skipped": False,
                "skip_reason": "",
                "reasoning_mode": reasoning_mode,
                "tool_steps_used": len(tool_calls),
                "tool_calls": tool_calls,
                "proposed_changes": proposed,
                "rationale": rationale,
                "confidence": 0.88,
            }
            return {"retrieval_proposal": prop, "specialist_traces": [prop]}

        cur_cfg = ExternalSearchConfig.model_validate(state["best_config"])
        safe_mid = round(
            max(0.40, min(0.46, (dev_m.max_neg_vector_score + dev_m.min_pos_vector_score) / 2.0)),
            2,
        )
        has_gate_drop = any(
            c.get("failure_category") == ExternalFailureCategory.VECTOR_GATE_DROP.value
            for c in cases
        )
        proposed: dict[str, Any] = {
            "top_k": min(4, max(3, cur_cfg.top_k + 1)),
            "min_vector_score": safe_mid,
            "vector_weight": 0.70,
            "text_weight": 0.30,
        }
        if has_gate_drop or round_num >= 2:
            proposed["fts_rescue_min_vector"] = round(max(0.38, safe_mid - 0.05), 2)

        tool_calls = [
            {
                "step": 1,
                "tool_name": "inspect_vector_margin",
                "result_summary": (
                    f"min_pos_vec={dev_m.min_pos_vector_score:.3f}, "
                    f"max_neg_vec={dev_m.max_neg_vector_score:.3f}, "
                    f"margin={dev_m.score_margin:+.3f}"
                ),
            },
            {
                "step": 2,
                "tool_name": "inspect_retrieval_drops",
                "result_summary": (
                    f"inspected={len(cases)} bad cases; gate_drops={int(has_gate_drop)}; "
                    f"suggested_min_vec={safe_mid}"
                ),
            },
        ]
        rationale = (
            f"Calibrate min_vector_score to {safe_mid}, boost text_weight to 0.30, "
            "and enable FTS5 exact-term rescue for borderline drops."
        )
        reasoning_mode = "deterministic_mock"
        if not resolved_clients.mock_mode:
            try:
                llm_out = resolved_clients.structured_chat(
                    (
                        "You are the Retrieval Specialist tuning an external hybrid RAG target. "
                        "Return JSON with keys: proposed_changes (subset of top_k 1..10, "
                        "min_vector_score 0.0..0.95, vector_weight 0..1, text_weight 0..1, "
                        "fts_rescue_min_vector 0.0..0.95 or null) and rationale (string)."
                    ),
                    json.dumps(
                        {
                            "current_config": cur_cfg.normalized_dict(),
                            "metrics": dev_m.model_dump(mode="json"),
                            "bad_cases": [
                                {"id": c.get("sample_id"), "detail": c.get("failure_detail")}
                                for c in cases[:6]
                            ],
                        },
                        ensure_ascii=False,
                    ),
                )
                raw_llm_changes = llm_out.get("proposed_changes")
                llm_applied = False
                if isinstance(raw_llm_changes, dict):
                    sanitized_llm = _sanitize_external_search_changes(
                        raw_llm_changes, _EXT_RETRIEVAL_KEYS
                    )
                    if sanitized_llm:
                        proposed = sanitized_llm
                        llm_applied = True
                if isinstance(llm_out.get("rationale"), str) and llm_out["rationale"].strip():
                    rationale = llm_out["rationale"].strip()
                    reasoning_mode = "llm"
                elif llm_applied:
                    reasoning_mode = "llm"
                else:
                    reasoning_mode = "llm_fallback"
            except BudgetExceededException:
                reasoning_mode = "llm_fallback"
            except Exception:
                reasoning_mode = "llm_fallback"

        prop = {
            "specialist": "retrieval_specialist",
            "round_num": round_num,
            "skipped": False,
            "skip_reason": "",
            "reasoning_mode": reasoning_mode,
            "tool_steps_used": len(tool_calls),
            "tool_calls": tool_calls,
            "proposed_changes": proposed,
            "rationale": rationale,
            "confidence": 0.88,
        }
        return {"retrieval_proposal": prop, "specialist_traces": [prop]}

    def grounding_specialist(state: ExternalTunerState) -> dict[str, Any]:
        round_num = int(state["current_round"])
        cases = list(state.get("triaged_grounding_cases", []))
        dev_m = ExternalEvalMetrics.model_validate(state["best_dev_metrics"])

        if not cases and round_num > 1:
            prop = {
                "specialist": "grounding_specialist",
                "round_num": round_num,
                "skipped": True,
                "skip_reason": "No entity duplication or negative leak failures remaining.",
                "tool_steps_used": 0,
                "tool_calls": [],
                "proposed_changes": {},
                "rationale": "Abstention and context diversity are healthy.",
                "confidence": 1.0,
            }
            return {"grounding_proposal": prop, "specialist_traces": [prop]}

        if ps is not None:
            cur_dict = ps.sanitize_config(state["best_config"], hot_only=True)
            allowed = _domain_allowed_names(ps, "grounding")
            proposed = _propose_schema_domain_changes(
                ps, cur_dict, allowed, "grounding", round_num, dev_m, cases
            )
            tool_calls = [
                {
                    "step": 1,
                    "tool_name": "inspect_negative_ceiling",
                    "result_summary": (
                        f"fp_rate={dev_m.false_positive_rate:.1%}, "
                        f"abstain_acc={dev_m.abstain_accuracy:.1%}"
                    ),
                },
                {
                    "step": 2,
                    "tool_name": "inspect_entity_diversity",
                    "result_summary": (
                        f"inspected={len(cases)} grounding cases; "
                        f"domain_params={sorted(allowed)}"
                    ),
                },
            ]
            rationale = (
                f"Schema-driven grounding tuning across {sorted(allowed)}: "
                f"proposing {proposed}."
            )
            reasoning_mode = "deterministic_mock"
            if not resolved_clients.mock_mode:
                allowed_specs = [
                    p.model_dump(mode="json") for p in ps.params if p.name in allowed
                ]
                try:
                    llm_out = resolved_clients.structured_chat(
                        (
                            "You are the Grounding Specialist tuning abstention, reranking, "
                            "and faithfulness for a schema-driven RAG target. Return JSON with "
                            "keys: proposed_changes (strict subset of allowed ParamSpec names "
                            "respecting min/max/choices) and rationale (string)."
                        ),
                        json.dumps(
                            {
                                "allowed_param_specs": allowed_specs,
                                "current_config": cur_dict,
                                "metrics": dev_m.model_dump(mode="json"),
                                "bad_cases": [
                                    {
                                        "id": c.get("sample_id"),
                                        "faithfulness": c.get("faithfulness"),
                                        "detail": c.get("failure_detail"),
                                    }
                                    for c in cases[:6]
                                ],
                            },
                            ensure_ascii=False,
                        ),
                    )
                    raw_llm_changes = llm_out.get("proposed_changes")
                    if isinstance(raw_llm_changes, dict):
                        filtered = {
                            k: v for k, v in raw_llm_changes.items() if k in allowed
                        }
                        if filtered:
                            sanitized = ps.sanitize_config(
                                {**cur_dict, **filtered}, hot_only=True
                            )
                            proposed = {k: sanitized[k] for k in sorted(filtered)}
                    if isinstance(llm_out.get("rationale"), str) and llm_out["rationale"].strip():
                        rationale = llm_out["rationale"].strip()
                        reasoning_mode = "llm"
                    else:
                        reasoning_mode = "llm_fallback"
                except Exception:
                    reasoning_mode = "llm_fallback"

            prop = {
                "specialist": "grounding_specialist",
                "round_num": round_num,
                "skipped": False,
                "skip_reason": "",
                "reasoning_mode": reasoning_mode,
                "tool_steps_used": len(tool_calls),
                "tool_calls": tool_calls,
                "proposed_changes": proposed,
                "rationale": rationale,
                "confidence": 0.90,
            }
            return {"grounding_proposal": prop, "specialist_traces": [prop]}

        has_dup = any(
            c.get("failure_category") == ExternalFailureCategory.ENTITY_DUPLICATION.value
            for c in cases
        )
        has_leak = dev_m.false_positive_rate > 0.0
        proposed: dict[str, Any] = {
            "min_score": round(max(0.45, dev_m.max_neg_vector_score + 0.01), 2),
            "max_chunks_per_entity": 1 if (has_dup or round_num >= 2) else 0,
        }
        if has_leak:
            proposed["min_score"] = round(min(0.55, dev_m.max_neg_vector_score + 0.04), 2)

        tool_calls = [
            {
                "step": 1,
                "tool_name": "inspect_negative_ceiling",
                "result_summary": (
                    f"fp_rate={dev_m.false_positive_rate:.1%}, "
                    f"max_neg_vec={dev_m.max_neg_vector_score:.3f}"
                ),
            },
            {
                "step": 2,
                "tool_name": "inspect_entity_diversity",
                "result_summary": f"entity_duplication_detected={has_dup}, cap=1",
            },
        ]
        rationale = (
            "Enforce 0% negative false-positive floor via min_score guard and cap "
            "max_chunks_per_entity=1 to stop duplicate entity chunks crowding top_k."
        )
        reasoning_mode = "deterministic_mock"
        if not resolved_clients.mock_mode:
            try:
                llm_out = resolved_clients.structured_chat(
                    (
                        "You are the Grounding Specialist tuning abstention and faithfulness "
                        "for an external RAG target. Return JSON with keys: proposed_changes "
                        "(subset of min_score 0.0..0.95, max_chunks_per_entity 0..5) and "
                        "rationale (string)."
                    ),
                    json.dumps(
                        {
                            "current_config": state["best_config"],
                            "metrics": dev_m.model_dump(mode="json"),
                            "bad_cases": [
                                {
                                    "id": c.get("sample_id"),
                                    "faithfulness": c.get("faithfulness"),
                                    "detail": c.get("failure_detail"),
                                }
                                for c in cases[:6]
                            ],
                        },
                        ensure_ascii=False,
                    ),
                )
                raw_llm_changes = llm_out.get("proposed_changes")
                llm_applied = False
                if isinstance(raw_llm_changes, dict):
                    sanitized_llm = _sanitize_external_search_changes(
                        raw_llm_changes, _EXT_GROUNDING_KEYS
                    )
                    if sanitized_llm:
                        proposed = sanitized_llm
                        llm_applied = True
                if isinstance(llm_out.get("rationale"), str) and llm_out["rationale"].strip():
                    rationale = llm_out["rationale"].strip()
                    reasoning_mode = "llm"
                elif llm_applied:
                    reasoning_mode = "llm"
                else:
                    reasoning_mode = "llm_fallback"
            except BudgetExceededException:
                reasoning_mode = "llm_fallback"
            except Exception:
                reasoning_mode = "llm_fallback"

        prop = {
            "specialist": "grounding_specialist",
            "round_num": round_num,
            "skipped": False,
            "skip_reason": "",
            "reasoning_mode": reasoning_mode,
            "tool_steps_used": len(tool_calls),
            "tool_calls": tool_calls,
            "proposed_changes": proposed,
            "rationale": rationale,
            "confidence": 0.90,
        }
        return {"grounding_proposal": prop, "specialist_traces": [prop]}

    def budget_arbitrator(state: ExternalTunerState) -> dict[str, Any]:
        round_num = int(state["current_round"])
        tracker = get_active_tracker()
        if tracker is not None:
            budget_exceeded, budget_reason = tracker.check_budget()
            if budget_exceeded:
                arb_trace = {
                    "round_num": round_num,
                    "conflicts": [],
                    "selected_candidates": [],
                    "deduplicated_count": 0,
                    "summary": f"Round {round_num} skipped candidate fan-out: {budget_reason}.",
                }
                return {
                    "arbitration_result": arb_trace,
                    "candidate_configs": [],
                    "arbitration_traces": [arb_trace],
                }
        dev_m = ExternalEvalMetrics.model_validate(state["baseline_dev_metrics"])
        tested = set(state.get("tested_fingerprints", []))

        if ps is not None:
            ret_prop = state.get("retrieval_proposal") or {}
            grd_prop = state.get("grounding_proposal") or {}
            ret_changes = (
                ret_prop.get("proposed_changes", {})
                if not ret_prop.get("skipped")
                else {}
            )
            grd_changes = (
                grd_prop.get("proposed_changes", {})
                if not grd_prop.get("skipped")
                else {}
            )
            conflicts: list[dict[str, Any]] = []
            proposed_hints: dict[str, Any] = dict(ret_changes)
            for key, val in grd_changes.items():
                if key in proposed_hints and proposed_hints[key] != val:
                    conflicts.append(
                        {
                            "conflict_type": "PARAM_PROPOSAL_CONFLICT",
                            "description": (
                                f"Specialists disagreed on '{key}': retrieval={proposed_hints[key]}"
                                f" vs grounding={val}."
                            ),
                            "resolution_strategy": (
                                "Prefer grounding guard when false_positive_rate > 0, "
                                "otherwise test both via hint + coordinate probes."
                            ),
                        }
                    )
                    if dev_m.false_positive_rate > 0.0:
                        proposed_hints[key] = val
                else:
                    proposed_hints[key] = val

            non_hot = ps.non_hot_specs()
            if non_hot:
                conflicts.append(
                    {
                        "conflict_type": "NON_HOT_PARAMETER_BOUNDARY",
                        "description": (
                            f"Excluded {len(non_hot)} non-hot param(s) "
                            f"({', '.join(p.name for p in non_hot)}) from query-time search."
                        ),
                        "resolution_strategy": (
                            "Optimize hot_applicable=True params now and route structural "
                            "params to engineering_advice_track."
                        ),
                    }
                )

            selected, dedup = ps.propose_candidates(
                state["best_config"],
                round_num=round_num,
                tested_fingerprints=tested,
                proposed_hints=proposed_hints,
                max_candidates=3,
            )
            summary = (
                f"Round {round_num} schema-driven arbitration emitted {len(selected)} unique "
                f"hot-apply candidate(s) (resolved {len(conflicts)} conflict(s), "
                f"deduplicated {dedup})."
            )
            arb_trace = {
                "round_num": round_num,
                "conflicts": conflicts,
                "selected_candidates": selected,
                "deduplicated_count": dedup,
                "summary": summary,
            }
            return {
                "arbitration_result": arb_trace,
                "candidate_configs": selected,
                "arbitration_traces": [arb_trace],
            }

        safe_vec = round(
            max(0.42, min(0.46, (dev_m.max_neg_vector_score + dev_m.min_pos_vector_score) / 2.0)),
            2,
        )

        conflicts: list[dict[str, Any]] = []
        if dev_m.min_pos_vector_score <= dev_m.max_neg_vector_score + 0.03:
            conflicts.append(
                {
                    "conflict_type": "THRESHOLD_MARGIN_CONFLICT",
                    "description": (
                        f"Narrow positive/negative vector gap "
                        f"[{dev_m.max_neg_vector_score:.3f}, {dev_m.min_pos_vector_score:.3f}] "
                        "prevents pure threshold lowering without false-positive risk."
                    ),
                    "resolution_strategy": (
                        "Split Round 1 pure-config candidates from FTS5 exact-term rescue + "
                        "per-entity diversity candidates keeping top_k<=3 within 2.2x char cap."
                    ),
                }
            )
        conflicts.append(
            {
                "conflict_type": "CONTEXT_BUDGET_CONFLICT",
                "description": (
                    f"Expanding top_k from 2 to 4 risks exceeding 2.2x baseline context budget "
                    f"({dev_m.avg_returned_chars * 2.2:.0f} chars)."
                ),
                "resolution_strategy": (
                    "Prioritize entity-diverse top_k=3 Pareto candidates alongside a top_k=4 probe."
                ),
            }
        )

        cur_best_cfg = ExternalSearchConfig.model_validate(state["best_config"])
        ret_prop = state.get("retrieval_proposal") or {}
        grd_prop = state.get("grounding_proposal") or {}
        ret_changes = (
            _sanitize_external_search_changes(
                ret_prop.get("proposed_changes") or {}, _EXT_RETRIEVAL_KEYS
            )
            if not ret_prop.get("skipped")
            else {}
        )
        grd_changes = (
            _sanitize_external_search_changes(
                grd_prop.get("proposed_changes") or {}, _EXT_GROUNDING_KEYS
            )
            if not grd_prop.get("skipped")
            else {}
        )
        has_llm_proposal = (
            ret_prop.get("reasoning_mode") == "llm"
            or grd_prop.get("reasoning_mode") == "llm"
        )
        proposal_pool: list[tuple[str, str, ExternalSearchConfig, str]] = []
        merged_specialist_changes = {**ret_changes, **grd_changes}
        if merged_specialist_changes and (has_llm_proposal or not resolved_clients.mock_mode):
            merged_cfg = _merge_external_search_config(cur_best_cfg, merged_specialist_changes)
            merged_track = (
                "enhanced"
                if (
                    merged_cfg.max_chunks_per_entity > 0
                    or merged_cfg.fts_rescue_min_vector is not None
                )
                else "config_only"
            )
            proposal_pool.append(
                (
                    f"R{round_num}-LLM: Specialist Merged Proposal",
                    merged_track,
                    merged_cfg,
                    "Applies sanitized Retrieval & Grounding Specialist LLM proposed_changes.",
                )
            )
            if ret_changes and grd_changes:
                ret_only_cfg = _merge_external_search_config(cur_best_cfg, ret_changes)
                ret_track = (
                    "enhanced"
                    if (
                        ret_only_cfg.max_chunks_per_entity > 0
                        or ret_only_cfg.fts_rescue_min_vector is not None
                    )
                    else "config_only"
                )
                proposal_pool.append(
                    (
                        f"R{round_num}-LLM: Retrieval Proposal Probe",
                        ret_track,
                        ret_only_cfg,
                        "Tests sanitized Retrieval Specialist LLM proposed_changes independently.",
                    )
                )

        if round_num == 1:
            fallback_pool = [
                (
                    "R1-A: Config-Only Safe Margin + TopK 3",
                    "config_only",
                    ExternalSearchConfig(
                        top_k=3,
                        min_score=round(max(0.45, safe_vec), 2),
                        min_vector_score=safe_vec,
                        vector_weight=0.72,
                        text_weight=0.28,
                    ),
                    "Pure parameter calibration with zero retrieval code changes.",
                ),
                (
                    "R1-B: Config-Only FTS Boost + TopK 3",
                    "config_only",
                    ExternalSearchConfig(
                        top_k=3,
                        min_score=0.45,
                        min_vector_score=0.45,
                        vector_weight=0.65,
                        text_weight=0.35,
                    ),
                    "Raises FTS5 lexical weight 0.22->0.35 within safe threshold band.",
                ),
                (
                    "R1-C: Entity-Diverse TopK 3 + FTS Rescue",
                    "enhanced",
                    ExternalSearchConfig(
                        top_k=3,
                        min_score=0.45,
                        min_vector_score=0.45,
                        vector_weight=0.70,
                        text_weight=0.30,
                        max_chunks_per_entity=1,
                        fts_rescue_min_vector=0.40,
                    ),
                    "Combines FTS5 exact-term rescue (0.40) and per-entity dedup (cap=1).",
                ),
            ]
        else:
            fallback_pool = [
                (
                    f"R{round_num}-A: Lean Entity-Diverse TopK 3",
                    "enhanced",
                    ExternalSearchConfig(
                        top_k=3,
                        min_score=0.46,
                        min_vector_score=0.45,
                        vector_weight=0.75,
                        text_weight=0.25,
                        max_chunks_per_entity=1,
                        fts_rescue_min_vector=0.42,
                    ),
                    "Tighter min_score=0.46 with entity dedup and 0.42 FTS rescue.",
                ),
                (
                    f"R{round_num}-B: Entity-Diverse TopK 4 Probe",
                    "enhanced",
                    ExternalSearchConfig(
                        top_k=4,
                        min_score=0.45,
                        min_vector_score=0.45,
                        vector_weight=0.68,
                        text_weight=0.32,
                        max_chunks_per_entity=1,
                        fts_rescue_min_vector=0.40,
                    ),
                    "Probes top_k=4 recall vs 2.2x context length guardrail.",
                ),
                (
                    f"R{round_num}-C: Config-Only TopK 4 Probe",
                    "config_only",
                    ExternalSearchConfig(
                        top_k=4,
                        min_score=0.45,
                        min_vector_score=0.45,
                        vector_weight=0.72,
                        text_weight=0.28,
                    ),
                    "Pure config wider recall probe.",
                ),
            ]

        raw_pool = proposal_pool + fallback_pool
        max_candidates = 3
        selected: list[dict[str, Any]] = []
        dedup = 0
        for label, track, cfg, rationale in raw_pool:
            if len(selected) >= max_candidates:
                break
            fp = cfg.fingerprint()
            if fp in tested:
                dedup += 1
                continue
            tested.add(fp)
            selected.append(
                {
                    "label": label,
                    "strategy": track,
                    "track": track,
                    "config": cfg.normalized_dict(),
                    "rationale": rationale,
                    "expected_tradeoff": rationale,
                }
            )

        summary = (
            f"Round {round_num} arbitration emitted {len(selected)} unique candidate(s) "
            f"(resolved {len(conflicts)} conflict(s), deduplicated {dedup})."
        )
        arb_trace = {
            "round_num": round_num,
            "conflicts": conflicts,
            "selected_candidates": selected,
            "deduplicated_count": dedup,
            "summary": summary,
        }
        return {
            "arbitration_result": arb_trace,
            "candidate_configs": selected,
            "arbitration_traces": [arb_trace],
        }

    def fanout_experiments(state: ExternalTunerState) -> list[Send] | str:
        cands = state.get("candidate_configs", [])
        if not cands:
            return "decide_next"
        base_chars = float(state["baseline_dev_metrics"].get("avg_returned_chars", 0.0))
        return [
            Send(
                "run_experiment",
                {
                    "round_num": int(state["current_round"]),
                    "label": c["label"],
                    "track": c["track"],
                    "rationale": c["rationale"],
                    "config": c["config"],
                    "baseline_chars": base_chars,
                },
            )
            for c in cands
        ]

    def run_experiment(payload: dict[str, Any]) -> dict[str, Any]:
        dev_samples = adapter.load_dev_samples()
        try:
            if ps is not None:
                cfg_dict = ps.sanitize_config(payload["config"], hot_only=True)
                cfg_fp = ps.fingerprint(cfg_dict)
                metrics, traces = adapter.evaluate_samples(
                    dev_samples, cfg_dict, baseline_chars=float(payload["baseline_chars"])
                )
            else:
                cfg = ExternalSearchConfig.model_validate(payload["config"])
                cfg_dict = cfg.normalized_dict()
                cfg_fp = cfg.fingerprint()
                metrics, traces = adapter.evaluate_samples(
                    dev_samples, cfg, baseline_chars=float(payload["baseline_chars"])
                )
            budget_aborted = False
        except BudgetExceededException:
            cfg_dict = dict(payload["config"])
            cfg_fp = ""
            metrics = ExternalEvalMetrics(
                sample_count=0,
                positive_count=0,
                negative_count=0,
                hit_rate=0.0,
                term_coverage=0.0,
                mrr=0.0,
                ndcg_at_k=0.0,
                abstain_accuracy=1.0,
                false_positive_rate=0.0,
                composite_score=0.0,
            )
            traces = []
            budget_aborted = True
        return {
            "round_experiments": [
                {
                    "round_num": int(payload["round_num"]),
                    "label": payload["label"],
                    "track": payload["track"],
                    "rationale": payload["rationale"],
                    "config": cfg_dict,
                    "fingerprint": cfg_fp,
                    "metrics": metrics.model_dump(mode="json"),
                    "traces": [t.model_dump(mode="json") for t in traces],
                    "budget_aborted": budget_aborted,
                }
            ]
        }

    def decide_next(state: ExternalTunerState) -> dict[str, Any]:
        round_num = int(state["current_round"])
        max_rounds = min(HARD_MAX_ROUNDS, max(1, int(state.get("max_rounds", HARD_MAX_ROUNDS))))
        min_delta = float(state.get("min_delta", 0.005))

        prev_score = float(state["best_dev_metrics"]["composite_score"])
        best_cfg = dict(state["best_config"])
        best_metrics = dict(state["best_dev_metrics"])
        best_traces = list(state["best_dev_traces"])
        best_cfg_only = dict(state["best_config_only"])
        best_cfg_only_metrics = dict(state["best_config_only_dev_metrics"])

        tested_fps = list(state.get("tested_fingerprints", []))
        all_candidates = list(state.get("all_candidates", []))
        experiments = list(state.get("round_experiments", []))

        for exp in experiments:
            fp = exp.get("fingerprint")
            if fp and fp not in tested_fps:
                tested_fps.append(fp)
            all_candidates.append(
                {
                    "round_num": exp["round_num"],
                    "label": exp["label"],
                    "track": exp["track"],
                    "config": exp["config"],
                    "rationale": exp["rationale"],
                    "dev_metrics": exp["metrics"],
                }
            )
            if exp["track"] == "config_only" and not exp["metrics"]["guardrail_violated"]:
                if float(exp["metrics"]["composite_score"]) > float(
                    best_cfg_only_metrics["composite_score"]
                ):
                    best_cfg_only = exp["config"]
                    best_cfg_only_metrics = exp["metrics"]

        improved = False
        complete_experiments = [e for e in experiments if not bool(e.get("budget_aborted", False))]
        if complete_experiments:
            ordered = sorted(
                complete_experiments,
                key=lambda e: (
                    not bool(e["metrics"]["guardrail_violated"]),
                    float(e["metrics"]["composite_score"]),
                    float(e["metrics"]["term_coverage"]),
                    -float(e["metrics"]["avg_returned_chars"]),
                ),
                reverse=True,
            )
            winner = ordered[0]
            delta = float(winner["metrics"]["composite_score"]) - prev_score
            if delta >= min_delta and not bool(winner["metrics"]["guardrail_violated"]):
                improved = True
                best_cfg = winner["config"]
                best_metrics = winner["metrics"]
                best_traces = winner["traces"]

        tracker = get_active_tracker()
        budget_exceeded, budget_reason = (
            tracker.check_budget() if tracker is not None else (False, "")
        )

        streak = 0 if improved else int(state.get("no_improve_streak", 0)) + 1
        stop_reason = ""
        if budget_exceeded:
            stop_reason = (
                f"Budget circuit breaker triggered at round {round_num}: {budget_reason}."
            )
        elif round_num >= max_rounds:
            stop_reason = f"Reached max_rounds limit ({max_rounds})."
        elif streak >= 1:
            stop_reason = f"Early stopped at round {round_num}: delta < {min_delta:.3f}."

        summaries = list(state.get("round_summaries", []))
        summaries.append(
            {
                "round_num": round_num,
                "candidate_count": len(experiments),
                "best_dev_score": float(best_metrics["composite_score"]),
                "improved": improved,
                "best_config": best_cfg,
            }
        )
        return {
            "best_config": best_cfg,
            "best_dev_metrics": best_metrics,
            "best_dev_traces": best_traces,
            "best_config_only": best_cfg_only,
            "best_config_only_dev_metrics": best_cfg_only_metrics,
            "tested_fingerprints": tested_fps,
            "no_improve_streak": streak,
            "stop_reason": stop_reason,
            "round_summaries": summaries,
            "all_candidates": all_candidates,
        }

    def route_after_decide(state: ExternalTunerState) -> str:
        return "eval_holdout" if state.get("stop_reason") else "triage_bad_cases"

    def eval_holdout(state: ExternalTunerState) -> dict[str, Any]:
        """ONLY stage permitted to read or generate the target's blind Holdout split."""
        mode = str(state.get("holdout_mode", "user_provided"))
        report_dir = Path(state.get("report_dir", "reports"))
        snapshot_path = report_dir / f"{state['thread_id']}.holdout.jsonl"
        seed = (
            int(hashlib.sha256(str(state["thread_id"]).encode("utf-8")).hexdigest()[:8], 16)
            % (2**31)
        )

        if mode == "llm_corpus":
            dev_samples = adapter.load_dev_samples()
            corpus = adapter.sample_corpus_docs(limit=24)
            if corpus:
                holdout_samples, provenance = generate_external_corpus_holdout(
                    corpus,
                    dev_samples=dev_samples,
                    clients=resolved_clients,
                    target_count=12,
                    seed=seed,
                    snapshot_path=snapshot_path,
                )
            else:
                holdout_samples, provenance = generate_external_adversarial_holdout(
                    dev_samples,
                    clients=resolved_clients,
                    target_count=12,
                    seed=seed,
                    snapshot_path=snapshot_path,
                )
                fallback_note = (
                    "Requested llm_corpus mode, but target returned no corpus documents; "
                    "fell back to llm_adversarial blind generation."
                )
                merged_notes = (
                    f"{fallback_note} {provenance.notes}".strip()
                    if provenance.notes
                    else fallback_note
                )
                provenance = provenance.model_copy(update={"notes": merged_notes})
        elif mode == "llm_adversarial":
            dev_samples = adapter.load_dev_samples()
            holdout_samples, provenance = generate_external_adversarial_holdout(
                dev_samples,
                clients=resolved_clients,
                target_count=12,
                seed=seed,
                snapshot_path=snapshot_path,
            )
        else:
            holdout_samples = adapter.load_holdout_samples()
            provenance = HoldoutProvenance(
                mode="user_provided",
                examiner_model="manual_dataset",
                sample_count=len(holdout_samples),
                unanswerable_count=sum(1 for s in holdout_samples if s.category == "negative"),
                fingerprint=compute_holdout_fingerprint([s.query for s in holdout_samples]),
                generated_at=datetime.now(UTC).isoformat(),
                notes="Loaded static user-provided Holdout split from target dataset.",
            )

        if ps is not None:
            base_cfg: ExternalSearchConfig | dict[str, Any] = ps.sanitize_config(
                state["baseline_config"], hot_only=True
            )
            best_cfg: ExternalSearchConfig | dict[str, Any] = ps.sanitize_config(
                state["best_config"], hot_only=True
            )
        else:
            base_cfg = ExternalSearchConfig.model_validate(state["baseline_config"])
            best_cfg = ExternalSearchConfig.model_validate(state["best_config"])

        try:
            base_m, base_traces = adapter.evaluate_samples(holdout_samples, base_cfg)
            best_m, best_traces = adapter.evaluate_samples(
                holdout_samples, best_cfg, baseline_chars=base_m.avg_returned_chars
            )
        except BudgetExceededException:
            empty_m = ExternalEvalMetrics(
                sample_count=0,
                positive_count=0,
                negative_count=0,
                hit_rate=0.0,
                term_coverage=0.0,
                mrr=0.0,
                ndcg_at_k=0.0,
                abstain_accuracy=1.0,
                false_positive_rate=0.0,
                composite_score=0.0,
            )
            base_m, base_traces = empty_m, []
            best_m, best_traces = empty_m, []
        return {
            "baseline_holdout_metrics": base_m.model_dump(mode="json"),
            "baseline_holdout_traces": [t.model_dump(mode="json") for t in base_traces],
            "best_holdout_metrics": best_m.model_dump(mode="json"),
            "best_holdout_traces": [t.model_dump(mode="json") for t in best_traces],
            "holdout_provenance": provenance.model_dump(mode="json"),
        }

    def generate_report(state: ExternalTunerState) -> dict[str, Any]:
        base_dev = ExternalEvalMetrics.model_validate(state["baseline_dev_metrics"])
        best_dev = ExternalEvalMetrics.model_validate(state["best_dev_metrics"])
        base_hold = ExternalEvalMetrics.model_validate(state["baseline_holdout_metrics"])
        best_hold = ExternalEvalMetrics.model_validate(state["best_holdout_metrics"])

        if ps is not None:
            b_dict = ps.sanitize_config(state["baseline_config"], hot_only=True)
            t_dict = ps.sanitize_config(state["best_config"], hot_only=True)
            best_cfg_for_snippet: ExternalSearchConfig | dict[str, Any] = t_dict
            hot_names = ps.hot_param_names()
        else:
            base_cfg = ExternalSearchConfig.model_validate(state["baseline_config"])
            best_cfg = ExternalSearchConfig.model_validate(state["best_config"])
            b_dict = base_cfg.normalized_dict()
            t_dict = best_cfg.normalized_dict()
            best_cfg_for_snippet = best_cfg
            hot_names = set(b_dict.keys())

        param_diffs = [
            {"param": k, "baseline": b_dict[k], "best": t_dict[k]}
            for k in b_dict
            if b_dict[k] != t_dict[k]
        ]

        all_base_traces = list(state["baseline_dev_traces"]) + list(
            state["baseline_holdout_traces"]
        )
        all_best_traces = list(state["best_dev_traces"]) + list(state["best_holdout_traces"])
        best_by_id = {t["sample_id"]: t for t in all_best_traces}

        top_bad_cases: list[dict[str, Any]] = []
        for bt in state["baseline_dev_traces"]:
            at = best_by_id.get(bt["sample_id"], bt)
            if bt.get("failure_category") is not None or at["term_coverage"] != bt["term_coverage"]:
                top_bad_cases.append(
                    {
                        "sample_id": bt["sample_id"],
                        "query": bt["query"],
                        "failure_category": bt.get("failure_category"),
                        "baseline_score": bt["term_coverage"],
                        "best_score": at["term_coverage"],
                        "baseline_answer": (
                            bt["hits"][0]["content_preview"]
                            if bt["hits"]
                            else "0 hits returned (dropped below threshold)"
                        ),
                        "best_answer": (
                            at["hits"][0]["content_preview"]
                            if at["hits"]
                            else "0 hits returned (clean abstention)"
                        ),
                        "baseline_docs": [h["doc_id"] for h in bt["hits"]],
                        "best_docs": [h["doc_id"] for h in at["hits"]],
                        "expected_docs": bt.get("expected_terms") or bt.get("expected_doc_ids", []),
                    }
                )
        top_bad_cases.sort(
            key=lambda x: (x["best_score"] - x["baseline_score"], -x["baseline_score"]),
            reverse=True,
        )

        score_dist = sorted(
            [
                {
                    "sample_id": t["sample_id"],
                    "split": t["split"],
                    "category": t["category"],
                    "top_vector_score": t["top_raw_vector_score"],
                    "query": t["query"],
                    "top_doc_id": t["top_raw_doc_id"],
                    "baseline_hit": t["hit_success"],
                }
                for t in all_base_traces
            ],
            key=lambda x: (x["category"] != "positive", -x["top_vector_score"]),
        )

        gate_drops = list(
            dict.fromkeys(
                t["sample_id"]
                for t in (list(state["baseline_dev_traces"]) + list(state["best_dev_traces"]))
                if t.get("failure_category") == ExternalFailureCategory.VECTOR_GATE_DROP.value
            )
        )
        dups = list(
            dict.fromkeys(
                t["sample_id"]
                for t in (list(state["baseline_dev_traces"]) + list(state["best_dev_traces"]))
                if t.get("failure_category") == ExternalFailureCategory.ENTITY_DUPLICATION.value
            )
        )
        target_file = str(
            adapter.profile.settings.get("js_source_path")
            or adapter.profile.settings.get("apply_url")
            or adapter.profile.settings.get("publish_config_path")
            or f"configs/targets/{adapter.profile.target_id}.tuned.json"
        )
        tuned_summary = ", ".join(f"{k}={v}" for k, v in t_dict.items())
        recommendations = [
            OptimizationRecommendation(
                priority="P0",
                title=(
                    "Apply tuned schema-driven hot parameters"
                    if ps is not None
                    else "Apply tuned hybrid parameters with FTS5 rescue and per-entity dedup"
                ),
                target_file=target_file,
                failure_category=(
                    ExternalFailureCategory.VECTOR_GATE_DROP.value
                    if gate_drops
                    else ExternalFailureCategory.TOP_K_TRUNCATION.value
                ),
                affected_queries=(gate_drops + dups)[:8],
                root_cause=(
                    f"Dev positive/negative vector boundary is "
                    f"[{base_dev.max_neg_vector_score:.3f}, {base_dev.min_pos_vector_score:.3f}]. "
                    "Baseline query-time parameters under-recall or leak noise on Dev failures."
                ),
                recommended_change=f"Apply {tuned_summary}.",
                measured_impact=(
                    f"Dev composite {base_dev.composite_score:.4f} -> "
                    f"{best_dev.composite_score:.4f} (HitRate {base_dev.hit_rate:.1%} -> "
                    f"{best_dev.hit_rate:.1%}, TermCov {base_dev.term_coverage:.1%} -> "
                    f"{best_dev.term_coverage:.1%}); "
                    f"Blind Holdout HitRate={best_hold.hit_rate:.1%}, "
                    f"TermCov={best_hold.term_coverage:.1%}, "
                    f"FP={best_hold.false_positive_rate:.1%}."
                ),
            ).model_dump(mode="json"),
            OptimizationRecommendation(
                priority="P1",
                title="Enforce 0% negative false-positive guardrail and <=2.2x context budget",
                target_file=target_file,
                failure_category=ExternalFailureCategory.TOP_K_TRUNCATION.value,
                affected_queries=[],
                root_cause=(
                    "Oversized retrieval fan-out inflates context chars past 2.2x baseline "
                    "without proportional recall gain."
                ),
                recommended_change="Verify 0% negative FP and context budget on every re-index.",
                measured_impact=(
                    f"Search P95 {best_dev.search_p95_ms:.1f}ms, Embed P95 "
                    f"{base_dev.embed_p95_ms:.1f}ms, Avg Chars {best_dev.avg_returned_chars:.0f}."
                ),
            ).model_dump(mode="json"),
        ]

        hot_apply_track = {
            "supported": True,
            "schema_driven": ps is not None,
            "param_names": sorted(hot_names),
            "baseline_config": b_dict,
            "best_config": t_dict,
            "param_diffs": param_diffs,
            "apply_destination": target_file,
            "ready_to_apply": len(param_diffs) > 0 and not best_hold.guardrail_violated,
        }

        engineering_advice_track: list[dict[str, Any]] = []
        if ps is not None:
            for spec in ps.non_hot_specs():
                engineering_advice_track.append(
                    {
                        "priority": "P1",
                        "category": "NON_HOT_PARAMETER",
                        "title": f"Offline / re-index parameter required: {spec.name}",
                        "evidence": (
                            f"Parameter '{spec.name}' (default={spec.default}, type={spec.type}, "
                            f"domain={spec.domain}) is marked hot_applicable=False and excluded "
                            "from query-time hot-apply tuning."
                        ),
                        "recommendation": (
                            spec.description.strip()
                            or f"Adjust '{spec.name}' via offline re-indexing or code deployment, "
                            "then re-run AutoTuner to measure structural improvement."
                        ),
                    }
                )

        if dups and "max_chunks_per_entity" not in hot_names:
            engineering_advice_track.append(
                {
                    "priority": "P0",
                    "category": "ENTITY_DUPLICATION",
                    "title": "Add per-entity chunk deduplication to retrieval pipeline",
                    "evidence": (
                        f"Detected {len(dups)} ENTITY_DUPLICATION failure(s) "
                        f"({', '.join(dups[:6])}), but 'max_chunks_per_entity' is not exposed "
                        "in hot-applicable parameters."
                    ),
                    "recommendation": (
                        "Cap duplicate chunks per document/entity during top-k selection "
                        "(e.g., max_chunks_per_entity=1) or expose it in ParamSpace."
                    ),
                }
            )

        if gate_drops and "fts_rescue_min_vector" not in hot_names:
            engineering_advice_track.append(
                {
                    "priority": "P0",
                    "category": "VECTOR_GATE_DROP",
                    "title": "Add lexical/FTS rescue path for hard vector threshold drops",
                    "evidence": (
                        f"Detected {len(gate_drops)} VECTOR_GATE_DROP failure(s) "
                        f"({', '.join(gate_drops[:6])}), but 'fts_rescue_min_vector' is not "
                        "exposed in hot-applicable parameters."
                    ),
                    "recommendation": (
                        "Implement a lexical/BM25/FTS rescue fallback for exact-term hits "
                        "below the dense vector gate, or expose fts_rescue_min_vector."
                    ),
                }
            )

        if best_dev.search_p95_ms >= 100.0:
            engineering_advice_track.append(
                {
                    "priority": "P1",
                    "category": "LATENCY_BOTTLENECK",
                    "title": f"High search P95 latency ({best_dev.search_p95_ms:.1f} ms >= 100 ms)",
                    "evidence": (
                        f"Measured Dev search P95 is {best_dev.search_p95_ms:.1f} ms "
                        f"(Holdout P95: {best_hold.search_p95_ms:.1f} ms), exceeding 100 ms."
                    ),
                    "recommendation": (
                        "Audit vector ANN index settings (HNSW ef_search / IVF nprobe), "
                        "trigram/FTS indexes, and reranker batching to cut query-time latency."
                    ),
                }
            )

        std_base_dev = _to_standard_metrics(base_dev)
        std_best_dev = _to_standard_metrics(best_dev)
        std_base_hold = _to_standard_metrics(base_hold)
        std_best_hold = _to_standard_metrics(best_hold)

        best_dev_by_id = {t["sample_id"]: t for t in state["best_dev_traces"]}
        paired_base_scores: list[float] = []
        paired_best_scores: list[float] = []
        for bt in state["baseline_dev_traces"]:
            at = best_dev_by_id.get(bt["sample_id"])
            if at is None:
                continue
            if bt.get("faithfulness") is not None and at.get("faithfulness") is not None:
                paired_base_scores.append(float(bt["faithfulness"]))
                paired_best_scores.append(float(at["faithfulness"]))
            else:
                paired_base_scores.append(float(bt.get("term_coverage", 0.0)))
                paired_best_scores.append(float(at.get("term_coverage", 0.0)))

        num_candidates = max(
            1,
            sum(int(r.get("candidate_count", 0)) for r in state.get("round_summaries", []))
            or max(1, len(state.get("tested_fingerprints", [])) - 1),
        )
        dev_significance = compute_paired_significance(
            paired_base_scores,
            paired_best_scores,
            num_candidates=num_candidates,
        ).model_dump(mode="json")

        best_hold_by_id = {t["sample_id"]: t for t in state["best_holdout_traces"]}
        paired_hold_base: list[float] = []
        paired_hold_best: list[float] = []
        for bt in state["baseline_holdout_traces"]:
            at = best_hold_by_id.get(bt["sample_id"])
            if at is None:
                continue
            if bt.get("faithfulness") is not None and at.get("faithfulness") is not None:
                paired_hold_base.append(float(bt["faithfulness"]))
                paired_hold_best.append(float(at["faithfulness"]))
            else:
                paired_hold_base.append(float(bt.get("term_coverage", 0.0)))
                paired_hold_best.append(float(at.get("term_coverage", 0.0)))

        holdout_significance = compute_paired_significance(
            paired_hold_base, paired_hold_best
        ).model_dump(mode="json")

        generalization_check = evaluate_generalization(
            base_dev.composite_score,
            best_dev.composite_score,
            base_hold.composite_score,
            best_hold.composite_score,
        ).model_dump(mode="json")

        tracker = get_active_tracker()
        usage_dict = tracker.summary().model_dump(mode="json") if tracker is not None else None
        report_data = {
            "thread_id": state["thread_id"],
            "generated_at": datetime.now(UTC).isoformat(),
            "baseline_config": b_dict,
            "best_config": t_dict,
            "param_diffs": param_diffs,
            "baseline_dev_metrics": std_base_dev,
            "best_dev_metrics": std_best_dev,
            "baseline_holdout_metrics": std_base_hold,
            "best_holdout_metrics": std_best_hold,
            "latency_delta_ms": round(
                std_best_dev["p95_latency_ms"] - std_base_dev["p95_latency_ms"], 2
            ),
            "latency_delta_pct": _pct_delta(
                std_base_dev["p95_latency_ms"], std_best_dev["p95_latency_ms"]
            ),
            "tokens_delta": round(
                std_best_dev["avg_total_tokens"] - std_base_dev["avg_total_tokens"], 2
            ),
            "tokens_delta_pct": _pct_delta(
                std_base_dev["avg_total_tokens"], std_best_dev["avg_total_tokens"]
            ),
            "top_bad_cases": top_bad_cases[:5],
            "round_summaries": list(state.get("round_summaries", [])),
            "specialist_traces": list(state.get("specialist_traces", [])),
            "arbitration_traces": list(state.get("arbitration_traces", [])),
            "usage_summary": usage_dict,
            "dev_significance": dev_significance,
            "holdout_significance": holdout_significance,
            "generalization_check": generalization_check,
            "holdout_provenance": state.get("holdout_provenance"),
            "approval_status": "pending",
            "stop_reason": str(state.get("stop_reason", "")),
        }

        extras = {
            "score_distribution": score_dist,
            "candidates": list(state.get("all_candidates", [])),
            "optimization_plan": recommendations,
            "hot_apply_track": hot_apply_track,
            "engineering_advice_track": engineering_advice_track,
            "config_patch": adapter.render_patch_snippet(best_cfg_for_snippet),
            "baseline_traces": all_base_traces,
            "tuned_traces": all_best_traces,
            "supports_source_patch": bool(
                adapter.profile.settings.get("js_source_path")
                or adapter.profile.settings.get("apply_url")
            ),
        }

        report_dir = Path(state.get("report_dir", "reports"))
        report_dir.mkdir(parents=True, exist_ok=True)
        json_path = report_dir / f"{state['thread_id']}.json"
        json_path.write_text(
            json.dumps({"report": report_data, "extras": extras}, indent=2, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
        return {
            "report_json_path": str(json_path),
            "report_data": report_data,
            "report_extras": extras,
        }

    def human_approval(state: ExternalTunerState) -> dict[str, Any]:
        decision = interrupt(
            {
                "thread_id": state["thread_id"],
                "target_id": state["target_id"],
                "best_config": state["best_config"],
                "best_dev_metrics": state["best_dev_metrics"],
                "best_holdout_metrics": state["best_holdout_metrics"],
            }
        )
        if not isinstance(decision, dict):
            decision = {"approved": bool(decision)}
        return {"approval_decision": decision}

    def publish_config(state: ExternalTunerState) -> dict[str, Any]:
        decision = state.get("approval_decision") or {}
        approved = bool(decision.get("approved", False))
        apply_mode = str(decision.get("apply_mode", "config_file"))
        reviewer = str(decision.get("reviewer", "reviewer"))
        raw_idem = decision.get("idempotency_key")
        idempotency_key = str(raw_idem).strip() if raw_idem else None

        apply_res_dict: dict[str, Any] | None = None
        published_path: str | None = None
        if approved:
            best_cfg_to_apply: ExternalSearchConfig | dict[str, Any] = (
                ps.sanitize_config(state["best_config"], hot_only=True)
                if ps is not None
                else ExternalSearchConfig.model_validate(state["best_config"])
            )
            apply_res = adapter.apply_config(
                best_cfg_to_apply,
                apply_mode=apply_mode,
                thread_id=state["thread_id"],
                reviewer=reviewer,
                idempotency_key=idempotency_key,
            )
            apply_res_dict = apply_res.model_dump(mode="json")
            published_path = apply_res.destination

        report_data = dict(state["report_data"]) if state.get("report_data") else None
        if report_data is not None:
            report_data["approval_status"] = "approved" if approved else "rejected"

        return {
            "apply_result": apply_res_dict,
            "published_config_path": published_path,
            "report_data": report_data,
        }

    graph = StateGraph(ExternalTunerState)
    graph.add_node("eval_baseline", eval_baseline)
    graph.add_node("triage_bad_cases", triage_bad_cases)
    graph.add_node("retrieval_specialist", retrieval_specialist)
    graph.add_node("grounding_specialist", grounding_specialist)
    graph.add_node("budget_arbitrator", budget_arbitrator)
    graph.add_node("run_experiment", run_experiment)
    graph.add_node("decide_next", decide_next)
    graph.add_node("eval_holdout", eval_holdout)
    graph.add_node("generate_report", generate_report)
    graph.add_node("human_approval", human_approval)
    graph.add_node("publish_config", publish_config)

    graph.add_edge(START, "eval_baseline")
    graph.add_edge("eval_baseline", "triage_bad_cases")
    graph.add_edge("triage_bad_cases", "retrieval_specialist")
    graph.add_edge("triage_bad_cases", "grounding_specialist")
    graph.add_edge("retrieval_specialist", "budget_arbitrator")
    graph.add_edge("grounding_specialist", "budget_arbitrator")
    graph.add_conditional_edges(
        "budget_arbitrator",
        fanout_experiments,
        ["run_experiment", "decide_next"],
    )
    graph.add_edge("run_experiment", "decide_next")
    graph.add_conditional_edges(
        "decide_next",
        route_after_decide,
        {"triage_bad_cases": "triage_bad_cases", "eval_holdout": "eval_holdout"},
    )
    graph.add_edge("eval_holdout", "generate_report")
    graph.add_edge("generate_report", "human_approval")
    graph.add_edge("human_approval", "publish_config")
    graph.add_edge("publish_config", END)
    return graph.compile(checkpointer=checkpointer)
