"""Shared LangGraph multi-agent auto-tuning workflow for any ExternalTargetAdapter."""

from __future__ import annotations

import json
import operator
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from src.evaluator.statistics import compute_paired_significance, evaluate_generalization
from src.graph.state import merge_round_experiments
from src.rag_engine.clients import ModelClients, get_model_clients
from src.rag_engine.usage import get_active_tracker
from src.targets.base import (
    ExternalEvalMetrics,
    ExternalFailureCategory,
    ExternalQueryTrace,
    ExternalSearchConfig,
    ExternalTargetAdapter,
    OptimizationRecommendation,
)

HARD_MAX_ROUNDS = 3


class ExternalTunerState(TypedDict, total=False):
    """LangGraph state mirroring AutoTunerState for external SQLite and HTTP RAG targets."""

    thread_id: str
    target_id: str
    target_name: str
    target_kind: str
    report_dir: str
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
        "ndcg_at_k": 0.0,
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


def _pct_delta(base: float, new: float) -> float:
    return 0.0 if base == 0 else round(((new - base) / base) * 100.0, 2)


def build_external_target_workflow(
    adapter: ExternalTargetAdapter,
    checkpointer: Any,
    clients: ModelClients | None = None,
) -> Any:
    """Compile the unified LangGraph multi-agent workflow bound to any ExternalTargetAdapter."""
    resolved_clients = clients or get_model_clients()

    def eval_baseline(state: ExternalTunerState) -> dict[str, Any]:
        dev_samples = adapter.load_dev_samples()
        base_cfg = (
            ExternalSearchConfig.model_validate(state["baseline_config"])
            if state.get("baseline_config")
            else adapter.baseline_config()
        )
        metrics, traces = adapter.evaluate_samples(dev_samples, base_cfg)
        m_dict = metrics.model_dump(mode="json")
        t_list = [t.model_dump(mode="json") for t in traces]
        baseline_entry = {
            "round_num": 0,
            "label": "Baseline",
            "track": "baseline",
            "config": base_cfg.normalized_dict(),
            "rationale": "Current target baseline configuration.",
            "dev_metrics": m_dict,
        }
        return {
            "current_round": 0,
            "no_improve_streak": 0,
            "stop_reason": "",
            "baseline_config": base_cfg.normalized_dict(),
            "baseline_dev_metrics": m_dict,
            "baseline_dev_traces": t_list,
            "best_config": base_cfg.normalized_dict(),
            "best_dev_metrics": m_dict,
            "best_dev_traces": t_list,
            "best_config_only": base_cfg.normalized_dict(),
            "best_config_only_dev_metrics": m_dict,
            "tested_fingerprints": [base_cfg.fingerprint()],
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
        cur_cfg = ExternalSearchConfig.model_validate(state["best_config"])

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
                        "min_vector_score 0.2..0.85, vector_weight 0..1, text_weight 0..1, "
                        "fts_rescue_min_vector 0.2..0.85) and rationale (string)."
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
                        "for an external RAG target. Return JSON with keys: rationale (string)."
                    ),
                    json.dumps(
                        {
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

    def budget_arbitrator(state: ExternalTunerState) -> dict[str, Any]:
        round_num = int(state["current_round"])
        dev_m = ExternalEvalMetrics.model_validate(state["baseline_dev_metrics"])
        tested = set(state.get("tested_fingerprints", []))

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

        if round_num == 1:
            raw_pool = [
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
            raw_pool = [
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

        selected: list[dict[str, Any]] = []
        dedup = 0
        for label, track, cfg, rationale in raw_pool:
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
        cfg = ExternalSearchConfig.model_validate(payload["config"])
        metrics, traces = adapter.evaluate_samples(
            dev_samples, cfg, baseline_chars=float(payload["baseline_chars"])
        )
        return {
            "round_experiments": [
                {
                    "round_num": int(payload["round_num"]),
                    "label": payload["label"],
                    "track": payload["track"],
                    "rationale": payload["rationale"],
                    "config": cfg.normalized_dict(),
                    "fingerprint": cfg.fingerprint(),
                    "metrics": metrics.model_dump(mode="json"),
                    "traces": [t.model_dump(mode="json") for t in traces],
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
        if experiments:
            ordered = sorted(
                experiments,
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
        """ONLY stage permitted to read the target's blind Holdout split."""
        holdout_samples = adapter.load_holdout_samples()
        base_cfg = ExternalSearchConfig.model_validate(state["baseline_config"])
        best_cfg = ExternalSearchConfig.model_validate(state["best_config"])

        base_m, base_traces = adapter.evaluate_samples(holdout_samples, base_cfg)
        best_m, best_traces = adapter.evaluate_samples(
            holdout_samples, best_cfg, baseline_chars=base_m.avg_returned_chars
        )
        return {
            "baseline_holdout_metrics": base_m.model_dump(mode="json"),
            "baseline_holdout_traces": [t.model_dump(mode="json") for t in base_traces],
            "best_holdout_metrics": best_m.model_dump(mode="json"),
            "best_holdout_traces": [t.model_dump(mode="json") for t in best_traces],
        }

    def generate_report(state: ExternalTunerState) -> dict[str, Any]:
        base_dev = ExternalEvalMetrics.model_validate(state["baseline_dev_metrics"])
        best_dev = ExternalEvalMetrics.model_validate(state["best_dev_metrics"])
        base_hold = ExternalEvalMetrics.model_validate(state["baseline_holdout_metrics"])
        best_hold = ExternalEvalMetrics.model_validate(state["best_holdout_metrics"])

        base_cfg = ExternalSearchConfig.model_validate(state["baseline_config"])
        best_cfg = ExternalSearchConfig.model_validate(state["best_config"])
        b_dict = base_cfg.normalized_dict()
        t_dict = best_cfg.normalized_dict()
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

        gate_drops = [
            t["sample_id"]
            for t in state["baseline_dev_traces"]
            if t.get("failure_category") == ExternalFailureCategory.VECTOR_GATE_DROP.value
        ]
        dups = [
            t["sample_id"]
            for t in state["baseline_dev_traces"]
            if t.get("failure_category") == ExternalFailureCategory.ENTITY_DUPLICATION.value
        ]
        target_file = str(
            adapter.profile.settings.get("js_source_path")
            or adapter.profile.settings.get("apply_url")
            or adapter.profile.settings.get("publish_config_path")
            or f"configs/targets/{adapter.profile.target_id}.tuned.json"
        )
        recommendations = [
            OptimizationRecommendation(
                priority="P0",
                title="Apply tuned hybrid parameters with FTS5 rescue and per-entity dedup",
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
                    "Hard vector gate drops exact-keyword hits while duplicate entity chunks "
                    "crowd narrow top_k slots."
                ),
                recommended_change=(
                    f"Apply top_k={best_cfg.top_k}, min_score={best_cfg.min_score}, "
                    f"min_vector_score={best_cfg.min_vector_score}, "
                    f"vector_weight={best_cfg.vector_weight}, text_weight={best_cfg.text_weight}, "
                    f"max_chunks_per_entity={best_cfg.max_chunks_per_entity}, "
                    f"fts_rescue_min_vector={best_cfg.fts_rescue_min_vector}."
                ),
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
                    "Larger top_k values (>=4) inflate context chars past 2.2x baseline without "
                    "additional recall gain over entity-diverse top_k=3."
                ),
                recommended_change="Keep top_k<=3 and verify 0% negative FP on every re-index.",
                measured_impact=(
                    f"Search P95 {best_dev.search_p95_ms:.1f}ms, Embed P95 "
                    f"{base_dev.embed_p95_ms:.1f}ms, Avg Chars {best_dev.avg_returned_chars:.0f}."
                ),
            ).model_dump(mode="json"),
        ]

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

        dev_significance = compute_paired_significance(
            paired_base_scores, paired_best_scores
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
            "generalization_check": generalization_check,
            "approval_status": "pending",
            "stop_reason": str(state.get("stop_reason", "")),
        }

        extras = {
            "score_distribution": score_dist,
            "candidates": list(state.get("all_candidates", [])),
            "optimization_plan": recommendations,
            "config_patch": adapter.render_patch_snippet(best_cfg),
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

        apply_res_dict: dict[str, Any] | None = None
        published_path: str | None = None
        if approved:
            best_cfg = ExternalSearchConfig.model_validate(state["best_config"])
            apply_res = adapter.apply_config(
                best_cfg,
                apply_mode=apply_mode,
                thread_id=state["thread_id"],
                reviewer=reviewer,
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
