"""Grounding Specialist subgraph handling RANKING_NOISE & HALLUCINATION_OR_ABSTAIN_FAIL."""

from __future__ import annotations

import json
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from src.graph.tools import GROUNDING_TOOLS
from src.rag_engine.clients import ModelClients, get_model_clients
from src.rag_engine.pipeline import RAGPipeline
from src.schemas.eval import BadCaseDiagnosis, FailureCategory
from src.schemas.multi_agent import SpecialistProposal, SpecialistState, ToolCallRecord

MAX_SPECIALIST_BAD_CASES = 8
MAX_TOOL_STEPS = 2
OWNED_GROUNDING_PARAMS = frozenset({"rerank_top_k", "rerank_threshold", "max_context_tokens"})


def _sanitize_grounding_changes(raw_changes: dict[str, Any]) -> dict[str, Any]:
    """Enforce grounding parameter ownership and schema bounds at the LLM boundary."""
    cleaned: dict[str, Any] = {}
    if "rerank_top_k" in raw_changes:
        cleaned["rerank_top_k"] = max(1, min(10, int(raw_changes["rerank_top_k"])))
    if "rerank_threshold" in raw_changes:
        cleaned["rerank_threshold"] = round(
            max(0.0, min(1.0, float(raw_changes["rerank_threshold"]))), 2
        )
    if "max_context_tokens" in raw_changes:
        cleaned["max_context_tokens"] = max(500, min(4000, int(raw_changes["max_context_tokens"])))
    return {k: v for k, v in cleaned.items() if k in OWNED_GROUNDING_PARAMS}


def build_grounding_specialist_graph(
    pipeline: RAGPipeline | None = None,
    clients: ModelClients | None = None,
) -> Any:
    """Compile the bounded Grounding Specialist LangGraph subgraph."""
    resolved_clients = clients or (pipeline.clients if pipeline else get_model_clients())

    def analyze_node(state: SpecialistState) -> dict[str, Any]:
        bad_cases = list(state.get("bad_cases", []))[:MAX_SPECIALIST_BAD_CASES]
        if not bad_cases:
            return {"pending_tool_call": None}

        tool_steps = int(state.get("tool_steps", 0))
        cap = min(MAX_TOOL_STEPS, max(0, int(state.get("max_tool_steps", MAX_TOOL_STEPS))))
        if tool_steps >= cap:
            return {"pending_tool_call": None}

        used_tools = {entry.get("tool_name") for entry in state.get("tool_outputs", [])}
        current_cfg = state.get("current_config", {})

        abstain_cases = [
            c
            for c in bad_cases
            if c.get("failure_category") == FailureCategory.HALLUCINATION_OR_ABSTAIN_FAIL.value
        ]
        noise_cases = [
            c for c in bad_cases if c.get("failure_category") == FailureCategory.RANKING_NOISE.value
        ]

        # Step 1: inspect rerank score distribution to locate clean cutoff threshold
        if "inspect_rerank_distribution" not in used_tools:
            target = abstain_cases[0] if abstain_cases else bad_cases[0]
            return {
                "pending_tool_call": {
                    "tool_name": "inspect_rerank_distribution",
                    "arguments": {
                        "query": target["query"],
                        "current_config": current_cfg,
                        "is_unanswerable": bool(target.get("is_unanswerable", False)),
                    },
                }
            }

        # Step 2: inspect answer grounding & context noise contamination
        if "inspect_answer_grounding" not in used_tools:
            target = noise_cases[0] if noise_cases else bad_cases[0]
            return {
                "pending_tool_call": {
                    "tool_name": "inspect_answer_grounding",
                    "arguments": {
                        "query": target["query"],
                        "answer": target.get("answer_preview", ""),
                        "retrieved_chunks": target.get("top_chunks_preview", []),
                        "is_unanswerable": bool(target.get("is_unanswerable", False)),
                    },
                }
            }

        return {"pending_tool_call": None}

    def route_after_analyze(state: SpecialistState) -> Literal["tool_node", "synthesize"]:
        cap = min(MAX_TOOL_STEPS, max(0, int(state.get("max_tool_steps", MAX_TOOL_STEPS))))
        if state.get("pending_tool_call") and int(state.get("tool_steps", 0)) < cap:
            return "tool_node"
        return "synthesize"

    def tool_node(state: SpecialistState) -> dict[str, Any]:
        call = state.get("pending_tool_call") or {}
        tool_name = str(call.get("tool_name", ""))
        args = dict(call.get("arguments", {}))
        if tool_name not in GROUNDING_TOOLS:
            raise ValueError(f"Grounding Specialist attempted disallowed tool: {tool_name}")

        if tool_name == "inspect_rerank_distribution":
            result = GROUNDING_TOOLS[tool_name](**args, pipeline=pipeline)
            summary = (
                f"top={result['top_rerank_score']} second={result['second_rerank_score']} "
                f"passing={result['passing_count']} suggested_th={result['suggested_threshold']}"
            )
        else:
            result = GROUNDING_TOOLS[tool_name](**args)
            summary = (
                f"grounding={result['grounding_ratio']} "
                f"noise_detected={result['noise_contamination_detected']} "
                f"low_rel_docs={len(result['low_relevance_chunk_docs'])}"
            )

        next_step = int(state.get("tool_steps", 0)) + 1
        outputs = list(state.get("tool_outputs", []))
        outputs.append(
            {
                "step": next_step,
                "tool_name": tool_name,
                "arguments": args,
                "result_summary": summary,
                "raw_result": result,
            }
        )
        return {
            "tool_steps": next_step,
            "tool_outputs": outputs,
            "pending_tool_call": None,
        }

    def synthesize_node(state: SpecialistState) -> dict[str, Any]:
        round_num = int(state.get("round_num", 1))
        bad_cases = list(state.get("bad_cases", []))[:MAX_SPECIALIST_BAD_CASES]
        current_cfg = state.get("current_config", {})
        tool_outputs = list(state.get("tool_outputs", []))

        if not bad_cases:
            proposal = SpecialistProposal(
                specialist="grounding_specialist",
                round_num=round_num,
                skipped=True,
                skip_reason=(
                    "No RANKING_NOISE or HALLUCINATION_OR_ABSTAIN_FAIL cases in current Dev triage."
                ),
                handled_categories=[],
                inspected_sample_count=0,
                tool_steps_used=0,
                tool_calls=[],
                proposed_changes={},
                expected_latency_delta_ms=0.0,
                expected_token_delta=0.0,
                rationale="Grounding and rerank filtering are healthy; no updates required.",
                confidence=1.0,
                diagnoses=[],
            )
            return {"proposal": proposal.model_dump(mode="json")}

        has_abstain_fail = any(
            c.get("failure_category") == FailureCategory.HALLUCINATION_OR_ABSTAIN_FAIL.value
            for c in bad_cases
        )
        has_unanswerable_fail = any(
            c.get("is_unanswerable") and not c.get("abstained") for c in bad_cases
        )
        has_false_abstain = any(
            (not c.get("is_unanswerable")) and c.get("abstained") for c in bad_cases
        )
        has_ranking_noise = any(
            c.get("failure_category") == FailureCategory.RANKING_NOISE.value for c in bad_cases
        )

        dist_out = next(
            (
                o["raw_result"]
                for o in tool_outputs
                if o["tool_name"] == "inspect_rerank_distribution"
            ),
            {},
        )
        ground_out = next(
            (o["raw_result"] for o in tool_outputs if o["tool_name"] == "inspect_answer_grounding"),
            {},
        )

        cur_threshold = float(current_cfg.get("rerank_threshold", 0.15))
        cur_rerank_k = int(current_cfg.get("rerank_top_k", 5))
        cur_max_ctx = int(current_cfg.get("max_context_tokens", 700))

        proposed: dict[str, Any] = {}
        expected_latency_delta = 0.0
        expected_token_delta = 0.0
        rationale_parts: list[str] = []

        if has_unanswerable_fail or (has_abstain_fail and not has_false_abstain):
            suggested = float(dist_out.get("suggested_threshold", 0.40))
            new_threshold = round(min(0.48, max(0.36, suggested, cur_threshold + 0.22)), 2)
            proposed["rerank_threshold"] = new_threshold
            rationale_parts.append(
                f"Raise rerank_threshold from {cur_threshold:.2f} to {new_threshold:.2f} "
                "to reject unanswerable low-score noise and enforce conservative abstention."
            )
        elif has_false_abstain:
            new_threshold = round(max(0.25, cur_threshold - 0.08), 2)
            proposed["rerank_threshold"] = new_threshold
            rationale_parts.append(
                f"Lower rerank_threshold to {new_threshold:.2f} to eliminate false abstentions."
            )

        if has_ranking_noise or ground_out.get("noise_contamination_detected"):
            new_rerank_k = max(2, min(3, cur_rerank_k - 2)) if cur_rerank_k > 3 else 3
            proposed["rerank_top_k"] = new_rerank_k
            expected_latency_delta -= max(0, cur_rerank_k - new_rerank_k) * 4.0
            expected_token_delta -= max(0, cur_rerank_k - new_rerank_k) * 85.0
            rationale_parts.append(
                f"Tighten rerank_top_k from {cur_rerank_k} to {new_rerank_k} "
                "to strip distractor chunks from LLM context."
            )

        if cur_max_ctx < 1200:
            new_ctx = 1500
            proposed["max_context_tokens"] = new_ctx
            expected_token_delta += 120.0
            rationale_parts.append(
                f"Raise max_context_tokens from {cur_max_ctx} to {new_ctx} "
                "so top grounded chunks are not truncated mid-procedure."
            )

        proposed = _sanitize_grounding_changes(proposed)
        rationale = " ".join(rationale_parts) or "Maintain current grounding parameters."
        tool_records = [
            ToolCallRecord(
                step=int(o["step"]),
                tool_name=str(o["tool_name"]),
                arguments=dict(o.get("arguments", {})),
                result_summary=str(o.get("result_summary", "")),
                raw_result=dict(o.get("raw_result", {})),
            )
            for o in tool_outputs[:MAX_TOOL_STEPS]
        ]
        confidence = 0.90 if tool_records else 0.75
        reasoning_mode: Literal["deterministic_mock", "llm", "llm_fallback"] = "deterministic_mock"

        if not resolved_clients.mock_mode:
            sys_prompt = (
                "You are the Grounding Specialist in a multi-agent RAG auto-tuning system. "
                "Analyze RANKING_NOISE and HALLUCINATION_OR_ABSTAIN_FAIL bad cases plus tool "
                "outputs. You may ONLY propose changes from: rerank_top_k (1..10), "
                "rerank_threshold (0.0..1.0), max_context_tokens (500..4000). Return strictly "
                "JSON with keys: proposed_changes (object), rationale (string), "
                "confidence (0.0..1.0)."
            )
            user_payload = {
                "current_config": current_cfg,
                "bad_cases": [
                    {
                        "sample_id": c.get("sample_id"),
                        "query": c.get("query"),
                        "is_unanswerable": c.get("is_unanswerable"),
                        "abstained": c.get("abstained"),
                        "faithfulness": c.get("faithfulness"),
                        "failure_category": c.get("failure_category"),
                    }
                    for c in bad_cases
                ],
                "tool_evidence": [
                    {
                        "tool": o.get("tool_name"),
                        "summary": o.get("result_summary"),
                    }
                    for o in tool_outputs[:MAX_TOOL_STEPS]
                ],
            }
            try:
                llm_out = resolved_clients.structured_chat(
                    sys_prompt,
                    json.dumps(user_payload, ensure_ascii=False),
                )
                raw_prop = llm_out.get("proposed_changes")
                if isinstance(raw_prop, dict):
                    llm_clean = _sanitize_grounding_changes(raw_prop)
                    if llm_clean:
                        proposed = llm_clean
                        rationale = str(llm_out.get("rationale") or rationale)
                        conf_val = float(llm_out.get("confidence", confidence))
                        confidence = round(max(0.0, min(1.0, conf_val)), 2)
                        reasoning_mode = "llm"
                    else:
                        reasoning_mode = "llm_fallback"
                else:
                    reasoning_mode = "llm_fallback"
            except Exception:
                reasoning_mode = "llm_fallback"

        handled_cats = sorted(
            {FailureCategory(c["failure_category"]) for c in bad_cases},
            key=lambda x: x.value,
        )
        diagnoses = [
            BadCaseDiagnosis(
                sample_id=c["sample_id"],
                query=c["query"],
                failure_category=FailureCategory(c["failure_category"]),
                root_cause=(
                    "Low rerank_threshold admitted unrelated chunks on unanswerable query."
                    if c.get("is_unanswerable")
                    else "Distractor chunks survived reranking and diluted answer grounding."
                ),
                evidence=f"abstained={c.get('abstained')} faithfulness={c.get('faithfulness')}",
                suggested_direction=", ".join(f"{k}={v}" for k, v in proposed.items()),
            )
            for c in bad_cases[:4]
        ]

        proposal = SpecialistProposal(
            specialist="grounding_specialist",
            round_num=round_num,
            skipped=False,
            reasoning_mode=reasoning_mode,
            handled_categories=handled_cats,
            inspected_sample_count=len(bad_cases),
            tool_steps_used=len(tool_records),
            tool_calls=tool_records,
            proposed_changes=proposed,
            expected_latency_delta_ms=round(expected_latency_delta, 2),
            expected_token_delta=round(expected_token_delta, 2),
            rationale=rationale,
            confidence=confidence,
            diagnoses=diagnoses,
        )
        return {"proposal": proposal.model_dump(mode="json")}

    graph = StateGraph(SpecialistState)
    graph.add_node("analyze", analyze_node)
    graph.add_node("tool_node", tool_node)
    graph.add_node("synthesize", synthesize_node)

    graph.add_edge(START, "analyze")
    graph.add_conditional_edges(
        "analyze",
        route_after_analyze,
        {"tool_node": "tool_node", "synthesize": "synthesize"},
    )
    graph.add_edge("tool_node", "analyze")
    graph.add_edge("synthesize", END)
    return graph.compile()


def run_grounding_specialist(
    round_num: int,
    current_config: dict[str, Any],
    bad_cases: list[dict[str, Any]],
    pipeline: RAGPipeline | None = None,
    clients: ModelClients | None = None,
    max_tool_steps: int = MAX_TOOL_STEPS,
) -> SpecialistProposal:
    """Invoke the compiled Grounding Specialist subgraph with strictly isolated private state."""
    subgraph = build_grounding_specialist_graph(pipeline=pipeline, clients=clients)
    private_input: SpecialistState = {
        "round_num": round_num,
        "specialist_name": "grounding_specialist",
        "current_config": dict(current_config),
        "bad_cases": list(bad_cases)[:MAX_SPECIALIST_BAD_CASES],
        "tool_steps": 0,
        "max_tool_steps": min(MAX_TOOL_STEPS, max(0, max_tool_steps)),
        "pending_tool_call": None,
        "tool_outputs": [],
        "proposal": None,
    }
    final_state = subgraph.invoke(private_input)
    return SpecialistProposal.model_validate(final_state["proposal"])
