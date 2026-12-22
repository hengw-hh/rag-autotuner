"""Retrieval Specialist subgraph handling TERM_MISS and CHUNK_SPLIT with max_tool_steps=2."""

from __future__ import annotations

from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from src.graph.tools import RETRIEVAL_TOOLS
from src.rag_engine.indexer import DualIndexStore
from src.rag_engine.pipeline import RAGPipeline
from src.schemas.eval import BadCaseDiagnosis, FailureCategory
from src.schemas.multi_agent import SpecialistProposal, SpecialistState, ToolCallRecord

MAX_SPECIALIST_BAD_CASES = 8
MAX_TOOL_STEPS = 2
OWNED_RETRIEVAL_PARAMS = frozenset(
    {"index_profile", "bm25_weight", "vector_weight", "recall_top_k", "enable_query_rewrite"}
)


def build_retrieval_specialist_graph(
    pipeline: RAGPipeline | None = None,
    store: DualIndexStore | None = None,
) -> Any:
    """Compile the bounded Retrieval Specialist LangGraph subgraph."""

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

        chunk_cases = [
            c for c in bad_cases if c.get("failure_category") == FailureCategory.CHUNK_SPLIT.value
        ]
        term_cases = [
            c for c in bad_cases if c.get("failure_category") == FailureCategory.TERM_MISS.value
        ]

        # Step 1: inspect chunk boundaries when CHUNK_SPLIT is present
        if chunk_cases and "inspect_doc_chunks" not in used_tools:
            target = chunk_cases[0]
            doc_id = (
                target["expected_doc_ids"][0]
                if target.get("expected_doc_ids")
                else (target["retrieved_doc_ids"][0] if target.get("retrieved_doc_ids") else "")
            )
            if doc_id:
                return {
                    "pending_tool_call": {
                        "tool_name": "inspect_doc_chunks",
                        "arguments": {
                            "doc_id": doc_id,
                            "index_profile": current_cfg.get("index_profile", "chunk_512"),
                        },
                    }
                }

        # Step 2 (or Step 1 if only TERM_MISS): inspect BM25 vs Vector ranking breakdown
        if "inspect_retrieval_scores" not in used_tools:
            target = term_cases[0] if term_cases else bad_cases[0]
            return {
                "pending_tool_call": {
                    "tool_name": "inspect_retrieval_scores",
                    "arguments": {
                        "query": target["query"],
                        "current_config": current_cfg,
                        "expected_doc_ids": target.get("expected_doc_ids", []),
                    },
                }
            }

        # Fallback second inspection if a second chunk-split doc exists and step cap allows
        if len(chunk_cases) > 1 and tool_steps < cap and "inspect_doc_chunks" in used_tools:
            target = chunk_cases[1]
            doc_id = target["expected_doc_ids"][0] if target.get("expected_doc_ids") else ""
            if doc_id:
                return {
                    "pending_tool_call": {
                        "tool_name": "inspect_doc_chunks",
                        "arguments": {
                            "doc_id": doc_id,
                            "index_profile": current_cfg.get("index_profile", "chunk_512"),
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
        if tool_name not in RETRIEVAL_TOOLS:
            raise ValueError(f"Retrieval Specialist attempted disallowed tool: {tool_name}")

        if tool_name == "inspect_doc_chunks":
            result = RETRIEVAL_TOOLS[tool_name](**args, store=store)
            summary = (
                f"doc={result['doc_id']} profile={result['index_profile']} "
                f"chunks={result['current_chunk_count']} vs {result['alt_profile']}="
                f"{result['alt_chunk_count']} fragmented={result['fragmentation_detected']}"
            )
        else:
            result = RETRIEVAL_TOOLS[tool_name](**args, pipeline=pipeline)
            summary = (
                f"bm25_w={result['current_bm25_weight']} recall_k={result['current_recall_top_k']} "
                f"bm25_better={result['bm25_outperforms_vector_on_expected']}"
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
                specialist="retrieval_specialist",
                round_num=round_num,
                skipped=True,
                skip_reason="No TERM_MISS or CHUNK_SPLIT failures in current Dev triage.",
                handled_categories=[],
                inspected_sample_count=0,
                tool_steps_used=0,
                tool_calls=[],
                proposed_changes={},
                expected_latency_delta_ms=0.0,
                expected_token_delta=0.0,
                rationale="Retrieval domain is healthy; no retrieval parameter updates needed.",
                confidence=1.0,
                diagnoses=[],
            )
            return {"proposal": proposal.model_dump(mode="json")}

        has_chunk_split = any(
            c.get("failure_category") == FailureCategory.CHUNK_SPLIT.value for c in bad_cases
        )
        has_term_miss = any(
            c.get("failure_category") == FailureCategory.TERM_MISS.value for c in bad_cases
        )

        # Inspect tool evidence
        fragmentation_found = any(
            o.get("raw_result", {}).get("fragmentation_detected") for o in tool_outputs
        )
        bm25_better = any(
            o.get("raw_result", {}).get("bm25_outperforms_vector_on_expected") for o in tool_outputs
        )

        cur_profile = str(current_cfg.get("index_profile", "chunk_512"))
        cur_bm25 = float(current_cfg.get("bm25_weight", 0.2))
        cur_recall_k = int(current_cfg.get("recall_top_k", 6))

        proposed: dict[str, Any] = {}
        expected_latency_delta = 0.0
        expected_token_delta = 0.0
        rationale_parts: list[str] = []

        if has_chunk_split or fragmentation_found:
            if cur_profile != "chunk_1024":
                proposed["index_profile"] = "chunk_1024"
                expected_latency_delta += 14.0
                expected_token_delta += 110.0
                rationale_parts.append(
                    "Switch index_profile to chunk_1024 to keep SOP tables and Step 5 intact."
                )

        if has_term_miss or bm25_better or cur_bm25 < 0.45:
            new_bm25 = round(min(0.65, max(0.50, cur_bm25 + 0.35)), 2)
            proposed["bm25_weight"] = new_bm25
            proposed["vector_weight"] = round(1.0 - new_bm25, 2)
            rationale_parts.append(
                f"Raise bm25_weight from {cur_bm25:.2f} to {new_bm25:.2f} for exact code recall."
            )

        target_recall_k = min(16, max(10, cur_recall_k + 6))
        if target_recall_k != cur_recall_k:
            proposed["recall_top_k"] = target_recall_k
            expected_latency_delta += (target_recall_k - cur_recall_k) * 3.5
            rationale_parts.append(
                f"Expand recall_top_k from {cur_recall_k} to {target_recall_k} to widen recall."
            )

        # Retrieval specialist aggressively asks for query rewrite if recall misses persist,
        # giving the Budget Arbitrator a genuine latency-vs-recall tradeoff to resolve.
        if (has_term_miss or len(bad_cases) >= 1) and not current_cfg.get(
            "enable_query_rewrite", False
        ):
            proposed["enable_query_rewrite"] = True
            expected_latency_delta += 62.0
            expected_token_delta += 65.0
            rationale_parts.append(
                "Propose enable_query_rewrite=True to expand acronyms (note latency impact)."
            )

        # Enforce strict parameter ownership
        proposed = {k: v for k, v in proposed.items() if k in OWNED_RETRIEVAL_PARAMS}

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
                    "Small 512-char chunking split long SOP steps from headings."
                    if c["failure_category"] == FailureCategory.CHUNK_SPLIT.value
                    else "Low BM25 weight diluted exact error-code/acronym matching."
                ),
                evidence=(
                    f"expected={c.get('expected_doc_ids')} retrieved={c.get('retrieved_doc_ids')}"
                ),
                suggested_direction=", ".join(f"{k}={v}" for k, v in proposed.items()),
            )
            for c in bad_cases[:4]
        ]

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

        proposal = SpecialistProposal(
            specialist="retrieval_specialist",
            round_num=round_num,
            skipped=False,
            handled_categories=handled_cats,
            inspected_sample_count=len(bad_cases),
            tool_steps_used=len(tool_records),
            tool_calls=tool_records,
            proposed_changes=proposed,
            expected_latency_delta_ms=round(expected_latency_delta, 2),
            expected_token_delta=round(expected_token_delta, 2),
            rationale=" ".join(rationale_parts) or "Maintain current retrieval settings.",
            confidence=0.86 if tool_records else 0.72,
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


def run_retrieval_specialist(
    round_num: int,
    current_config: dict[str, Any],
    bad_cases: list[dict[str, Any]],
    pipeline: RAGPipeline | None = None,
    store: DualIndexStore | None = None,
    max_tool_steps: int = MAX_TOOL_STEPS,
) -> SpecialistProposal:
    """Invoke the compiled Retrieval Specialist subgraph with strictly isolated private state."""
    subgraph = build_retrieval_specialist_graph(pipeline=pipeline, store=store)
    private_input: SpecialistState = {
        "round_num": round_num,
        "specialist_name": "retrieval_specialist",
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
