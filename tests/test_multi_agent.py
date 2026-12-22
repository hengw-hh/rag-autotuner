"""Milestone 5 multi-agent tests: isolation, max_tool_steps=2, empty skip, arbitration & dedup."""

from __future__ import annotations

from pathlib import Path

from src.graph.arbitrator import arbitrate_proposals
from src.graph.subgraphs.grounding_specialist import (
    OWNED_GROUNDING_PARAMS,
    run_grounding_specialist,
)
from src.graph.subgraphs.retrieval_specialist import (
    OWNED_RETRIEVAL_PARAMS,
    run_retrieval_specialist,
)
from src.graph.tools import GROUNDING_TOOL_NAMES, RETRIEVAL_TOOL_NAMES
from src.rag_engine.clients import ModelClients
from src.rag_engine.indexer import DualIndexStore
from src.rag_engine.pipeline import RAGPipeline
from src.schemas.config import RAGConfig
from src.schemas.eval import EvalMetrics, FailureCategory
from src.schemas.multi_agent import BadCaseSummary, SpecialistProposal, SpecialistState


def _make_bad_case(
    sample_id: str,
    query: str,
    failure_category: FailureCategory,
    expected_doc_ids: list[str],
    is_unanswerable: bool = False,
) -> dict[str, object]:
    cat = "terminology" if failure_category == FailureCategory.TERM_MISS else "long_table_sop"
    is_ret_fail = failure_category in {FailureCategory.TERM_MISS, FailureCategory.CHUNK_SPLIT}
    return BadCaseSummary(
        sample_id=sample_id,
        query=query,
        category=cat,
        is_unanswerable=is_unanswerable,
        expected_doc_ids=expected_doc_ids,
        retrieved_doc_ids=["doc_17_ratelimit_v2_legacy"],
        answer_preview="Based on retrieved notes: legacy rate limit fixed window.",
        recall_at_k=0.0 if is_ret_fail else 1.0,
        mrr=0.0 if failure_category == FailureCategory.TERM_MISS else 0.5,
        faithfulness=0.35,
        abstained=False,
        sample_score=0.25,
        failure_category=failure_category,
        top_chunks_preview=[
            {
                "chunk_id": "doc_17_ratelimit_v2_legacy::chunk_512::0",
                "doc_id": "doc_17_ratelimit_v2_legacy",
                "rerank_score": 0.22,
                "preview": "Legacy rate limiting fixed window.",
            }
        ],
    ).model_dump(mode="json")


def test_tool_partitioning_and_private_specialist_state_schema() -> None:
    assert RETRIEVAL_TOOL_NAMES.isdisjoint(GROUNDING_TOOL_NAMES)
    assert RETRIEVAL_TOOL_NAMES == {"inspect_doc_chunks", "inspect_retrieval_scores"}
    assert GROUNDING_TOOL_NAMES == {"inspect_rerank_distribution", "inspect_answer_grounding"}

    private_keys = set(SpecialistState.__annotations__.keys())
    assert "baseline_dev_samples" not in private_keys
    assert "round_summaries" not in private_keys
    assert "holdout_dataset_path" not in private_keys


def test_retrieval_specialist_bounded_steps_and_max_8_cap(tmp_path: Path) -> None:
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_ret", clients=clients)
    try:
        pipeline = RAGPipeline(index_store=store, clients=clients)
        baseline_cfg = RAGConfig.from_yaml(Path("configs/baseline.yaml")).normalized_dict()

        # Pass 12 bad cases and max_tool_steps=5 -> MUST clamp to 8 cases and <= 2 tool steps
        cases = [
            _make_bad_case(
                f"s-{i}",
                "In the PostgreSQL Primary Failover SOP, what is Step 5 rollback?",
                FailureCategory.CHUNK_SPLIT if i % 2 == 0 else FailureCategory.TERM_MISS,
                ["doc_09_db_failover_sop" if i % 2 == 0 else "doc_01_gateway_errors"],
            )
            for i in range(12)
        ]
        proposal = run_retrieval_specialist(
            round_num=1,
            current_config=baseline_cfg,
            bad_cases=cases,
            pipeline=pipeline,
            store=store,
            max_tool_steps=5,
        )
        assert proposal.skipped is False
        assert proposal.inspected_sample_count == 8
        assert 1 <= proposal.tool_steps_used <= 2
        assert len(proposal.tool_calls) <= 2
        assert all(tc.tool_name in RETRIEVAL_TOOL_NAMES for tc in proposal.tool_calls)
        assert set(proposal.proposed_changes.keys()).issubset(OWNED_RETRIEVAL_PARAMS)
    finally:
        store.close()


def test_grounding_specialist_bounded_steps_and_empty_domain_skip(tmp_path: Path) -> None:
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_grd", clients=clients)
    try:
        pipeline = RAGPipeline(index_store=store, clients=clients)
        baseline_cfg = RAGConfig.from_yaml(Path("configs/baseline.yaml")).normalized_dict()

        # Empty failure domain -> specialist auto-skips with 0 tool calls
        skipped_ret = run_retrieval_specialist(
            round_num=1,
            current_config=baseline_cfg,
            bad_cases=[],
            pipeline=pipeline,
            store=store,
        )
        assert skipped_ret.skipped is True
        assert skipped_ret.tool_steps_used == 0
        assert skipped_ret.proposed_changes == {}

        skipped_grd = run_grounding_specialist(
            round_num=1,
            current_config=baseline_cfg,
            bad_cases=[],
            pipeline=pipeline,
        )
        assert skipped_grd.skipped is True
        assert skipped_grd.tool_steps_used == 0
        assert skipped_grd.proposed_changes == {}

        # Active grounding bad cases -> runs <= 2 grounding-only tools and proposes grounding params
        grd_cases = [
            _make_bad_case(
                "u-1",
                "Which catering vendor supplies lunches at Singapore office?",
                FailureCategory.HALLUCINATION_OR_ABSTAIN_FAIL,
                [],
                is_unanswerable=True,
            ),
            _make_bad_case(
                "d-1",
                "What is the default limit for API Gateway Rate Limiting v3?",
                FailureCategory.RANKING_NOISE,
                ["doc_18_ratelimit_v3_sliding"],
            ),
        ]
        proposal = run_grounding_specialist(
            round_num=1,
            current_config=baseline_cfg,
            bad_cases=grd_cases,
            pipeline=pipeline,
            max_tool_steps=4,
        )
        assert proposal.skipped is False
        assert 1 <= proposal.tool_steps_used <= 2
        assert all(tc.tool_name in GROUNDING_TOOL_NAMES for tc in proposal.tool_calls)
        assert set(proposal.proposed_changes.keys()).issubset(OWNED_GROUNDING_PARAMS)
        assert "rerank_threshold" in proposal.proposed_changes
    finally:
        store.close()


def test_budget_arbitrator_resolves_conflicts_and_deduplicates_history() -> None:
    baseline_cfg = RAGConfig.from_yaml(Path("configs/baseline.yaml"))
    baseline_metrics = EvalMetrics(
        recall_at_k=0.85,
        mrr=0.80,
        faithfulness=0.68,
        abstain_accuracy=0.50,
        p95_latency_ms=92.0,
        avg_total_tokens=560.0,
        composite_score=0.72,
        sample_count=30,
    )

    # Aggressive proposals that together exceed latency & token guardrails
    ret_prop = SpecialistProposal(
        specialist="retrieval_specialist",
        round_num=1,
        proposed_changes={
            "index_profile": "chunk_1024",
            "bm25_weight": 0.55,
            "vector_weight": 0.45,
            "recall_top_k": 18,
            "enable_query_rewrite": True,
        },
        expected_latency_delta_ms=110.0,
        rationale="Expand recall and enable rewrite.",
        confidence=0.85,
    )
    grd_prop = SpecialistProposal(
        specialist="grounding_specialist",
        round_num=1,
        proposed_changes={
            "rerank_top_k": 4,
            "rerank_threshold": 0.40,
            "max_context_tokens": 2200,
        },
        expected_token_delta=350.0,
        rationale="Raise threshold and widen context window.",
        confidence=0.90,
    )

    arb1 = arbitrate_proposals(
        round_num=1,
        current_best=baseline_cfg,
        baseline_metrics=baseline_metrics,
        retrieval_proposal=ret_prop,
        grounding_proposal=grd_prop,
        tested_fingerprints={baseline_cfg.fingerprint()},
    )
    assert len(arb1.conflicts) >= 1
    assert any(c.conflict_type == "LATENCY_BUDGET_CONFLICT" for c in arb1.conflicts)
    assert 2 <= len(arb1.candidates) <= 3

    fps_round1 = {c.config.fingerprint() for c in arb1.candidates}
    assert len(fps_round1) == len(arb1.candidates)
    assert baseline_cfg.fingerprint() not in fps_round1

    # Round 2 with round 1 configs in tested_fingerprints -> MUST deduplicate and never repeat!
    tested_history = {baseline_cfg.fingerprint()} | fps_round1
    arb2 = arbitrate_proposals(
        round_num=2,
        current_best=baseline_cfg,
        baseline_metrics=baseline_metrics,
        retrieval_proposal=ret_prop,
        grounding_proposal=grd_prop,
        tested_fingerprints=tested_history,
    )
    assert arb2.deduplicated_count >= 1
    assert len(arb2.candidates) >= 2
    for cand in arb2.candidates:
        assert cand.config.fingerprint() not in tested_history


def test_real_llm_reasoning_enforces_ownership_bounds_and_graceful_fallback(
    tmp_path: Path,
) -> None:
    class FakeLLMClients(ModelClients):
        def __init__(self, payload: dict[str, object] | Exception) -> None:
            super().__init__(mock_mode=False)
            self._payload = payload
            self.calls = 0

        def structured_chat(self, system_prompt: str, user_prompt: str) -> dict[str, object]:
            self.calls += 1
            if isinstance(self._payload, Exception):
                raise self._payload
            return self._payload

    mock_clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_llm", clients=mock_clients)
    try:
        pipeline = RAGPipeline(index_store=store, clients=mock_clients)
        baseline_cfg = RAGConfig.from_yaml(Path("configs/baseline.yaml"))

        # 1. Retrieval Specialist in LLM mode: strips disallowed grounding params & clamps bounds
        ret_llm = FakeLLMClients(
            {
                "proposed_changes": {
                    "index_profile": "chunk_1024",
                    "bm25_weight": 0.62,
                    "recall_top_k": 99,  # out of bounds -> must clamp to 30
                    "rerank_threshold": 0.99,  # disallowed grounding key -> must strip!
                },
                "rationale": "LLM diagnosed chunk splitting and exact-code miss.",
                "confidence": 0.91,
            }
        )
        ret_prop = run_retrieval_specialist(
            round_num=1,
            current_config=baseline_cfg.normalized_dict(),
            bad_cases=[
                _make_bad_case(
                    "s-1",
                    "What is Step 5 rollback in PostgreSQL Primary Failover SOP?",
                    FailureCategory.CHUNK_SPLIT,
                    ["doc_09_db_failover_sop"],
                )
            ],
            pipeline=pipeline,
            store=store,
            clients=ret_llm,
        )
        assert ret_llm.calls == 1
        assert ret_prop.reasoning_mode == "llm"
        assert "rerank_threshold" not in ret_prop.proposed_changes
        assert ret_prop.proposed_changes["recall_top_k"] == 30
        assert ret_prop.proposed_changes["vector_weight"] == 0.38

        # 2. Grounding Specialist in LLM mode: strips retrieval keys
        grd_llm = FakeLLMClients(
            {
                "proposed_changes": {
                    "rerank_threshold": 0.41,
                    "rerank_top_k": 3,
                    "bm25_weight": 0.9,  # disallowed retrieval key -> must strip!
                },
                "rationale": "LLM tightened rerank cutoff to block unanswerable noise.",
                "confidence": 0.89,
            }
        )
        grd_prop = run_grounding_specialist(
            round_num=1,
            current_config=baseline_cfg.normalized_dict(),
            bad_cases=[
                _make_bad_case(
                    "u-1",
                    "Which catering vendor supplies lunches at Singapore office?",
                    FailureCategory.HALLUCINATION_OR_ABSTAIN_FAIL,
                    [],
                    is_unanswerable=True,
                )
            ],
            pipeline=pipeline,
            clients=grd_llm,
        )
        assert grd_llm.calls == 1
        assert grd_prop.reasoning_mode == "llm"
        assert "bm25_weight" not in grd_prop.proposed_changes
        assert grd_prop.proposed_changes["rerank_threshold"] == 0.41

        # 3. Budget Arbitrator in LLM mode: sanitizes + deduplicates LLM candidates
        arb_llm = FakeLLMClients(
            {
                "conflicts": [
                    {
                        "conflict_type": "LLM_COST_TRADEOFF",
                        "description": "High recall_top_k=30 risks latency cap.",
                        "resolution_strategy": "Cap recall_top_k to 12 in balanced plan.",
                        "compromise_params": {"recall_top_k": 12},
                    }
                ],
                "candidates": [
                    {
                        "label": "LLM-Balanced",
                        "strategy": "llm_pareto",
                        "expected_tradeoff": "Balanced recall and strict grounding.",
                        "config": {
                            "index_profile": "chunk_1024",
                            "bm25_weight": 0.58,
                            "vector_weight": 0.42,
                            "recall_top_k": 12,
                            "rerank_top_k": 3,
                            "rerank_threshold": 0.41,
                            "enable_query_rewrite": False,
                            "max_context_tokens": 1500,
                        },
                    }
                ],
            }
        )
        base_metrics = EvalMetrics(
            recall_at_k=0.85,
            mrr=0.80,
            faithfulness=0.68,
            abstain_accuracy=0.50,
            p95_latency_ms=92.0,
            avg_total_tokens=560.0,
            composite_score=0.72,
            sample_count=30,
        )
        arb = arbitrate_proposals(
            round_num=1,
            current_best=baseline_cfg,
            baseline_metrics=base_metrics,
            retrieval_proposal=ret_prop,
            grounding_proposal=grd_prop,
            tested_fingerprints={baseline_cfg.fingerprint()},
            clients=arb_llm,
        )
        assert arb.reasoning_mode == "llm"
        assert arb.candidates[0].label == "LLM-Balanced"
        assert len(arb.candidates) == 3

        # 4. Graceful fallback when LLM API fails
        failing_llm = FakeLLMClients(RuntimeError("upstream timeout"))
        fallback_prop = run_retrieval_specialist(
            round_num=1,
            current_config=baseline_cfg.normalized_dict(),
            bad_cases=[
                _make_bad_case(
                    "s-2",
                    "What causes ERR_GW_4291?",
                    FailureCategory.TERM_MISS,
                    ["doc_01_gateway_errors"],
                )
            ],
            pipeline=pipeline,
            store=store,
            clients=failing_llm,
        )
        assert fallback_prop.reasoning_mode == "llm_fallback"
        assert set(fallback_prop.proposed_changes.keys()).issubset(OWNED_RETRIEVAL_PARAMS)
    finally:
        store.close()
