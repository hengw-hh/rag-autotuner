"""Outer state-machine nodes: baseline, triage, specialists, arbitrator, experiments, HITL."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langgraph.types import Send, interrupt

from src.evaluator.holdout_generator import (
    compute_holdout_fingerprint,
    generate_adversarial_holdout,
    generate_corpus_holdout,
    load_markdown_corpus,
)
from src.evaluator.metrics import aggregate_metrics
from src.evaluator.runner import EvaluationRunner, load_eval_samples
from src.graph.arbitrator import arbitrate_proposals
from src.graph.subgraphs.grounding_specialist import (
    MAX_SPECIALIST_BAD_CASES,
    run_grounding_specialist,
)
from src.graph.subgraphs.retrieval_specialist import run_retrieval_specialist
from src.rag_engine.usage import BudgetExceededException, get_active_tracker
from src.reporter.generator import build_comparison_report, write_report_files
from src.schemas.config import RAGConfig
from src.schemas.eval import EvalMetrics, FailureCategory, SampleEvalResult
from src.schemas.multi_agent import BadCaseSummary, SpecialistProposal
from src.schemas.report import (
    ArbitrationTraceEntry,
    ComparisonReport,
    HoldoutProvenance,
    RoundSummary,
    SpecialistTraceEntry,
)

RETRIEVAL_DOMAIN_FAILURES = {FailureCategory.TERM_MISS, FailureCategory.CHUNK_SPLIT}
GROUNDING_DOMAIN_FAILURES = {
    FailureCategory.RANKING_NOISE,
    FailureCategory.HALLUCINATION_OR_ABSTAIN_FAIL,
}
HARD_MAX_ROUNDS = 3


def _to_bad_case_summary(sample: SampleEvalResult) -> dict[str, Any]:
    """Compress SampleEvalResult into a compact BadCaseSummary dict for private SpecialistState."""
    assert sample.failure_category is not None
    top_chunks_preview = [
        {
            "chunk_id": c.chunk_id,
            "doc_id": c.doc_id,
            "rerank_score": c.rerank_score,
            "bm25_score": c.bm25_score,
            "vector_score": c.vector_score,
            "preview": c.content[:220],
        }
        for c in sample.retrieved_chunks[:3]
    ]
    summary = BadCaseSummary(
        sample_id=sample.sample_id,
        query=sample.query,
        category=sample.category,
        is_unanswerable=sample.is_unanswerable,
        expected_doc_ids=list(sample.expected_doc_ids),
        retrieved_doc_ids=list(sample.retrieved_doc_ids),
        answer_preview=sample.answer[:280],
        recall_at_k=sample.recall_at_k,
        mrr=sample.mrr,
        faithfulness=sample.faithfulness,
        abstained=sample.abstained,
        sample_score=sample.sample_score,
        failure_category=sample.failure_category,
        top_chunks_preview=top_chunks_preview,
    )
    return summary.model_dump(mode="json")


def _summarize_failure_breakdown(samples: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for s in samples:
        cat = s.get("failure_category")
        if cat:
            key = str(cat)
            counts[key] = counts.get(key, 0) + 1
    return counts


def make_workflow_nodes(runner: EvaluationRunner | None = None) -> dict[str, Any]:
    """Build node callables bound to a shared EvaluationRunner."""
    eval_runner = runner or EvaluationRunner()

    def eval_baseline(state: dict[str, Any]) -> dict[str, Any]:
        dev_samples = load_eval_samples(state["dev_dataset_path"])
        baseline_cfg = RAGConfig.model_validate(state["baseline_config"])
        result = eval_runner.evaluate(dev_samples, baseline_cfg, baseline_metrics=None)

        metrics_dict = result.metrics.model_dump(mode="json")
        samples_list = [s.model_dump(mode="json") for s in result.samples]
        baseline_history_entry = {
            "round_num": 0,
            "label": "Baseline",
            "config": baseline_cfg.normalized_dict(),
            "composite_score": result.metrics.composite_score,
            "recall_at_k": result.metrics.recall_at_k,
            "mrr": result.metrics.mrr,
            "ndcg_at_k": result.metrics.ndcg_at_k,
            "faithfulness": result.metrics.faithfulness,
            "abstain_accuracy": result.metrics.abstain_accuracy,
            "p95_latency_ms": result.metrics.p95_latency_ms,
            "avg_total_tokens": result.metrics.avg_total_tokens,
            "guardrail_violated": result.metrics.guardrail_violated,
            "failure_breakdown": _summarize_failure_breakdown(samples_list),
        }
        return {
            "current_round": 0,
            "no_improve_streak": 0,
            "stop_reason": "",
            "baseline_config": baseline_cfg.normalized_dict(),
            "baseline_dev_metrics": metrics_dict,
            "baseline_dev_samples": samples_list,
            "best_config": baseline_cfg.normalized_dict(),
            "best_dev_metrics": metrics_dict,
            "best_dev_samples": samples_list,
            "tested_fingerprints": [baseline_cfg.fingerprint()],
            "round_summaries": [],
            "experiment_history": [baseline_history_entry],
            "round_experiments": [{"__reset__": True}],
        }

    def triage_bad_cases(state: dict[str, Any]) -> dict[str, Any]:
        """Deterministically partition Dev bad cases into Retrieval vs Grounding (<=8 each)."""
        next_round = int(state.get("current_round", 0)) + 1
        samples = [SampleEvalResult.model_validate(s) for s in state["best_dev_samples"]]

        retrieval_bad = sorted(
            [s for s in samples if s.failure_category in RETRIEVAL_DOMAIN_FAILURES],
            key=lambda s: (s.sample_score, s.sample_id),
        )[:MAX_SPECIALIST_BAD_CASES]

        grounding_bad = sorted(
            [s for s in samples if s.failure_category in GROUNDING_DOMAIN_FAILURES],
            key=lambda s: (s.sample_score, s.sample_id),
        )[:MAX_SPECIALIST_BAD_CASES]

        return {
            "current_round": next_round,
            "triaged_retrieval_cases": [_to_bad_case_summary(s) for s in retrieval_bad],
            "triaged_grounding_cases": [_to_bad_case_summary(s) for s in grounding_bad],
            "retrieval_proposal": None,
            "grounding_proposal": None,
            "arbitration_result": None,
            "candidate_configs": [],
            "round_experiments": [{"__reset__": True}],
        }

    def retrieval_specialist_node(state: dict[str, Any]) -> dict[str, Any]:
        """Invoke Retrieval Specialist subgraph with strictly isolated private SpecialistState."""
        try:
            proposal = run_retrieval_specialist(
                round_num=int(state["current_round"]),
                current_config=dict(state["best_config"]),
                bad_cases=list(state.get("triaged_retrieval_cases", []))[
                    :MAX_SPECIALIST_BAD_CASES
                ],
                pipeline=eval_runner.pipeline,
                store=eval_runner.pipeline.index_store,
            )
        except BudgetExceededException as exc:
            proposal = SpecialistProposal(
                specialist="retrieval_specialist",
                round_num=int(state["current_round"]),
                skipped=True,
                skip_reason=f"Budget circuit breaker tripped: {exc.reason}",
                rationale="Skipped due to real-time budget cap.",
                confidence=1.0,
            )
        trace = SpecialistTraceEntry(
            round_num=proposal.round_num,
            specialist=proposal.specialist,
            skipped=proposal.skipped,
            skip_reason=proposal.skip_reason,
            reasoning_mode=proposal.reasoning_mode,
            tool_steps_used=proposal.tool_steps_used,
            tool_calls=[tc.model_dump(mode="json") for tc in proposal.tool_calls],
            proposed_changes=dict(proposal.proposed_changes),
            rationale=proposal.rationale,
            confidence=proposal.confidence,
        )
        return {
            "retrieval_proposal": proposal.model_dump(mode="json"),
            "specialist_traces": [trace.model_dump(mode="json")],
        }

    def grounding_specialist_node(state: dict[str, Any]) -> dict[str, Any]:
        """Invoke Grounding Specialist subgraph with strictly isolated private SpecialistState."""
        try:
            proposal = run_grounding_specialist(
                round_num=int(state["current_round"]),
                current_config=dict(state["best_config"]),
                bad_cases=list(state.get("triaged_grounding_cases", []))[
                    :MAX_SPECIALIST_BAD_CASES
                ],
                pipeline=eval_runner.pipeline,
            )
        except BudgetExceededException as exc:
            proposal = SpecialistProposal(
                specialist="grounding_specialist",
                round_num=int(state["current_round"]),
                skipped=True,
                skip_reason=f"Budget circuit breaker tripped: {exc.reason}",
                rationale="Skipped due to real-time budget cap.",
                confidence=1.0,
            )
        trace = SpecialistTraceEntry(
            round_num=proposal.round_num,
            specialist=proposal.specialist,
            skipped=proposal.skipped,
            skip_reason=proposal.skip_reason,
            reasoning_mode=proposal.reasoning_mode,
            tool_steps_used=proposal.tool_steps_used,
            tool_calls=[tc.model_dump(mode="json") for tc in proposal.tool_calls],
            proposed_changes=dict(proposal.proposed_changes),
            rationale=proposal.rationale,
            confidence=proposal.confidence,
        )
        return {
            "grounding_proposal": proposal.model_dump(mode="json"),
            "specialist_traces": [trace.model_dump(mode="json")],
        }

    def budget_arbitrator(state: dict[str, Any]) -> dict[str, Any]:
        """Synthesize deduplicated Pareto candidate configs under cost guardrails."""
        round_num = int(state["current_round"])
        tracker = get_active_tracker()
        if tracker is not None:
            budget_exceeded, budget_reason = tracker.check_budget()
            if budget_exceeded:
                trace = ArbitrationTraceEntry(
                    round_num=round_num,
                    reasoning_mode="deterministic_mock",
                    conflicts=[],
                    selected_candidates=[],
                    deduplicated_count=0,
                    summary=f"Round {round_num} skipped candidate fan-out: {budget_reason}.",
                )
                return {
                    "arbitration_result": trace.model_dump(mode="json"),
                    "candidate_configs": [],
                    "arbitration_traces": [trace.model_dump(mode="json")],
                }

        baseline_cfg = RAGConfig.model_validate(state["baseline_config"])
        current_best = RAGConfig.model_validate(state["best_config"])
        baseline_metrics = EvalMetrics.model_validate(state["baseline_dev_metrics"])
        retrieval_prop = (
            SpecialistProposal.model_validate(state["retrieval_proposal"])
            if state.get("retrieval_proposal")
            else None
        )
        grounding_prop = (
            SpecialistProposal.model_validate(state["grounding_proposal"])
            if state.get("grounding_proposal")
            else None
        )
        tested = set(state.get("tested_fingerprints", []))

        arb = arbitrate_proposals(
            round_num=round_num,
            current_best=current_best,
            baseline_metrics=baseline_metrics,
            retrieval_proposal=retrieval_prop,
            grounding_proposal=grounding_prop,
            tested_fingerprints=tested,
            clients=eval_runner.pipeline.clients,
            baseline_config=baseline_cfg,
            round_summaries=list(state.get("round_summaries", [])),
            tested_configs=list(state.get("experiment_history", [])),
        )
        trace = ArbitrationTraceEntry(
            round_num=arb.round_num,
            reasoning_mode=arb.reasoning_mode,
            conflicts=[c.model_dump(mode="json") for c in arb.conflicts],
            selected_candidates=[
                {
                    "label": cand.label,
                    "strategy": cand.strategy,
                    "config": cand.config.normalized_dict(),
                    "expected_tradeoff": cand.expected_tradeoff,
                }
                for cand in arb.candidates
            ],
            deduplicated_count=arb.deduplicated_count,
            summary=arb.summary,
        )
        candidates_payload = [
            {
                "label": cand.label,
                "strategy": cand.strategy,
                "config": cand.config.normalized_dict(),
                "expected_tradeoff": cand.expected_tradeoff,
            }
            for cand in arb.candidates
        ]
        return {
            "arbitration_result": arb.model_dump(mode="json"),
            "candidate_configs": candidates_payload,
            "arbitration_traces": [trace.model_dump(mode="json")],
        }

    def fanout_experiments(state: dict[str, Any]) -> list[Send] | str:
        """Dynamically fan out parallel experiment executions via LangGraph Send."""
        candidates = state.get("candidate_configs", [])
        if not candidates:
            return "decide_next"
        return [
            Send(
                "run_experiment",
                {
                    "candidate_label": cand["label"],
                    "candidate_strategy": cand["strategy"],
                    "candidate_config": cand["config"],
                    "dev_dataset_path": state["dev_dataset_path"],
                    "baseline_dev_metrics": state["baseline_dev_metrics"],
                },
            )
            for cand in candidates
        ]

    def run_experiment(payload: dict[str, Any]) -> dict[str, Any]:
        """Evaluate a single candidate RAGConfig on Dev set (invoked in parallel via Send)."""
        dev_samples = load_eval_samples(payload["dev_dataset_path"])
        cfg = RAGConfig.model_validate(payload["candidate_config"])
        baseline_metrics = EvalMetrics.model_validate(payload["baseline_dev_metrics"])
        result = eval_runner.evaluate(dev_samples, cfg, baseline_metrics=baseline_metrics)
        return {
            "round_experiments": [
                {
                    "label": payload["candidate_label"],
                    "strategy": payload["candidate_strategy"],
                    "config": cfg.normalized_dict(),
                    "fingerprint": cfg.fingerprint(),
                    "metrics": result.metrics.model_dump(mode="json"),
                    "samples": [s.model_dump(mode="json") for s in result.samples],
                    "budget_aborted": result.budget_aborted,
                }
            ]
        }

    def decide_next(state: dict[str, Any]) -> dict[str, Any]:
        """Select winning candidate, update best config, and check circuit-breaker."""
        round_num = int(state["current_round"])
        max_rounds = min(HARD_MAX_ROUNDS, max(1, int(state.get("max_rounds", HARD_MAX_ROUNDS))))
        min_delta = float(state.get("min_delta", 0.005))

        prev_best_metrics = EvalMetrics.model_validate(state["best_dev_metrics"])
        prev_best_score = prev_best_metrics.composite_score
        best_config = dict(state["best_config"])
        best_metrics = dict(state["best_dev_metrics"])
        best_samples = list(state["best_dev_samples"])

        tested_fps = list(state.get("tested_fingerprints", []))
        history = list(state.get("experiment_history", []))
        experiments = list(state.get("round_experiments", []))
        complete_experiments = [e for e in experiments if not bool(e.get("budget_aborted", False))]

        for exp in experiments:
            fp = exp.get("fingerprint")
            if fp and fp not in tested_fps:
                tested_fps.append(fp)
            exp_metrics = exp.get("metrics") or {}
            history.append(
                {
                    "round_num": round_num,
                    "label": exp.get("label", ""),
                    "config": exp.get("config", {}),
                    "composite_score": exp_metrics.get("composite_score", 0.0),
                    "recall_at_k": exp_metrics.get("recall_at_k", 0.0),
                    "mrr": exp_metrics.get("mrr", 0.0),
                    "ndcg_at_k": exp_metrics.get("ndcg_at_k", 0.0),
                    "faithfulness": exp_metrics.get("faithfulness", 0.0),
                    "abstain_accuracy": exp_metrics.get("abstain_accuracy", 0.0),
                    "p95_latency_ms": exp_metrics.get("p95_latency_ms", 0.0),
                    "avg_total_tokens": exp_metrics.get("avg_total_tokens", 0.0),
                    "guardrail_violated": bool(exp_metrics.get("guardrail_violated", False)),
                    "budget_aborted": bool(exp.get("budget_aborted", False)),
                    "failure_breakdown": _summarize_failure_breakdown(exp.get("samples", [])),
                }
            )

        improved = False
        if complete_experiments:
            experiments_sorted = sorted(
                complete_experiments,
                key=lambda e: (
                    not bool(e["metrics"].get("guardrail_violated", False)),
                    float(e["metrics"]["composite_score"]),
                ),
                reverse=True,
            )
            winner = experiments_sorted[0]
            winner_score = float(winner["metrics"]["composite_score"])
            delta = winner_score - prev_best_score
            if delta >= min_delta and not bool(winner["metrics"].get("guardrail_violated", False)):
                improved = True
                best_config = winner["config"]
                best_metrics = winner["metrics"]
                best_samples = winner["samples"]

        no_improve_streak = 0 if improved else int(state.get("no_improve_streak", 0)) + 1

        remaining_failures = sum(1 for s in best_samples if s.get("failure_category") is not None)

        tracker = get_active_tracker()
        budget_exceeded, budget_reason = (
            tracker.check_budget() if tracker is not None else (False, "")
        )

        stop_reason = ""
        if budget_exceeded:
            stop_reason = (
                f"Budget circuit breaker triggered at round {round_num}: {budget_reason}."
            )
        elif round_num >= max_rounds:
            stop_reason = f"Reached max_rounds limit ({max_rounds})."
        elif no_improve_streak >= 1:
            stop_reason = (
                f"Early stopped at round {round_num}: score improvement delta < {min_delta:.3f}."
            )
        elif remaining_failures == 0 and float(best_metrics["composite_score"]) >= 0.98:
            stop_reason = f"Converged cleanly at round {round_num} with 0 remaining Dev failures."

        summary = RoundSummary(
            round_num=round_num,
            candidate_count=len(experiments),
            best_dev_score=float(best_metrics["composite_score"]),
            improved=improved,
            best_config=RAGConfig.model_validate(best_config),
        )
        summaries = list(state.get("round_summaries", []))
        summaries.append(summary.model_dump(mode="json"))

        return {
            "best_config": best_config,
            "best_dev_metrics": best_metrics,
            "best_dev_samples": best_samples,
            "tested_fingerprints": tested_fps,
            "experiment_history": history,
            "no_improve_streak": no_improve_streak,
            "stop_reason": stop_reason,
            "round_summaries": summaries,
        }

    def route_after_decide(state: dict[str, Any]) -> str:
        """Exit tuning loop to eval_holdout once stop_reason is set, else loop to triage."""
        if state.get("stop_reason"):
            return "eval_holdout"
        return "triage_bad_cases"

    def eval_holdout(state: dict[str, Any]) -> dict[str, Any]:
        """Final blind Holdout evaluation — the ONLY stage permitted to read/generate Holdout."""
        mode = str(state.get("holdout_mode", "user_provided"))
        report_dir = Path(state.get("report_dir", "reports"))
        snapshot_path = report_dir / f"{state['thread_id']}.holdout.jsonl"
        seed = (
            int(hashlib.sha256(str(state["thread_id"]).encode("utf-8")).hexdigest()[:8], 16)
            % (2**31)
        )

        if mode == "llm_corpus":
            corpus = load_markdown_corpus(eval_runner.pipeline.index_store.docs_dir)
            dev_samples = load_eval_samples(state["dev_dataset_path"])
            holdout_samples, provenance = generate_corpus_holdout(
                corpus,
                dev_queries={s.query for s in dev_samples},
                clients=eval_runner.pipeline.clients,
                target_count=12,
                seed=seed,
                snapshot_path=snapshot_path,
            )
        elif mode == "llm_adversarial":
            dev_samples = load_eval_samples(state["dev_dataset_path"])
            holdout_samples, provenance = generate_adversarial_holdout(
                dev_samples,
                clients=eval_runner.pipeline.clients,
                target_count=12,
                seed=seed,
                snapshot_path=snapshot_path,
            )
        else:
            holdout_samples = load_eval_samples(state["holdout_dataset_path"])
            provenance = HoldoutProvenance(
                mode="user_provided",
                examiner_model="manual_dataset",
                sample_count=len(holdout_samples),
                unanswerable_count=sum(1 for s in holdout_samples if s.is_unanswerable),
                fingerprint=compute_holdout_fingerprint([s.query for s in holdout_samples]),
                generated_at=datetime.now(UTC).isoformat(),
                snapshot_path=str(state["holdout_dataset_path"]),
                notes="Loaded static user-provided Holdout dataset.",
            )

        baseline_cfg = RAGConfig.model_validate(state["baseline_config"])
        best_cfg = RAGConfig.model_validate(state["best_config"])

        try:
            baseline_res = eval_runner.evaluate(
                holdout_samples, baseline_cfg, baseline_metrics=None
            )
            best_res = eval_runner.evaluate(
                holdout_samples,
                best_cfg,
                baseline_metrics=baseline_res.metrics,
            )
            base_m = baseline_res.metrics
            best_m = best_res.metrics
            base_samples_out = [s.model_dump(mode="json") for s in baseline_res.samples]
            best_samples_out = [s.model_dump(mode="json") for s in best_res.samples]
        except BudgetExceededException:
            empty_m = aggregate_metrics([])
            base_m = empty_m
            best_m = empty_m
            base_samples_out = []
            best_samples_out = []

        return {
            "baseline_holdout_metrics": base_m.model_dump(mode="json"),
            "best_holdout_metrics": best_m.model_dump(mode="json"),
            "baseline_holdout_samples": base_samples_out,
            "best_holdout_samples": best_samples_out,
            "holdout_provenance": provenance.model_dump(mode="json"),
        }

    def generate_report(state: dict[str, Any]) -> dict[str, Any]:
        """Generate JSON & Markdown comparison reports including multi-agent audit trace."""
        tracker = get_active_tracker()
        usage_dict = tracker.summary().model_dump(mode="json") if tracker is not None else None
        raw_prov = state.get("holdout_provenance")
        provenance = HoldoutProvenance.model_validate(raw_prov) if raw_prov else None
        round_sums = [
            RoundSummary.model_validate(r) for r in state.get("round_summaries", [])
        ]
        num_candidates = max(
            1,
            sum(r.candidate_count for r in round_sums)
            or max(1, len(state.get("tested_fingerprints", [])) - 1),
        )
        base_holdout_samples = [
            SampleEvalResult.model_validate(s)
            for s in state.get("baseline_holdout_samples", [])
        ]
        best_holdout_samples = [
            SampleEvalResult.model_validate(s)
            for s in state.get("best_holdout_samples", [])
        ]
        report = build_comparison_report(
            thread_id=state["thread_id"],
            baseline_config=RAGConfig.model_validate(state["baseline_config"]),
            best_config=RAGConfig.model_validate(state["best_config"]),
            baseline_dev_metrics=EvalMetrics.model_validate(state["baseline_dev_metrics"]),
            best_dev_metrics=EvalMetrics.model_validate(state["best_dev_metrics"]),
            baseline_holdout_metrics=EvalMetrics.model_validate(state["baseline_holdout_metrics"]),
            best_holdout_metrics=EvalMetrics.model_validate(state["best_holdout_metrics"]),
            baseline_dev_samples=[
                SampleEvalResult.model_validate(s) for s in state["baseline_dev_samples"]
            ],
            best_dev_samples=[
                SampleEvalResult.model_validate(s) for s in state["best_dev_samples"]
            ],
            round_summaries=round_sums,
            specialist_traces=[
                SpecialistTraceEntry.model_validate(t) for t in state.get("specialist_traces", [])
            ],
            arbitration_traces=[
                ArbitrationTraceEntry.model_validate(a) for a in state.get("arbitration_traces", [])
            ],
            stop_reason=str(state.get("stop_reason", "")),
            approval_status="pending",
            usage_summary=usage_dict,
            holdout_provenance=provenance,
            baseline_holdout_samples=base_holdout_samples or None,
            best_holdout_samples=best_holdout_samples or None,
            num_candidates=num_candidates,
        )
        json_path, md_path = write_report_files(report, Path(state.get("report_dir", "reports")))
        return {
            "report_json_path": str(json_path),
            "report_md_path": str(md_path),
            "report_data": report.model_dump(mode="json"),
        }

    def human_approval(state: dict[str, Any]) -> dict[str, Any]:
        """Suspend workflow via LangGraph interrupt() for human-in-the-loop config approval."""
        payload = {
            "thread_id": state["thread_id"],
            "message": "Review Dev/Holdout comparison report and approve or reject tuned config.",
            "baseline_config": state["baseline_config"],
            "best_config": state["best_config"],
            "best_dev_metrics": state["best_dev_metrics"],
            "best_holdout_metrics": state["best_holdout_metrics"],
            "report_md_path": state.get("report_md_path"),
            "report_json_path": state.get("report_json_path"),
        }
        decision = interrupt(payload)
        if not isinstance(decision, dict):
            decision = {"approved": bool(decision)}
        return {"approval_decision": decision}

    def publish_config(state: dict[str, Any]) -> dict[str, Any]:
        """Publish configs/tuned.yaml upon approval or record rejection rollback."""
        decision = state.get("approval_decision") or {}
        approved = bool(decision.get("approved", False))
        published_path: str | None = None

        if approved:
            best_cfg = RAGConfig.model_validate(state["best_config"])
            out_path = Path(state.get("output_config_path", "configs/tuned.yaml"))
            best_cfg.to_yaml(out_path)
            published_path = str(out_path)

        status = "approved" if approved else "rejected"
        report_data = state.get("report_data")
        if report_data:
            updated_report = ComparisonReport.model_validate(report_data).model_copy(
                update={"approval_status": status}
            )
            write_report_files(updated_report, Path(state.get("report_dir", "reports")))
            report_data = updated_report.model_dump(mode="json")

        return {
            "published_config_path": published_path,
            "report_data": report_data,
        }

    return {
        "eval_baseline": eval_baseline,
        "triage_bad_cases": triage_bad_cases,
        "retrieval_specialist": retrieval_specialist_node,
        "grounding_specialist": grounding_specialist_node,
        "budget_arbitrator": budget_arbitrator,
        "fanout_experiments": fanout_experiments,
        "run_experiment": run_experiment,
        "decide_next": decide_next,
        "route_after_decide": route_after_decide,
        "eval_holdout": eval_holdout,
        "generate_report": generate_report,
        "human_approval": human_approval,
        "publish_config": publish_config,
    }
