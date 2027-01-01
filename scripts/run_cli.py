"""CLI runner for the Enterprise RAG AutoTuner LangGraph workflow with HITL approval."""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from langgraph.types import Command  # noqa: E402

from src.graph.workflow import (  # noqa: E402
    build_autotuner_workflow,
    build_initial_state,
    create_sqlite_checkpointer,
)
from src.rag_engine.clients import is_mock_mode  # noqa: E402
from src.rag_engine.usage import UsageTracker, usage_scope  # noqa: E402
from src.schemas.config import RAGConfig  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Enterprise RAG AutoTuner multi-agent workflow."
    )
    parser.add_argument("--thread-id", default=f"cli-{uuid.uuid4().hex[:8]}")
    parser.add_argument("--baseline", default="configs/baseline.yaml")
    parser.add_argument("--dev-set", default="data/eval_sets/dev.jsonl")
    parser.add_argument("--holdout-set", default="data/eval_sets/holdout.jsonl")
    parser.add_argument(
        "--holdout-mode",
        choices=["user_provided", "llm_corpus", "llm_adversarial"],
        default="user_provided",
    )
    parser.add_argument("--output", default="configs/tuned.yaml")
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--checkpoint-db", default="data/checkpoints.sqlite")
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--max-budget-usd", type=float, default=None)
    parser.add_argument("--max-total-tokens", type=int, default=None)
    parser.add_argument("--auto-approve", action="store_true")
    parser.add_argument("--reject", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    baseline_cfg = RAGConfig.from_yaml(Path(args.baseline))
    checkpointer = create_sqlite_checkpointer(Path(args.checkpoint_db))
    workflow = build_autotuner_workflow(checkpointer=checkpointer)

    initial_state = build_initial_state(
        thread_id=args.thread_id,
        baseline_config=baseline_cfg,
        dev_dataset_path=args.dev_set,
        holdout_dataset_path=args.holdout_set,
        holdout_mode=args.holdout_mode,
        output_config_path=args.output,
        report_dir=args.report_dir,
        max_rounds=args.max_rounds,
    )
    config = {"configurable": {"thread_id": args.thread_id}}

    print(f"[RAG AutoTuner] Starting run thread_id={args.thread_id} (max_rounds={args.max_rounds})")
    tracker = UsageTracker(
        mock_mode=is_mock_mode(),
        max_budget_usd=args.max_budget_usd,
        max_total_tokens=args.max_total_tokens,
    )
    with usage_scope(tracker):
        workflow.invoke(initial_state, config=config)

    usage = tracker.summary()
    snapshot = workflow.get_state(config)
    values = snapshot.values
    print(f"[RAG AutoTuner] Paused at HITL approval. Stop reason: {values.get('stop_reason')}")
    print(
        f"[RAG AutoTuner] API calls={usage.total_calls}, tokens={usage.total_tokens} "
        f"(est=${usage.estimated_cost_usd:.4f} / ¥{usage.estimated_cost_cny:.3f}, "
        f"actual=${usage.actual_cost_usd:.4f})"
    )
    print(f"[RAG AutoTuner] Report MD:   {values.get('report_md_path')}")
    print(f"[RAG AutoTuner] Report JSON: {values.get('report_json_path')}")

    if args.auto_approve:
        approved = True
        reviewer = "cli-auto-approve"
    elif args.reject:
        approved = False
        reviewer = "cli-reject"
    else:
        answer = input("Approve and publish tuned config? [y/N]: ").strip().lower()
        approved = answer in {"y", "yes"}
        reviewer = "cli-interactive"

    final_state = workflow.invoke(
        Command(resume={"approved": approved, "reviewer": reviewer}),
        config=config,
    )
    print(f"[RAG AutoTuner] Approval decision: {'APPROVED' if approved else 'REJECTED'}")
    if final_state.get("published_config_path"):
        print(f"[RAG AutoTuner] Published config: {final_state['published_config_path']}")
    else:
        print("[RAG AutoTuner] Config not published (rolled back to baseline).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
