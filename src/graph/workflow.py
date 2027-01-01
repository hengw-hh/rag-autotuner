"""Compiled LangGraph multi-agent auto-tuning workflow with SqliteSaver checkpointing."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from src.evaluator.runner import EvaluationRunner
from src.graph.nodes import HARD_MAX_ROUNDS, make_workflow_nodes
from src.graph.state import AutoTunerState
from src.schemas.config import RAGConfig
from src.schemas.report import HoldoutMode

DEFAULT_CHECKPOINT_DB = Path(os.getenv("CHECKPOINT_DB_PATH", "data/checkpoints.sqlite"))


def create_sqlite_checkpointer(db_path: str | Path = DEFAULT_CHECKPOINT_DB) -> SqliteSaver:
    """Create a thread-safe SqliteSaver checkpointer for resumable HITL workflows."""
    path = Path(db_path)
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.execute("PRAGMA busy_timeout = 5000")
    if str(path) != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL")
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


def create_postgres_checkpointer(conn_string: str) -> Any:
    """Factory hook reserved for PostgresSaver in multi-instance production deployments."""
    try:
        from langgraph.checkpoint.postgres import PostgresSaver  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "langgraph-checkpoint-postgres is not installed; install it for PostgresSaver."
        ) from exc
    saver = PostgresSaver.from_conn_string(conn_string)
    return saver


def build_autotuner_workflow(
    runner: EvaluationRunner | None = None,
    checkpointer: Any | None = None,
) -> Any:
    """Compile the full multi-agent RAG auto-tuning StateGraph."""
    nodes = make_workflow_nodes(runner=runner)

    graph = StateGraph(AutoTunerState)
    graph.add_node("eval_baseline", nodes["eval_baseline"])
    graph.add_node("triage_bad_cases", nodes["triage_bad_cases"])
    graph.add_node("retrieval_specialist", nodes["retrieval_specialist"])
    graph.add_node("grounding_specialist", nodes["grounding_specialist"])
    graph.add_node("budget_arbitrator", nodes["budget_arbitrator"])
    graph.add_node("run_experiment", nodes["run_experiment"])
    graph.add_node("decide_next", nodes["decide_next"])
    graph.add_node("eval_holdout", nodes["eval_holdout"])
    graph.add_node("generate_report", nodes["generate_report"])
    graph.add_node("human_approval", nodes["human_approval"])
    graph.add_node("publish_config", nodes["publish_config"])

    # Outer pipeline topology
    graph.add_edge(START, "eval_baseline")
    graph.add_edge("eval_baseline", "triage_bad_cases")

    # Parallel fan-out from triage to domain specialists
    graph.add_edge("triage_bad_cases", "retrieval_specialist")
    graph.add_edge("triage_bad_cases", "grounding_specialist")

    # Parallel fan-in into Budget Arbitrator
    graph.add_edge("retrieval_specialist", "budget_arbitrator")
    graph.add_edge("grounding_specialist", "budget_arbitrator")

    # Dynamic parallel Send fan-out for Pareto candidates
    graph.add_conditional_edges(
        "budget_arbitrator",
        nodes["fanout_experiments"],
        ["run_experiment", "decide_next"],
    )
    graph.add_edge("run_experiment", "decide_next")

    # Bounded loop decision -> either next round or blind Holdout evaluation
    graph.add_conditional_edges(
        "decide_next",
        nodes["route_after_decide"],
        {"triage_bad_cases": "triage_bad_cases", "eval_holdout": "eval_holdout"},
    )

    # Final blind evaluation -> report -> HITL approval interrupt -> publish/reject
    graph.add_edge("eval_holdout", "generate_report")
    graph.add_edge("generate_report", "human_approval")
    graph.add_edge("human_approval", "publish_config")
    graph.add_edge("publish_config", END)

    resolved_cp = checkpointer if checkpointer is not None else create_sqlite_checkpointer()
    return graph.compile(checkpointer=resolved_cp)


def build_initial_state(
    thread_id: str,
    baseline_config: RAGConfig | None = None,
    dev_dataset_path: str | Path = "data/eval_sets/dev.jsonl",
    holdout_dataset_path: str | Path = "data/eval_sets/holdout.jsonl",
    output_config_path: str | Path = "configs/tuned.yaml",
    report_dir: str | Path = "reports",
    max_rounds: int = HARD_MAX_ROUNDS,
    min_delta: float = 0.005,
    holdout_mode: HoldoutMode = "user_provided",
) -> AutoTunerState:
    """Construct validated initial AutoTunerState for a workflow run."""
    cfg = baseline_config or RAGConfig.from_yaml(Path("configs/baseline.yaml"))
    return AutoTunerState(
        thread_id=thread_id,
        dev_dataset_path=str(dev_dataset_path),
        holdout_dataset_path=str(holdout_dataset_path),
        holdout_mode=holdout_mode,
        output_config_path=str(output_config_path),
        report_dir=str(report_dir),
        max_rounds=min(HARD_MAX_ROUNDS, max(1, max_rounds)),
        min_delta=min_delta,
        baseline_config=cfg.normalized_dict(),
        specialist_traces=[],
        arbitration_traces=[],
        round_experiments=[],
    )
