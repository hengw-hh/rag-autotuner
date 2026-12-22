"""Milestone 5 workflow tests: parallel subgraphs, Send fan-out, max_rounds, Holdout, HITL."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph.types import Command

import src.graph.nodes as graph_nodes
from src.evaluator.runner import EvaluationRunner
from src.graph.workflow import (
    build_autotuner_workflow,
    build_initial_state,
    create_sqlite_checkpointer,
)
from src.rag_engine.clients import ModelClients
from src.rag_engine.indexer import DualIndexStore
from src.rag_engine.pipeline import RAGPipeline
from src.schemas.config import RAGConfig


def test_full_workflow_hitl_approve_holdout_isolation_and_report(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_wf", clients=clients)
    try:
        pipeline = RAGPipeline(index_store=store, clients=clients)
        runner = EvaluationRunner(pipeline=pipeline)

        # Track exact sequence of dataset reads to prove Holdout is NEVER touched during tuning
        dataset_reads: list[str] = []
        original_loader = graph_nodes.load_eval_samples

        def spy_load_eval_samples(path: str | Path) -> list[Any]:
            dataset_reads.append(Path(path).name)
            return original_loader(path)

        monkeypatch.setattr(graph_nodes, "load_eval_samples", spy_load_eval_samples)

        cp = create_sqlite_checkpointer(tmp_path / "checkpoints.sqlite")
        workflow = build_autotuner_workflow(runner=runner, checkpointer=cp)

        out_cfg = tmp_path / "tuned.yaml"
        report_dir = tmp_path / "reports"
        thread_id = "test-approve-001"
        config = {"configurable": {"thread_id": thread_id}}

        init_state = build_initial_state(
            thread_id=thread_id,
            baseline_config=RAGConfig.from_yaml(Path("configs/baseline.yaml")),
            output_config_path=out_cfg,
            report_dir=report_dir,
            max_rounds=3,
        )

        # Phase 1: run until HITL interrupt()
        workflow.invoke(init_state, config=config)
        snapshot = workflow.get_state(config)
        assert "human_approval" in snapshot.next
        assert not out_cfg.exists(), "Tuned config must NOT be written before human approval"

        values = snapshot.values
        assert 1 <= int(values["current_round"]) <= 3
        dev_best = values["best_dev_metrics"]["composite_score"]
        dev_base = values["baseline_dev_metrics"]["composite_score"]
        hold_best = values["best_holdout_metrics"]["composite_score"]
        hold_base = values["baseline_holdout_metrics"]["composite_score"]
        assert dev_best > dev_base
        assert hold_best >= hold_base

        # Verify parallel specialist traces + arbitration trace + Send experiments executed
        specialists_seen = {t["specialist"] for t in values["specialist_traces"]}
        assert specialists_seen == {"retrieval_specialist", "grounding_specialist"}
        assert len(values["arbitration_traces"]) >= 1
        assert len(values["round_summaries"]) >= 1
        assert values["round_summaries"][0]["candidate_count"] >= 2

        # Verify Holdout isolation: holdout.jsonl was read ONLY at the very end, exactly once
        assert dataset_reads.count("holdout.jsonl") == 1
        assert dataset_reads[-1] == "holdout.jsonl"
        assert "holdout.jsonl" not in dataset_reads[:-1]

        # Phase 2: resume with approval -> writes configs/tuned.yaml and updates report
        final_state = workflow.invoke(
            Command(resume={"approved": True, "reviewer": "pytest-reviewer"}),
            config=config,
        )
        assert out_cfg.exists()
        published = RAGConfig.from_yaml(out_cfg)
        assert published == RAGConfig.model_validate(final_state["best_config"])
        assert final_state["report_data"]["approval_status"] == "approved"

        md_path = Path(final_state["report_md_path"])
        json_path = Path(final_state["report_json_path"])
        assert md_path.exists() and json_path.exists()
        md_text = md_path.read_text(encoding="utf-8")
        assert "多 Agent 诊断与仲裁轨迹" in md_text
        assert "Holdout" in md_text
    finally:
        store.close()


def test_workflow_hitl_reject_and_max_rounds_circuit_breaker(tmp_path: Path) -> None:
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_reject", clients=clients)
    try:
        pipeline = RAGPipeline(index_store=store, clients=clients)
        runner = EvaluationRunner(pipeline=pipeline)
        cp = create_sqlite_checkpointer(tmp_path / "checkpoints_reject.sqlite")
        workflow = build_autotuner_workflow(runner=runner, checkpointer=cp)

        out_cfg = tmp_path / "should_not_exist.yaml"
        report_dir = tmp_path / "reports_reject"
        thread_id = "test-reject-002"
        config = {"configurable": {"thread_id": thread_id}}

        # Force max_rounds=1 to test hard circuit breaker
        init_state = build_initial_state(
            thread_id=thread_id,
            baseline_config=RAGConfig.from_yaml(Path("configs/baseline.yaml")),
            output_config_path=out_cfg,
            report_dir=report_dir,
            max_rounds=1,
        )
        workflow.invoke(init_state, config=config)
        snapshot = workflow.get_state(config)
        assert snapshot.values["current_round"] == 1
        assert "max_rounds" in snapshot.values["stop_reason"]

        final_state = workflow.invoke(
            Command(resume={"approved": False, "reviewer": "pytest-reject"}),
            config=config,
        )
        assert not out_cfg.exists()
        assert final_state["published_config_path"] is None
        assert final_state["report_data"]["approval_status"] == "rejected"
    finally:
        store.close()
