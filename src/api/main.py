"""FastAPI SSE API for launching, streaming, inspecting, and approving RAG AutoTuner runs."""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from src.evaluator.runner import EvaluationRunner
from src.graph.workflow import (
    DEFAULT_CHECKPOINT_DB,
    build_autotuner_workflow,
    build_initial_state,
    create_sqlite_checkpointer,
)
from src.rag_engine.clients import is_mock_mode
from src.reporter.generator import render_markdown_report
from src.schemas.config import RAGConfig
from src.schemas.report import ComparisonReport

WEB_INDEX_PATH = Path(__file__).resolve().parent.parent.parent / "web" / "index.html"


class StartRunRequest(BaseModel):
    """Optional configuration overrides when starting a new auto-tuning run."""

    thread_id: str | None = None
    max_rounds: int = Field(default=3, ge=1, le=3)
    baseline_config: RAGConfig | None = None


class StartRunResponse(BaseModel):
    """Response returned immediately after launching a run."""

    thread_id: str
    status: str
    stream_url: str
    report_url: str


class ApprovalRequest(BaseModel):
    """Human-in-the-loop approval or rejection payload."""

    approved: bool
    reviewer: str = "web-reviewer"
    comment: str = ""


@dataclass
class RunRecord:
    """In-memory run tracking with thread-safe event buffer for replayable SSE streaming."""

    thread_id: str
    status: str = "running"
    events: list[dict[str, Any]] = field(default_factory=list)
    done_initial: bool = False
    error: str | None = None
    published_config_path: str | None = None
    report_data: dict[str, Any] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


class RunManager:
    """Coordinates LangGraph runs, SqliteSaver checkpoints, and SSE event broadcasting."""

    def __init__(
        self,
        runner: EvaluationRunner | None = None,
        checkpoint_db: Path = DEFAULT_CHECKPOINT_DB,
        report_dir: Path = Path("reports"),
        output_config_path: Path = Path("configs/tuned.yaml"),
    ) -> None:
        self.report_dir = Path(report_dir)
        self.output_config_path = Path(output_config_path)
        self.checkpointer = create_sqlite_checkpointer(checkpoint_db)
        self.workflow = build_autotuner_workflow(runner=runner, checkpointer=self.checkpointer)
        self._runs: dict[str, RunRecord] = {}
        self._global_lock = threading.Lock()

    def _append_event(self, record: RunRecord, event_type: str, data: dict[str, Any]) -> None:
        payload = {
            "event": event_type,
            "timestamp": datetime.now(UTC).isoformat(),
            **data,
        }
        with record.lock:
            record.events.append(payload)

    def start_run(self, req: StartRunRequest) -> RunRecord:
        thread_id = req.thread_id or f"run-{uuid.uuid4().hex[:8]}"
        with self._global_lock:
            if thread_id in self._runs:
                raise HTTPException(status_code=409, detail=f"Run {thread_id} already exists")
            record = RunRecord(thread_id=thread_id, status="running")
            self._runs[thread_id] = record

        baseline_cfg = req.baseline_config or RAGConfig.from_yaml(Path("configs/baseline.yaml"))
        initial_state = build_initial_state(
            thread_id=thread_id,
            baseline_config=baseline_cfg,
            output_config_path=self.output_config_path,
            report_dir=self.report_dir,
            max_rounds=req.max_rounds,
        )

        self._append_event(
            record,
            "run_started",
            {"thread_id": thread_id, "max_rounds": req.max_rounds, "status": "running"},
        )

        worker = threading.Thread(
            target=self._execute_until_interrupt,
            args=(record, initial_state),
            daemon=True,
        )
        worker.start()
        return record

    def _summarize_node_output(self, node_name: str, update: Any) -> dict[str, Any]:
        """Extract concise UI-friendly telemetry from a streamed LangGraph node update."""
        if not isinstance(update, dict):
            return {"node": node_name}

        info: dict[str, Any] = {"node": node_name}
        if node_name == "eval_baseline":
            metrics = update.get("baseline_dev_metrics", {})
            info["metrics"] = metrics
            info["detail"] = f"Baseline Dev composite={metrics.get('composite_score', 0):.4f}"
        elif node_name == "triage_bad_cases":
            ret_n = len(update.get("triaged_retrieval_cases", []))
            grd_n = len(update.get("triaged_grounding_cases", []))
            info["round_num"] = update.get("current_round")
            info["detail"] = (
                f"Round {update.get('current_round')}: triaged retrieval={ret_n}, grounding={grd_n}"
            )
        elif node_name in {"retrieval_specialist", "grounding_specialist"}:
            key = (
                "retrieval_proposal"
                if node_name == "retrieval_specialist"
                else "grounding_proposal"
            )
            prop = update.get(key) or {}
            info["skipped"] = bool(prop.get("skipped", False))
            info["tool_steps_used"] = prop.get("tool_steps_used", 0)
            info["proposed_changes"] = prop.get("proposed_changes", {})
            info["detail"] = (
                f"Skipped ({prop.get('skip_reason', '')})"
                if prop.get("skipped")
                else f"Used {prop.get('tool_steps_used', 0)} tool step(s), proposed "
                f"{list(prop.get('proposed_changes', {}).keys())}"
            )
        elif node_name == "budget_arbitrator":
            arb = update.get("arbitration_result") or {}
            info["conflicts_count"] = len(arb.get("conflicts", []))
            info["candidates_count"] = len(arb.get("candidates", []))
            info["detail"] = arb.get("summary", "Arbitration completed")
        elif node_name == "run_experiment":
            exps = update.get("round_experiments", [])
            if exps:
                exp = exps[0]
                score = exp.get("metrics", {}).get("composite_score", 0.0)
                info["candidate_label"] = exp.get("label")
                info["composite_score"] = score
                info["guardrail_violated"] = exp.get("metrics", {}).get(
                    "guardrail_violated", False
                )
                info["detail"] = f"{exp.get('label')}: score={score:.4f}"
        elif node_name == "decide_next":
            metrics = update.get("best_dev_metrics", {})
            info["best_dev_score"] = metrics.get("composite_score", 0.0)
            info["stop_reason"] = update.get("stop_reason", "")
            info["detail"] = (
                f"Best Dev score={metrics.get('composite_score', 0.0):.4f} "
                f"{update.get('stop_reason', '')}".strip()
            )
        elif node_name == "eval_holdout":
            best_h = update.get("best_holdout_metrics", {})
            base_h = update.get("baseline_holdout_metrics", {})
            info["baseline_holdout_score"] = base_h.get("composite_score", 0.0)
            info["best_holdout_score"] = best_h.get("composite_score", 0.0)
            info["detail"] = (
                f"Blind Holdout: {base_h.get('composite_score', 0.0):.4f} -> "
                f"{best_h.get('composite_score', 0.0):.4f}"
            )
        elif node_name == "generate_report":
            info["report_md_path"] = update.get("report_md_path")
            info["report_json_path"] = update.get("report_json_path")
            info["detail"] = "Comparison report and multi-agent trace generated."
        elif node_name == "publish_config":
            info["published_config_path"] = update.get("published_config_path")
            info["detail"] = (
                f"Published {update.get('published_config_path')}"
                if update.get("published_config_path")
                else "Rejected — rolled back to baseline."
            )
        return info

    def _execute_until_interrupt(self, record: RunRecord, initial_state: dict[str, Any]) -> None:
        config = {"configurable": {"thread_id": record.thread_id}}
        try:
            for chunk in self.workflow.stream(initial_state, config=config, stream_mode="updates"):
                for node_name, update in chunk.items():
                    if node_name == "__interrupt__":
                        continue
                    summary = self._summarize_node_output(node_name, update)
                    self._append_event(record, "node_progress", summary)

            snapshot = self.workflow.get_state(config)
            values = snapshot.values
            with record.lock:
                record.report_data = values.get("report_data")
                if "human_approval" in snapshot.next:
                    record.status = "awaiting_approval"
                else:
                    record.status = "completed"
                record.done_initial = True

            if record.status == "awaiting_approval":
                self._append_event(
                    record,
                    "awaiting_approval",
                    {
                        "thread_id": record.thread_id,
                        "status": "awaiting_approval",
                        "stop_reason": values.get("stop_reason", ""),
                        "best_dev_score": (values.get("best_dev_metrics") or {}).get(
                            "composite_score"
                        ),
                        "best_holdout_score": (values.get("best_holdout_metrics") or {}).get(
                            "composite_score"
                        ),
                    },
                )
        except Exception as exc:  # pragma: no cover - defensive runtime capture
            with record.lock:
                record.status = "failed"
                record.error = str(exc)
                record.done_initial = True
            self._append_event(
                record,
                "run_error",
                {"thread_id": record.thread_id, "error": str(exc)},
            )

    def get_run(self, thread_id: str) -> RunRecord:
        with self._global_lock:
            record = self._runs.get(thread_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Run {thread_id} not found")
        return record

    def approve_run(self, thread_id: str, req: ApprovalRequest) -> dict[str, Any]:
        record = self.get_run(thread_id)
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.workflow.get_state(config)
        if "human_approval" not in snapshot.next:
            raise HTTPException(
                status_code=409,
                detail=f"Run {thread_id} is not awaiting approval (status={record.status})",
            )

        decision_payload = {
            "approved": req.approved,
            "reviewer": req.reviewer,
            "comment": req.comment,
        }
        final_state = self.workflow.invoke(Command(resume=decision_payload), config=config)

        new_status = "approved" if req.approved else "rejected"
        with record.lock:
            record.status = new_status
            record.published_config_path = final_state.get("published_config_path")
            record.report_data = final_state.get("report_data")

        self._append_event(
            record,
            "approval_completed",
            {
                "thread_id": thread_id,
                "status": new_status,
                "approved": req.approved,
                "reviewer": req.reviewer,
                "published_config_path": final_state.get("published_config_path"),
            },
        )
        return {
            "thread_id": thread_id,
            "status": new_status,
            "approved": req.approved,
            "published_config_path": final_state.get("published_config_path"),
            "report": final_state.get("report_data"),
        }

    def get_report(self, thread_id: str) -> tuple[str, ComparisonReport]:
        record = self.get_run(thread_id)
        with record.lock:
            status = record.status
            report_data = record.report_data

        if report_data is None:
            # Check LangGraph checkpoint or report file on disk as fallback
            config = {"configurable": {"thread_id": thread_id}}
            snap = self.workflow.get_state(config)
            report_data = (snap.values or {}).get("report_data") if snap else None

        if report_data is None:
            json_path = self.report_dir / f"{thread_id}.json"
            if json_path.exists():
                report_data = json.loads(json_path.read_text(encoding="utf-8"))

        if report_data is None:
            raise HTTPException(
                status_code=404,
                detail=f"Report for run {thread_id} is not ready yet (status={status})",
            )
        return status, ComparisonReport.model_validate(report_data)

    async def stream_events(self, thread_id: str) -> AsyncGenerator[str, None]:
        record = self.get_run(thread_id)
        cursor = 0
        while True:
            with record.lock:
                pending = record.events[cursor:]
                cursor += len(pending)
                done = record.done_initial
                status = record.status

            for item in pending:
                event_name = item.get("event", "message")
                yield f"event: {event_name}\ndata: {json.dumps(item, ensure_ascii=False)}\n\n"

            if done and cursor >= len(record.events):
                if status in {"awaiting_approval", "approved", "rejected", "completed", "failed"}:
                    break
            await asyncio.sleep(0.05)


def create_app(manager: RunManager | None = None) -> FastAPI:
    """Create configured FastAPI app (supports injecting isolated RunManager in tests)."""
    app = FastAPI(
        title="Enterprise RAG AutoTuner API",
        version="0.1.0",
        description="Multi-Agent LangGraph RAG Auto-Tuning & HITL Approval Service",
    )
    run_manager = manager or RunManager()
    app.state.run_manager = run_manager

    @app.get("/", response_class=HTMLResponse)
    def serve_dashboard() -> HTMLResponse:
        if not WEB_INDEX_PATH.exists():
            raise HTTPException(status_code=404, detail="Dashboard web/index.html not found")
        return HTMLResponse(WEB_INDEX_PATH.read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "mock_mode": is_mock_mode()}

    @app.post("/runs", response_model=StartRunResponse)
    def create_run(req: StartRunRequest | None = None) -> StartRunResponse:
        payload = req or StartRunRequest()
        record = run_manager.start_run(payload)
        return StartRunResponse(
            thread_id=record.thread_id,
            status=record.status,
            stream_url=f"/runs/{record.thread_id}/stream",
            report_url=f"/runs/{record.thread_id}/report",
        )

    @app.get("/runs/{thread_id}/stream")
    async def stream_run(thread_id: str) -> StreamingResponse:
        # Validate run exists before returning streaming response
        run_manager.get_run(thread_id)
        return StreamingResponse(
            run_manager.stream_events(thread_id),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/runs/{thread_id}/report")
    def get_run_report(
        thread_id: str,
        format: str = Query(default="json", pattern="^(json|markdown)$"),
    ) -> Any:
        status, report = run_manager.get_report(thread_id)
        if format == "markdown":
            return PlainTextResponse(render_markdown_report(report), media_type="text/markdown")
        return {
            "thread_id": thread_id,
            "status": status,
            "report": report.model_dump(mode="json"),
        }

    @app.post("/runs/{thread_id}/approve")
    def approve_run(thread_id: str, req: ApprovalRequest) -> dict[str, Any]:
        return run_manager.approve_run(thread_id, req)

    return app


app = create_app()
