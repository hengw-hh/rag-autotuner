"""Unified FastAPI SSE API supporting pluggable RAG targets, LangGraph HITL runs, and auto-apply."""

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
from src.rag_engine.usage import UsageTracker, usage_scope
from src.reporter.generator import render_markdown_report
from src.schemas.config import RAGConfig
from src.schemas.report import ComparisonReport
from src.targets.base import (
    ExternalSearchConfig,
    ExternalTargetAdapter,
    TargetProfile,
)
from src.targets.builtin import BuiltInQdrantTarget
from src.targets.external_workflow import build_external_target_workflow
from src.targets.registry import BUILTIN_TARGET_ID, TargetRegistry

WEB_INDEX_PATH = Path(__file__).resolve().parent.parent.parent / "web" / "index.html"


class StartRunRequest(BaseModel):
    """Launch payload for any registered RAG target."""

    target_id: str = BUILTIN_TARGET_ID
    thread_id: str | None = None
    max_rounds: int = Field(default=3, ge=1, le=3)
    baseline_config: dict[str, Any] | None = None


class StartRunResponse(BaseModel):
    """Immediate run response with SSE stream and report endpoints."""

    thread_id: str
    target_id: str
    target_kind: str
    status: str
    stream_url: str
    report_url: str


class ApprovalRequest(BaseModel):
    """Human-in-the-loop approval payload controlling auto-apply mode."""

    approved: bool
    reviewer: str = "web-reviewer"
    comment: str = ""
    apply_mode: str = Field(
        default="config_file",
        pattern="^(config_file|patch_source|webhook|auto)$",
    )


class LiveQueryRequest(BaseModel):
    """Single-query side-by-side comparison payload for any target."""

    query: str = Field(min_length=1)
    baseline_config: dict[str, Any] | None = None
    tuned_config: dict[str, Any] | None = None


@dataclass
class RunRecord:
    """Thread-safe run record with replayable SSE event log."""

    thread_id: str
    target_id: str
    target_kind: str
    workflow: Any
    status: str = "running"
    events: list[dict[str, Any]] = field(default_factory=list)
    done_initial: bool = False
    error: str | None = None
    published_config_path: str | None = None
    apply_result: dict[str, Any] | None = None
    report_data: dict[str, Any] | None = None
    report_extras: dict[str, Any] | None = None
    usage_tracker: UsageTracker = field(
        default_factory=lambda: UsageTracker(mock_mode=is_mock_mode())
    )
    lock: threading.Lock = field(default_factory=threading.Lock)


class RunManager:
    """Coordinates multi-target LangGraph runs, SqliteSaver checkpoints, SSE, and auto-apply."""

    def __init__(
        self,
        runner: EvaluationRunner | None = None,
        registry: TargetRegistry | None = None,
        checkpoint_db: Path = DEFAULT_CHECKPOINT_DB,
        report_dir: Path = Path("reports"),
        output_config_path: Path = Path("configs/tuned.yaml"),
    ) -> None:
        self.report_dir = Path(report_dir)
        self.output_config_path = Path(output_config_path)
        self.checkpointer = create_sqlite_checkpointer(checkpoint_db)
        self.registry = registry or TargetRegistry(
            runner=runner,
            output_config_path=self.output_config_path,
        )
        self.builtin_workflow = build_autotuner_workflow(
            runner=self.registry.runner,
            checkpointer=self.checkpointer,
        )
        self._external_workflows: dict[str, Any] = {}
        self._runs: dict[str, RunRecord] = {}
        self._latest_best_by_target: dict[str, dict[str, Any]] = {}
        self._global_lock = threading.Lock()

    def _get_workflow_for_target(
        self,
        target_id: str,
    ) -> tuple[BuiltInQdrantTarget | ExternalTargetAdapter, Any]:
        try:
            adapter = self.registry.get_adapter(target_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if isinstance(adapter, BuiltInQdrantTarget):
            return adapter, self.builtin_workflow

        with self._global_lock:
            if target_id not in self._external_workflows:
                self._external_workflows[target_id] = build_external_target_workflow(
                    adapter=adapter,
                    checkpointer=self.checkpointer,
                    clients=self.registry.runner.pipeline.clients,
                )
            return adapter, self._external_workflows[target_id]

    def _append_event(self, record: RunRecord, event_type: str, data: dict[str, Any]) -> None:
        payload = {
            "event": event_type,
            "timestamp": datetime.now(UTC).isoformat(),
            **data,
        }
        with record.lock:
            record.events.append(payload)

    def start_run(self, req: StartRunRequest) -> RunRecord:
        adapter, workflow = self._get_workflow_for_target(req.target_id)
        thread_id = req.thread_id or f"run-{uuid.uuid4().hex[:8]}"

        with self._global_lock:
            if thread_id in self._runs:
                raise HTTPException(status_code=409, detail=f"Run {thread_id} already exists")
            record = RunRecord(
                thread_id=thread_id,
                target_id=adapter.profile.target_id,
                target_kind=adapter.profile.kind,
                workflow=workflow,
                status="running",
            )
            self._runs[thread_id] = record

        if isinstance(adapter, BuiltInQdrantTarget):
            baseline_cfg = (
                RAGConfig.model_validate(req.baseline_config)
                if req.baseline_config
                else RAGConfig.from_yaml(adapter.baseline_config_path)
            )
            initial_state: dict[str, Any] = dict(
                build_initial_state(
                    thread_id=thread_id,
                    baseline_config=baseline_cfg,
                    dev_dataset_path=adapter.dev_dataset_path,
                    holdout_dataset_path=adapter.holdout_dataset_path,
                    output_config_path=adapter.output_config_path,
                    report_dir=self.report_dir,
                    max_rounds=req.max_rounds,
                )
            )
        else:
            ext_cfg = (
                ExternalSearchConfig.model_validate(req.baseline_config)
                if req.baseline_config
                else adapter.baseline_config()
            )
            initial_state = {
                "thread_id": thread_id,
                "target_id": adapter.profile.target_id,
                "target_name": adapter.profile.name,
                "target_kind": adapter.profile.kind,
                "report_dir": str(self.report_dir),
                "max_rounds": req.max_rounds,
                "min_delta": 0.005,
                "baseline_config": ext_cfg.normalized_dict(),
                "specialist_traces": [],
                "arbitration_traces": [],
                "round_experiments": [],
            }

        self._append_event(
            record,
            "run_started",
            {
                "thread_id": thread_id,
                "target_id": adapter.profile.target_id,
                "target_kind": adapter.profile.kind,
                "max_rounds": req.max_rounds,
                "status": "running",
            },
        )

        worker = threading.Thread(
            target=self._execute_until_interrupt,
            args=(record, initial_state),
            daemon=True,
        )
        worker.start()
        return record

    def _summarize_node_output(self, node_name: str, update: Any) -> dict[str, Any]:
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
            info["candidates_count"] = len(
                arb.get("candidates", arb.get("selected_candidates", []))
            )
            info["detail"] = arb.get("summary", "Arbitration completed")
        elif node_name == "run_experiment":
            exps = update.get("round_experiments", [])
            if exps:
                exp = exps[0]
                score = exp.get("metrics", {}).get("composite_score", 0.0)
                info["candidate_label"] = exp.get("label")
                info["composite_score"] = score
                info["guardrail_violated"] = exp.get("metrics", {}).get("guardrail_violated", False)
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
            info["detail"] = "Comparison report and multi-agent trace generated."
        elif node_name == "publish_config":
            info["published_config_path"] = update.get("published_config_path")
            info["detail"] = (
                f"Applied config to {update.get('published_config_path')}"
                if update.get("published_config_path")
                else "Rejected — rolled back to baseline."
            )
        return info

    def _execute_until_interrupt(self, record: RunRecord, initial_state: dict[str, Any]) -> None:
        config = {"configurable": {"thread_id": record.thread_id}}
        try:
            with usage_scope(record.usage_tracker):
                for chunk in record.workflow.stream(
                    initial_state, config=config, stream_mode="updates"
                ):
                    for node_name, update in chunk.items():
                        if node_name == "__interrupt__":
                            continue
                        summary = self._summarize_node_output(node_name, update)
                        self._append_event(record, "node_progress", summary)

            snapshot = record.workflow.get_state(config)
            values = snapshot.values
            usage_summary = record.usage_tracker.summary().model_dump(mode="json")
            with record.lock:
                rep_data = values.get("report_data")
                if isinstance(rep_data, dict):
                    rep_data = {**rep_data, "usage_summary": usage_summary}
                record.report_data = rep_data
                record.report_extras = values.get("report_extras")
                if values.get("best_config"):
                    self._latest_best_by_target[record.target_id] = dict(values["best_config"])
                record.status = (
                    "awaiting_approval" if "human_approval" in snapshot.next else "completed"
                )
                record.done_initial = True

            if record.status == "awaiting_approval":
                self._append_event(
                    record,
                    "awaiting_approval",
                    {
                        "thread_id": record.thread_id,
                        "target_id": record.target_id,
                        "status": "awaiting_approval",
                        "stop_reason": values.get("stop_reason", ""),
                        "best_dev_score": (values.get("best_dev_metrics") or {}).get(
                            "composite_score"
                        ),
                        "best_holdout_score": (values.get("best_holdout_metrics") or {}).get(
                            "composite_score"
                        ),
                        "usage": usage_summary,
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
        snapshot = record.workflow.get_state(config)
        if "human_approval" not in snapshot.next:
            raise HTTPException(
                status_code=409,
                detail=f"Run {thread_id} is not awaiting approval (status={record.status})",
            )

        decision_payload = {
            "approved": req.approved,
            "reviewer": req.reviewer,
            "comment": req.comment,
            "apply_mode": req.apply_mode,
        }
        final_state = record.workflow.invoke(Command(resume=decision_payload), config=config)

        new_status = "approved" if req.approved else "rejected"
        with record.lock:
            record.status = new_status
            record.published_config_path = final_state.get("published_config_path")
            record.apply_result = final_state.get("apply_result")
            record.report_data = final_state.get("report_data")

        self._append_event(
            record,
            "approval_completed",
            {
                "thread_id": thread_id,
                "target_id": record.target_id,
                "status": new_status,
                "approved": req.approved,
                "reviewer": req.reviewer,
                "published_config_path": final_state.get("published_config_path"),
                "apply_result": final_state.get("apply_result"),
            },
        )
        return {
            "thread_id": thread_id,
            "target_id": record.target_id,
            "status": new_status,
            "approved": req.approved,
            "published_config_path": final_state.get("published_config_path"),
            "apply_result": final_state.get("apply_result"),
            "report": final_state.get("report_data"),
            "extras": record.report_extras,
        }

    def get_report(self, thread_id: str) -> dict[str, Any]:
        record = self.get_run(thread_id)
        with record.lock:
            status = record.status
            report_data = record.report_data
            extras = record.report_extras
            apply_result = record.apply_result

        if report_data is None:
            config = {"configurable": {"thread_id": thread_id}}
            snap = record.workflow.get_state(config)
            if snap and snap.values:
                report_data = snap.values.get("report_data")
                extras = extras or snap.values.get("report_extras")

        if report_data is None:
            raise HTTPException(
                status_code=404,
                detail=f"Report for run {thread_id} is not ready yet (status={status})",
            )
        return {
            "thread_id": thread_id,
            "target_id": record.target_id,
            "target_kind": record.target_kind,
            "status": status,
            "report": report_data,
            "extras": extras or {},
            "usage": record.usage_tracker.summary().model_dump(mode="json"),
            "apply_result": apply_result,
        }

    def run_live_query(self, target_id: str, req: LiveQueryRequest) -> dict[str, Any]:
        try:
            adapter = self.registry.get_adapter(target_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        latest_best = self._latest_best_by_target.get(target_id)
        if isinstance(adapter, BuiltInQdrantTarget):
            b_cfg = RAGConfig.model_validate(req.baseline_config) if req.baseline_config else None
            t_raw = req.tuned_config or latest_best
            t_cfg = RAGConfig.model_validate(t_raw) if t_raw else None
            res = adapter.run_live_query(req.query, baseline_cfg=b_cfg, tuned_cfg=t_cfg)
        else:
            b_cfg = (
                ExternalSearchConfig.model_validate(req.baseline_config)
                if req.baseline_config
                else None
            )
            t_raw = req.tuned_config or latest_best
            t_cfg = ExternalSearchConfig.model_validate(t_raw) if t_raw else None
            res = adapter.run_live_query(req.query, baseline_cfg=b_cfg, tuned_cfg=t_cfg)
        return res.model_dump(mode="json")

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


def _render_external_markdown(payload: dict[str, Any]) -> str:
    rep = payload["report"]
    lines = [
        f"# RAG AutoTuner Report ({payload['target_id']} / `{payload['thread_id']}`)",
        "",
        f"- Status: `{payload['status']}`",
        f"- Stop Reason: {rep.get('stop_reason', '')}",
        f"- Dev Composite: `{rep['baseline_dev_metrics']['composite_score']:.4f}` -> "
        f"`{rep['best_dev_metrics']['composite_score']:.4f}`",
        f"- Blind Holdout Composite: `{rep['baseline_holdout_metrics']['composite_score']:.4f}` -> "
        f"`{rep['best_holdout_metrics']['composite_score']:.4f}`",
        "",
        "## 多 Agent 诊断与仲裁轨迹",
        "",
    ]
    for trace in rep.get("specialist_traces", []):
        lines.append(
            f"- Round {trace.get('round_num')} **{trace.get('specialist')}**: "
            f"{trace.get('rationale', trace.get('skip_reason', ''))}"
        )
    for arb in rep.get("arbitration_traces", []):
        lines.append(f"- Round {arb.get('round_num')} **budget_arbitrator**: {arb.get('summary')}")
    return "\n".join(lines) + "\n"


def create_app(manager: RunManager | None = None) -> FastAPI:
    """Create the unified FastAPI application with lazy default RunManager initialization."""
    app = FastAPI(
        title="Enterprise RAG AutoTuner API",
        version="0.2.0",
        description="Pluggable Multi-Agent LangGraph RAG Auto-Tuning & HITL Auto-Apply Platform",
    )
    manager_holder: dict[str, RunManager | None] = {"instance": manager}
    init_lock = threading.Lock()

    def get_manager() -> RunManager:
        inst = manager_holder["instance"]
        if inst is None:
            with init_lock:
                inst = manager_holder["instance"]
                if inst is None:
                    inst = RunManager()
                    manager_holder["instance"] = inst
                    app.state.run_manager = inst
        return inst

    if manager is not None:
        app.state.run_manager = manager

    @app.get("/", response_class=HTMLResponse)
    def serve_dashboard() -> HTMLResponse:
        if not WEB_INDEX_PATH.exists():
            raise HTTPException(status_code=404, detail="Dashboard web/index.html not found")
        return HTMLResponse(WEB_INDEX_PATH.read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "mock_mode": is_mock_mode(),
            "target_count": len(get_manager().registry.list_profiles()),
        }

    # --- Pluggable Target Registry Endpoints ---
    @app.get("/targets")
    def list_targets() -> dict[str, Any]:
        return {"targets": get_manager().registry.list_with_health()}

    @app.post("/targets")
    def register_target(profile: TargetProfile) -> dict[str, Any]:
        mgr = get_manager()
        try:
            saved = mgr.registry.register_target(profile)
            target_health = mgr.registry.inspect_target(saved.target_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid target config: {exc}") from exc
        return {
            "profile": saved.model_dump(mode="json"),
            "health": target_health.model_dump(mode="json"),
        }

    @app.delete("/targets/{target_id}")
    def delete_target(target_id: str) -> dict[str, Any]:
        try:
            get_manager().registry.delete_target(target_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"deleted": target_id}

    @app.get("/targets/{target_id}/health")
    def get_target_health(target_id: str) -> dict[str, Any]:
        try:
            return get_manager().registry.inspect_target(target_id).model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/targets/{target_id}/query")
    def query_target_live(target_id: str, req: LiveQueryRequest) -> dict[str, Any]:
        try:
            return get_manager().run_live_query(target_id, req)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Live query failed: {exc}") from exc

    # --- Unified Auto-Tuning Run & HITL Endpoints ---
    @app.post("/runs", response_model=StartRunResponse)
    def create_run(req: StartRunRequest | None = None) -> StartRunResponse:
        payload = req or StartRunRequest()
        record = get_manager().start_run(payload)
        return StartRunResponse(
            thread_id=record.thread_id,
            target_id=record.target_id,
            target_kind=record.target_kind,
            status=record.status,
            stream_url=f"/runs/{record.thread_id}/stream",
            report_url=f"/runs/{record.thread_id}/report",
        )

    @app.get("/runs/{thread_id}/stream")
    async def stream_run(thread_id: str) -> StreamingResponse:
        mgr = get_manager()
        mgr.get_run(thread_id)
        return StreamingResponse(
            mgr.stream_events(thread_id),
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
        payload = get_manager().get_report(thread_id)
        if format == "markdown":
            if payload["target_kind"] == "builtin_qdrant":
                rep = ComparisonReport.model_validate(payload["report"])
                return PlainTextResponse(render_markdown_report(rep), media_type="text/markdown")
            return PlainTextResponse(_render_external_markdown(payload), media_type="text/markdown")
        return payload

    @app.post("/runs/{thread_id}/approve")
    def approve_run(thread_id: str, req: ApprovalRequest) -> dict[str, Any]:
        return get_manager().approve_run(thread_id, req)

    return app


app = create_app()
