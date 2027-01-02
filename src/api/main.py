"""Unified FastAPI SSE API supporting pluggable RAG targets, LangGraph HITL runs, and auto-apply."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import threading
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from src.api.run_store import RunStore
from src.api.security import (
    is_js_source_patch_allowed,
    redact_target_profile,
    require_api_auth,
    validate_local_path,
    validate_target_url,
)
from src.evaluator.runner import EvaluationRunner
from src.graph.workflow import (
    DEFAULT_CHECKPOINT_DB,
    build_autotuner_workflow,
    build_initial_state,
    create_sqlite_checkpointer,
)
from src.rag_engine.clients import is_mock_mode
from src.rag_engine.usage import RunCancelledException, UsageTracker, usage_scope
from src.reporter.generator import render_markdown_report
from src.schemas.config import RAGConfig
from src.schemas.report import ComparisonReport, HoldoutMode
from src.targets.base import (
    ExternalSearchConfig,
    ExternalTargetAdapter,
    TargetProfile,
)
from src.targets.builtin import BuiltInQdrantTarget
from src.targets.external_workflow import build_external_target_workflow
from src.targets.param_space import ParamSpace
from src.targets.registry import BUILTIN_TARGET_ID, TargetRegistry

WEB_INDEX_PATH = Path(__file__).resolve().parent.parent.parent / "web" / "index.html"


class StartRunRequest(BaseModel):
    """Launch payload for any registered RAG target."""

    target_id: str = BUILTIN_TARGET_ID
    thread_id: str | None = None
    max_rounds: int = Field(default=3, ge=1, le=3)
    holdout_mode: HoldoutMode = "user_provided"
    max_budget_usd: float | None = Field(default=None, gt=0.0)
    max_total_tokens: int | None = Field(default=None, ge=1)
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
    idempotency_key: str | None = None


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
    stop_reason: str = ""
    max_rounds: int = 3
    max_budget_usd: float | None = None
    max_total_tokens: int | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    done_initial: bool = False
    error: str | None = None
    published_config_path: str | None = None
    apply_result: dict[str, Any] | None = None
    report_data: dict[str, Any] | None = None
    report_extras: dict[str, Any] | None = None
    best_config: dict[str, Any] | None = None
    persisted_usage: dict[str, Any] | None = None
    usage_tracker: UsageTracker = field(
        default_factory=lambda: UsageTracker(mock_mode=is_mock_mode())
    )
    cancel_event: threading.Event = field(default_factory=threading.Event)
    future: concurrent.futures.Future[Any] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def resolve_usage(self) -> dict[str, Any]:
        """Return live tracker summary, or persisted snapshot when recovered across restarts."""
        live = self.usage_tracker.summary().model_dump(mode="json")
        if live.get("total_calls", 0) > 0 or self.persisted_usage is None:
            return live
        return dict(self.persisted_usage)


class RunManager:
    """Coordinates multi-target LangGraph runs, SqliteSaver checkpoints, SSE, and auto-apply."""

    def __init__(
        self,
        runner: EvaluationRunner | None = None,
        registry: TargetRegistry | None = None,
        checkpoint_db: Path = DEFAULT_CHECKPOINT_DB,
        report_dir: Path = Path("reports"),
        output_config_path: Path = Path("configs/tuned.yaml"),
        max_workers: int | None = None,
    ) -> None:
        self.checkpoint_db = checkpoint_db
        self.report_dir = Path(report_dir)
        self.output_config_path = Path(output_config_path)
        self.checkpointer = create_sqlite_checkpointer(checkpoint_db)
        self.run_store = RunStore(checkpoint_db)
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
        self._approval_locks: dict[str, threading.Lock] = {}
        self._latest_best_by_target: dict[str, dict[str, Any]] = (
            self.run_store.get_latest_best_configs()
        )
        self._global_lock = threading.Lock()
        resolved_workers = (
            int(os.getenv("RUN_MAX_WORKERS", "4")) if max_workers is None else int(max_workers)
        )
        self.max_workers = max(1, resolved_workers)
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="rag-autotuner-run",
        )

    def _get_approval_lock(self, thread_id: str) -> threading.Lock:
        with self._global_lock:
            lock = self._approval_locks.get(thread_id)
            if lock is None:
                lock = threading.Lock()
                self._approval_locks[thread_id] = lock
            return lock

    def close(self) -> None:
        """Shut down bounded executor, close target pools, and close SQLite connections."""
        for record in list(self._runs.values()):
            record.cancel_event.set()
        self._executor.shutdown(wait=False, cancel_futures=True)
        for adapter in list(getattr(self.registry, "_adapters", {}).values()):
            close_fn = getattr(adapter, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        self.run_store.close()
        conn = getattr(self.checkpointer, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _persist_record(
        self,
        record: RunRecord,
        *,
        approval_idempotency_key: str | None = None,
    ) -> None:
        with record.lock:
            usage_snap = record.resolve_usage()
            record.persisted_usage = usage_snap
            payload = {
                "thread_id": record.thread_id,
                "target_id": record.target_id,
                "target_kind": record.target_kind,
                "status": record.status,
                "stop_reason": record.stop_reason,
                "max_rounds": record.max_rounds,
                "max_budget_usd": record.max_budget_usd,
                "max_total_tokens": record.max_total_tokens,
                "published_config_path": record.published_config_path,
                "apply_result": record.apply_result,
                "usage": usage_snap,
                "report": record.report_data,
                "extras": record.report_extras,
                "best_config": record.best_config,
                "error": record.error,
                "approval_idempotency_key": approval_idempotency_key,
            }
        self.run_store.upsert_run(**payload)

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

        cancel_event = threading.Event()
        tracker = UsageTracker(
            mock_mode=is_mock_mode(),
            max_budget_usd=req.max_budget_usd,
            max_total_tokens=req.max_total_tokens,
            cancel_event=cancel_event,
        )
        with self._global_lock:
            if thread_id in self._runs or self.run_store.get_run(thread_id) is not None:
                raise HTTPException(status_code=409, detail=f"Run {thread_id} already exists")
            record = RunRecord(
                thread_id=thread_id,
                target_id=adapter.profile.target_id,
                target_kind=adapter.profile.kind,
                workflow=workflow,
                status="running",
                max_rounds=req.max_rounds,
                max_budget_usd=tracker.max_budget_usd,
                max_total_tokens=tracker.max_total_tokens,
                usage_tracker=tracker,
                cancel_event=cancel_event,
            )
            self._runs[thread_id] = record
        self._persist_record(record)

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
                    holdout_mode=req.holdout_mode,
                )
            )
        else:
            ps = adapter.param_space()
            if ps is not None:
                raw_base = (
                    req.baseline_config
                    if req.baseline_config is not None
                    else adapter.baseline_config()
                )
                if isinstance(raw_base, ExternalSearchConfig):
                    raw_base = raw_base.normalized_dict()
                ext_cfg_dict = ps.sanitize_config(
                    raw_base if isinstance(raw_base, dict) else {},
                    hot_only=True,
                )
            else:
                ext_cfg = (
                    ExternalSearchConfig.model_validate(req.baseline_config)
                    if req.baseline_config
                    else adapter.baseline_config()
                )
                ext_cfg_dict = (
                    ext_cfg.normalized_dict()
                    if isinstance(ext_cfg, ExternalSearchConfig)
                    else dict(ext_cfg)
                )
            initial_state = {
                "thread_id": thread_id,
                "target_id": adapter.profile.target_id,
                "target_name": adapter.profile.name,
                "target_kind": adapter.profile.kind,
                "report_dir": str(self.report_dir),
                "holdout_mode": req.holdout_mode,
                "max_rounds": req.max_rounds,
                "min_delta": 0.005,
                "baseline_config": ext_cfg_dict,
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
                "holdout_mode": req.holdout_mode,
                "status": "running",
            },
        )

        future = self._executor.submit(
            self._execute_until_interrupt,
            record,
            initial_state,
        )
        with record.lock:
            record.future = future
        return record

    def cancel_run(self, thread_id: str) -> dict[str, Any]:
        """Request cooperative cancellation of a queued, running, or awaiting_approval run."""
        record = self.get_run(thread_id)
        with record.lock:
            if record.status in {"approved", "rejected", "completed", "failed"}:
                raise HTTPException(
                    status_code=409,
                    detail=f"Run {thread_id} is already finalized (status={record.status})",
                )
            if record.status == "cancelled":
                return {
                    "thread_id": thread_id,
                    "target_id": record.target_id,
                    "status": "cancelled",
                    "stop_reason": record.stop_reason or "Cancelled by user request.",
                }
            record.cancel_event.set()
            if record.future is not None:
                record.future.cancel()
            record.status = "cancelled"
            record.stop_reason = "Cancelled by user request."
            record.done_initial = True

        self._persist_record(record)
        self.run_store.record_audit_event(
            event_type="run_cancelled",
            actor="api",
            thread_id=thread_id,
            target_id=record.target_id,
            decision="cancelled",
            details={"stop_reason": record.stop_reason},
        )
        self._append_event(
            record,
            "run_cancelled",
            {
                "thread_id": thread_id,
                "target_id": record.target_id,
                "status": "cancelled",
                "stop_reason": record.stop_reason,
            },
        )
        return {
            "thread_id": thread_id,
            "target_id": record.target_id,
            "status": "cancelled",
            "stop_reason": record.stop_reason,
        }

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
        if record.cancel_event.is_set():
            with record.lock:
                record.status = "cancelled"
                record.stop_reason = record.stop_reason or "Cancelled by user request."
                record.done_initial = True
            self._persist_record(record)
            return
        try:
            with usage_scope(record.usage_tracker):
                for chunk in record.workflow.stream(
                    initial_state, config=config, stream_mode="updates"
                ):
                    if record.cancel_event.is_set():
                        raise RunCancelledException("Cancelled by user request.")
                    for node_name, update in chunk.items():
                        if node_name == "__interrupt__":
                            continue
                        summary = self._summarize_node_output(node_name, update)
                        self._append_event(record, "node_progress", summary)

            if record.cancel_event.is_set():
                raise RunCancelledException("Cancelled by user request.")

            snapshot = record.workflow.get_state(config)
            values = snapshot.values
            usage_summary = record.usage_tracker.summary().model_dump(mode="json")
            with record.lock:
                if record.cancel_event.is_set():
                    record.status = "cancelled"
                    record.stop_reason = record.stop_reason or "Cancelled by user request."
                    record.done_initial = True
                    return
                rep_data = values.get("report_data")
                if isinstance(rep_data, dict):
                    rep_data = {**rep_data, "usage_summary": usage_summary}
                record.report_data = rep_data
                record.report_extras = values.get("report_extras")
                record.persisted_usage = usage_summary
                record.stop_reason = str(values.get("stop_reason", ""))
                if values.get("best_config"):
                    best_cfg = dict(values["best_config"])
                    record.best_config = best_cfg
                    self._latest_best_by_target[record.target_id] = best_cfg
                record.status = (
                    "awaiting_approval" if "human_approval" in snapshot.next else "completed"
                )

            self._persist_record(record)

            with record.lock:
                if record.status == "awaiting_approval":
                    record.events.append(
                        {
                            "event": "awaiting_approval",
                            "timestamp": datetime.now(UTC).isoformat(),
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
                        }
                    )
                record.done_initial = True
        except RunCancelledException:
            with record.lock:
                record.status = "cancelled"
                record.stop_reason = record.stop_reason or "Cancelled by user request."
                record.done_initial = True
            self._persist_record(record)
        except Exception as exc:  # pragma: no cover - defensive runtime capture
            if record.cancel_event.is_set():
                with record.lock:
                    record.status = "cancelled"
                    record.stop_reason = record.stop_reason or "Cancelled by user request."
                    record.done_initial = True
                self._persist_record(record)
                return
            with record.lock:
                record.status = "failed"
                record.error = str(exc)
            self._persist_record(record)
            with record.lock:
                record.events.append(
                    {
                        "event": "run_error",
                        "timestamp": datetime.now(UTC).isoformat(),
                        "thread_id": record.thread_id,
                        "error": str(exc),
                    }
                )
                record.done_initial = True

    def _recover_run_from_store(self, thread_id: str) -> RunRecord | None:
        """Reconstruct a RunRecord after a server restart using RunStore + SqliteSaver."""
        row = self.run_store.get_run(thread_id)
        if row is None:
            return None

        _, workflow = self._get_workflow_for_target(row["target_id"])
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = workflow.get_state(config)
        values = snapshot.values if snapshot and getattr(snapshot, "values", None) else {}
        next_nodes = tuple(snapshot.next) if snapshot and getattr(snapshot, "next", None) else ()

        status = str(row["status"])
        if "human_approval" in next_nodes:
            status = "awaiting_approval"
        elif status == "running":
            status = "interrupted"

        report_data = row["report"] or values.get("report_data")
        report_extras = row["extras"] or values.get("report_extras")
        usage_snap = row["usage"] or (
            report_data.get("usage_summary") if isinstance(report_data, dict) else None
        )
        if isinstance(report_data, dict) and usage_snap and not report_data.get("usage_summary"):
            report_data = {**report_data, "usage_summary": usage_snap}

        best_cfg = row["best_config"] or values.get("best_config")
        stop_reason = row["stop_reason"] or str(values.get("stop_reason", ""))

        recovered = RunRecord(
            thread_id=thread_id,
            target_id=str(row["target_id"]),
            target_kind=str(row["target_kind"]),
            workflow=workflow,
            status=status,
            stop_reason=stop_reason,
            max_rounds=int(row["max_rounds"]),
            max_budget_usd=row["max_budget_usd"],
            max_total_tokens=row["max_total_tokens"],
            done_initial=True,
            error=row["error"],
            published_config_path=row["published_config_path"],
            apply_result=row["apply_result"],
            report_data=report_data,
            report_extras=report_extras,
            best_config=best_cfg,
            persisted_usage=usage_snap,
            usage_tracker=UsageTracker(
                mock_mode=is_mock_mode(),
                max_budget_usd=row["max_budget_usd"],
                max_total_tokens=row["max_total_tokens"],
            ),
        )
        event_type = "awaiting_approval" if status == "awaiting_approval" else "run_recovered"
        self._append_event(
            recovered,
            event_type,
            {
                "thread_id": thread_id,
                "target_id": recovered.target_id,
                "status": status,
                "stop_reason": stop_reason,
                "recovered": True,
                "usage": usage_snap,
            },
        )

        with self._global_lock:
            existing = self._runs.get(thread_id)
            if existing is not None:
                return existing
            self._runs[thread_id] = recovered
            if isinstance(best_cfg, dict):
                self._latest_best_by_target[recovered.target_id] = dict(best_cfg)

        if status != row["status"]:
            self._persist_record(recovered)
        return recovered

    def list_runs(
        self,
        *,
        limit: int = 50,
        target_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return persisted run summaries ordered newest first."""
        return self.run_store.list_runs(limit=limit, target_id=target_id)

    def list_audit_logs(
        self,
        *,
        limit: int = 50,
        thread_id: str | None = None,
        target_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return persisted audit log events ordered newest first."""
        return self.run_store.list_audit_logs(
            limit=limit,
            thread_id=thread_id,
            target_id=target_id,
        )

    def get_run(self, thread_id: str) -> RunRecord:
        with self._global_lock:
            record = self._runs.get(thread_id)
        if record is None:
            record = self._recover_run_from_store(thread_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Run {thread_id} not found")
        return record

    def approve_run(
        self,
        thread_id: str,
        req: ApprovalRequest,
        *,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        effective_key = (idempotency_key or req.idempotency_key or "").strip() or None
        record = self.get_run(thread_id)
        approval_lock = self._get_approval_lock(thread_id)

        with approval_lock:
            claim_state, existing_row = self.run_store.try_claim_approval(
                thread_id,
                idempotency_key=effective_key,
            )
            if claim_state == "idempotent_replay" and existing_row is not None:
                return {
                    "thread_id": thread_id,
                    "target_id": str(existing_row["target_id"]),
                    "status": str(existing_row["status"]),
                    "approved": str(existing_row["status"]) == "approved",
                    "published_config_path": existing_row["published_config_path"],
                    "apply_result": existing_row["apply_result"],
                    "report": existing_row["report"],
                    "extras": existing_row["extras"],
                    "usage": existing_row["usage"] or record.resolve_usage(),
                    "idempotent_replay": True,
                }
            if claim_state != "claimed":
                cur_status = (
                    str(existing_row["status"]) if existing_row is not None else record.status
                )
                raise HTTPException(
                    status_code=409,
                    detail=f"Run {thread_id} is not awaiting approval (status={cur_status})",
                )

            config = {"configurable": {"thread_id": thread_id}}
            snapshot = record.workflow.get_state(config)
            if "human_approval" not in snapshot.next:
                self.run_store.release_approval_claim(thread_id)
                raise HTTPException(
                    status_code=409,
                    detail=f"Run {thread_id} is not awaiting approval (status={record.status})",
                )

            with record.lock:
                record.status = "approving"

            audit_id = self.run_store.record_audit_event(
                event_type="run_approval_pending",
                actor=req.reviewer,
                thread_id=thread_id,
                target_id=record.target_id,
                decision="approving",
                apply_mode=req.apply_mode,
                details={
                    "approved": req.approved,
                    "comment": req.comment,
                    "idempotency_key": effective_key,
                },
            )

            decision_payload = {
                "approved": req.approved,
                "reviewer": req.reviewer,
                "comment": req.comment,
                "apply_mode": req.apply_mode,
                "idempotency_key": effective_key or f"{thread_id}:apply",
            }
            try:
                final_state = record.workflow.invoke(
                    Command(resume=decision_payload), config=config
                )
            except Exception as exc:
                with record.lock:
                    record.status = "awaiting_approval"
                    record.error = str(exc)
                self.run_store.release_approval_claim(thread_id, error=str(exc))
                self.run_store.update_audit_event(
                    audit_id,
                    event_type="run_approval_failed",
                    decision="failed",
                    destination=None,
                    details={
                        "approved": req.approved,
                        "comment": req.comment,
                        "idempotency_key": effective_key,
                        "error": str(exc),
                    },
                )
                raise HTTPException(
                    status_code=500,
                    detail=f"Approval execution failed: {exc}",
                ) from exc

            new_status = "approved" if req.approved else "rejected"
            with record.lock:
                record.status = new_status
                record.error = None
                record.published_config_path = final_state.get("published_config_path")
                record.apply_result = final_state.get("apply_result")
                rep_data = final_state.get("report_data") or record.report_data
                usage_snap = record.resolve_usage()
                if isinstance(rep_data, dict) and not rep_data.get("usage_summary"):
                    rep_data = {**rep_data, "usage_summary": usage_snap}
                record.report_data = rep_data
            self._persist_record(record, approval_idempotency_key=effective_key)

            pub_path = final_state.get("published_config_path")
            apply_res = final_state.get("apply_result")
            destination = (
                str(apply_res.get("destination"))
                if isinstance(apply_res, dict) and apply_res.get("destination")
                else (str(pub_path) if pub_path else None)
            )
            self.run_store.update_audit_event(
                audit_id,
                event_type="run_approved" if req.approved else "run_rejected",
                decision=new_status,
                destination=destination,
                details={
                    "comment": req.comment,
                    "published_config_path": pub_path,
                    "apply_result": apply_res,
                    "idempotency_key": effective_key,
                },
            )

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
                "report": record.report_data,
                "extras": record.report_extras,
                "usage": record.resolve_usage(),
            }

    def get_report(self, thread_id: str) -> dict[str, Any]:
        record = self.get_run(thread_id)
        with record.lock:
            status = record.status
            report_data = record.report_data
            extras = record.report_extras
            apply_result = record.apply_result
            usage_snap = record.resolve_usage()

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
            "usage": usage_snap,
            "apply_result": apply_result,
        }

    def compare_runs(self, base_thread_id: str, cand_thread_id: str) -> dict[str, Any]:
        """Compute cross-run diff across Dev/Holdout metrics, tuned configs, and usage cost."""
        base_payload = self.get_report(base_thread_id)
        cand_payload = self.get_report(cand_thread_id)

        base_rep = base_payload["report"]
        cand_rep = cand_payload["report"]

        metric_keys = (
            "composite_score",
            "recall_at_k",
            "mrr",
            "ndcg_at_k",
            "faithfulness",
            "abstain_accuracy",
            "p95_latency_ms",
            "avg_total_tokens",
        )

        def _metric_deltas(
            base_m: dict[str, Any], cand_m: dict[str, Any]
        ) -> dict[str, float]:
            return {
                k: round(float(cand_m.get(k, 0.0)) - float(base_m.get(k, 0.0)), 4)
                for k in metric_keys
            }

        base_dev = base_rep.get("best_dev_metrics") or {}
        cand_dev = cand_rep.get("best_dev_metrics") or {}
        base_hold = base_rep.get("best_holdout_metrics") or {}
        cand_hold = cand_rep.get("best_holdout_metrics") or {}

        dev_metric_deltas = _metric_deltas(base_dev, cand_dev)
        holdout_metric_deltas = _metric_deltas(base_hold, cand_hold)

        base_cfg = base_rep.get("best_config") or {}
        cand_cfg = cand_rep.get("best_config") or {}
        param_diffs = [
            {"param": k, "base": base_cfg.get(k), "candidate": cand_cfg.get(k)}
            for k in sorted(set(base_cfg) | set(cand_cfg))
            if base_cfg.get(k) != cand_cfg.get(k)
        ]

        base_usage = base_payload.get("usage") or base_rep.get("usage_summary") or {}
        cand_usage = cand_payload.get("usage") or cand_rep.get("usage_summary") or {}
        usage_deltas = {
            "total_tokens_delta": (
                int(cand_usage.get("total_tokens", 0)) - int(base_usage.get("total_tokens", 0))
            ),
            "estimated_cost_usd_delta": round(
                float(cand_usage.get("estimated_cost_usd", 0.0))
                - float(base_usage.get("estimated_cost_usd", 0.0)),
                6,
            ),
            "total_calls_delta": (
                int(cand_usage.get("total_calls", 0)) - int(base_usage.get("total_calls", 0))
            ),
        }

        def _run_meta(payload: dict[str, Any]) -> dict[str, Any]:
            rep = payload["report"]
            usage = payload.get("usage") or rep.get("usage_summary") or {}
            return {
                "thread_id": payload["thread_id"],
                "target_id": payload["target_id"],
                "target_kind": payload["target_kind"],
                "status": payload["status"],
                "best_dev_metrics": rep.get("best_dev_metrics") or {},
                "best_holdout_metrics": rep.get("best_holdout_metrics") or {},
                "best_config": rep.get("best_config") or {},
                "dev_significance": rep.get("dev_significance"),
                "holdout_significance": rep.get("holdout_significance"),
                "generalization_check": rep.get("generalization_check"),
                "total_tokens": int(usage.get("total_tokens", 0)),
                "estimated_cost_usd": float(usage.get("estimated_cost_usd", 0.0)),
            }

        summary = (
            f"{base_thread_id} -> {cand_thread_id}: "
            f"Dev composite {dev_metric_deltas['composite_score']:+.4f}, "
            f"Holdout composite {holdout_metric_deltas['composite_score']:+.4f}, "
            f"{len(param_diffs)} param diff(s), "
            f"tokens {usage_deltas['total_tokens_delta']:+d}."
        )
        return {
            "base": _run_meta(base_payload),
            "candidate": _run_meta(cand_payload),
            "dev_metric_deltas": dev_metric_deltas,
            "holdout_metric_deltas": holdout_metric_deltas,
            "param_diffs": param_diffs,
            "usage_deltas": usage_deltas,
            "summary": summary,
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
            ps = adapter.param_space()
            t_raw = req.tuned_config or latest_best
            if ps is not None:
                b_cfg: ExternalSearchConfig | dict[str, Any] | None = (
                    ps.sanitize_config(req.baseline_config, hot_only=True)
                    if req.baseline_config
                    else None
                )
                t_cfg: ExternalSearchConfig | dict[str, Any] | None = (
                    ps.sanitize_config(t_raw, hot_only=True) if t_raw else None
                )
            else:
                b_cfg = (
                    ExternalSearchConfig.model_validate(req.baseline_config)
                    if req.baseline_config
                    else None
                )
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
                exhausted = record.done_initial and cursor >= len(record.events)
                status = record.status

            for item in pending:
                event_name = item.get("event", "message")
                yield f"event: {event_name}\ndata: {json.dumps(item, ensure_ascii=False)}\n\n"

            if exhausted:
                if status in {
                    "awaiting_approval",
                    "approved",
                    "rejected",
                    "completed",
                    "failed",
                    "cancelled",
                }:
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
    ]
    sig = rep.get("dev_significance")
    if isinstance(sig, dict):
        adj_txt = (
            f", adj_p=`{float(sig['adjusted_p_value']):.4f}` (m={sig.get('num_candidates', 1)})"
            if sig.get("adjusted_p_value") is not None and int(sig.get("num_candidates", 1)) > 1
            else ""
        )
        lines.append(
            f"- Dev Paired Significance: `{sig.get('verdict')}` | "
            f"95% CI=`[{float(sig.get('ci_low', 0.0)):+.4f}, "
            f"{float(sig.get('ci_high', 0.0)):+.4f}]`, "
            f"p=`{float(sig.get('p_value', 1.0)):.4f}`{adj_txt}, "
            f"W/L/T=`{sig.get('wins', 0)}/{sig.get('losses', 0)}/{sig.get('ties', 0)}`"
        )
    hsig = rep.get("holdout_significance")
    if isinstance(hsig, dict):
        lines.append(
            f"- Holdout Paired Significance: `{hsig.get('verdict')}` | "
            f"95% CI=`[{float(hsig.get('ci_low', 0.0)):+.4f}, "
            f"{float(hsig.get('ci_high', 0.0)):+.4f}]`, "
            f"p=`{float(hsig.get('p_value', 1.0)):.4f}`, "
            f"W/L/T=`{hsig.get('wins', 0)}/{hsig.get('losses', 0)}/{hsig.get('ties', 0)}`"
        )
    gen = rep.get("generalization_check")
    if isinstance(gen, dict):
        lines.append(
            f"- Generalization Check: `{gen.get('status')}` | "
            f"Dev=`{float(gen.get('dev_delta', 0.0)):+.4f}`, "
            f"Holdout=`{float(gen.get('holdout_delta', 0.0)):+.4f}`, "
            f"Gap=`{float(gen.get('generalization_gap', 0.0)):+.4f}`"
        )
    hp = rep.get("holdout_provenance")
    if isinstance(hp, dict):
        lines.extend(
            [
                "",
                "## 盲测来源与考官溯源",
                "",
                f"- 盲测模式: `{hp.get('mode')}` | 考官模型: `{hp.get('examiner_model')}`",
                f"- 题量统计: `{hp.get('sample_count', 0)}` 题"
                f"（含不可回答负样本 `{hp.get('unanswerable_count', 0)}` 题）",
                f"- 题目指纹: `{hp.get('fingerprint', '')}` | "
                f"生成时间: `{hp.get('generated_at', '')}`",
            ]
        )
        if hp.get("snapshot_path"):
            lines.append(f"- 审计快照: `{hp['snapshot_path']}`")
        if hp.get("notes"):
            lines.append(f"- 说明: {hp['notes']}")
    lines.extend(["", "## 多 Agent 诊断与仲裁轨迹", ""])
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
    @app.get("/targets", dependencies=[Depends(require_api_auth)])
    def list_targets() -> dict[str, Any]:
        return {"targets": get_manager().registry.list_with_health()}

    @app.post("/targets", dependencies=[Depends(require_api_auth)])
    def register_target(profile: TargetProfile) -> dict[str, Any]:
        mgr = get_manager()
        allowed_roots = [Path.cwd().resolve(), mgr.registry.registry_path.parent.resolve()]
        settings = profile.settings
        try:
            for path_field in ("dataset_path", "db_path", "publish_config_path"):
                if settings.get(path_field):
                    validate_local_path(
                        str(settings[path_field]),
                        field_name=path_field,
                        allowed_roots=allowed_roots,
                    )
            if settings.get("js_source_path"):
                if not is_js_source_patch_allowed():
                    raise ValueError(
                        "Setting js_source_path via API is disabled; "
                        "set ALLOW_JS_SOURCE_PATCH=true to allow"
                    )
                validate_local_path(
                    str(settings["js_source_path"]),
                    field_name="js_source_path",
                    allowed_roots=allowed_roots,
                )

            if profile.kind == "http_rag":
                raw_query_url = settings.get("query_url")
                if not raw_query_url:
                    raise ValueError("http_rag target requires settings.query_url")
                validate_target_url(str(raw_query_url))
                for url_field in ("apply_url", "health_url", "schema_url", "corpus_url"):
                    if settings.get(url_field):
                        validate_target_url(str(settings[url_field]))
                if settings.get("param_space") is not None:
                    ParamSpace.model_validate(settings["param_space"])
            elif profile.kind == "sqlite_hybrid":
                if settings.get("embedding_base_url"):
                    validate_target_url(str(settings["embedding_base_url"]))
                elif not settings.get("mock_embed", False):
                    validate_target_url("http://127.0.0.1:11434/v1")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            saved = mgr.registry.register_target(profile)
            target_health = mgr.registry.inspect_target(saved.target_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid target config: {exc}") from exc
        mgr.run_store.record_audit_event(
            event_type="target_registered",
            actor="api",
            target_id=saved.target_id,
            destination=target_health.publish_destination or None,
            details={"kind": saved.kind, "name": saved.name},
        )
        return {
            "profile": redact_target_profile(saved.model_dump(mode="json")),
            "health": target_health.model_dump(mode="json"),
        }

    @app.delete("/targets/{target_id}", dependencies=[Depends(require_api_auth)])
    def delete_target(target_id: str) -> dict[str, Any]:
        mgr = get_manager()
        try:
            mgr.registry.delete_target(target_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        mgr.run_store.record_audit_event(
            event_type="target_deleted",
            actor="api",
            target_id=target_id,
        )
        return {"deleted": target_id}

    @app.get("/targets/{target_id}/health", dependencies=[Depends(require_api_auth)])
    def get_target_health(target_id: str) -> dict[str, Any]:
        try:
            return get_manager().registry.inspect_target(target_id).model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/targets/{target_id}/query", dependencies=[Depends(require_api_auth)])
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
    @app.get("/runs", dependencies=[Depends(require_api_auth)])
    def list_runs(
        limit: int = Query(default=50, ge=1, le=200),
        target_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        return {"runs": get_manager().list_runs(limit=limit, target_id=target_id)}

    @app.post("/runs", response_model=StartRunResponse, dependencies=[Depends(require_api_auth)])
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

    @app.get("/runs/compare", dependencies=[Depends(require_api_auth)])
    def compare_runs(
        base: str = Query(..., min_length=1),
        cand: str = Query(..., min_length=1),
    ) -> dict[str, Any]:
        return get_manager().compare_runs(base, cand)

    @app.get("/runs/{thread_id}/stream", dependencies=[Depends(require_api_auth)])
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

    @app.get("/runs/{thread_id}/report", dependencies=[Depends(require_api_auth)])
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

    @app.post("/runs/{thread_id}/approve", dependencies=[Depends(require_api_auth)])
    def approve_run(
        thread_id: str,
        req: ApprovalRequest,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        return get_manager().approve_run(thread_id, req, idempotency_key=idempotency_key)

    @app.post("/runs/{thread_id}/cancel", dependencies=[Depends(require_api_auth)])
    def cancel_run(thread_id: str) -> dict[str, Any]:
        return get_manager().cancel_run(thread_id)

    @app.get("/audit-logs", dependencies=[Depends(require_api_auth)])
    def list_audit_logs(
        limit: int = Query(default=50, ge=1, le=200),
        thread_id: str | None = Query(default=None),
        target_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        return {
            "logs": get_manager().list_audit_logs(
                limit=limit,
                thread_id=thread_id,
                target_id=target_id,
            )
        }

    return app


app = create_app()
