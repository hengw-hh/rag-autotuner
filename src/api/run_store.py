"""SQLite-backed persistent run store enabling restart-safe HITL recovery and run history."""

from __future__ import annotations

import atexit
import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _safe_json_dumps(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False)


def _safe_json_loads(raw: str | None) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


class RunStore:
    """Thread-safe SQLite store persisting run metadata, reports, usage, and HITL state."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path) if str(db_path) != ":memory:" else db_path
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._closed = False
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        atexit.register(self.close)

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout = 5000")
            if str(self.db_path) != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS autotuner_runs (
                    thread_id TEXT PRIMARY KEY,
                    target_id TEXT NOT NULL,
                    target_kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stop_reason TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    max_rounds INTEGER NOT NULL DEFAULT 3,
                    max_budget_usd REAL,
                    max_total_tokens INTEGER,
                    baseline_dev_score REAL,
                    best_dev_score REAL,
                    baseline_holdout_score REAL,
                    best_holdout_score REAL,
                    published_config_path TEXT,
                    apply_result_json TEXT,
                    usage_json TEXT,
                    report_json TEXT,
                    extras_json TEXT,
                    best_config_json TEXT,
                    error TEXT,
                    approval_idempotency_key TEXT
                )
                """
            )
            existing_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(autotuner_runs)").fetchall()
            }
            if "approval_idempotency_key" not in existing_cols:
                self._conn.execute(
                    "ALTER TABLE autotuner_runs ADD COLUMN approval_idempotency_key TEXT"
                )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_autotuner_runs_created_at
                ON autotuner_runs (created_at DESC)
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_autotuner_runs_target_id
                ON autotuner_runs (target_id, created_at DESC)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS autotuner_audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    thread_id TEXT,
                    target_id TEXT,
                    decision TEXT,
                    apply_mode TEXT,
                    destination TEXT,
                    details_json TEXT
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_autotuner_audit_logs_created_at
                ON autotuner_audit_logs (created_at DESC)
                """
            )
            self._conn.commit()

    def upsert_run(
        self,
        *,
        thread_id: str,
        target_id: str,
        target_kind: str,
        status: str,
        stop_reason: str = "",
        max_rounds: int = 3,
        max_budget_usd: float | None = None,
        max_total_tokens: int | None = None,
        published_config_path: str | None = None,
        apply_result: dict[str, Any] | None = None,
        usage: dict[str, Any] | None = None,
        report: dict[str, Any] | None = None,
        extras: dict[str, Any] | None = None,
        best_config: dict[str, Any] | None = None,
        error: str | None = None,
        approval_idempotency_key: str | None = None,
        created_at: str | None = None,
    ) -> None:
        """Insert or update a run row while preserving its original created_at timestamp."""
        now = _now_iso()
        base_dev = _extract_score(report, "baseline_dev_metrics")
        best_dev = _extract_score(report, "best_dev_metrics")
        base_hold = _extract_score(report, "baseline_holdout_metrics")
        best_hold = _extract_score(report, "best_holdout_metrics")

        with self._lock:
            existing = self._conn.execute(
                "SELECT created_at FROM autotuner_runs WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            resolved_created = (
                str(existing["created_at"]) if existing is not None else (created_at or now)
            )
            self._conn.execute(
                """
                INSERT INTO autotuner_runs (
                    thread_id, target_id, target_kind, status, stop_reason,
                    created_at, updated_at, max_rounds, max_budget_usd, max_total_tokens,
                    baseline_dev_score, best_dev_score,
                    baseline_holdout_score, best_holdout_score,
                    published_config_path, apply_result_json, usage_json,
                    report_json, extras_json, best_config_json, error,
                    approval_idempotency_key
                ) VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?,
                    ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?
                )
                ON CONFLICT(thread_id) DO UPDATE SET
                    target_id = excluded.target_id,
                    target_kind = excluded.target_kind,
                    status = excluded.status,
                    stop_reason = excluded.stop_reason,
                    updated_at = excluded.updated_at,
                    max_rounds = excluded.max_rounds,
                    max_budget_usd = excluded.max_budget_usd,
                    max_total_tokens = excluded.max_total_tokens,
                    baseline_dev_score = COALESCE(
                        excluded.baseline_dev_score, autotuner_runs.baseline_dev_score
                    ),
                    best_dev_score = COALESCE(
                        excluded.best_dev_score, autotuner_runs.best_dev_score
                    ),
                    baseline_holdout_score = COALESCE(
                        excluded.baseline_holdout_score, autotuner_runs.baseline_holdout_score
                    ),
                    best_holdout_score = COALESCE(
                        excluded.best_holdout_score, autotuner_runs.best_holdout_score
                    ),
                    published_config_path = COALESCE(
                        excluded.published_config_path, autotuner_runs.published_config_path
                    ),
                    apply_result_json = COALESCE(
                        excluded.apply_result_json, autotuner_runs.apply_result_json
                    ),
                    usage_json = COALESCE(excluded.usage_json, autotuner_runs.usage_json),
                    report_json = COALESCE(excluded.report_json, autotuner_runs.report_json),
                    extras_json = COALESCE(excluded.extras_json, autotuner_runs.extras_json),
                    best_config_json = COALESCE(
                        excluded.best_config_json, autotuner_runs.best_config_json
                    ),
                    error = excluded.error,
                    approval_idempotency_key = COALESCE(
                        excluded.approval_idempotency_key,
                        autotuner_runs.approval_idempotency_key
                    )
                """,
                (
                    thread_id,
                    target_id,
                    target_kind,
                    status,
                    stop_reason,
                    resolved_created,
                    now,
                    max_rounds,
                    max_budget_usd,
                    max_total_tokens,
                    base_dev,
                    best_dev,
                    base_hold,
                    best_hold,
                    published_config_path,
                    _safe_json_dumps(apply_result),
                    _safe_json_dumps(usage),
                    _safe_json_dumps(report),
                    _safe_json_dumps(extras),
                    _safe_json_dumps(best_config),
                    error,
                    approval_idempotency_key,
                ),
            )
            self._conn.commit()

    def try_claim_approval(
        self,
        thread_id: str,
        *,
        idempotency_key: str | None = None,
    ) -> tuple[str, dict[str, Any] | None]:
        """Atomically claim approval via DB CAS or return an idempotent replay snapshot.

        Returns one of:
        - ("claimed", None): caller won exclusive right to execute resume/publish.
        - ("idempotent_replay", run_row): already finalized with the same idempotency_key.
        - ("conflict", run_row): already approved/rejected/approving or not awaiting approval.
        - ("not_found", None): thread_id does not exist in RunStore.
        """
        now = _now_iso()
        clean_key = (idempotency_key or "").strip() or None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM autotuner_runs WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            if row is None:
                return "not_found", None

            cur_status = str(row["status"])
            existing_key = row["approval_idempotency_key"]
            if (
                cur_status in {"approved", "rejected"}
                and clean_key is not None
                and existing_key == clean_key
            ):
                return "idempotent_replay", self._row_to_run_dict(row)

            cur = self._conn.execute(
                """
                UPDATE autotuner_runs
                SET status = 'approving',
                    approval_idempotency_key = COALESCE(?, approval_idempotency_key),
                    updated_at = ?
                WHERE thread_id = ? AND status = 'awaiting_approval'
                """,
                (clean_key, now, thread_id),
            )
            self._conn.commit()
            if cur.rowcount == 1:
                return "claimed", None
            latest = self._conn.execute(
                "SELECT * FROM autotuner_runs WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            return "conflict", (self._row_to_run_dict(latest) if latest is not None else None)

    def release_approval_claim(
        self,
        thread_id: str,
        *,
        error: str | None = None,
    ) -> None:
        """Revert an in-flight 'approving' claim back to 'awaiting_approval' on failure."""
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                """
                UPDATE autotuner_runs
                SET status = 'awaiting_approval',
                    approval_idempotency_key = NULL,
                    error = ?,
                    updated_at = ?
                WHERE thread_id = ? AND status = 'approving'
                """,
                (error, now, thread_id),
            )
            self._conn.commit()

    @staticmethod
    def _row_to_run_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "thread_id": row["thread_id"],
            "target_id": row["target_id"],
            "target_kind": row["target_kind"],
            "status": row["status"],
            "stop_reason": row["stop_reason"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "max_rounds": row["max_rounds"],
            "max_budget_usd": row["max_budget_usd"],
            "max_total_tokens": row["max_total_tokens"],
            "baseline_dev_score": row["baseline_dev_score"],
            "best_dev_score": row["best_dev_score"],
            "baseline_holdout_score": row["baseline_holdout_score"],
            "best_holdout_score": row["best_holdout_score"],
            "published_config_path": row["published_config_path"],
            "apply_result": _safe_json_loads(row["apply_result_json"]),
            "usage": _safe_json_loads(row["usage_json"]),
            "report": _safe_json_loads(row["report_json"]),
            "extras": _safe_json_loads(row["extras_json"]),
            "best_config": _safe_json_loads(row["best_config_json"]),
            "error": row["error"],
            "approval_idempotency_key": row["approval_idempotency_key"],
        }

    def get_run(self, thread_id: str) -> dict[str, Any] | None:
        """Load one full persisted run row including report, extras, and usage snapshots."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM autotuner_runs WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_run_dict(row)

    def list_runs(
        self,
        *,
        limit: int = 50,
        target_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return lightweight run summaries ordered newest first."""
        clamped_limit = max(1, min(200, int(limit)))
        sql = """
            SELECT
                thread_id, target_id, target_kind, status, stop_reason,
                created_at, updated_at, max_rounds, max_budget_usd, max_total_tokens,
                baseline_dev_score, best_dev_score,
                baseline_holdout_score, best_holdout_score,
                published_config_path, usage_json, error
            FROM autotuner_runs
        """
        params: list[Any] = []
        if target_id:
            sql += " WHERE target_id = ?"
            params.append(target_id)
        sql += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        params.append(clamped_limit)

        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()

        summaries: list[dict[str, Any]] = []
        for row in rows:
            usage = _safe_json_loads(row["usage_json"]) or {}
            summaries.append(
                {
                    "thread_id": row["thread_id"],
                    "target_id": row["target_id"],
                    "target_kind": row["target_kind"],
                    "status": row["status"],
                    "stop_reason": row["stop_reason"],
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                    "max_rounds": row["max_rounds"],
                    "max_budget_usd": row["max_budget_usd"],
                    "max_total_tokens": row["max_total_tokens"],
                    "baseline_dev_score": row["baseline_dev_score"],
                    "best_dev_score": row["best_dev_score"],
                    "baseline_holdout_score": row["baseline_holdout_score"],
                    "best_holdout_score": row["best_holdout_score"],
                    "published_config_path": row["published_config_path"],
                    "total_calls": int(usage.get("total_calls", 0)),
                    "total_tokens": int(usage.get("total_tokens", 0)),
                    "estimated_cost_usd": float(usage.get("estimated_cost_usd", 0.0)),
                    "actual_cost_usd": float(usage.get("actual_cost_usd", 0.0)),
                    "budget_exceeded": bool(usage.get("budget_exceeded", False)),
                    "error": row["error"],
                }
            )
        return summaries

    def get_latest_best_configs(self) -> dict[str, dict[str, Any]]:
        """Recover the most recent best_config per target_id across process restarts."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT target_id, best_config_json
                FROM autotuner_runs
                WHERE best_config_json IS NOT NULL
                ORDER BY updated_at DESC, rowid DESC
                """
            ).fetchall()

        latest: dict[str, dict[str, Any]] = {}
        for row in rows:
            tid = str(row["target_id"])
            if tid in latest:
                continue
            cfg = _safe_json_loads(row["best_config_json"])
            if isinstance(cfg, dict):
                latest[tid] = cfg
        return latest

    def record_audit_event(
        self,
        *,
        event_type: str,
        actor: str,
        thread_id: str | None = None,
        target_id: str | None = None,
        decision: str | None = None,
        apply_mode: str | None = None,
        destination: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> int:
        """Persist an append-only audit log event and return its row id."""
        now = _now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO autotuner_audit_logs (
                    created_at, event_type, actor, thread_id, target_id,
                    decision, apply_mode, destination, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    event_type,
                    actor,
                    thread_id,
                    target_id,
                    decision,
                    apply_mode,
                    destination,
                    _safe_json_dumps(details),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def update_audit_event(
        self,
        audit_id: int,
        *,
        event_type: str,
        decision: str | None = None,
        destination: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Finalize a pending audit intent row with outcome details."""
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                """
                UPDATE autotuner_audit_logs
                SET created_at = ?,
                    event_type = ?,
                    decision = ?,
                    destination = ?,
                    details_json = ?
                WHERE id = ?
                """,
                (
                    now,
                    event_type,
                    decision,
                    destination,
                    _safe_json_dumps(details),
                    int(audit_id),
                ),
            )
            self._conn.commit()

    def list_audit_logs(
        self,
        *,
        limit: int = 50,
        thread_id: str | None = None,
        target_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return persisted audit log entries ordered newest first."""
        clamped_limit = max(1, min(200, int(limit)))
        sql = """
            SELECT
                id, created_at, event_type, actor, thread_id, target_id,
                decision, apply_mode, destination, details_json
            FROM autotuner_audit_logs
        """
        clauses: list[str] = []
        params: list[Any] = []
        if thread_id:
            clauses.append("thread_id = ?")
            params.append(thread_id)
        if target_id:
            clauses.append("target_id = ?")
            params.append(target_id)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
        params.append(clamped_limit)

        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()

        return [
            {
                "id": int(row["id"]),
                "created_at": row["created_at"],
                "event_type": row["event_type"],
                "actor": row["actor"],
                "thread_id": row["thread_id"],
                "target_id": row["target_id"],
                "decision": row["decision"],
                "apply_mode": row["apply_mode"],
                "destination": row["destination"],
                "details": _safe_json_loads(row["details_json"]),
            }
            for row in rows
        ]

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                try:
                    self._conn.close()
                except Exception:
                    pass


def _extract_score(report: dict[str, Any] | None, metrics_key: str) -> float | None:
    if not isinstance(report, dict):
        return None
    metrics = report.get(metrics_key)
    if not isinstance(metrics, dict):
        return None
    val = metrics.get("composite_score")
    return float(val) if val is not None else None
