"""Thread-safe, run-scoped API call, token, and cost telemetry tracker."""

from __future__ import annotations

import contextvars
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

from pydantic import BaseModel, Field

UsageCategory = Literal[
    "rag_generation",
    "faithfulness_judge",
    "multi_agent_reasoning",
    "query_rewrite",
    "embedding",
    "rerank",
    "external_http_query",
    "holdout_examiner",
]

CATEGORY_LABELS: dict[str, str] = {
    "rag_generation": "RAG 答案生成 (LLM)",
    "faithfulness_judge": "忠实度裁判 (LLM Judge)",
    "multi_agent_reasoning": "多 Agent 诊断与仲裁 (LLM)",
    "query_rewrite": "Query 改写 (LLM)",
    "embedding": "向量编码 (Embedding)",
    "rerank": "精排重打分 (Rerank)",
    "external_http_query": "外部 HTTP RAG 查询",
    "holdout_examiner": "盲测考官出题 (Examiner LLM)",
}

_ACTIVE_TRACKER: contextvars.ContextVar[UsageTracker | None] = contextvars.ContextVar(
    "rag_autotuner_usage_tracker",
    default=None,
)


class BudgetExceededException(RuntimeError):
    """Raised immediately before a model call when hard USD or token budget cap is exceeded."""

    def __init__(self, reason: str, summary: RunUsageSummary | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.summary = summary


class RunCancelledException(RuntimeError):
    """Raised when a running tuning job is cancelled via cancel_event."""


class CategoryUsage(BaseModel):
    """Per-API-category call, token, and estimated cost breakdown."""

    category: str
    label: str
    calls: int = Field(ge=0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    token_share_pct: float = Field(ge=0.0, le=100.0)
    estimated_cost_usd: float = Field(ge=0.0)


class RunUsageSummary(BaseModel):
    """Complete API & token billing summary for one auto-tuning run."""

    mock_mode: bool = True
    local_only: bool = False
    pricing_note: str = ""
    total_calls: int = Field(ge=0)
    total_prompt_tokens: int = Field(ge=0)
    total_completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    estimated_cost_usd: float = Field(ge=0.0)
    estimated_cost_cny: float = Field(ge=0.0)
    actual_cost_usd: float = Field(ge=0.0)
    max_budget_usd: float | None = Field(default=None, gt=0.0)
    max_total_tokens: int | None = Field(default=None, ge=1)
    budget_exceeded: bool = False
    budget_exceeded_reason: str = ""
    judge_parse_errors: int = Field(default=0, ge=0)
    breakdown: list[CategoryUsage] = Field(default_factory=list)


def _optional_float_env(name: str) -> float | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    val = float(raw)
    return val if val > 0.0 else None


def _optional_int_env(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    val = int(raw)
    return val if val >= 1 else None


class UsageTracker:
    """Thread-safe accumulator tracking every API call and token inside a run scope."""

    def __init__(
        self,
        mock_mode: bool = True,
        max_budget_usd: float | None = None,
        max_total_tokens: int | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        self.mock_mode = mock_mode
        self._lock = threading.Lock()
        self._stats: dict[str, dict[str, int]] = {}
        self._has_cloud_call = False
        self._has_local_call = False
        self._judge_parse_errors = 0
        self._budget_tripped = False
        self._budget_tripped_reason = ""
        self.cancel_event = cancel_event

        self.llm_in_per_1m = float(os.getenv("LLM_INPUT_PRICE_PER_1M", "0.15"))
        self.llm_out_per_1m = float(os.getenv("LLM_OUTPUT_PRICE_PER_1M", "0.60"))
        self.embed_per_1m = float(os.getenv("EMBED_PRICE_PER_1M", "0.02"))
        self.rerank_per_1k = float(os.getenv("RERANK_PRICE_PER_1K_CALLS", "1.0"))
        self.usd_to_cny = float(os.getenv("USD_TO_CNY_RATE", "7.25"))
        self.max_budget_usd = (
            _optional_float_env("MAX_BUDGET_USD")
            if max_budget_usd is None
            else float(max_budget_usd)
        )
        self.max_total_tokens = (
            _optional_int_env("MAX_TOTAL_TOKENS")
            if max_total_tokens is None
            else int(max_total_tokens)
        )

    def record(
        self,
        category: UsageCategory,
        *,
        calls: int = 1,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        is_local: bool = False,
    ) -> None:
        with self._lock:
            bucket = self._stats.setdefault(
                category,
                {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0},
            )
            bucket["calls"] += max(0, int(calls))
            bucket["prompt_tokens"] += max(0, int(prompt_tokens))
            bucket["completion_tokens"] += max(0, int(completion_tokens))
            if is_local:
                self._has_local_call = True
            elif not self.mock_mode:
                self._has_cloud_call = True

    def record_judge_parse_error(self, count: int = 1) -> None:
        with self._lock:
            self._judge_parse_errors += max(0, int(count))

    def _category_cost_usd(
        self,
        category: str,
        calls: int,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> float:
        if category == "embedding":
            return (prompt_tokens / 1_000_000.0) * self.embed_per_1m
        if category == "rerank":
            return (calls / 1000.0) * self.rerank_per_1k
        if category == "external_http_query":
            return 0.0
        return (prompt_tokens / 1_000_000.0) * self.llm_in_per_1m + (
            completion_tokens / 1_000_000.0
        ) * self.llm_out_per_1m

    def _evaluate_budget(self, est_usd: float, total_tokens: int) -> tuple[bool, str]:
        reasons: list[str] = []
        if self.max_total_tokens is not None and total_tokens >= self.max_total_tokens:
            reasons.append(
                f"total tokens {total_tokens:,} >= max_total_tokens {self.max_total_tokens:,}"
            )
        if self.max_budget_usd is not None and est_usd >= self.max_budget_usd:
            reasons.append(
                f"estimated cost ${est_usd:.4f} >= max_budget_usd ${self.max_budget_usd:.4f}"
            )
        if reasons:
            return True, "; ".join(reasons)
        return False, ""

    def before_call(
        self,
        category: UsageCategory,
        *,
        estimated_prompt_tokens: int = 0,
        estimated_completion_tokens: int = 0,
    ) -> None:
        """Pre-flight budget & cancellation gate called BEFORE every model invocation."""
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise RunCancelledException("Run cancelled before model call.")

        if self.max_budget_usd is None and self.max_total_tokens is None:
            return

        with self._lock:
            snapshot = {k: dict(v) for k, v in self._stats.items()}
            already_tripped = self._budget_tripped
            tripped_reason = self._budget_tripped_reason

        if already_tripped:
            raise BudgetExceededException(tripped_reason or "Budget cap exceeded.")

        cur_tokens = sum(v["prompt_tokens"] + v["completion_tokens"] for v in snapshot.values())
        cur_usd = sum(
            self._category_cost_usd(cat, v["calls"], v["prompt_tokens"], v["completion_tokens"])
            for cat, v in snapshot.items()
        )
        exceeded, reason = self._evaluate_budget(cur_usd, cur_tokens)
        if not exceeded and (estimated_prompt_tokens > 0 or estimated_completion_tokens > 0):
            proj_tokens = (
                cur_tokens + max(0, int(estimated_prompt_tokens))
                + max(0, int(estimated_completion_tokens))
            )
            add_usd = self._category_cost_usd(
                category,
                1,
                max(0, int(estimated_prompt_tokens)),
                max(0, int(estimated_completion_tokens)),
            )
            # Block pre-emptively if projected call would exceed configured cap
            # (allow first call only if it fits within budget; block strictly if already > 0 or
            # single projected call exceeds hard cap)
            proj_exceeded, proj_reason = self._evaluate_budget(cur_usd + add_usd, proj_tokens)
            if proj_exceeded and cur_tokens > 0:
                exceeded, reason = True, proj_reason

        if exceeded:
            with self._lock:
                self._budget_tripped = True
                self._budget_tripped_reason = reason
            raise BudgetExceededException(reason, summary=self.summary())

    def check_budget(self) -> tuple[bool, str]:
        """Return (exceeded, reason) when configured hard token or USD caps are reached."""
        if self.max_budget_usd is None and self.max_total_tokens is None:
            return False, ""
        with self._lock:
            if self._budget_tripped:
                return True, self._budget_tripped_reason
            snapshot = {k: dict(v) for k, v in self._stats.items()}
        total_tokens = sum(v["prompt_tokens"] + v["completion_tokens"] for v in snapshot.values())
        est_usd = sum(
            self._category_cost_usd(cat, v["calls"], v["prompt_tokens"], v["completion_tokens"])
            for cat, v in snapshot.items()
        )
        return self._evaluate_budget(est_usd, total_tokens)

    def summary(self) -> RunUsageSummary:
        with self._lock:
            snapshot = {k: dict(v) for k, v in self._stats.items()}
            has_cloud = self._has_cloud_call
            has_local = self._has_local_call
            judge_parse_errors = self._judge_parse_errors

        total_calls = sum(v["calls"] for v in snapshot.values())
        total_prompt = sum(v["prompt_tokens"] for v in snapshot.values())
        total_comp = sum(v["completion_tokens"] for v in snapshot.values())
        total_tokens = total_prompt + total_comp

        breakdown: list[CategoryUsage] = []
        est_usd = 0.0
        for cat, vals in snapshot.items():
            c_calls = vals["calls"]
            c_in = vals["prompt_tokens"]
            c_out = vals["completion_tokens"]
            c_tot = c_in + c_out
            cost = self._category_cost_usd(cat, c_calls, c_in, c_out)
            est_usd += cost
            share = round((c_tot / total_tokens) * 100.0, 1) if total_tokens > 0 else 0.0
            breakdown.append(
                CategoryUsage(
                    category=cat,
                    label=CATEGORY_LABELS.get(cat, cat),
                    calls=c_calls,
                    prompt_tokens=c_in,
                    completion_tokens=c_out,
                    total_tokens=c_tot,
                    token_share_pct=share,
                    estimated_cost_usd=round(cost, 6),
                )
            )
        breakdown.sort(key=lambda item: (item.total_tokens, item.calls), reverse=True)

        local_only = has_local and not has_cloud
        actual_usd = 0.0 if (self.mock_mode or local_only) else round(est_usd, 6)
        if self.mock_mode and local_only:
            note = (
                "本机 Ollama + 离线 Mock 模式：实际云端费用 $0.00"
                "（下表为按 gpt-4o-mini / embedding 公开价折算的参考估算）。"
            )
        elif self.mock_mode:
            note = (
                "当前为 MOCK_MODE=true 离线模式：实际云端费用 $0.00"
                "（下表为切换到真实 API 后的参考估算，按 $0.15/1M in, $0.60/1M out）。"
            )
        elif local_only:
            note = "全部调用命中本机 Ollama / 本地服务：实际云端费用 $0.00。"
        else:
            note = (
                f"真实 API 模式估算单价：LLM ${self.llm_in_per_1m}/1M in, "
                f"${self.llm_out_per_1m}/1M out；Embedding ${self.embed_per_1m}/1M。"
            )

        budget_exceeded, budget_reason = self._evaluate_budget(est_usd, total_tokens)
        with self._lock:
            if self._budget_tripped and not budget_exceeded:
                budget_exceeded = True
                budget_reason = self._budget_tripped_reason

        return RunUsageSummary(
            mock_mode=self.mock_mode,
            local_only=local_only,
            pricing_note=note,
            total_calls=total_calls,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_comp,
            total_tokens=total_tokens,
            estimated_cost_usd=round(est_usd, 6),
            estimated_cost_cny=round(est_usd * self.usd_to_cny, 4),
            actual_cost_usd=actual_usd,
            max_budget_usd=self.max_budget_usd,
            max_total_tokens=self.max_total_tokens,
            budget_exceeded=budget_exceeded,
            budget_exceeded_reason=budget_reason,
            judge_parse_errors=judge_parse_errors,
            breakdown=breakdown,
        )


def get_active_tracker() -> UsageTracker | None:
    """Return the active run's UsageTracker if inside a usage_scope."""
    return _ACTIVE_TRACKER.get()


def check_budget_before_call(
    category: UsageCategory,
    *,
    estimated_prompt_tokens: int = 0,
    estimated_completion_tokens: int = 0,
) -> None:
    """Enforce real-time budget & cancellation guard in the active usage_scope."""
    tracker = _ACTIVE_TRACKER.get()
    if tracker is not None:
        tracker.before_call(
            category,
            estimated_prompt_tokens=estimated_prompt_tokens,
            estimated_completion_tokens=estimated_completion_tokens,
        )


def record_usage(
    category: UsageCategory,
    *,
    calls: int = 1,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    is_local: bool = False,
) -> None:
    """Record API & token usage into the active run tracker (no-op if outside scope)."""
    tracker = _ACTIVE_TRACKER.get()
    if tracker is not None:
        tracker.record(
            category,
            calls=calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            is_local=is_local,
        )


def record_judge_parse_error(count: int = 1) -> None:
    """Record an LLM judge JSON parse failure in the active run tracker."""
    tracker = _ACTIVE_TRACKER.get()
    if tracker is not None:
        tracker.record_judge_parse_error(count=count)


@contextmanager
def usage_scope(tracker: UsageTracker) -> Iterator[UsageTracker]:
    """Bind tracker to current contextvars context for the duration of a workflow run."""
    token = _ACTIVE_TRACKER.set(tracker)
    try:
        yield tracker
    finally:
        _ACTIVE_TRACKER.reset(token)
