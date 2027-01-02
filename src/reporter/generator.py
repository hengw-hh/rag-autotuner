"""Markdown & JSON comparison report generator with Multi-Agent Diagnosis & Arbitration Trace."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from src.evaluator.statistics import compute_paired_significance, evaluate_generalization
from src.schemas.config import RAGConfig
from src.schemas.eval import EvalMetrics, SampleEvalResult
from src.schemas.report import (
    ArbitrationTraceEntry,
    BadCaseComparison,
    ComparisonReport,
    HoldoutProvenance,
    ParamDiff,
    RoundSummary,
    SpecialistTraceEntry,
)


def _pct_delta(base: float, new: float) -> float:
    if base == 0:
        return 0.0
    return round(((new - base) / base) * 100.0, 2)


def build_comparison_report(
    thread_id: str,
    baseline_config: RAGConfig,
    best_config: RAGConfig,
    baseline_dev_metrics: EvalMetrics,
    best_dev_metrics: EvalMetrics,
    baseline_holdout_metrics: EvalMetrics,
    best_holdout_metrics: EvalMetrics,
    baseline_dev_samples: list[SampleEvalResult],
    best_dev_samples: list[SampleEvalResult],
    round_summaries: list[RoundSummary],
    specialist_traces: list[SpecialistTraceEntry],
    arbitration_traces: list[ArbitrationTraceEntry],
    stop_reason: str = "",
    approval_status: str = "pending",
    usage_summary: dict[str, object] | None = None,
    holdout_provenance: HoldoutProvenance | None = None,
    baseline_holdout_samples: list[SampleEvalResult] | None = None,
    best_holdout_samples: list[SampleEvalResult] | None = None,
    num_candidates: int = 1,
) -> ComparisonReport:
    """Assemble the strongly-typed ComparisonReport model."""
    base_dict = baseline_config.normalized_dict()
    best_dict = best_config.normalized_dict()
    diffs = [
        ParamDiff(param=k, baseline=base_dict[k], best=best_dict[k])
        for k in base_dict
        if base_dict[k] != best_dict[k]
    ]

    best_by_id = {s.sample_id: s for s in best_dev_samples}
    bad_case_pairs: list[BadCaseComparison] = []
    paired_base_scores: list[float] = []
    paired_best_scores: list[float] = []
    for base_s in baseline_dev_samples:
        best_s = best_by_id.get(base_s.sample_id)
        if best_s is None:
            continue
        paired_base_scores.append(base_s.sample_score)
        paired_best_scores.append(best_s.sample_score)
        if base_s.failure_category is not None or best_s.sample_score != base_s.sample_score:
            bad_case_pairs.append(
                BadCaseComparison(
                    sample_id=base_s.sample_id,
                    query=base_s.query,
                    failure_category=base_s.failure_category,
                    baseline_score=base_s.sample_score,
                    best_score=best_s.sample_score,
                    baseline_answer=base_s.answer,
                    best_answer=best_s.answer,
                    baseline_docs=list(base_s.retrieved_doc_ids),
                    best_docs=list(best_s.retrieved_doc_ids),
                    expected_docs=list(base_s.expected_doc_ids),
                )
            )

    bad_case_pairs.sort(
        key=lambda item: (item.best_score - item.baseline_score, -item.baseline_score),
        reverse=True,
    )

    lat_delta_ms = round(best_dev_metrics.p95_latency_ms - baseline_dev_metrics.p95_latency_ms, 2)
    lat_delta_pct = _pct_delta(baseline_dev_metrics.p95_latency_ms, best_dev_metrics.p95_latency_ms)
    tok_delta = round(best_dev_metrics.avg_total_tokens - baseline_dev_metrics.avg_total_tokens, 2)
    tok_delta_pct = _pct_delta(
        baseline_dev_metrics.avg_total_tokens, best_dev_metrics.avg_total_tokens
    )

    dev_significance = compute_paired_significance(
        paired_base_scores,
        paired_best_scores,
        num_candidates=max(1, int(num_candidates)),
    )

    holdout_significance = None
    if baseline_holdout_samples and best_holdout_samples:
        best_hold_by_id = {s.sample_id: s for s in best_holdout_samples}
        hold_base_scores: list[float] = []
        hold_best_scores: list[float] = []
        for base_hs in baseline_holdout_samples:
            best_hs = best_hold_by_id.get(base_hs.sample_id)
            if best_hs is None:
                continue
            hold_base_scores.append(base_hs.sample_score)
            hold_best_scores.append(best_hs.sample_score)
        holdout_significance = compute_paired_significance(hold_base_scores, hold_best_scores)

    generalization_check = evaluate_generalization(
        baseline_dev_metrics.composite_score,
        best_dev_metrics.composite_score,
        baseline_holdout_metrics.composite_score,
        best_holdout_metrics.composite_score,
    )

    return ComparisonReport(
        thread_id=thread_id,
        generated_at=datetime.now(UTC).isoformat(),
        baseline_config=baseline_config,
        best_config=best_config,
        param_diffs=diffs,
        baseline_dev_metrics=baseline_dev_metrics,
        best_dev_metrics=best_dev_metrics,
        baseline_holdout_metrics=baseline_holdout_metrics,
        best_holdout_metrics=best_holdout_metrics,
        latency_delta_ms=lat_delta_ms,
        latency_delta_pct=lat_delta_pct,
        tokens_delta=tok_delta,
        tokens_delta_pct=tok_delta_pct,
        top_bad_cases=bad_case_pairs[:5],
        round_summaries=round_summaries,
        specialist_traces=specialist_traces,
        arbitration_traces=arbitration_traces,
        usage_summary=dict(usage_summary) if usage_summary else None,
        dev_significance=dev_significance,
        holdout_significance=holdout_significance,
        generalization_check=generalization_check,
        holdout_provenance=holdout_provenance,
        approval_status=approval_status,  # type: ignore[arg-type]
        stop_reason=stop_reason,
    )


def render_markdown_report(report: ComparisonReport) -> str:
    """Render a comprehensive Markdown report with metrics, diffs, bad cases, and agent trace."""
    lines: list[str] = [
        f"# Enterprise RAG AutoTuner 对比报告 (`{report.thread_id}`)",
        "",
        f"- **生成时间**: `{report.generated_at}`",
        f"- **审批状态**: `{report.approval_status}`",
        f"- **停止原因**: {report.stop_reason or 'Completed'}",
        "",
        "## 1. Baseline vs Best 指标对比（Dev & Holdout 盲测）",
        "",
        "| 指标 | Dev Baseline | Dev Best | Dev Delta | Holdout Baseline | Holdout Best | Holdout Delta |",  # noqa: E501
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    metric_rows = [
        ("Composite Score", "composite_score", ".4f"),
        ("Recall@K", "recall_at_k", ".4f"),
        ("MRR", "mrr", ".4f"),
        ("NDCG@K", "ndcg_at_k", ".4f"),
        ("Faithfulness", "faithfulness", ".4f"),
        ("Abstain Accuracy", "abstain_accuracy", ".4f"),
        ("P95 Latency (ms)", "p95_latency_ms", ".2f"),
        ("Avg Total Tokens", "avg_total_tokens", ".1f"),
    ]
    for label, field, fmt in metric_rows:
        db = float(getattr(report.baseline_dev_metrics, field))
        dt = float(getattr(report.best_dev_metrics, field))
        hb = float(getattr(report.baseline_holdout_metrics, field))
        ht = float(getattr(report.best_holdout_metrics, field))
        lines.append(
            f"| {label} | {db:{fmt}} | {dt:{fmt}} | {dt - db:+{fmt}} | "
            f"{hb:{fmt}} | {ht:{fmt}} | {ht - hb:+{fmt}} |"
        )

    lines.extend(
        [
            "",
            f"- **Dev 延迟变化**: `{report.latency_delta_ms:+.2f} ms` (`{report.latency_delta_pct:+.2f}%`)",  # noqa: E501
            f"- **Dev Token 变化**: `{report.tokens_delta:+.2f}` (`{report.tokens_delta_pct:+.2f}%`)",  # noqa: E501
            f"- **护栏违约状态**: Dev=`{report.best_dev_metrics.guardrail_violated}`, "
            f"Holdout=`{report.best_holdout_metrics.guardrail_violated}`",
        ]
    )

    if report.holdout_provenance is not None:
        hp = report.holdout_provenance
        lines.extend(
            [
                "",
                "### 盲测来源与考官溯源",
                "",
                f"- **盲测模式**: `{hp.mode}` | **考官模型**: `{hp.examiner_model}`",
                f"- **题量统计**: `{hp.sample_count}` 题"
                f"（含不可回答负样本 `{hp.unanswerable_count}` 题）",
                f"- **题目指纹**: `{hp.fingerprint}` | **生成时间**: `{hp.generated_at}`",
            ]
        )
        if hp.snapshot_path:
            lines.append(f"- **审计快照**: `{hp.snapshot_path}`")
        if hp.notes:
            lines.append(f"- **说明**: {hp.notes}")

    if report.dev_significance or report.holdout_significance or report.generalization_check:
        lines.extend(["", "### 统计显著性与泛化校验", ""])
        if report.dev_significance is not None:
            sig = report.dev_significance
            adj_info = (
                f", adj_p=`{sig.adjusted_p_value:.4f}` (m={sig.num_candidates})"
                if sig.adjusted_p_value is not None and sig.num_candidates > 1
                else ""
            )
            lines.append(
                f"- **Dev 配对显著性 (Bootstrap 95% CI)**: `{sig.verdict}` | "
                f"mean_delta=`{sig.mean_delta:+.4f}`, "
                f"95% CI=`[{sig.ci_low:+.4f}, {sig.ci_high:+.4f}]`, "
                f"p=`{sig.p_value:.4f}`{adj_info}, "
                f"W/L/T=`{sig.wins}/{sig.losses}/{sig.ties}` (n={sig.sample_count})"
            )
        if report.holdout_significance is not None:
            hsig = report.holdout_significance
            lines.append(
                f"- **Holdout 盲测配对显著性 (Bootstrap 95% CI)**: `{hsig.verdict}` | "
                f"mean_delta=`{hsig.mean_delta:+.4f}`, "
                f"95% CI=`[{hsig.ci_low:+.4f}, {hsig.ci_high:+.4f}]`, "
                f"p=`{hsig.p_value:.4f}`, "
                f"W/L/T=`{hsig.wins}/{hsig.losses}/{hsig.ties}` (n={hsig.sample_count})"
            )
        if report.generalization_check is not None:
            gen = report.generalization_check
            lines.append(
                f"- **Dev vs Holdout 泛化校验**: `{gen.status}` | "
                f"Dev Delta=`{gen.dev_delta:+.4f}`, "
                f"Holdout Delta=`{gen.holdout_delta:+.4f}`, "
                f"Gap=`{gen.generalization_gap:+.4f}` — {gen.summary}"
            )

    lines.extend(
        [
            "",
            "## 2. 参数变更明细（Parameter Diff）",
            "",
        ]
    )

    if report.param_diffs:
        lines.extend(["| 参数 | Baseline | Best |", "| --- | --- | --- |"])
        for diff in report.param_diffs:
            lines.append(f"| `{diff.param}` | `{diff.baseline}` | `{diff.best}` |")
    else:
        lines.append("_无参数变更（保持 Baseline 配置）。_")

    lines.extend(["", "## 3. Top 5 Bad Case 修复前后对照", ""])
    if report.top_bad_cases:
        for idx, case in enumerate(report.top_bad_cases, start=1):
            cat = case.failure_category.value if case.failure_category else "N/A"
            lines.extend(
                [
                    f"### {idx}. `{case.sample_id}` ({cat}) — Score `{case.baseline_score:.2f}` → `{case.best_score:.2f}`",  # noqa: E501
                    f"- **Query**: {case.query}",
                    f"- **Expected Docs**: `{case.expected_docs}`",
                    f"- **Docs Before → After**: `{case.baseline_docs}` → `{case.best_docs}`",
                    f"- **Baseline Answer**: {case.baseline_answer[:220]}",
                    f"- **Best Answer**: {case.best_answer[:220]}",
                    "",
                ]
            )
    else:
        lines.append("_未发现需要对比的 Bad Case。_")

    lines.extend(["## 4. 多 Agent 诊断与仲裁轨迹", ""])
    rounds = sorted(
        {
            *(t.round_num for t in report.specialist_traces),
            *(a.round_num for a in report.arbitration_traces),
            *(r.round_num for r in report.round_summaries),
        }
    )
    for rnum in rounds:
        lines.append(f"### Round {rnum}")
        for trace in [t for t in report.specialist_traces if t.round_num == rnum]:
            if trace.skipped:
                lines.append(f"- **{trace.specialist}** (SKIPPED): {trace.skip_reason}")
            else:
                lines.append(
                    f"- **{trace.specialist}** (tool_steps={trace.tool_steps_used}, "
                    f"confidence={trace.confidence:.2f}): {trace.rationale}"
                )
                lines.append(f"  - Proposed Changes: `{trace.proposed_changes}`")
                for tc in trace.tool_calls:
                    lines.append(
                        f"  - Tool Step {tc.get('step')}: `{tc.get('tool_name')}` → "
                        f"{tc.get('result_summary')}"
                    )

        for arb in [a for a in report.arbitration_traces if a.round_num == rnum]:
            lines.append(f"- **budget_arbitrator**: {arb.summary}")
            for conflict in arb.conflicts:
                lines.append(
                    f"  - Conflict `{conflict.get('conflict_type')}`: "
                    f"{conflict.get('description')} → Strategy: {conflict.get('resolution_strategy')}"  # noqa: E501
                )
            for cand in arb.selected_candidates:
                lines.append(
                    f"  - Candidate `{cand.get('label')}` ({cand.get('strategy')}): "
                    f"`{cand.get('config')}`"
                )

        for summary in [s for s in report.round_summaries if s.round_num == rnum]:
            lines.append(
                f"- **Round Outcome**: candidates={summary.candidate_count}, "
                f"best_dev_score=`{summary.best_dev_score:.4f}`, improved=`{summary.improved}`"
            )
        lines.append("")

    if report.usage_summary:
        u = report.usage_summary
        lines.extend(
            [
                "## 5. 本次审查 API 与 Token 消耗账单",
                "",
                f"- **计费说明**: {u.get('pricing_note', '')}",
                f"- **总调用次数**: `{u.get('total_calls', 0)}` | "
                f"**总 Tokens**: `{u.get('total_tokens', 0)}` "
                f"(`{u.get('total_prompt_tokens', 0)}` in / "
                f"`{u.get('total_completion_tokens', 0)}` out)",
                f"- **参考估算费用**: `${float(u.get('estimated_cost_usd', 0.0)):.4f}` "
                f"(`¥{float(u.get('estimated_cost_cny', 0.0)):.3f}`) | "
                f"**实际云端支出**: `${float(u.get('actual_cost_usd', 0.0)):.4f}`",
            ]
        )
        if u.get("budget_exceeded"):
            lines.append(
                f"- **预算熔断已触发**: {u.get('budget_exceeded_reason', 'Budget limit reached')}"
            )
        elif u.get("max_budget_usd") is not None or u.get("max_total_tokens") is not None:
            lines.append(
                f"- **预算上限**: max_budget_usd=`{u.get('max_budget_usd')}`, "
                f"max_total_tokens=`{u.get('max_total_tokens')}` (未触发熔断)"
            )
        lines.extend(
            [
                "",
                "| API 类别 | 调用次数 | Input Tokens | Output Tokens | Total Tokens | 占比 | 参考估算 (USD) |",  # noqa: E501
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in u.get("breakdown", []):
            lines.append(
                f"| {row.get('label', row.get('category'))} | {row.get('calls', 0)} | "
                f"{row.get('prompt_tokens', 0)} | {row.get('completion_tokens', 0)} | "
                f"{row.get('total_tokens', 0)} | {float(row.get('token_share_pct', 0.0)):.1f}% | "
                f"${float(row.get('estimated_cost_usd', 0.0)):.5f} |"
            )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def write_report_files(
    report: ComparisonReport,
    report_dir: Path = Path("reports"),
) -> tuple[Path, Path]:
    """Persist ComparisonReport as both JSON and Markdown under report_dir."""
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / f"{report.thread_id}.json"
    md_path = report_dir / f"{report.thread_id}.md"

    json_path.write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, md_path
