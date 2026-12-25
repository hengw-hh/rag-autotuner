"""Reproducible side-by-side benchmark harness for weighted vs RRF hybrid RAG configs."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluator.runner import EvaluationRunner, load_eval_samples  # noqa: E402
from src.evaluator.statistics import (  # noqa: E402
    compute_paired_significance,
    evaluate_generalization,
)
from src.rag_engine.clients import ModelClients  # noqa: E402
from src.rag_engine.indexer import DualIndexStore, get_index_store  # noqa: E402
from src.rag_engine.pipeline import RAGPipeline  # noqa: E402
from src.rag_engine.usage import UsageTracker, usage_scope  # noqa: E402
from src.schemas.config import RAGConfig  # noqa: E402

DEFAULT_TUNED_WEIGHTED_CONFIG = RAGConfig(
    index_profile="chunk_1024",
    fusion_strategy="weighted",
    rrf_k=60,
    bm25_weight=0.5,
    vector_weight=0.5,
    recall_top_k=10,
    rerank_top_k=3,
    rerank_threshold=0.37,
    enable_query_rewrite=False,
    max_context_tokens=1500,
)


def _load_tuned_weighted_config(tuned_path: str | Path | None) -> RAGConfig:
    if tuned_path is not None:
        candidate = Path(tuned_path)
        if candidate.is_file():
            loaded = RAGConfig.from_yaml(candidate)
            return loaded.model_copy(update={"fusion_strategy": "weighted"})
    return DEFAULT_TUNED_WEIGHTED_CONFIG.model_copy()


def render_benchmark_markdown(report: dict[str, Any]) -> str:
    """Render a concise Markdown comparison table across all evaluated strategies."""
    lines: list[str] = [
        "# RAG AutoTuner Benchmark Report",
        "",
        f"- **Generated At**: `{report['generated_at']}`",
        f"- **Mode**: `{report['mode']}` (`mock_mode={report['mock_mode']}`)",
        f"- **Datasets**: Dev=`{report['dev_set']}` ({report['dev_sample_count']} samples), "
        f"Holdout=`{report['holdout_set']}` ({report['holdout_sample_count']} samples)",
        "",
        "## Strategy Comparison (Dev & Blind Holdout)",
        "",
        "| Strategy | Fusion | Dev Composite | Dev Recall@K | Dev MRR | Dev NDCG@K | "
        "Dev Faithfulness | Holdout Composite | Holdout NDCG@K | Dev P95 (ms) | "
        "Usage Calls | Usage Tokens | Est. USD |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: |",
    ]

    strategies: dict[str, dict[str, Any]] = report["strategies"]
    for name in ("baseline_weighted", "tuned_weighted", "tuned_rrf"):
        entry = strategies[name]
        cfg = entry["config"]
        dm = entry["dev_metrics"]
        hm = entry["holdout_metrics"]
        usage = entry["usage"]
        fusion_label = (
            f"rrf (k={cfg['rrf_k']})" if cfg["fusion_strategy"] == "rrf" else "weighted"
        )
        lines.append(
            f"| `{name}` | `{fusion_label}` | {dm['composite_score']:.4f} | "
            f"{dm['recall_at_k']:.4f} | {dm['mrr']:.4f} | {dm['ndcg_at_k']:.4f} | "
            f"{dm['faithfulness']:.4f} | {hm['composite_score']:.4f} | "
            f"{hm['ndcg_at_k']:.4f} | {dm['p95_latency_ms']:.2f} | "
            f"{usage['total_calls']} | {usage['total_tokens']} | "
            f"${usage['estimated_cost_usd']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Statistical Significance & Generalization (vs `baseline_weighted`)",
            "",
            "| Strategy | Dev Mean Delta | 95% CI | p-value | W/L/T | Significance | "
            "Holdout Delta | Gen Gap | Generalization |",
            "| --- | ---: | --- | ---: | --- | --- | ---: | ---: | --- |",
        ]
    )

    for name in ("tuned_weighted", "tuned_rrf"):
        entry = strategies[name]
        sig = entry["dev_significance"]
        gen = entry["generalization_check"]
        lines.append(
            f"| `{name}` | {sig['mean_delta']:+.4f} | "
            f"[{sig['ci_low']:+.4f}, {sig['ci_high']:+.4f}] | "
            f"{sig['p_value']:.4f} | {sig['wins']}/{sig['losses']}/{sig['ties']} | "
            f"`{sig['verdict']}` | {gen['holdout_delta']:+.4f} | "
            f"{gen['generalization_gap']:+.4f} | `{gen['status']}` |"
        )

    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    *,
    mock_mode: bool = True,
    dev_set: str | Path = Path("data/eval_sets/dev.jsonl"),
    holdout_set: str | Path = Path("data/eval_sets/holdout.jsonl"),
    baseline_path: str | Path = Path("configs/baseline.yaml"),
    tuned_path: str | Path | None = None,
    rrf_k: int = 60,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
    storage_dir: str | Path | None = None,
    docs_dir: str | Path = Path("data/docs"),
) -> dict[str, Any]:
    """Evaluate baseline_weighted, tuned_weighted, and tuned_rrf on Dev and blind Holdout."""
    dev_samples = load_eval_samples(dev_set)
    holdout_samples = load_eval_samples(holdout_set)

    baseline_cfg = RAGConfig.from_yaml(baseline_path).model_copy(
        update={"fusion_strategy": "weighted"}
    )
    tuned_weighted_cfg = _load_tuned_weighted_config(tuned_path)
    tuned_rrf_cfg = tuned_weighted_cfg.model_copy(
        update={"fusion_strategy": "rrf", "rrf_k": rrf_k}
    )

    clients = ModelClients(mock_mode=mock_mode)
    dedicated_store: DualIndexStore | None = None
    if storage_dir is not None:
        dedicated_store = DualIndexStore(
            docs_dir=Path(docs_dir),
            storage_dir=Path(storage_dir),
            clients=clients,
        )
        store = dedicated_store
    else:
        store = get_index_store(docs_dir=Path(docs_dir), clients=clients)

    try:
        pipeline = RAGPipeline(index_store=store, clients=clients)
        runner = EvaluationRunner(pipeline=pipeline)

        strategy_configs: list[tuple[str, RAGConfig]] = [
            ("baseline_weighted", baseline_cfg),
            ("tuned_weighted", tuned_weighted_cfg),
            ("tuned_rrf", tuned_rrf_cfg),
        ]

        strategies_out: dict[str, dict[str, Any]] = {}
        baseline_dev_metrics = None
        baseline_holdout_metrics = None
        baseline_dev_scores: list[float] = []

        for name, cfg in strategy_configs:
            tracker = UsageTracker(mock_mode=mock_mode)
            with usage_scope(tracker):
                dev_res = runner.evaluate(
                    dev_samples,
                    cfg,
                    baseline_metrics=baseline_dev_metrics,
                )
                holdout_res = runner.evaluate(
                    holdout_samples,
                    cfg,
                    baseline_metrics=baseline_holdout_metrics,
                )

            dev_scores = [s.sample_score for s in dev_res.samples]
            if name == "baseline_weighted":
                baseline_dev_metrics = dev_res.metrics
                baseline_holdout_metrics = holdout_res.metrics
                baseline_dev_scores = dev_scores
                dev_sig = None
                gen_check = None
            else:
                assert baseline_dev_metrics is not None
                assert baseline_holdout_metrics is not None
                dev_sig = compute_paired_significance(
                    baseline_dev_scores, dev_scores
                ).model_dump(mode="json")
                gen_check = evaluate_generalization(
                    baseline_dev_metrics.composite_score,
                    dev_res.metrics.composite_score,
                    baseline_holdout_metrics.composite_score,
                    holdout_res.metrics.composite_score,
                ).model_dump(mode="json")

            strategies_out[name] = {
                "name": name,
                "config": cfg.normalized_dict(),
                "fingerprint": cfg.fingerprint(),
                "dev_metrics": dev_res.metrics.model_dump(mode="json"),
                "holdout_metrics": holdout_res.metrics.model_dump(mode="json"),
                "dev_significance": dev_sig,
                "generalization_check": gen_check,
                "usage": tracker.summary().model_dump(mode="json"),
            }
    finally:
        if dedicated_store is not None:
            dedicated_store.close()

    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": "mock" if mock_mode else "live",
        "mock_mode": mock_mode,
        "dev_set": str(dev_set),
        "holdout_set": str(holdout_set),
        "dev_sample_count": len(dev_samples),
        "holdout_sample_count": len(holdout_samples),
        "strategies": strategies_out,
    }

    markdown = render_benchmark_markdown(report)

    if output_json is not None:
        json_path = Path(output_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if output_md is not None:
        md_path = Path(output_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(markdown, encoding="utf-8")

    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark baseline_weighted, tuned_weighted, and tuned_rrf on Dev & Holdout."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--mock",
        action="store_true",
        help="Run offline deterministic benchmark with mock models (default).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Run live benchmark using OpenAI-compatible or Ollama endpoints from .env.",
    )
    parser.add_argument("--dev-set", default="data/eval_sets/dev.jsonl")
    parser.add_argument("--holdout-set", default="data/eval_sets/holdout.jsonl")
    parser.add_argument("--baseline", default="configs/baseline.yaml")
    parser.add_argument(
        "--tuned",
        default=None,
        help="Optional tuned YAML config path; falls back to built-in tuned weighted preset.",
    )
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-md", default=None)
    parser.add_argument("--storage-dir", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mock_mode = not args.live
    report = run_benchmark(
        mock_mode=mock_mode,
        dev_set=args.dev_set,
        holdout_set=args.holdout_set,
        baseline_path=args.baseline,
        tuned_path=args.tuned,
        rrf_k=args.rrf_k,
        output_json=args.output_json,
        output_md=args.output_md,
        storage_dir=args.storage_dir,
    )
    print(render_benchmark_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
