"""Milestone 4 tests: deterministic metrics, guardrail penalties, and concurrent evaluation."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from src.evaluator.judge import FaithfulnessJudge, JudgeItem
from src.evaluator.metrics import (
    compute_abstain_accuracy,
    compute_mrr,
    compute_p95_latency,
    compute_recall_at_k,
)
from src.evaluator.runner import EvaluationRunner, load_eval_samples
from src.evaluator.scorer import score_metrics
from src.rag_engine.clients import ModelClients
from src.rag_engine.indexer import DualIndexStore
from src.rag_engine.pipeline import RAGPipeline
from src.schemas.config import RAGConfig
from src.schemas.eval import EvalMetrics, SampleEvalResult


def test_deterministic_retrieval_and_latency_metrics() -> None:
    assert compute_recall_at_k(["d1", "d2"], ["d2", "d3", "d1"]) == 1.0
    assert compute_recall_at_k(["d1", "d2"], ["d2", "d3"]) == 0.5
    assert compute_recall_at_k([], []) == 1.0
    assert compute_recall_at_k([], ["d1"]) == 0.0

    assert compute_mrr(["d2"], ["d1", "d2", "d3"]) == 0.5
    assert compute_mrr(["d1"], ["d1", "d2"]) == 1.0
    assert compute_mrr(["d9"], ["d1", "d2"]) == 0.0

    latencies = [10.0 * i for i in range(1, 21)]  # 10..200
    assert compute_p95_latency(latencies) == pytest.approx(190.5, abs=0.1)

    samples = [
        SampleEvalResult(sample_id="1", query="q1", is_unanswerable=True, abstained=True),
        SampleEvalResult(sample_id="2", query="q2", is_unanswerable=True, abstained=False),
        SampleEvalResult(sample_id="3", query="q3", is_unanswerable=False, abstained=False),
        SampleEvalResult(sample_id="4", query="q4", is_unanswerable=False, abstained=False),
    ]
    # 0.5 * (1/2) + 0.5 * (2/2) = 0.75
    assert compute_abstain_accuracy(samples) == 0.75


def test_scorer_penalizes_latency_and_token_guardrail_violations() -> None:
    baseline = score_metrics(
        EvalMetrics(
            recall_at_k=0.75,
            mrr=0.70,
            faithfulness=0.78,
            abstain_accuracy=0.65,
            p95_latency_ms=100.0,
            avg_total_tokens=500.0,
            sample_count=30,
        )
    )
    assert baseline.guardrail_violated is False
    assert baseline.composite_score > 0.7

    # High quality, within budget -> improves cleanly
    good_within_budget = score_metrics(
        EvalMetrics(
            recall_at_k=0.92,
            mrr=0.88,
            faithfulness=0.90,
            abstain_accuracy=0.95,
            p95_latency_ms=125.0,
            avg_total_tokens=620.0,
            sample_count=30,
        ),
        baseline=baseline,
    )
    assert good_within_budget.guardrail_violated is False
    assert good_within_budget.composite_score > baseline.composite_score

    # Same quality, but violates both latency (>1.5x) and tokens (>1.4x) guardrails
    violated = score_metrics(
        EvalMetrics(
            recall_at_k=0.92,
            mrr=0.88,
            faithfulness=0.90,
            abstain_accuracy=0.95,
            p95_latency_ms=175.0,
            avg_total_tokens=760.0,
            sample_count=30,
        ),
        baseline=baseline,
    )
    assert violated.guardrail_violated is True
    assert len(violated.guardrail_reasons) == 2
    assert violated.composite_score < good_within_budget.composite_score - 0.35


@pytest.mark.asyncio
async def test_faithfulness_judge_respects_semaphore_concurrency() -> None:
    active = 0
    max_seen = 0

    class CountingClients(ModelClients):
        async def judge_faithfulness(
            self,
            query: str,
            answer: str,
            context_blocks: list[str],
            is_unanswerable: bool = False,
            abstained: bool = False,
        ) -> float:
            nonlocal active, max_seen
            active += 1
            max_seen = max(max_seen, active)
            await asyncio.sleep(0.01)
            score = await super().judge_faithfulness(
                query=query,
                answer=answer,
                context_blocks=context_blocks,
                is_unanswerable=is_unanswerable,
                abstained=abstained,
            )
            active -= 1
            return score

    judge = FaithfulnessJudge(clients=CountingClients(mock_mode=True), max_concurrency=3)
    items = [
        JudgeItem(
            sample_id=f"s-{i}",
            query="What causes ERR_GW_4291?",
            answer="ERR_GW_4291 happens when token bucket burst exceeds 200 req/s.",
            context_blocks=["ERR_GW_4291 TokenBucketLimiter burst exceeds 200 req/s"],
        )
        for i in range(10)
    ]
    scores = await judge.evaluate_batch(items)
    assert len(scores) == 10
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert max_seen <= 3


def test_evaluation_runner_baseline_vs_tuned_on_dev_set(tmp_path: Path) -> None:
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(
        docs_dir=Path("data/docs"),
        storage_dir=tmp_path / "qdrant_eval",
        clients=clients,
    )
    try:
        pipeline = RAGPipeline(index_store=store, clients=clients)
        runner = EvaluationRunner(pipeline=pipeline)
        dev_samples = load_eval_samples(Path("data/eval_sets/dev.jsonl"))

        baseline_cfg = RAGConfig.from_yaml(Path("configs/baseline.yaml"))
        baseline_res = runner.evaluate(dev_samples, baseline_cfg)

        assert len(baseline_res.samples) == 30
        assert baseline_res.metrics.sample_count == 30
        assert baseline_res.metrics.p95_latency_ms > 0
        assert baseline_res.metrics.avg_total_tokens > 0
        # Baseline should exhibit diagnosable bad cases for auto-tuning
        assert any(s.failure_category is not None for s in baseline_res.samples)

        improved_cfg = RAGConfig(
            index_profile="chunk_1024",
            bm25_weight=0.55,
            vector_weight=0.45,
            recall_top_k=10,
            rerank_top_k=3,
            rerank_threshold=0.42,
            enable_query_rewrite=False,
            max_context_tokens=1500,
        )
        improved_res = runner.evaluate(
            dev_samples,
            improved_cfg,
            baseline_metrics=baseline_res.metrics,
        )
        assert improved_res.metrics.guardrail_violated is False
        assert improved_res.metrics.composite_score > baseline_res.metrics.composite_score
    finally:
        store.close()
