"""End-to-end dataset evaluation runner producing EvalMetrics and SampleEvalResult list."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import json
import os
from pathlib import Path

from pydantic import BaseModel, Field

from src.evaluator.judge import FaithfulnessJudge, JudgeItem
from src.evaluator.metrics import (
    aggregate_metrics,
    classify_sample_failure,
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
    compute_sample_score,
)
from src.evaluator.scorer import GuardrailThresholds, score_metrics
from src.rag_engine.pipeline import PipelineResult, RAGPipeline
from src.schemas.config import RAGConfig
from src.schemas.eval import EvalMetrics, EvalSample, SampleEvalResult


def load_eval_samples(path: str | Path) -> list[EvalSample]:
    """Load and validate an evaluation JSONL dataset."""
    file_path = Path(path)
    lines = [
        line.strip()
        for line in file_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [EvalSample.model_validate(json.loads(line)) for line in lines]


class EvaluationResult(BaseModel):
    """Complete evaluation bundle for one RAGConfig against an evaluation dataset."""

    config: RAGConfig
    metrics: EvalMetrics
    samples: list[SampleEvalResult] = Field(default_factory=list)


class EvaluationRunner:
    """Runs RAGPipeline over a dataset, judges faithfulness concurrently, and scores guardrails."""

    def __init__(
        self,
        pipeline: RAGPipeline | None = None,
        judge: FaithfulnessJudge | None = None,
        thresholds: GuardrailThresholds = GuardrailThresholds(),
        max_concurrency: int | None = None,
    ) -> None:
        self.pipeline = pipeline or RAGPipeline()
        self.judge = judge or FaithfulnessJudge(clients=self.pipeline.clients)
        self.thresholds = thresholds
        resolved_conc = (
            int(os.getenv("EVAL_CONCURRENCY", "4")) if max_concurrency is None else max_concurrency
        )
        self.max_concurrency = max(1, resolved_conc)

    async def aevaluate(
        self,
        samples: list[EvalSample],
        config: RAGConfig,
        baseline_metrics: EvalMetrics | None = None,
    ) -> EvaluationResult:
        """Asynchronously run bounded-concurrency RAG evaluation over all samples."""
        sem = asyncio.Semaphore(self.max_concurrency)

        async def _run_sample(sample: EvalSample) -> PipelineResult:
            async with sem:
                return await asyncio.to_thread(self.pipeline.run, sample.query, config)

        pipeline_outputs = list(await asyncio.gather(*(_run_sample(s) for s in samples)))

        judge_items = [
            JudgeItem(
                sample_id=sample.id,
                query=sample.query,
                answer=out.answer,
                context_blocks=[c.content for c in out.retrieved_chunks],
                is_unanswerable=sample.is_unanswerable,
                abstained=out.abstained,
                expected_answer=sample.expected_answer,
            )
            for sample, out in zip(samples, pipeline_outputs, strict=True)
        ]
        faithfulness_scores = await self.judge.evaluate_batch(judge_items)

        sample_results: list[SampleEvalResult] = []
        for sample, out, faith in zip(samples, pipeline_outputs, faithfulness_scores, strict=True):
            recall = compute_recall_at_k(sample.expected_doc_ids, out.retrieved_doc_ids)
            mrr = compute_mrr(sample.expected_doc_ids, out.retrieved_doc_ids)
            ndcg = compute_ndcg_at_k(sample.expected_doc_ids, out.retrieved_doc_ids)
            abstain_correct = (
                out.abstained if sample.is_unanswerable else (not out.abstained)
            )
            draft = SampleEvalResult(
                sample_id=sample.id,
                query=sample.query,
                category=sample.category.value,
                is_unanswerable=sample.is_unanswerable,
                expected_doc_ids=list(sample.expected_doc_ids),
                expected_answer=sample.expected_answer,
                retrieved_doc_ids=list(out.retrieved_doc_ids),
                retrieved_chunks=list(out.retrieved_chunks),
                rewritten_query=out.rewritten_query,
                answer=out.answer,
                recall_at_k=round(recall, 4),
                mrr=round(mrr, 4),
                ndcg_at_k=round(ndcg, 4),
                faithfulness=round(faith, 4),
                abstained=out.abstained,
                abstain_correct=abstain_correct,
                latency_ms=out.latency_ms,
                prompt_tokens=out.prompt_tokens,
                completion_tokens=out.completion_tokens,
            )
            sample_score = compute_sample_score(draft)
            failure_cat = classify_sample_failure(draft)
            sample_results.append(
                draft.model_copy(
                    update={"sample_score": sample_score, "failure_category": failure_cat}
                )
            )

        raw_metrics = aggregate_metrics(sample_results)
        scored_metrics = score_metrics(
            raw_metrics,
            baseline=baseline_metrics,
            thresholds=self.thresholds,
        )
        return EvaluationResult(config=config, metrics=scored_metrics, samples=sample_results)

    def evaluate(
        self,
        samples: list[EvalSample],
        config: RAGConfig,
        baseline_metrics: EvalMetrics | None = None,
    ) -> EvaluationResult:
        """Synchronous wrapper safe inside or outside an active asyncio event loop."""
        coro = self.aevaluate(samples=samples, config=config, baseline_metrics=baseline_metrics)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)

        ctx = contextvars.copy_context()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(ctx.run, asyncio.run, coro).result()
