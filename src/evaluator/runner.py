"""End-to-end dataset evaluation runner producing EvalMetrics and SampleEvalResult list."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import json
import os
import threading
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
from src.rag_engine.usage import BudgetExceededException
from src.schemas.config import RAGConfig
from src.schemas.eval import EvalMetrics, EvalSample, SampleEvalResult

_GLOBAL_SEM_LOCK = threading.Lock()
_GLOBAL_EVAL_SEMAPHORE: threading.Semaphore | None = None
_GLOBAL_EVAL_LIMIT: int | None = None


def get_global_eval_semaphore(limit: int | None = None) -> threading.Semaphore:
    """Return process-wide concurrency semaphore bounded by EVAL_CONCURRENCY."""
    global _GLOBAL_EVAL_SEMAPHORE, _GLOBAL_EVAL_LIMIT
    resolved = max(1, int(os.getenv("EVAL_CONCURRENCY", "4")) if limit is None else int(limit))
    with _GLOBAL_SEM_LOCK:
        if _GLOBAL_EVAL_SEMAPHORE is None or _GLOBAL_EVAL_LIMIT != resolved:
            _GLOBAL_EVAL_SEMAPHORE = threading.Semaphore(resolved)
            _GLOBAL_EVAL_LIMIT = resolved
        return _GLOBAL_EVAL_SEMAPHORE


def reset_global_eval_semaphore() -> None:
    """Reset process-wide concurrency semaphore (useful in tests changing EVAL_CONCURRENCY)."""
    global _GLOBAL_EVAL_SEMAPHORE, _GLOBAL_EVAL_LIMIT
    with _GLOBAL_SEM_LOCK:
        _GLOBAL_EVAL_SEMAPHORE = None
        _GLOBAL_EVAL_LIMIT = None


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
    budget_aborted: bool = False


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
        """Asynchronously run globally bounded-concurrency RAG evaluation over all samples."""
        sem = asyncio.Semaphore(self.max_concurrency)
        global_sem = get_global_eval_semaphore()
        budget_hit = threading.Event()

        def _bounded_pipeline_run(query: str) -> PipelineResult | None:
            if budget_hit.is_set():
                return None
            with global_sem:
                if budget_hit.is_set():
                    return None
                try:
                    return self.pipeline.run(query, config)
                except BudgetExceededException:
                    budget_hit.set()
                    return None

        async def _run_sample(sample: EvalSample) -> PipelineResult | None:
            async with sem:
                if budget_hit.is_set():
                    return None
                return await asyncio.to_thread(_bounded_pipeline_run, sample.query)

        raw_outputs = list(await asyncio.gather(*(_run_sample(s) for s in samples)))
        completed_pairs: list[tuple[EvalSample, PipelineResult]] = [
            (s, out)
            for s, out in zip(samples, raw_outputs, strict=True)
            if out is not None
        ]

        if not completed_pairs:
            raw_metrics = aggregate_metrics([])
            scored_metrics = score_metrics(
                raw_metrics,
                baseline=baseline_metrics,
                thresholds=self.thresholds,
            )
            return EvaluationResult(
                config=config,
                metrics=scored_metrics,
                samples=[],
                budget_aborted=budget_hit.is_set(),
            )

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
            for sample, out in completed_pairs
        ]
        if budget_hit.is_set():
            faithfulness_scores = [0.0 for _ in judge_items]
        else:
            try:
                faithfulness_scores = await self.judge.evaluate_batch(judge_items)
            except BudgetExceededException:
                budget_hit.set()
                faithfulness_scores = [0.0 for _ in judge_items]

        sample_results: list[SampleEvalResult] = []
        for (sample, out), faith in zip(completed_pairs, faithfulness_scores, strict=True):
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
        return EvaluationResult(
            config=config,
            metrics=scored_metrics,
            samples=sample_results,
            budget_aborted=budget_hit.is_set(),
        )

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
