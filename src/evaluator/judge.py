"""Async concurrent faithfulness judge bounded by asyncio.Semaphore."""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass

from src.rag_engine.clients import ModelClients, get_model_clients


@dataclass(frozen=True)
class JudgeItem:
    """Single sample payload passed to FaithfulnessJudge."""

    sample_id: str
    query: str
    answer: str
    context_blocks: list[str]
    is_unanswerable: bool = False
    abstained: bool = False
    expected_answer: str | None = None


class FaithfulnessJudge:
    """Evaluates answer faithfulness concurrently with bounded semaphore concurrency."""

    def __init__(
        self,
        clients: ModelClients | None = None,
        max_concurrency: int | None = None,
    ) -> None:
        self.clients = clients or get_model_clients()
        default_conc = int(os.getenv("EVAL_CONCURRENCY", "4"))
        self.max_concurrency = max(1, max_concurrency or default_conc)

    async def evaluate_one(
        self,
        item: JudgeItem,
        semaphore: asyncio.Semaphore,
    ) -> float:
        async with semaphore:
            kwargs: dict[str, object] = {
                "query": item.query,
                "answer": item.answer,
                "context_blocks": item.context_blocks,
                "is_unanswerable": item.is_unanswerable,
                "abstained": item.abstained,
            }
            if item.expected_answer is not None:
                kwargs["expected_answer"] = item.expected_answer
            score = await self.clients.judge_faithfulness(**kwargs)  # type: ignore[arg-type]
            return round(max(0.0, min(1.0, float(score))), 4)

    async def evaluate_batch(self, items: list[JudgeItem]) -> list[float]:
        """Evaluate all items concurrently under asyncio.Semaphore."""
        if not items:
            return []
        semaphore = asyncio.Semaphore(self.max_concurrency)
        tasks = [self.evaluate_one(item, semaphore) for item in items]
        return list(await asyncio.gather(*tasks))
