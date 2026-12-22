"""Milestone 1 tests: strict RAGConfig bounds, weights sum, and evaluation/report schemas."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.schemas.config import RAGConfig
from src.schemas.eval import (
    BadCaseDiagnosis,
    EvalCategory,
    EvalMetrics,
    EvalSample,
    FailureCategory,
    SampleEvalResult,
)
from src.schemas.report import ComparisonReport, ParamDiff


def test_load_baseline_yaml_valid() -> None:
    cfg = RAGConfig.from_yaml(Path("configs/baseline.yaml"))
    assert cfg.index_profile == "chunk_512"
    assert abs((cfg.bm25_weight + cfg.vector_weight) - 1.0) <= 1e-6
    assert 5 <= cfg.recall_top_k <= 30
    assert 1 <= cfg.rerank_top_k <= 10
    assert cfg.rerank_top_k <= cfg.recall_top_k


def test_valid_rag_config_roundtrip(tmp_path: Path) -> None:
    cfg = RAGConfig(
        index_profile="chunk_1024",
        bm25_weight=0.55,
        vector_weight=0.45,
        recall_top_k=14,
        rerank_top_k=4,
        rerank_threshold=0.42,
        enable_query_rewrite=True,
        max_context_tokens=2200,
    )
    out = tmp_path / "tuned.yaml"
    cfg.to_yaml(out)
    loaded = RAGConfig.from_yaml(out)
    assert loaded == cfg
    assert loaded.fingerprint() == cfg.fingerprint()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"index_profile": "chunk_256"},
        {"bm25_weight": -0.1, "vector_weight": 1.1},
        {"bm25_weight": 1.2, "vector_weight": -0.2},
        {"recall_top_k": 4},
        {"recall_top_k": 31},
        {"rerank_top_k": 0},
        {"rerank_top_k": 11, "recall_top_k": 15},
        {"rerank_threshold": -0.01},
        {"rerank_threshold": 1.01},
        {"max_context_tokens": 499},
        {"max_context_tokens": 4001},
        {"unknown_param": 123},
    ],
)
def test_rag_config_out_of_bounds_rejected(kwargs: dict[str, object]) -> None:
    base = {
        "index_profile": "chunk_512",
        "bm25_weight": 0.4,
        "vector_weight": 0.6,
        "recall_top_k": 10,
        "rerank_top_k": 4,
        "rerank_threshold": 0.3,
        "enable_query_rewrite": False,
        "max_context_tokens": 1500,
    }
    base.update(kwargs)
    with pytest.raises(ValidationError):
        RAGConfig.model_validate(base)


def test_rag_config_weight_sum_validation() -> None:
    with pytest.raises(ValidationError, match="must equal 1.0"):
        RAGConfig(
            index_profile="chunk_512",
            bm25_weight=0.4,
            vector_weight=0.5,
            recall_top_k=10,
            rerank_top_k=4,
            rerank_threshold=0.3,
            enable_query_rewrite=False,
            max_context_tokens=1500,
        )


def test_rag_config_rerank_top_k_exceeds_recall_top_k() -> None:
    with pytest.raises(ValidationError, match="rerank_top_k"):
        RAGConfig(
            index_profile="chunk_512",
            bm25_weight=0.5,
            vector_weight=0.5,
            recall_top_k=5,
            rerank_top_k=6,
            rerank_threshold=0.3,
            enable_query_rewrite=False,
            max_context_tokens=1500,
        )


def test_eval_and_report_schemas() -> None:
    assert {c.value for c in FailureCategory} == {
        "TERM_MISS",
        "CHUNK_SPLIT",
        "RANKING_NOISE",
        "HALLUCINATION_OR_ABSTAIN_FAIL",
    }

    sample = EvalSample(
        id="dev-001",
        query="What does error ERR_GW_4291 mean?",
        expected_doc_ids=["doc_gateway_errors"],
        expected_answer="Rate limit burst exceeded on token bucket.",
        is_unanswerable=False,
        category=EvalCategory.TERMINOLOGY,
    )
    assert sample.category == EvalCategory.TERMINOLOGY

    sample_res = SampleEvalResult(
        sample_id="dev-001",
        query=sample.query,
        expected_doc_ids=sample.expected_doc_ids,
        retrieved_doc_ids=["doc_gateway_errors"],
        answer=sample.expected_answer,
        recall_at_k=1.0,
        mrr=1.0,
        faithfulness=0.95,
        sample_score=0.98,
        latency_ms=120.5,
        prompt_tokens=320,
        completion_tokens=42,
        failure_category=None,
    )
    assert sample_res.recall_at_k == 1.0

    diag = BadCaseDiagnosis(
        sample_id="dev-002",
        query="SOP rollback steps",
        failure_category=FailureCategory.CHUNK_SPLIT,
        root_cause="Chunk boundary split table and rollback step 4.",
    )
    assert diag.failure_category == FailureCategory.CHUNK_SPLIT

    metrics = EvalMetrics(
        recall_at_k=0.8,
        mrr=0.72,
        faithfulness=0.88,
        abstain_accuracy=0.85,
        p95_latency_ms=210.0,
        avg_total_tokens=900.0,
        composite_score=0.82,
        sample_count=30,
    )
    baseline = RAGConfig()
    best = RAGConfig(
        index_profile="chunk_1024",
        bm25_weight=0.5,
        vector_weight=0.5,
        recall_top_k=12,
        rerank_top_k=4,
        rerank_threshold=0.4,
        enable_query_rewrite=False,
        max_context_tokens=1600,
    )
    report = ComparisonReport(
        thread_id="run-001",
        generated_at="2026-12-22T00:00:00Z",
        baseline_config=baseline,
        best_config=best,
        param_diffs=[ParamDiff(param="index_profile", baseline="chunk_512", best="chunk_1024")],
        baseline_dev_metrics=metrics,
        best_dev_metrics=metrics,
        baseline_holdout_metrics=metrics,
        best_holdout_metrics=metrics,
        latency_delta_ms=15.0,
        latency_delta_pct=7.1,
        tokens_delta=80.0,
        tokens_delta_pct=8.9,
    )
    assert report.approval_status == "pending"
    assert len(report.param_diffs) == 1
