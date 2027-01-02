"""Regression tests covering all five P1 architecture, algorithm, and evaluation rigor fixes."""

from __future__ import annotations

import ast
import concurrent.futures
import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import RunManager, create_app
from src.evaluator.holdout_generator import (
    CorpusDocument,
    _build_corpus_prompt,
    _extract_sliding_window_excerpt,
    generate_corpus_holdout,
)
from src.evaluator.metrics import classify_sample_failure
from src.evaluator.runner import (
    EvaluationRunner,
    load_eval_samples,
    reset_global_eval_semaphore,
)
from src.evaluator.scorer import GuardrailThresholds, score_metrics
from src.evaluator.statistics import compute_paired_significance, holm_bonferroni_adjust
from src.graph.arbitrator import _estimate_latency_ms, arbitrate_proposals
from src.graph.workflow import create_sqlite_checkpointer
from src.rag_engine.clients import (
    ABSTAIN_PREFIX,
    ModelClients,
    is_abstention_response,
    tokenize_for_bm25,
)
from src.rag_engine.indexer import DualIndexStore, split_markdown
from src.rag_engine.pipeline import PipelineResult, RAGPipeline
from src.rag_engine.usage import BudgetExceededException, UsageTracker, usage_scope
from src.reporter.generator import build_comparison_report, render_markdown_report
from src.schemas.config import RAGConfig
from src.schemas.eval import (
    EvalCategory,
    EvalMetrics,
    FailureCategory,
    RetrievedChunk,
    SampleEvalResult,
)
from src.schemas.multi_agent import SpecialistProposal
from src.targets.base import (
    ExternalEvalMetrics,
    ExternalFailureCategory,
    ExternalQuerySample,
    ExternalQueryTrace,
    ExternalSearchConfig,
    ExternalTargetAdapter,
    TargetApplyResult,
    TargetHealth,
    TargetLiveQueryResult,
    TargetProfile,
    TargetQueryHit,
    compute_external_ndcg_at_k,
)
from src.targets.external_workflow import _to_standard_metrics, build_external_target_workflow
from src.targets.http_rag import HttpRagTarget
from src.targets.registry import TargetRegistry
from src.targets.sqlite_hybrid import SqliteHybridTarget

# ---------------------------------------------------------------------------
# P1-1: Holdout AST coverage, Blind Examiner sliding window & Hard Negatives,
#       SQLite stratified sampling, holdout_significance, & UI collapse
# ---------------------------------------------------------------------------


def test_p1_1_verify_sh_ast_covers_external_workflow_and_async_defs() -> None:
    """scripts/verify.sh scans external_workflow.py, targets, and AsyncFunctionDef nodes."""
    verify_script = Path("scripts/verify.sh").read_text(encoding="utf-8")
    assert "src/targets/external_workflow.py" in verify_script
    assert "src/targets/param_space.py" in verify_script
    assert "ast.AsyncFunctionDef" in verify_script

    # Demonstrate AST check catches an async def leaking holdout in a protected function
    bad_source = (
        "async def retrieval_specialist(state):\n"
        "    return state['holdout']\n"
    )
    tree = ast.parse(bad_source)
    pat = re.compile(r"\bholdout\b", re.IGNORECASE)
    found = []
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "retrieval_specialist"
        ):
            seg = ast.get_source_segment(bad_source, node) or ""
            if pat.search(seg):
                found.append(node.name)
    assert found == ["retrieval_specialist"]


def test_p1_1_blind_examiner_sliding_window_and_domain_hard_negatives() -> None:
    """_build_corpus_prompt includes tail Step 5 and generates in-domain hard negatives."""
    padding = ("Routine telemetry verification paragraph for production gateway nodes. " * 35)
    long_doc = CorpusDocument(
        doc_id="doc_long_sop",
        title="PostgreSQL Primary Failover SOP",
        content=(
            "# PostgreSQL Primary Failover SOP\n"
            "Step 1: Verify replica lag is below 50ms and ERR_DB_5102 is clear.\n"
            + padding
            + "\nMiddle Checkpoint: Confirm PgBouncer pause completed cleanly.\n"
            + padding
            + "\nStep 5: Emergency rollback command: "
            "pg_ctl promote --rollback-wal-threshold=16MB.\n"
        ),
    )
    assert len(long_doc.content) > 2000

    excerpt = _extract_sliding_window_excerpt(long_doc.content, max_chars=1200)
    assert "Step 1:" in excerpt
    assert "Middle Checkpoint:" in excerpt
    assert "Step 5: Emergency rollback command" in excerpt
    assert "--rollback-wal-threshold=16MB" in excerpt

    _, user_prompt = _build_corpus_prompt(
        [long_doc],
        {
            EvalCategory.TERMINOLOGY: 1,
            EvalCategory.LONG_TABLE_SOP: 1,
            EvalCategory.DISTRACTOR: 1,
            EvalCategory.UNANSWERABLE: 1,
        },
        [],
    )
    payload = json.loads(user_prompt)
    prompt_content = payload["corpus_excerpts"][0]["content"]
    assert "Step 5: Emergency rollback command" in prompt_content

    clients = ModelClients(mock_mode=True)
    samples, prov = generate_corpus_holdout(
        [long_doc],
        dev_queries=set(),
        clients=clients,
        target_count=12,
        seed=42,
    )
    unans = [s for s in samples if s.is_unanswerable]
    assert len(unans) >= 3
    assert prov.unanswerable_count == len(unans)
    # Must be in-domain hard negatives rather than trivial HR/cafeteria/travel templates
    for s in unans:
        low = s.query.lower()
        assert "cafeteria" not in low
        assert "reimbursement" not in low
        assert "elevator badges" not in low
        assert "ERR_DB_5102" not in s.query  # fabricated codes must not collide with real codes


def test_p1_1_sqlite_stratified_equidistant_corpus_sampling(tmp_path: Path) -> None:
    """sample_corpus_docs covers all doc_types and tail rowids instead of LIMIT 24 head bias."""
    db_path = tmp_path / "stratified.sqlite"
    ds_path = tmp_path / "eval.jsonl"
    ds_path.write_text(
        json.dumps({"id": "q1", "category": "positive", "query": "test", "expectedTerms": ["a"]})
        + "\n",
        encoding="utf-8",
    )
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE index_meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute(
        "CREATE TABLE documents ("
        "id TEXT, namespace TEXT, doc_type TEXT, title TEXT, content TEXT)"
    )
    conn.execute("CREATE TABLE document_vectors (doc_rowid INTEGER, embedding BLOB)")
    vec = np.ones(8, dtype=np.float32).tobytes()
    # 60 docs: 1..20 sop, 21..40 error_ref, 41..60 runbook
    for i in range(1, 61):
        dtype = "sop" if i <= 20 else ("error_ref" if i <= 40 else "runbook")
        conn.execute(
            "INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
            (f"doc-{i:03d}", "canon", dtype, f"Title {i}", f"Content body for document {i}."),
        )
        conn.execute("INSERT INTO document_vectors VALUES (?, ?)", (i, vec))
    conn.commit()
    conn.close()

    profile = TargetProfile(
        target_id="sqlite-strat",
        name="SQLite Stratified",
        kind="sqlite_hybrid",
        settings={
            "db_path": str(db_path),
            "dataset_path": str(ds_path),
            "namespace": "canon",
            "mock_embed": True,
        },
    )
    adapter = SqliteHybridTarget(profile, mock_embed=True)
    docs_a = adapter.sample_corpus_docs(limit=12)
    docs_b = adapter.sample_corpus_docs(limit=12)

    assert len(docs_a) == 12
    assert [d.doc_id for d in docs_a] == [d.doc_id for d in docs_b]
    # All 3 doc_types must be sampled equally (4 each)
    types_seen = {d.doc_type for d in docs_a}
    assert types_seen == {"sop", "error_ref", "runbook"}
    # Tail of the DB (doc-060) must be included, proving no head-only LIMIT bias
    doc_ids = [d.doc_id for d in docs_a]
    assert "doc-001" in doc_ids
    assert "doc-060" in doc_ids


def test_p1_1_holdout_significance_report_and_ui_anti_overfit_collapse() -> None:
    """ComparisonReport computes holdout_significance and web/index.html collapses Holdout."""
    base_m = EvalMetrics(
        recall_at_k=0.75,
        mrr=0.70,
        ndcg_at_k=0.72,
        faithfulness=0.68,
        abstain_accuracy=0.60,
        p95_latency_ms=90.0,
        avg_total_tokens=500.0,
        composite_score=0.69,
        sample_count=10,
    )
    best_m = base_m.model_copy(update={"composite_score": 0.93, "recall_at_k": 0.95})
    dev_base = [
        SampleEvalResult(sample_id=f"d{i}", query=f"dq{i}", sample_score=0.55) for i in range(10)
    ]
    dev_best = [
        SampleEvalResult(sample_id=f"d{i}", query=f"dq{i}", sample_score=0.92) for i in range(10)
    ]
    hold_base = [
        SampleEvalResult(sample_id=f"h{i}", query=f"hq{i}", sample_score=0.52) for i in range(10)
    ]
    hold_best = [
        SampleEvalResult(sample_id=f"h{i}", query=f"hq{i}", sample_score=0.90) for i in range(10)
    ]

    report = build_comparison_report(
        thread_id="p1-hsig-001",
        baseline_config=RAGConfig(),
        best_config=RAGConfig(index_profile="chunk_1024", bm25_weight=0.55, vector_weight=0.45),
        baseline_dev_metrics=base_m,
        best_dev_metrics=best_m,
        baseline_holdout_metrics=base_m,
        best_holdout_metrics=best_m,
        baseline_dev_samples=dev_base,
        best_dev_samples=dev_best,
        baseline_holdout_samples=hold_base,
        best_holdout_samples=hold_best,
        round_summaries=[],
        specialist_traces=[],
        arbitration_traces=[],
        num_candidates=3,
    )
    assert report.holdout_significance is not None
    assert report.holdout_significance.verdict == "significant_gain"
    assert report.holdout_significance.ci_low > 0.0
    assert report.holdout_significance.p_value < 0.05
    assert report.dev_significance is not None
    assert report.dev_significance.num_candidates == 3
    assert report.dev_significance.adjusted_p_value is not None

    md = render_markdown_report(report)
    assert "Holdout 盲测配对显著性" in md
    assert "adj_p=" in md

    html = Path("web/index.html").read_text(encoding="utf-8")
    assert "holdout_significance" in html
    assert "holdoutDetailsUnlocked = false" in html
    assert "confirmRevealHoldout" in html
    assert "Holdout 盲测逐题明细默认折叠" in html


# ---------------------------------------------------------------------------
# P1-2: External workflow consumes LLM proposed_changes; Arbitrator dynamic
#       latency calibration and historical experiment memory
# ---------------------------------------------------------------------------


def test_p1_2_external_workflow_consumes_sanitized_llm_proposals(tmp_path: Path) -> None:
    """Non-ParamSpace external workflow sanitizes and evaluates LLM specialist proposed_changes."""
    evaluated_configs: list[dict[str, Any]] = []

    class _StubAdapter(ExternalTargetAdapter):
        def inspect(self) -> TargetHealth:
            return TargetHealth(
                target_id=self.profile.target_id,
                name=self.profile.name,
                kind="http_rag",
                available=True,
                dev_count=8,
                holdout_count=6,
            )

        def baseline_config(self) -> ExternalSearchConfig:
            return ExternalSearchConfig(top_k=2, min_score=0.46, min_vector_score=0.47)

        def load_dev_samples(self) -> list[ExternalQuerySample]:
            return [
                ExternalQuerySample(
                    id=f"dev-{i}",
                    category="positive",
                    query=f"q {i}",
                    expected_terms=["alpha"],
                    split="dev",
                )
                for i in range(8)
            ]

        def load_holdout_samples(self) -> list[ExternalQuerySample]:
            return [
                ExternalQuerySample(
                    id=f"hold-{i}",
                    category="positive",
                    query=f"hq {i}",
                    expected_terms=["alpha"],
                    split="holdout",
                )
                for i in range(6)
            ]

        def evaluate_samples(
            self,
            samples: list[ExternalQuerySample],
            config: ExternalSearchConfig | dict[str, Any],
            baseline_chars: float | None = None,
        ) -> tuple[ExternalEvalMetrics, list[ExternalQueryTrace]]:
            cfg = (
                config
                if isinstance(config, ExternalSearchConfig)
                else ExternalSearchConfig.model_validate(config)
            )
            evaluated_configs.append(cfg.normalized_dict())
            is_llm_cfg = cfg.top_k == 7 and abs(cfg.min_score - 0.51) < 1e-4
            cov = 0.96 if is_llm_cfg else 0.50
            comp = 0.95 if is_llm_cfg else 0.55
            traces = [
                ExternalQueryTrace(
                    sample_id=s.id,
                    split=s.split,
                    category=s.category,
                    query=s.query,
                    expected_terms=s.expected_terms,
                    term_coverage=cov,
                    hit_success=is_llm_cfg,
                    mrr=1.0 if is_llm_cfg else 0.5,
                    ndcg_at_k=1.0 if is_llm_cfg else 0.5,
                    top_raw_vector_score=0.60,
                    failure_category=(
                        None if is_llm_cfg else ExternalFailureCategory.VECTOR_GATE_DROP
                    ),
                    hits=[
                        TargetQueryHit(
                            doc_id="d1",
                            title="D1",
                            content="alpha",
                            content_preview="alpha",
                            score=0.8,
                        )
                    ],
                )
                for s in samples
            ]
            metrics = ExternalEvalMetrics(
                sample_count=len(samples),
                positive_count=len(samples),
                negative_count=0,
                hit_rate=1.0 if is_llm_cfg else 0.5,
                term_coverage=cov,
                mrr=1.0 if is_llm_cfg else 0.5,
                ndcg_at_k=1.0 if is_llm_cfg else 0.5,
                abstain_accuracy=1.0,
                false_positive_rate=0.0,
                min_pos_vector_score=0.45,
                max_neg_vector_score=0.35,
                score_margin=0.10,
                search_p95_ms=8.0,
                avg_returned_chars=180.0,
                composite_score=comp,
            )
            return metrics, traces

        def run_live_query(
            self,
            query: str,
            baseline_cfg: ExternalSearchConfig | dict[str, Any] | None = None,
            tuned_cfg: ExternalSearchConfig | dict[str, Any] | None = None,
        ) -> TargetLiveQueryResult:
            return TargetLiveQueryResult(
                target_id=self.profile.target_id, query=query, baseline={}, tuned={}
            )

        def apply_config(
            self,
            config: ExternalSearchConfig | dict[str, Any],
            apply_mode: str = "config_file",
            thread_id: str = "",
            reviewer: str = "",
            idempotency_key: str | None = None,
        ) -> TargetApplyResult:
            return TargetApplyResult(
                target_id=self.profile.target_id,
                applied=True,
                method=apply_mode,
                destination="stub.json",
            )

    class _FakeLLMClients(ModelClients):
        def __init__(self) -> None:
            super().__init__(mock_mode=False)

        def structured_chat(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
            if "Retrieval Specialist" in system_prompt:
                return {
                    "proposed_changes": {
                        "top_k": 7,
                        "min_vector_score": 0.39,
                        "vector_weight": 0.62,
                        "min_score": 0.99,  # disallowed grounding key -> must be stripped!
                    },
                    "rationale": "LLM proposed top_k=7 and min_vector_score=0.39.",
                }
            return {
                "proposed_changes": {
                    "min_score": 0.51,
                    "max_chunks_per_entity": 99,  # out of bounds -> must clamp to 5!
                    "top_k": 1,  # disallowed retrieval key -> must be stripped!
                },
                "rationale": "LLM proposed min_score=0.51 and entity cap.",
            }

    profile = TargetProfile(target_id="llm-ext-p12", name="LLM Ext", kind="http_rag")
    cp = create_sqlite_checkpointer(tmp_path / "p12_ext.sqlite")
    try:
        wf = build_external_target_workflow(
            adapter=_StubAdapter(profile),
            checkpointer=cp,
            clients=_FakeLLMClients(),
        )
        cfg = {"configurable": {"thread_id": "p12-ext-run"}}
        wf.invoke(
            {
                "thread_id": "p12-ext-run",
                "target_id": "llm-ext-p12",
                "target_name": "LLM Ext",
                "target_kind": "http_rag",
                "report_dir": str(tmp_path / "reports"),
                "max_rounds": 1,
                "min_delta": 0.005,
                "specialist_traces": [],
                "arbitration_traces": [],
                "round_experiments": [],
            },
            config=cfg,
        )
        snap = wf.get_state(cfg)
        rep = snap.values["report_data"]
        # LLM merged proposal was sanitized, evaluated, and won!
        assert any(
            c["top_k"] == 7
            and abs(c["min_score"] - 0.51) < 1e-4
            and c["max_chunks_per_entity"] == 5
            for c in evaluated_configs
        )
        assert rep["best_config"]["top_k"] == 7
        assert rep["best_config"]["min_score"] == 0.51
        assert rep["best_config"]["max_chunks_per_entity"] == 5
        assert rep["best_config"]["vector_weight"] == 0.62
        assert rep["best_config"]["text_weight"] == 0.38
        assert rep["holdout_significance"] is not None
    finally:
        conn = getattr(cp, "conn", None)
        if conn is not None:
            conn.close()


def test_p1_2_arbitrator_dynamic_latency_calibration_and_history_injection() -> None:
    """Arbitrator scales latency projections from real P95 and passes history to LLM prompt."""
    baseline_cfg = RAGConfig(
        index_profile="chunk_512",
        bm25_weight=0.2,
        vector_weight=0.8,
        recall_top_k=6,
        rerank_top_k=3,
        enable_query_rewrite=False,
    )
    # Real-mode latency scale: 2400ms baseline P95 (old fixed 150ms model never triggered conflict!)
    real_baseline_metrics = EvalMetrics(
        recall_at_k=0.80,
        mrr=0.75,
        ndcg_at_k=0.78,
        faithfulness=0.72,
        abstain_accuracy=0.65,
        p95_latency_ms=2400.0,
        avg_total_tokens=1800.0,
        composite_score=0.74,
        sample_count=30,
    )

    heavy_cfg = baseline_cfg.model_copy(
        update={"index_profile": "chunk_1024", "recall_top_k": 20, "enable_query_rewrite": True}
    )
    projected = _estimate_latency_ms(
        heavy_cfg,
        reference_cfg=baseline_cfg,
        reference_metrics=real_baseline_metrics,
    )
    assert projected > real_baseline_metrics.p95_latency_ms * 1.5

    ret_prop = SpecialistProposal(
        specialist="retrieval_specialist",
        round_num=2,
        proposed_changes={
            "index_profile": "chunk_1024",
            "recall_top_k": 20,
            "enable_query_rewrite": True,
        },
        rationale="Expand recall and enable rewrite.",
        confidence=0.85,
    )
    grd_prop = SpecialistProposal(
        specialist="grounding_specialist",
        round_num=2,
        proposed_changes={"rerank_top_k": 4, "rerank_threshold": 0.42},
        rationale="Tighten rerank threshold.",
        confidence=0.90,
    )

    captured_prompts: list[dict[str, Any]] = []

    class _CapturingLLM(ModelClients):
        def __init__(self) -> None:
            super().__init__(mock_mode=False)

        def structured_chat(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
            captured_prompts.append(
                {"system": system_prompt, "user": json.loads(user_prompt)}
            )
            return {"conflicts": [], "candidates": []}

    history_summaries = [{"round_num": 1, "best_dev_score": 0.88, "improved": True}]
    history_tested = [
        {
            "round_num": 1,
            "label": "R1-A",
            "config": baseline_cfg.normalized_dict(),
            "composite_score": 0.88,
            "failure_breakdown": {"TERM_MISS": 2},
        }
    ]
    arb = arbitrate_proposals(
        round_num=2,
        current_best=baseline_cfg,
        baseline_metrics=real_baseline_metrics,
        retrieval_proposal=ret_prop,
        grounding_proposal=grd_prop,
        tested_fingerprints={baseline_cfg.fingerprint()},
        clients=_CapturingLLM(),
        baseline_config=baseline_cfg,
        round_summaries=history_summaries,
        tested_configs=history_tested,
    )
    assert any(c.conflict_type == "LATENCY_BUDGET_CONFLICT" for c in arb.conflicts)
    assert len(captured_prompts) == 1
    user_data = captured_prompts[0]["user"]
    assert user_data["round_summaries"] == history_summaries
    assert user_data["tested_configs"] == history_tested
    assert user_data["baseline_guardrails"]["projected_merged_latency_ms"] > 3600.0


# ---------------------------------------------------------------------------
# P1-3: Real external ndcg_at_k, configurable scorer ndcg_weight,
#       Holm-Bonferroni multiple-testing correction & CI/p consistency
# ---------------------------------------------------------------------------


def test_p1_3_external_real_ndcg_at_k_and_configurable_scorer_weight(tmp_path: Path) -> None:
    """External targets compute real nDCG@K and scorer supports optional ndcg_weight."""
    sample_doc = ExternalQuerySample(
        id="p1",
        category="positive",
        query="err 4291",
        expected_doc_ids=["doc_a", "doc_b"],
    )
    hit_a = TargetQueryHit(doc_id="doc_a", title="A", content="err 4291")
    hit_b = TargetQueryHit(doc_id="doc_b", title="B", content="remediation")
    hit_x = TargetQueryHit(doc_id="doc_x", title="X", content="noise")

    ndcg_perfect = compute_external_ndcg_at_k(sample_doc, [hit_a, hit_b])
    ndcg_displaced = compute_external_ndcg_at_k(sample_doc, [hit_x, hit_a, hit_b])
    ndcg_miss = compute_external_ndcg_at_k(sample_doc, [hit_x])
    assert ndcg_perfect == 1.0
    assert 0.0 < ndcg_displaced < 1.0
    assert ndcg_miss == 0.0

    # Term-based external sample nDCG@K
    sample_terms = ExternalQuerySample(
        id="t1",
        category="positive",
        query="chicanery battery",
        expected_terms=["chicanery", "battery"],
    )
    t_hit1 = TargetQueryHit(doc_id="d1", title="Noise", content="unrelated")
    t_hit2 = TargetQueryHit(doc_id="d2", title="Chicanery", content="battery planted")
    assert compute_external_ndcg_at_k(sample_terms, [t_hit2]) == 1.0
    assert 0.5 < compute_external_ndcg_at_k(sample_terms, [t_hit1, t_hit2]) < 0.7

    # HttpRagTarget populates real ndcg_at_k and _to_standard_metrics forwards it (not 0.0!)
    ds_path = tmp_path / "ndcg_eval.jsonl"
    ds_path.write_text(
        json.dumps(
            {
                "id": "p1",
                "category": "positive",
                "query": "gateway 4291",
                "expected_doc_ids": ["doc_gw"],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "hits": [
                    {"doc_id": "doc_noise", "title": "Noise", "content": "other", "score": 0.9},
                    {"doc_id": "doc_gw", "title": "GW", "content": "gateway 4291", "score": 0.8},
                ],
                "latency_ms": 5.0,
            },
        )

    mock_http = httpx.Client(transport=httpx.MockTransport(_handler))
    try:
        adapter = HttpRagTarget(
            TargetProfile(
                target_id="ndcg-http",
                name="NDCG HTTP",
                kind="http_rag",
                settings={
                    "query_url": "https://rag.example.com/query",
                    "dataset_path": str(ds_path),
                },
            ),
            http_client=mock_http,
            clients=ModelClients(mock_mode=True),
        )
        metrics, traces = adapter.evaluate_samples(
            adapter.load_dev_samples() + adapter.load_holdout_samples(),
            ExternalSearchConfig(),
        )
        assert metrics.ndcg_at_k == pytest.approx(0.6309, abs=1e-3)
        assert traces[0].ndcg_at_k == pytest.approx(0.6309, abs=1e-3)
        std = _to_standard_metrics(metrics)
        assert std["ndcg_at_k"] == pytest.approx(0.6309, abs=1e-3)
    finally:
        mock_http.close()

    # Configurable ndcg_weight in scorer.py (default=0.0 backward-compatible; >0 auto-normalizes)
    m_low_ndcg = EvalMetrics(
        recall_at_k=0.80,
        mrr=0.80,
        ndcg_at_k=0.20,
        faithfulness=0.80,
        abstain_accuracy=0.80,
        p95_latency_ms=50.0,
        avg_total_tokens=200.0,
        sample_count=10,
    )
    m_high_ndcg = m_low_ndcg.model_copy(update={"ndcg_at_k": 1.0})
    assert (
        score_metrics(m_low_ndcg).composite_score == score_metrics(m_high_ndcg).composite_score
    )
    weighted_th = GuardrailThresholds(ndcg_weight=0.50)
    assert (
        score_metrics(m_high_ndcg, thresholds=weighted_th).composite_score
        > score_metrics(m_low_ndcg, thresholds=weighted_th).composite_score
    )
    assert (
        score_metrics(m_high_ndcg, ndcg_weight=0.50).composite_score
        == score_metrics(m_high_ndcg, thresholds=weighted_th).composite_score
    )


def test_p1_3_holm_bonferroni_and_ci_pvalue_consistency() -> None:
    """Holm-Bonferroni adjusts p-values and verdict requires BOTH CI and p-value agreement."""
    # Exact Holm-Bonferroni step-down check
    adj = holm_bonferroni_adjust([0.01, 0.04, 0.03])
    assert adj == [0.03, 0.06, 0.06]

    # Small sample (n=4): bootstrap 95% CI > 0, but exact sign-flip p >= 0.125 -> inconclusive!
    small_sig = compute_paired_significance(
        [0.50, 0.50, 0.50, 0.50],
        [0.95, 0.95, 0.95, 0.95],
        n_bootstrap=500,
        seed=42,
    )
    assert small_sig.ci_low > 0.0
    assert small_sig.p_value >= 0.05
    assert small_sig.verdict == "inconclusive"
    assert small_sig.significant is False

    # Winner's Curse mitigation: n=6 significant for m=1, inconclusive after Holm-Bonferroni m=5
    base_6 = [0.50] * 6
    cand_6 = [0.90] * 6
    sig_single = compute_paired_significance(base_6, cand_6, n_bootstrap=800, seed=42)
    sig_multi = compute_paired_significance(
        base_6, cand_6, n_bootstrap=800, seed=42, num_candidates=5
    )
    assert sig_single.verdict == "significant_gain"
    assert sig_single.significant is True
    assert sig_multi.adjusted_p_value is not None
    assert sig_multi.adjusted_p_value >= 0.05
    assert sig_multi.verdict == "inconclusive"
    assert sig_multi.significant is False


# ---------------------------------------------------------------------------
# P1-4: Real-time pre-call budget breaker, global concurrency semaphore,
#       HttpRagTarget pool & retry, bounded executor & /runs/{id}/cancel
# ---------------------------------------------------------------------------


def test_p1_4_realtime_budget_precheck_blocks_before_call() -> None:
    """UsageTracker.before_call raises BudgetExceededException BEFORE hitting model clients."""
    clients = ModelClients(mock_mode=True)
    tracker = UsageTracker(mock_mode=True, max_total_tokens=200)

    with usage_scope(tracker):
        # First call succeeds and pushes tokens past 200
        clients.generate_answer("What causes ERR_GW_4291?", ["ERR_GW_4291 burst limit " * 30])
        assert tracker.summary().total_tokens >= 200
        calls_before = tracker.summary().total_calls

        # Immediate next call is blocked BEFORE execution
        with pytest.raises(BudgetExceededException):
            clients.generate_answer("Second query", ["More context"])
        assert tracker.summary().total_calls == calls_before


def test_p1_4_global_eval_concurrency_semaphore_caps_parallel_runners(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Process-wide EVAL_CONCURRENCY caps total concurrency across simultaneous Send runners."""
    monkeypatch.setenv("EVAL_CONCURRENCY", "2")
    reset_global_eval_semaphore()
    try:
        samples = load_eval_samples("data/eval_sets/dev.jsonl")[:4]
        mock_clients = ModelClients(mock_mode=True)
        lock = threading.Lock()
        state = {"active": 0, "peak": 0}

        class _SlowDouble:
            def __init__(self) -> None:
                self.clients = mock_clients

            def run(self, query: str, config: RAGConfig) -> PipelineResult:
                with lock:
                    state["active"] += 1
                    state["peak"] = max(state["peak"], state["active"])
                try:
                    time.sleep(0.03)
                    return PipelineResult(
                        query=query,
                        answer="ok",
                        abstained=False,
                        retrieved_doc_ids=["d1"],
                        retrieved_chunks=[],
                        latency_ms=30.0,
                        prompt_tokens=20,
                        completion_tokens=5,
                    )
                finally:
                    with lock:
                        state["active"] -= 1

        def _run_one(_: int) -> None:
            runner = EvaluationRunner(
                pipeline=_SlowDouble(),  # type: ignore[arg-type]
                max_concurrency=4,
            )
            runner.evaluate(samples, RAGConfig())

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(_run_one, range(3)))

        assert 1 <= state["peak"] <= 2
    finally:
        reset_global_eval_semaphore()


def test_p1_4_http_rag_pool_reuse_tenacity_retry_and_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HttpRagTarget reuses one persistent httpx.Client, retries transient errors/5xx, closes."""
    ds_path = tmp_path / "pool_eval.jsonl"
    ds_path.write_text(
        json.dumps({"id": "p1", "category": "positive", "query": "test"}) + "\n",
        encoding="utf-8",
    )

    created_clients: list[Any] = []
    attempts = {"n": 0}

    class _CountingClient:
        def __init__(self, **kwargs: Any) -> None:
            assert kwargs.get("follow_redirects") is False
            self.closed = False
            created_clients.append(self)

        def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
            assert kwargs.get("follow_redirects") is False
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise httpx.ConnectError("transient reset")
            if attempts["n"] == 2:
                return httpx.Response(503, request=httpx.Request(method, url))
            if "fail400" in url:
                return httpx.Response(400, request=httpx.Request(method, url))
            return httpx.Response(
                200,
                request=httpx.Request(method, url),
                json={"hits": [], "latency_ms": 2.0},
            )

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(httpx, "Client", _CountingClient)

    profile = TargetProfile(
        target_id="pool-http",
        name="Pool HTTP",
        kind="http_rag",
        settings={
            "query_url": "https://rag.example.com/query",
            "dataset_path": str(ds_path),
            "max_retries": 3,
            "retry_min_wait": 0.001,
            "retry_max_wait": 0.005,
        },
    )
    target = HttpRagTarget(profile, clients=ModelClients(mock_mode=True))
    try:
        # 1st logical call retries ConnectError -> 503 -> 200 (3 attempts)
        resp1 = target._request("POST", "https://rag.example.com/query", json_body={"q": "1"})
        assert resp1.status_code == 200
        assert attempts["n"] == 3

        # 2nd logical call reuses the SAME httpx.Client instance (connection pool)
        resp2 = target._request("POST", "https://rag.example.com/query", json_body={"q": "2"})
        assert resp2.status_code == 200
        assert len(created_clients) == 1

        # 400 fails fast without retry (only +1 attempt)
        before_400 = attempts["n"]
        resp_400 = target._request("POST", "https://rag.example.com/fail400")
        assert resp_400.status_code == 400
        assert attempts["n"] == before_400 + 1

        # SSRF URL is still blocked before request is sent
        with pytest.raises(ValueError):
            target._request("GET", "http://169.254.169.254/latest/meta-data/")
    finally:
        target.close()
    assert created_clients[0].closed is True


def test_p1_4_bounded_executor_and_cancel_endpoint_with_auth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RunManager uses bounded ThreadPoolExecutor and exposes auth-protected /cancel endpoint."""
    monkeypatch.setenv("API_AUTH_TOKEN", "cancel-secret-token")
    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(Path("data/docs"), tmp_path / "qdrant_cancel", clients=clients)
    mgr: RunManager | None = None
    try:
        pipeline = RAGPipeline(index_store=store, clients=clients)
        runner = EvaluationRunner(pipeline=pipeline)
        out_cfg = tmp_path / "tuned.yaml"
        registry = TargetRegistry(
            runner=runner,
            registry_path=tmp_path / "targets.json",
            output_config_path=out_cfg,
            auto_discover_saul=False,
        )
        mgr = RunManager(
            runner=runner,
            registry=registry,
            checkpoint_db=tmp_path / "cancel_cp.sqlite",
            report_dir=tmp_path / "reports",
            output_config_path=out_cfg,
            max_workers=2,
        )
        assert mgr.max_workers == 2
        assert isinstance(mgr._executor, concurrent.futures.ThreadPoolExecutor)
        assert mgr._executor._max_workers == 2

        # Gate workflow stream so we can deterministically test mid-run cancellation
        started = threading.Event()
        release = threading.Event()

        class _SlowWorkflow:
            def stream(self, *args: Any, **kwargs: Any) -> Any:
                started.set()
                yield {"eval_baseline": {"baseline_dev_metrics": {"composite_score": 0.5}}}
                release.wait(timeout=5.0)
                yield {"triage_bad_cases": {"current_round": 1}}

            def get_state(self, *args: Any, **kwargs: Any) -> Any:
                return SimpleNamespace(values={}, next=())

        mgr.builtin_workflow = _SlowWorkflow()
        client = TestClient(create_app(manager=mgr))
        auth_hdr = {"Authorization": "Bearer cancel-secret-token"}

        r = client.post(
            "/runs",
            json={"thread_id": "cancel-run-001", "max_rounds": 1},
            headers=auth_hdr,
        )
        assert r.status_code == 200
        assert started.wait(timeout=3.0)

        # Unauthenticated cancel is rejected with 401
        assert client.post("/runs/cancel-run-001/cancel").status_code == 401

        # Authenticated cancel transitions run to cancelled and sets cancel_event
        c_resp = client.post("/runs/cancel-run-001/cancel", headers=auth_hdr)
        assert c_resp.status_code == 200
        assert c_resp.json()["status"] == "cancelled"
        assert mgr.get_run("cancel-run-001").cancel_event.is_set()
        release.set()

        # Persisted in RunStore and audit log
        row = mgr.run_store.get_run("cancel-run-001")
        assert row is not None and row["status"] == "cancelled"
        logs = mgr.run_store.list_audit_logs(thread_id="cancel-run-001")
        assert any(entry["event_type"] == "run_cancelled" for entry in logs)
    finally:
        if mgr is not None:
            mgr.close()
        store.close()


# ---------------------------------------------------------------------------
# P1-5: CJK BM25, saturated BM25 normalization, heading/table split_markdown,
#       max_tokens guardrail, multi-form abstention, signal-driven CHUNK_SPLIT
# ---------------------------------------------------------------------------


def test_p1_5_cjk_bm25_and_saturated_normalization(tmp_path: Path) -> None:
    """tokenize_for_bm25 supports CJK bigrams + codes; saturated BM25 prevents 1.0 noise."""
    toks = tokenize_for_bm25("ERR_GW_4291 数据库主从切换故障排查")
    assert "err_gw_4291" in toks
    assert "数据" in toks
    assert "据库" in toks
    assert "主从" in toks
    assert "切换" in toks

    docs_dir = tmp_path / "cjk_docs"
    docs_dir.mkdir()
    (docs_dir / "doc_zh_db.md").write_text(
        "# 数据库主从切换手册\n当主库出现 ERR_DB_9001 超时时，执行主从切换并检查复制延迟。\n",
        encoding="utf-8",
    )
    (docs_dir / "doc_zh_cache.md").write_text(
        "# 缓存穿透排查指南\n使用布隆过滤器与空值缓存防止 Redis 缓存穿透，观察指标。\n",
        encoding="utf-8",
    )
    (docs_dir / "doc_en_misc.md").write_text(
        "# Gateway Overview\nStandard gateway routing overview and basic configuration guide.\n",
        encoding="utf-8",
    )

    clients = ModelClients(mock_mode=True)
    store = DualIndexStore(docs_dir=docs_dir, storage_dir=tmp_path / "qdrant_zh", clients=clients)
    try:
        zh_hits = store.search_bm25("数据库主从切换如何处理", "chunk_512", top_k=3)
        assert zh_hits
        assert zh_hits[0][0].doc_id == "doc_zh_db"

        # Saturated normalization: accidental single-word OOD match must NOT inflate to 1.0!
        ood_hits = store.search_bm25("office catering menu basic", "chunk_512", top_k=3)
        assert ood_hits
        assert ood_hits[0][1] < 0.50
    finally:
        store.close()


def test_p1_5_split_markdown_headings_tables_and_independent_params() -> None:
    """split_markdown keeps tables intact, preserves heading hierarchy, decouples prepend_title."""
    doc = (
        "# Gateway Runbook\n\n"
        "Introductory paragraph explaining service scope and baseline monitoring rules. " * 4
        + "\n\n## Error Code Table\n\n"
        "| Code | Cause | Fix |\n"
        "| --- | --- | --- |\n"
        "| ERR_GW_4291 | Burst exceeded | Raise X-Quota-Burst |\n"
        "| ERR_GW_5022 | Upstream reset | Drain unhealthy node |\n\n"
        "## Recovery Steps\n\n"
        + ("Step details describing controlled traffic shift and validation checks. " * 6)
    )

    chunks_with_title = split_markdown(
        "doc_tbl", doc, "chunk_512", chunk_size=320, chunk_overlap=0, prepend_title=True
    )
    chunks_no_title = split_markdown(
        "doc_tbl", doc, "chunk_512", chunk_size=320, chunk_overlap=0, prepend_title=False
    )
    assert len(chunks_with_title) >= 2
    assert len(chunks_no_title) >= 2

    # Independent prepend_title works even on chunk_512 profile!
    assert all(c["content"].lstrip().startswith("#") for c in chunks_with_title)
    assert any(not c["content"].lstrip().startswith("#") for c in chunks_no_title[1:])

    # Table rows remain together in a single chunk instead of being torn apart mid-table
    table_chunks = [c["content"] for c in chunks_with_title if "ERR_GW_4291" in c["content"]]
    assert len(table_chunks) == 1
    assert "ERR_GW_5022" in table_chunks[0]
    assert "| Code | Cause | Fix |" in table_chunks[0]


def test_p1_5_max_tokens_multiform_abstention_and_signal_driven_chunk_split() -> None:
    """generate_answer enforces max_tokens; abstention & CHUNK_SPLIT work without brittle rules."""
    # 1. max_tokens forwarded in live mode and enforced in mock mode
    captured_kwargs: dict[str, Any] = {}

    def _fake_create(**kwargs: Any) -> Any:
        captured_kwargs.update(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Grounded reply."))],
            usage=SimpleNamespace(prompt_tokens=30, completion_tokens=5),
        )

    live_clients = ModelClients(mock_mode=False)
    live_clients._sync_openai = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create))
    )  # type: ignore[assignment]
    live_clients.generate_answer("q", ["ctx"], max_tokens=192)
    assert captured_kwargs["max_tokens"] == 192

    mock_clients = ModelClients(mock_mode=True)
    short_out = mock_clients.generate_answer(
        "ERR_GW_4291",
        ["ERR_GW_4291 " + ("detailed remediation instructions " * 40)],
        max_tokens=16,
    )
    assert len(short_out.text) <= 64

    # 2. Multi-form and structured abstention detection
    assert is_abstention_response(f"{ABSTAIN_PREFIX} Missing docs.") is True
    assert is_abstention_response('{"abstained": true, "reason": "no context"}') is True
    assert is_abstention_response('{"status": "abstain", "answer": ""}') is True
    assert is_abstention_response('{"answerable": false}') is True
    assert (
        is_abstention_response(
            "I'm sorry, the provided context does not contain enough evidence to answer."
        )
        is True
    )
    assert is_abstention_response("知识库中未找到相关记录，无法回答该问题。") is True
    assert is_abstention_response("Increase X-Quota-Burst override to 500 req/s.") is False

    # 3. Signal-driven CHUNK_SPLIT attribution without synthetic category label
    split_sample = SampleEvalResult(
        sample_id="sig-split-1",
        query="What is the Step 5 emergency rollback command?",
        category="",  # NO synthetic label!
        is_unanswerable=False,
        expected_doc_ids=["doc_09_db_failover_sop"],
        expected_answer="Execute pg_ctl promote --rollback and restore synchronous_commit=on.",
        retrieved_doc_ids=["doc_09_db_failover_sop"],
        retrieved_chunks=[
            RetrievedChunk(
                chunk_id="doc_09_db_failover_sop::chunk_512::0",
                doc_id="doc_09_db_failover_sop",
                title="PostgreSQL Primary Failover SOP",
                content="Overview and preconditions for standard database failover monitoring.",
                chunk_index=0,
                total_chunks=4,
            )
        ],
        recall_at_k=1.0,
        mrr=1.0,
        faithfulness=0.40,
        abstained=False,
    )
    assert classify_sample_failure(split_sample) == FailureCategory.CHUNK_SPLIT

    # Whole intact document (total_chunks=1) with low faithfulness -> HALLUCINATION_OR_ABSTAIN_FAIL
    intact_sample = split_sample.model_copy(
        update={
            "retrieved_chunks": [
                split_sample.retrieved_chunks[0].model_copy(update={"total_chunks": 1})
            ]
        }
    )
    assert classify_sample_failure(intact_sample) == FailureCategory.HALLUCINATION_OR_ABSTAIN_FAIL
