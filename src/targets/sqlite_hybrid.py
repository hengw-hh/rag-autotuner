"""Generic SQLite FTS5 + OpenAI/Ollama hybrid RAG target adapter (supports Saul and others)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import hashlib
import json
import os
import re
import shutil
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import numpy as np

from src.api.security import validate_target_url
from src.evaluator.judge import FaithfulnessJudge, JudgeItem

if TYPE_CHECKING:
    from src.evaluator.holdout_generator import CorpusDocument
from src.rag_engine.clients import (
    ModelClients,
    estimate_tokens,
    get_model_clients,
    is_abstention_response,
)
from src.rag_engine.pipeline import ABSTAIN_MESSAGE
from src.rag_engine.usage import check_budget_before_call, record_usage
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
    build_safe_fts_query,
    compute_external_ndcg_at_k,
    load_flexible_dataset,
    percentile,
    split_stratified_dev_holdout,
)

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
_FTS_STRIP_RE = re.compile(
    r"""["'^*():;{}[\]\\|<>?!.,，。！？、；：“”‘’（）【】《》/+\-=~`@#$%&]+"""
)
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9]{2,}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
_JS_OPTIONS_RE = re.compile(
    r"export\s+const\s+DEFAULT_SEARCH_OPTIONS\s*=\s*\{[^}]*\};",
    re.MULTILINE | re.DOTALL,
)


def discover_saul_home() -> Path | None:
    """Auto-discover local Saul workspace via SAUL_HOME or LOCALAPPDATA hint file."""
    env_home = os.getenv("SAUL_HOME", "").strip()
    if env_home and Path(env_home).exists():
        return Path(env_home)
    local_app_data = os.getenv("LOCALAPPDATA", "").strip()
    if local_app_data:
        hint = Path(local_app_data) / "SaulGoodman" / "saul-home.txt"
        if hint.exists():
            raw = hint.read_text(encoding="utf-8").strip()
            if raw and Path(raw).exists():
                return Path(raw)
    return None


def _entity_key_from_doc_id(doc_id: str) -> str:
    parts = doc_id.split(":")
    if len(parts) >= 4 and parts[-1].isdigit():
        return ":".join(parts[:-1])
    return doc_id


def _deterministic_mock_vector(text: str, dim: int = 64) -> np.ndarray:
    """Deterministic unit-norm embedding used strictly in offline unit tests."""
    vec = np.zeros(dim, dtype=np.float32)
    cleaned = _FTS_STRIP_RE.sub(" ", text.lower()).strip()
    feats: list[str] = []
    for part in cleaned.split():
        for m in _ASCII_TOKEN_RE.finditer(part):
            feats.append(m.group(0))
        for m in _CJK_RUN_RE.finditer(part):
            run = m.group(0)
            feats.append(run)
            for i in range(len(run) - 1):
                feats.append(run[i : i + 2])
    if not feats:
        feats = ["empty"]
    for feat in feats:
        digest = hashlib.sha256(feat.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dim
        sign = 1.0 if (digest[2] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 0 else vec


def classify_external_failure(
    sample: ExternalQuerySample,
    config: ExternalSearchConfig,
    hits: list[TargetQueryHit],
    raw_top5: list[TargetQueryHit],
    matched_terms: list[str],
    term_coverage: float,
    faithfulness: float | None = None,
    abstained: bool = False,
) -> tuple[ExternalFailureCategory | None, str]:
    """Deterministically diagnose root cause on one evaluated external-target sample."""
    if sample.category == "negative":
        if hits:
            top = hits[0]
            return (
                ExternalFailureCategory.NEGATIVE_NOISE_LEAK,
                f"Negative query leaked {len(hits)} hit(s); top={top.doc_id} "
                f"(vec={top.vector_score}, score={top.score}).",
            )
        if faithfulness is not None and not abstained:
            return (
                ExternalFailureCategory.HALLUCINATION_OR_ABSTAIN_FAIL,
                "Negative query returned a non-abstaining answer despite zero retrieved hits.",
            )
        return None, ""

    if not hits:
        if raw_top5 and raw_top5[0].vector_score < config.min_vector_score:
            top = raw_top5[0]
            return (
                ExternalFailureCategory.VECTOR_GATE_DROP,
                f"Top candidate {top.doc_id} had vector_score={top.vector_score} < "
                f"min_vector_score={config.min_vector_score} (dropped before FTS boost).",
            )
        return (
            ExternalFailureCategory.VECTOR_GATE_DROP,
            f"Zero hits passed min_score={config.min_score} and "
            f"min_vector_score={config.min_vector_score}.",
        )

    if faithfulness is not None and faithfulness < 0.65:
        return (
            ExternalFailureCategory.HALLUCINATION_OR_ABSTAIN_FAIL,
            f"Generated answer scored low faithfulness ({faithfulness:.2f} < 0.65).",
        )

    if term_coverage < 0.75:
        entities = [h.entity_key for h in hits if h.entity_key]
        if len(entities) >= 2 and len(set(entities)) < len(entities):
            return (
                ExternalFailureCategory.ENTITY_DUPLICATION,
                f"Duplicate chunks from entity {entities[0]} occupied top_k={config.top_k} slots.",
            )
        extra_blob = " ".join(f"{h.title} {h.content}".lower() for h in raw_top5[config.top_k :])
        missed = [t for t in sample.expected_terms if t not in matched_terms]
        if any(t.lower() in extra_blob for t in missed):
            return (
                ExternalFailureCategory.TOP_K_TRUNCATION,
                f"Missed terms {missed} appeared in ranks {config.top_k + 1}..5 but were clipped "
                f"by top_k={config.top_k}.",
            )
        return (
            ExternalFailureCategory.TERM_PARTIAL_COVERAGE,
            f"Partial coverage ({term_coverage:.0%}); missed {missed}.",
        )
    return None, ""


def judge_external_traces(
    traces: list[ExternalQueryTrace],
    judge: FaithfulnessJudge,
) -> list[ExternalQueryTrace]:
    """Run async Semaphore-bounded FaithfulnessJudge across external traces with answers."""
    if not traces or not any(t.answer.strip() for t in traces):
        return traces

    items = [
        JudgeItem(
            sample_id=t.sample_id,
            query=t.query,
            answer=t.answer,
            context_blocks=[h.content for h in t.hits],
            is_unanswerable=(t.category == "negative"),
            abstained=t.abstained,
        )
        for t in traces
    ]
    coro = judge.evaluate_batch(items)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        scores = asyncio.run(coro)
    else:
        ctx = contextvars.copy_context()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            scores = pool.submit(ctx.run, asyncio.run, coro).result()

    updated: list[ExternalQueryTrace] = []
    for trace, faith in zip(traces, scores, strict=True):
        f_cat = trace.failure_category
        f_detail = trace.failure_detail
        if f_cat is None and faith < 0.65:
            f_cat = ExternalFailureCategory.HALLUCINATION_OR_ABSTAIN_FAIL
            f_detail = f"Answer faithfulness {faith:.2f} fell below 0.65 grounding threshold."
        updated.append(
            trace.model_copy(
                update={
                    "faithfulness": round(faith, 4),
                    "failure_category": f_cat,
                    "failure_detail": f_detail,
                }
            )
        )
    return updated


def aggregate_external_traces(
    traces: list[ExternalQueryTrace],
    embed_times: list[float],
    search_times: list[float],
    baseline_chars: float | None = None,
) -> ExternalEvalMetrics:
    """Compute composite metrics (with optional E2E faithfulness) and hard guardrails."""
    pos_traces = [t for t in traces if t.category == "positive"]
    neg_traces = [t for t in traces if t.category == "negative"]

    hit_rate = sum(1 for t in pos_traces if t.hit_success) / max(1, len(pos_traces))
    term_cov = sum(t.term_coverage for t in pos_traces) / max(1, len(pos_traces))
    mrr = sum(t.mrr for t in pos_traces) / max(1, len(pos_traces))
    ndcg_at_k = sum(t.ndcg_at_k for t in pos_traces) / max(1, len(pos_traces))
    fp_rate = sum(1 for t in neg_traces if t.false_positive) / max(1, len(neg_traces))
    abstain_acc = 1.0 - fp_rate

    judged = [t.faithfulness for t in traces if t.faithfulness is not None]
    mean_faith = round(sum(judged) / len(judged), 4) if judged else None

    pos_vecs = [t.top_raw_vector_score for t in pos_traces]
    neg_vecs = [t.top_raw_vector_score for t in neg_traces]
    min_pos = min(pos_vecs) if pos_vecs else 0.0
    med_pos = percentile(pos_vecs, 0.5)
    max_neg = max(neg_vecs) if neg_vecs else 0.0
    med_neg = percentile(neg_vecs, 0.5)
    avg_chars = sum(t.returned_chars for t in traces) / max(1, len(traces))

    if mean_faith is not None:
        raw_score = (
            (0.25 * hit_rate)
            + (0.20 * term_cov)
            + (0.10 * mrr)
            + (0.25 * mean_faith)
            + (0.20 * abstain_acc)
        )
    else:
        raw_score = (0.30 * hit_rate) + (0.30 * term_cov) + (0.15 * mrr) + (0.25 * abstain_acc)

    violated = False
    reasons: list[str] = []
    penalty = 0.0
    if fp_rate > 0.0:
        violated = True
        penalty += 0.25 * fp_rate
        reasons.append(f"false_positive_rate={fp_rate:.1%} exceeded 0% abstention guardrail")

    if baseline_chars and baseline_chars > 0 and avg_chars > baseline_chars * 2.2:
        violated = True
        penalty += 0.12
        reasons.append(
            f"avg_returned_chars ({avg_chars:.0f}) exceeded "
            f"2.2x baseline ({baseline_chars * 2.2:.0f})"
        )
    elif baseline_chars and baseline_chars > 0 and avg_chars > baseline_chars:
        penalty += ((avg_chars / baseline_chars) - 1.0) * 0.015

    return ExternalEvalMetrics(
        sample_count=len(traces),
        positive_count=len(pos_traces),
        negative_count=len(neg_traces),
        hit_rate=round(hit_rate, 4),
        term_coverage=round(term_cov, 4),
        mrr=round(mrr, 4),
        ndcg_at_k=round(ndcg_at_k, 4),
        abstain_accuracy=round(abstain_acc, 4),
        false_positive_rate=round(fp_rate, 4),
        faithfulness=mean_faith,
        faithfulness_evaluated_count=len(judged),
        min_pos_vector_score=round(min_pos, 4),
        median_pos_vector_score=round(med_pos, 4),
        max_neg_vector_score=round(max_neg, 4),
        median_neg_vector_score=round(med_neg, 4),
        score_margin=round(min_pos - max_neg, 4),
        embed_p95_ms=percentile(embed_times, 0.95),
        search_p95_ms=percentile(search_times, 0.95),
        avg_returned_chars=round(avg_chars, 1),
        composite_score=round(max(0.0, raw_score - penalty), 4),
        guardrail_violated=violated,
        guardrail_reasons=reasons,
    )


@dataclass(frozen=True)
class _DocRow:
    rowid: int
    doc_id: str
    namespace: str
    doc_type: str
    title: str
    content: str
    entity_key: str


class SqliteHybridTarget(ExternalTargetAdapter):
    """Pluggable adapter for any SQLite FTS5 + Float32 vector RAG store (including Saul)."""

    def __init__(
        self,
        profile: TargetProfile,
        mock_embed: bool = False,
        clients: ModelClients | None = None,
    ) -> None:
        super().__init__(profile)
        s = profile.settings
        self.db_path = Path(str(s["db_path"]))
        self.dataset_path = Path(str(s["dataset_path"]))
        self.namespace = str(s.get("namespace", "canon"))
        self.mock_embed = mock_embed or bool(s.get("mock_embed", False))
        raw_emb_url = str(s.get("embedding_base_url", DEFAULT_OLLAMA_BASE_URL)).rstrip("/")
        if s.get("embedding_base_url") or not self.mock_embed:
            raw_emb_url = validate_target_url(raw_emb_url).rstrip("/")
        self.embedding_base_url = raw_emb_url
        self.embedding_model = str(s.get("embedding_model", "bge-m3"))
        emb_key_env = str(s.get("embedding_api_key_env", "")).strip()
        resolved_emb_key = (
            str(s.get("embedding_api_key") or "").strip()
            or (os.getenv(emb_key_env, "").strip() if emb_key_env else "")
            or "ollama"
        )
        self.embedding_api_key = resolved_emb_key
        self.publish_config_path = Path(
            str(s.get("publish_config_path", f"configs/targets/{profile.target_id}.tuned.json"))
        )
        self.js_source_path = Path(str(s["js_source_path"])) if s.get("js_source_path") else None
        self.generate_answers = bool(s.get("generate_answers", False))
        self.clients = clients or get_model_clients()
        self.judge = FaithfulnessJudge(clients=self.clients)

        self._lock = threading.RLock()
        self._docs: list[_DocRow] = []
        self._matrix: np.ndarray | None = None
        self._dim: int = 0
        self._embed_cache: dict[str, tuple[np.ndarray, float]] = {}

    def baseline_config(self) -> ExternalSearchConfig:
        raw = self.profile.settings.get("baseline_config")
        if isinstance(raw, dict):
            return ExternalSearchConfig.model_validate(raw)
        return ExternalSearchConfig()

    def _open_ro(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise FileNotFoundError(f"SQLite RAG DB not found: {self.db_path}")
        uri = f"file:{self.db_path.resolve().as_posix()}?mode=ro"
        return sqlite3.connect(uri, uri=True, check_same_thread=False)

    def _ensure_loaded(self) -> None:
        with self._lock:
            if self._matrix is not None:
                return
            conn = self._open_ro()
            try:
                rows = conn.execute(
                    """
                    SELECT d.rowid, d.id, d.namespace, d.doc_type, d.title, d.content, v.embedding
                    FROM documents d
                    INNER JOIN document_vectors v ON v.doc_rowid = d.rowid
                    WHERE d.namespace = ?
                    ORDER BY d.rowid
                    """,
                    (self.namespace,),
                ).fetchall()
                docs: list[_DocRow] = []
                vecs: list[np.ndarray] = []
                for r in rows:
                    docs.append(
                        _DocRow(
                            rowid=int(r[0]),
                            doc_id=str(r[1]),
                            namespace=str(r[2]),
                            doc_type=str(r[3]),
                            title=str(r[4]),
                            content=str(r[5]),
                            entity_key=_entity_key_from_doc_id(str(r[1])),
                        )
                    )
                    vecs.append(np.frombuffer(r[6], dtype=np.float32).copy())
                self._docs = docs
                if vecs:
                    self._matrix = np.vstack(vecs)
                    self._dim = int(self._matrix.shape[1])
                else:
                    self._matrix = np.zeros((0, 0), dtype=np.float32)
                    self._dim = 0
            finally:
                conn.close()

    def inspect(self) -> TargetHealth:
        db_exists = self.db_path.exists()
        ds_exists = self.dataset_path.exists()
        doc_count = 0
        emb_model = self.embedding_model
        emb_dim = 0
        doc_types: dict[str, int] = {}
        dev_n = 0
        hold_n = 0
        err: str | None = None
        ollama_ok = self.mock_embed
        models: list[str] = ["mock-bge-m3"] if self.mock_embed else []

        if db_exists:
            try:
                conn = self._open_ro()
                try:
                    meta = dict(conn.execute("SELECT key, value FROM index_meta").fetchall())
                    emb_model = str(meta.get("embedding_model", self.embedding_model))
                    emb_dim = int(meta.get("embedding_dim", "0") or 0)
                    doc_count = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
                    rows = conn.execute(
                        "SELECT doc_type, COUNT(*) FROM documents "
                        "GROUP BY doc_type ORDER BY COUNT(*) DESC"
                    ).fetchall()
                    doc_types = {str(r[0]): int(r[1]) for r in rows}
                finally:
                    conn.close()
            except Exception as exc:
                err = f"SQLite inspect error: {exc}"

        presets: list[dict[str, str]] = []
        if ds_exists:
            samples = load_flexible_dataset(self.dataset_path)
            dev, holdout = split_stratified_dev_holdout(samples)
            dev_n = len(dev)
            hold_n = len(holdout)
            pos = [s for s in samples if s.category == "positive"]
            neg = [s for s in samples if s.category == "negative"]
            for s in pos[:3] + neg[:1]:
                presets.append({"label": f"{s.id}: {s.query[:22]}", "query": s.query})

        if not self.mock_embed:
            try:
                if "11434" in self.embedding_base_url:
                    probe_url = validate_target_url(DEFAULT_OLLAMA_TAGS_URL)
                    resp = httpx.get(probe_url, timeout=2.5, follow_redirects=False)
                    if resp.status_code == 200:
                        ollama_ok = True
                        models = [m.get("name", "") for m in resp.json().get("models", [])]
                else:
                    probe_url = validate_target_url(f"{self.embedding_base_url}/models")
                    resp = httpx.get(probe_url, timeout=2.5, follow_redirects=False)
                    ollama_ok = resp.status_code < 500
            except Exception:
                ollama_ok = False

        available = db_exists and ds_exists and ollama_ok and err is None
        return TargetHealth(
            target_id=self.profile.target_id,
            name=self.profile.name,
            kind=self.profile.kind,
            available=available,
            document_count=doc_count,
            embedding_model=emb_model,
            embedding_dim=emb_dim,
            dev_count=dev_n,
            holdout_count=hold_n,
            publish_destination=str(self.publish_config_path),
            supports_source_patch=self.js_source_path is not None and self.js_source_path.exists(),
            preset_queries=presets,
            details={
                "db_path": str(self.db_path),
                "dataset_path": str(self.dataset_path),
                "namespace": self.namespace,
                "embedding_base_url": self.embedding_base_url,
                "doc_types": doc_types,
                "embedding_service_ok": ollama_ok,
                "models": models[:4],
                "js_source_path": str(self.js_source_path) if self.js_source_path else None,
            },
            error=err,
        )

    def load_dev_samples(self) -> list[ExternalQuerySample]:
        dev, _ = split_stratified_dev_holdout(load_flexible_dataset(self.dataset_path))
        return dev

    def load_holdout_samples(self) -> list[ExternalQuerySample]:
        _, holdout = split_stratified_dev_holdout(load_flexible_dataset(self.dataset_path))
        return holdout

    def sample_corpus_docs(self, limit: int = 24) -> list[CorpusDocument]:
        """Deterministic stratified + equidistant full-DB sampling for Blind Examiner Holdout."""
        if not self.db_path.exists():
            return []
        from src.evaluator.holdout_generator import CorpusDocument

        cap = max(1, int(limit))
        conn = self._open_ro()
        try:
            meta_rows = conn.execute(
                """
                SELECT rowid, COALESCE(NULLIF(TRIM(doc_type), ''), 'doc') AS dtype
                FROM documents
                WHERE namespace = ? AND TRIM(COALESCE(content, '')) != ''
                ORDER BY rowid
                """,
                (self.namespace,),
            ).fetchall()
            if not meta_rows:
                return []

            if len(meta_rows) <= cap:
                selected_rowids = [int(r[0]) for r in meta_rows]
            else:
                strata: dict[str, list[int]] = {}
                for rowid, dtype in meta_rows:
                    strata.setdefault(str(dtype), []).append(int(rowid))

                types_sorted = sorted(strata.keys())
                total_docs = len(meta_rows)
                # Allocate quotas across doc_type strata proportionally (at least 1 when cap allows)
                quotas: dict[str, int] = {t: 0 for t in types_sorted}
                if cap >= len(types_sorted):
                    for t in types_sorted:
                        quotas[t] = 1
                    remaining = cap - len(types_sorted)
                else:
                    # Pick most populous strata deterministically when limit < number of strata
                    by_size = sorted(types_sorted, key=lambda t: (-len(strata[t]), t))
                    for t in by_size[:cap]:
                        quotas[t] = 1
                    remaining = 0

                if remaining > 0:
                    remainders: list[tuple[float, str]] = []
                    for t in types_sorted:
                        spare = len(strata[t]) - quotas[t]
                        if spare <= 0:
                            continue
                        exact = (len(strata[t]) / total_docs) * remaining
                        add = min(spare, int(exact))
                        quotas[t] += add
                        remainders.append((exact - add, t))
                    left = cap - sum(quotas.values())
                    for _, t in sorted(remainders, key=lambda x: (-x[0], x[1])):
                        if left <= 0:
                            break
                        if quotas[t] < len(strata[t]):
                            quotas[t] += 1
                            left -= 1
                    # Final fill if rounding left unused slots
                    while left > 0:
                        progressed = False
                        for t in types_sorted:
                            if quotas[t] < len(strata[t]) and left > 0:
                                quotas[t] += 1
                                left -= 1
                                progressed = True
                        if not progressed:
                            break

                selected_rowids = []
                for t in types_sorted:
                    q = quotas[t]
                    group = strata[t]
                    if q <= 0:
                        continue
                    if q >= len(group):
                        selected_rowids.extend(group)
                    elif q == 1:
                        selected_rowids.append(group[len(group) // 2])
                    else:
                        m = len(group)
                        picked_indices: list[int] = []
                        for i in range(q):
                            idx = round(i * (m - 1) / (q - 1))
                            if idx not in picked_indices:
                                picked_indices.append(idx)
                        selected_rowids.extend(group[idx] for idx in picked_indices)
                selected_rowids.sort()

            placeholders = ",".join("?" for _ in selected_rowids)
            rows = conn.execute(
                f"""
                SELECT id, doc_type, title, content
                FROM documents
                WHERE rowid IN ({placeholders})
                ORDER BY rowid
                """,
                tuple(selected_rowids),
            ).fetchall()
            docs: list[CorpusDocument] = []
            for row in rows:
                content = str(row[3] or "").strip()
                if not content:
                    continue
                docs.append(
                    CorpusDocument(
                        doc_id=str(row[0]),
                        doc_type=str(row[1] or "doc"),
                        title=str(row[2] or row[0]),
                        content=content,
                    )
                )
            return docs
        except Exception:
            return []
        finally:
            conn.close()

    def _embed_queries(self, queries: list[str]) -> tuple[list[np.ndarray], list[float]]:
        self._ensure_loaded()
        dim = self._dim or 1024
        if self.mock_embed:
            return [_deterministic_mock_vector(q, dim=dim) for q in queries], [0.5 for _ in queries]

        missing: list[str] = []
        with self._lock:
            for q in queries:
                if q not in self._embed_cache and q not in missing:
                    missing.append(q)

        if missing:
            est_tok = sum(estimate_tokens(q) for q in missing)
            check_budget_before_call("embedding", estimated_prompt_tokens=est_tok)
            embed_url = validate_target_url(f"{self.embedding_base_url}/embeddings")
            t0 = time.perf_counter()
            resp = httpx.post(
                embed_url,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.embedding_api_key}",
                },
                json={"model": self.embedding_model, "input": missing},
                timeout=90.0,
                follow_redirects=False,
            )
            resp.raise_for_status()
            usage_obj = resp.json().get("usage") or {}
            used_tok = int(usage_obj.get("prompt_tokens") or est_tok)
            is_local = (
                "127.0.0.1" in self.embedding_base_url.lower()
                or "localhost" in self.embedding_base_url.lower()
            )
            record_usage("embedding", calls=1, prompt_tokens=used_tok, is_local=is_local)
            per_ms = round(((time.perf_counter() - t0) * 1000.0) / max(1, len(missing)), 2)
            ordered = sorted(resp.json()["data"], key=lambda x: int(x.get("index", 0)))
            with self._lock:
                for q_text, item in zip(missing, ordered, strict=True):
                    arr = np.array(item["embedding"], dtype=np.float32)
                    norm = float(np.linalg.norm(arr))
                    if norm > 0:
                        arr = arr / norm
                    self._embed_cache[q_text] = (arr, per_ms)

        with self._lock:
            vecs = [self._embed_cache[q][0] for q in queries]
            times = [self._embed_cache[q][1] for q in queries]
        return vecs, times

    def _fts_scores(self, query_text: str) -> dict[int, float]:
        fts_q = build_safe_fts_query(query_text)
        if not fts_q:
            return {}
        conn = self._open_ro()
        try:
            rows = conn.execute(
                """
                SELECT d.rowid, bm25(documents_fts) AS rank
                FROM documents_fts
                INNER JOIN documents d ON d.rowid = documents_fts.rowid
                WHERE documents_fts MATCH ? AND d.namespace = ?
                ORDER BY rank
                LIMIT 50
                """,
                (fts_q, self.namespace),
            ).fetchall()
            out: dict[int, float] = {}
            for rowid, rank in rows:
                raw = abs(float(rank))
                out[int(rowid)] = raw / (raw + 1.0)
            return out
        except sqlite3.OperationalError:
            return {}
        finally:
            conn.close()

    def _search_vector(
        self,
        query_text: str,
        qvec: np.ndarray,
        config: ExternalSearchConfig,
    ) -> tuple[list[TargetQueryHit], list[TargetQueryHit], float]:
        self._ensure_loaded()
        t0 = time.perf_counter()
        if self._matrix is None or not self._docs:
            return [], [], 0.0

        sims = np.maximum(0.0, self._matrix @ qvec)
        fts_map = self._fts_scores(query_text)

        candidate_indices = set(int(i) for i in np.argsort(-sims)[:25])
        rowid_map = {d.rowid: idx for idx, d in enumerate(self._docs)}
        for rowid in fts_map:
            if rowid in rowid_map:
                candidate_indices.add(rowid_map[rowid])

        rescue_floor = (
            config.fts_rescue_min_vector
            if config.fts_rescue_min_vector is not None
            else config.min_vector_score
        )
        raw_hits: list[TargetQueryHit] = []
        passing: list[TargetQueryHit] = []

        for idx in candidate_indices:
            doc = self._docs[idx]
            v_score = float(sims[idx])
            t_score = float(fts_map.get(doc.rowid, 0.0))
            combined = (config.vector_weight * v_score) + (config.text_weight * t_score)
            if t_score == 0.0:
                combined = max(combined, v_score * 0.92)

            rescued = False
            ok_vec = v_score >= config.min_vector_score
            if not ok_vec and t_score >= 0.45 and v_score >= rescue_floor:
                ok_vec = True
                rescued = True

            hit = TargetQueryHit(
                doc_id=doc.doc_id,
                doc_type=doc.doc_type,
                title=doc.title,
                content=doc.content,
                content_preview=doc.content[:240].replace("\n", " "),
                score=round(combined, 4),
                vector_score=round(v_score, 4),
                text_score=round(t_score, 4),
                entity_key=doc.entity_key,
                rescued_by_fts=rescued,
            )
            raw_hits.append(hit)
            if ok_vec and combined >= config.min_score:
                passing.append(hit)

        raw_hits.sort(key=lambda h: (h.vector_score, h.score), reverse=True)
        passing.sort(key=lambda h: (h.score, h.vector_score), reverse=True)

        if config.max_chunks_per_entity > 0:
            selected: list[TargetQueryHit] = []
            counts: dict[str, int] = {}
            for hit in passing:
                c = counts.get(hit.entity_key, 0)
                if c >= config.max_chunks_per_entity:
                    continue
                counts[hit.entity_key] = c + 1
                selected.append(hit)
                if len(selected) >= config.top_k:
                    break
        else:
            selected = passing[: config.top_k]

        return selected, raw_hits[:5], round((time.perf_counter() - t0) * 1000.0, 2)

    def evaluate_samples(
        self,
        samples: list[ExternalQuerySample],
        config: ExternalSearchConfig,
        baseline_chars: float | None = None,
    ) -> tuple[ExternalEvalMetrics, list[ExternalQueryTrace]]:
        vecs, embed_times = self._embed_queries([s.query for s in samples])
        traces: list[ExternalQueryTrace] = []
        search_times: list[float] = []

        for sample, qvec, emb_ms in zip(samples, vecs, embed_times, strict=True):
            hits, raw_top5, s_ms = self._search_vector(sample.query, qvec, config)
            search_times.append(s_ms)
            top_raw = raw_top5[0] if raw_top5 else None
            returned_chars = sum(len(h.title) + len(h.content) for h in hits)
            answer_text = ""
            abstained = len(hits) == 0
            if self.generate_answers:
                if not hits:
                    answer_text = ABSTAIN_MESSAGE
                    abstained = True
                else:
                    gen = self.clients.generate_answer(sample.query, [h.content for h in hits])
                    answer_text = gen.text
                    abstained = is_abstention_response(answer_text)

            ndcg_val = compute_external_ndcg_at_k(sample, hits)

            if sample.category == "positive":
                blob = " ".join(f"{h.title} {h.content}".lower() for h in hits)
                if sample.expected_terms:
                    matched = [t for t in sample.expected_terms if t.lower() in blob]
                    missed = [t for t in sample.expected_terms if t.lower() not in blob]
                    cov = len(matched) / len(sample.expected_terms)
                    hit_ok = len(matched) > 0
                    mrr = 0.0
                    for rank, h in enumerate(hits, start=1):
                        hb = f"{h.title} {h.content}".lower()
                        if any(t.lower() in hb for t in sample.expected_terms):
                            mrr = 1.0 / rank
                            break
                else:
                    exp_set = set(sample.expected_doc_ids)
                    got_ids = [h.doc_id for h in hits]
                    matched = [d for d in sample.expected_doc_ids if d in got_ids]
                    missed = [d for d in sample.expected_doc_ids if d not in got_ids]
                    cov = len(matched) / max(1, len(exp_set))
                    hit_ok = cov > 0
                    mrr = next(
                        (1.0 / r for r, d in enumerate(got_ids, start=1) if d in exp_set),
                        0.0,
                    )

                f_cat, f_detail = classify_external_failure(
                    sample, config, hits, raw_top5, matched, cov
                )
                traces.append(
                    ExternalQueryTrace(
                        sample_id=sample.id,
                        split=sample.split,
                        category=sample.category,
                        query=sample.query,
                        expected_terms=list(sample.expected_terms),
                        expected_doc_ids=list(sample.expected_doc_ids),
                        matched_terms=matched,
                        missed_terms=missed,
                        term_coverage=round(cov, 4),
                        hit_success=hit_ok,
                        mrr=round(mrr, 4),
                        ndcg_at_k=ndcg_val,
                        false_positive=False,
                        top_raw_vector_score=top_raw.vector_score if top_raw else 0.0,
                        top_raw_doc_id=top_raw.doc_id if top_raw else "",
                        top_raw_title=top_raw.title if top_raw else "",
                        returned_chars=returned_chars,
                        embed_ms=emb_ms,
                        search_ms=s_ms,
                        answer=answer_text,
                        abstained=abstained,
                        hits=hits,
                        failure_category=f_cat,
                        failure_detail=f_detail,
                    )
                )
            else:
                is_fp = len(hits) > 0
                f_cat, f_detail = classify_external_failure(sample, config, hits, raw_top5, [], 0.0)
                traces.append(
                    ExternalQueryTrace(
                        sample_id=sample.id,
                        split=sample.split,
                        category=sample.category,
                        query=sample.query,
                        term_coverage=0.0 if is_fp else 1.0,
                        hit_success=not is_fp,
                        mrr=0.0 if is_fp else 1.0,
                        ndcg_at_k=ndcg_val,
                        false_positive=is_fp,
                        top_raw_vector_score=top_raw.vector_score if top_raw else 0.0,
                        top_raw_doc_id=top_raw.doc_id if top_raw else "",
                        top_raw_title=top_raw.title if top_raw else "",
                        returned_chars=returned_chars,
                        embed_ms=emb_ms,
                        search_ms=s_ms,
                        answer=answer_text,
                        abstained=abstained,
                        hits=hits,
                        failure_category=f_cat,
                        failure_detail=f_detail,
                    )
                )

        if self.generate_answers:
            traces = judge_external_traces(traces, self.judge)

        metrics = aggregate_external_traces(traces, embed_times, search_times, baseline_chars)
        return metrics, traces

    def run_live_query(
        self,
        query: str,
        baseline_cfg: ExternalSearchConfig | None = None,
        tuned_cfg: ExternalSearchConfig | None = None,
    ) -> TargetLiveQueryResult:
        b_cfg = baseline_cfg or self.baseline_config()
        if tuned_cfg is None and self.publish_config_path.exists():
            raw = json.loads(self.publish_config_path.read_text(encoding="utf-8"))
            tuned_cfg = ExternalSearchConfig.model_validate(raw.get("config", raw))
        t_cfg = tuned_cfg or ExternalSearchConfig(
            top_k=3,
            min_score=0.45,
            min_vector_score=0.45,
            vector_weight=0.70,
            text_weight=0.30,
            max_chunks_per_entity=1,
            fts_rescue_min_vector=0.40,
        )
        vecs, emb_times = self._embed_queries([query])
        b_hits, b_raw, b_ms = self._search_vector(query, vecs[0], b_cfg)
        t_hits, _, t_ms = self._search_vector(query, vecs[0], t_cfg)
        return TargetLiveQueryResult(
            target_id=self.profile.target_id,
            query=query,
            embed_ms=emb_times[0],
            baseline={
                "config": b_cfg.normalized_dict(),
                "search_ms": b_ms,
                "hit_count": len(b_hits),
                "hits": [h.model_dump(mode="json") for h in b_hits],
                "raw_top5": [h.model_dump(mode="json") for h in b_raw],
            },
            tuned={
                "config": t_cfg.normalized_dict(),
                "search_ms": t_ms,
                "hit_count": len(t_hits),
                "hits": [h.model_dump(mode="json") for h in t_hits],
            },
        )

    def render_patch_snippet(self, config: ExternalSearchConfig) -> str:
        rescue = (
            config.fts_rescue_min_vector
            if config.fts_rescue_min_vector is not None
            else config.min_vector_score
        )
        if self.js_source_path:
            return (
                f"// Auto-apply target: {self.js_source_path}\n"
                "export const DEFAULT_SEARCH_OPTIONS = {\n"
                f"  topK: {config.top_k},\n"
                f"  minScore: {config.min_score},\n"
                f"  minVectorScore: {config.min_vector_score},\n"
                f"  vectorWeight: {config.vector_weight},\n"
                f"  textWeight: {config.text_weight},\n"
                f"  maxChunksPerEntity: {config.max_chunks_per_entity},\n"
                f"  ftsRescueMinVector: {rescue},\n"
                "};"
            )
        return json.dumps(config.normalized_dict(), indent=2, ensure_ascii=False)

    def apply_config(
        self,
        config: ExternalSearchConfig,
        apply_mode: str = "config_file",
        thread_id: str = "",
        reviewer: str = "",
        idempotency_key: str | None = None,
    ) -> TargetApplyResult:
        """Write tuned JSON config (and optionally patch JS source with automatic .bak backup)."""
        self.publish_config_path.parent.mkdir(parents=True, exist_ok=True)
        backup_path: str | None = None
        if self.publish_config_path.exists():
            ts = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
            bak = self.publish_config_path.with_suffix(f".{ts}.bak")
            shutil.copy2(self.publish_config_path, bak)
            backup_path = str(bak)

        payload = {
            "target_id": self.profile.target_id,
            "thread_id": thread_id,
            "reviewer": reviewer,
            "applied_at": datetime.now(UTC).isoformat(),
            "config": config.normalized_dict(),
        }
        self.publish_config_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        if apply_mode == "patch_source" and self.js_source_path and self.js_source_path.exists():
            src_text = self.js_source_path.read_text(encoding="utf-8")
            if _JS_OPTIONS_RE.search(src_text):
                ts = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
                src_bak = self.js_source_path.with_suffix(f".mjs.{ts}.bak")
                shutil.copy2(self.js_source_path, src_bak)
                rescue = (
                    config.fts_rescue_min_vector
                    if config.fts_rescue_min_vector is not None
                    else config.min_vector_score
                )
                replacement = (
                    "export const DEFAULT_SEARCH_OPTIONS = {\n"
                    f"  topK: {config.top_k},\n"
                    f"  minScore: {config.min_score},\n"
                    f"  minVectorScore: {config.min_vector_score},\n"
                    f"  vectorWeight: {config.vector_weight},\n"
                    f"  textWeight: {config.text_weight},\n"
                    f"  maxChunksPerEntity: {config.max_chunks_per_entity},\n"
                    f"  ftsRescueMinVector: {rescue},\n"
                    "};"
                )
                updated = _JS_OPTIONS_RE.sub(replacement, src_text, count=1)
                self.js_source_path.write_text(updated, encoding="utf-8")
                return TargetApplyResult(
                    target_id=self.profile.target_id,
                    applied=True,
                    method="js_patch_with_backup",
                    destination=str(self.js_source_path),
                    backup_path=str(src_bak),
                    summary=(
                        f"Patched DEFAULT_SEARCH_OPTIONS in {self.js_source_path.name} "
                        f"(backup: {src_bak.name}) and saved {self.publish_config_path}."
                    ),
                )

        return TargetApplyResult(
            target_id=self.profile.target_id,
            applied=True,
            method="json_file",
            destination=str(self.publish_config_path),
            backup_path=backup_path,
            summary=f"Saved tuned config to {self.publish_config_path}.",
        )
