"""Core domain contracts and pure helpers for pluggable RAG target adapters."""

from __future__ import annotations

import hashlib
import json
import math
import re
from abc import ABC, abstractmethod
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.targets.param_space import ParamSpace

if TYPE_CHECKING:
    from src.evaluator.holdout_generator import CorpusDocument

TargetKind = Literal["builtin_qdrant", "sqlite_hybrid", "http_rag"]

_FTS_STRIP_RE = re.compile(
    r"""["'^*():;{}[\]\\|<>?!.,，。！？、；：“”‘’（）【】《》/+\-=~`@#$%&]+"""
)
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9]{2,}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


class ExternalFailureCategory(StrEnum):
    """Domain failure taxonomy for external retrieval targets (SQLite hybrid / HTTP RAG)."""

    VECTOR_GATE_DROP = "VECTOR_GATE_DROP"
    TOP_K_TRUNCATION = "TOP_K_TRUNCATION"
    ENTITY_DUPLICATION = "ENTITY_DUPLICATION"
    NEGATIVE_NOISE_LEAK = "NEGATIVE_NOISE_LEAK"
    TERM_PARTIAL_COVERAGE = "TERM_PARTIAL_COVERAGE"
    HALLUCINATION_OR_ABSTAIN_FAIL = "HALLUCINATION_OR_ABSTAIN_FAIL"


class ExternalSearchConfig(BaseModel):
    """Validated query-time search parameters for SQLite hybrid and generic HTTP RAG targets."""

    model_config = ConfigDict(extra="forbid")

    top_k: int = Field(default=2, ge=1, le=10)
    min_score: float = Field(default=0.46, ge=0.0, le=0.95)
    min_vector_score: float = Field(default=0.47, ge=0.0, le=0.95)
    vector_weight: float = Field(default=0.78, ge=0.0, le=1.0)
    text_weight: float = Field(default=0.22, ge=0.0, le=1.0)
    max_chunks_per_entity: int = Field(default=0, ge=0, le=5)
    fts_rescue_min_vector: float | None = Field(default=None, ge=0.0, le=0.95)

    @model_validator(mode="after")
    def validate_weights(self) -> ExternalSearchConfig:
        total = self.vector_weight + self.text_weight
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"vector_weight ({self.vector_weight}) + text_weight ({self.text_weight}) "
                f"must equal 1.0, got {total:.6f}"
            )
        return self

    def normalized_dict(self) -> dict[str, Any]:
        data = self.model_dump()
        data["min_score"] = round(float(data["min_score"]), 4)
        data["min_vector_score"] = round(float(data["min_vector_score"]), 4)
        data["vector_weight"] = round(float(data["vector_weight"]), 4)
        data["text_weight"] = round(float(data["text_weight"]), 4)
        if data["fts_rescue_min_vector"] is not None:
            data["fts_rescue_min_vector"] = round(float(data["fts_rescue_min_vector"]), 4)
        return data

    def fingerprint(self) -> str:
        payload = json.dumps(self.normalized_dict(), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class TargetProfile(BaseModel):
    """Registered RAG target definition persisted by TargetRegistry."""

    model_config = ConfigDict(extra="forbid")

    target_id: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    name: str = Field(min_length=1, max_length=120)
    kind: TargetKind
    description: str = ""
    is_builtin: bool = False
    settings: dict[str, Any] = Field(default_factory=dict)


class TargetHealth(BaseModel):
    """Live environment health and metadata snapshot for any RAG target."""

    target_id: str
    name: str
    kind: TargetKind
    available: bool
    document_count: int = 0
    embedding_model: str = ""
    embedding_dim: int = 0
    dev_count: int = 0
    holdout_count: int = 0
    publish_destination: str = ""
    supports_source_patch: bool = False
    preset_queries: list[dict[str, str]] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class TargetQueryHit(BaseModel):
    """Normalized retrieval hit returned by any RAG target."""

    doc_id: str
    doc_type: str = "chunk"
    title: str = ""
    content: str = ""
    content_preview: str = ""
    score: float = 0.0
    vector_score: float = 0.0
    text_score: float = 0.0
    entity_key: str = ""
    rescued_by_fts: bool = False


class TargetLiveQueryResult(BaseModel):
    """Side-by-side live query comparison (Baseline vs Tuned) for any RAG target."""

    target_id: str
    query: str
    embed_ms: float = 0.0
    baseline: dict[str, Any]
    tuned: dict[str, Any]


class TargetApplyResult(BaseModel):
    """Audit record returned when an approved tuned config is written back to a target."""

    target_id: str
    applied: bool
    method: str
    destination: str
    backup_path: str | None = None
    summary: str = ""


class ExternalQuerySample(BaseModel):
    """Unified evaluation sample supporting both expected_terms and expected_doc_ids formats."""

    id: str
    category: str  # "positive" | "negative"
    query: str
    expected_terms: list[str] = Field(default_factory=list)
    expected_doc_ids: list[str] = Field(default_factory=list)
    split: str = "dev"


class ExternalQueryTrace(BaseModel):
    """Per-query diagnostic trace for external RAG targets."""

    sample_id: str
    split: str
    category: str
    query: str
    expected_terms: list[str] = Field(default_factory=list)
    expected_doc_ids: list[str] = Field(default_factory=list)
    matched_terms: list[str] = Field(default_factory=list)
    missed_terms: list[str] = Field(default_factory=list)
    term_coverage: float = 0.0
    hit_success: bool = False
    mrr: float = 0.0
    ndcg_at_k: float = 0.0
    false_positive: bool = False
    top_raw_vector_score: float = 0.0
    top_raw_doc_id: str = ""
    top_raw_title: str = ""
    returned_chars: int = 0
    embed_ms: float = 0.0
    search_ms: float = 0.0
    answer: str = ""
    abstained: bool = False
    faithfulness: float | None = None
    hits: list[TargetQueryHit] = Field(default_factory=list)
    failure_category: ExternalFailureCategory | None = None
    failure_detail: str = ""


class ExternalEvalMetrics(BaseModel):
    """Aggregated evaluation metrics for an external RAG target."""

    sample_count: int
    positive_count: int
    negative_count: int
    hit_rate: float
    term_coverage: float
    mrr: float
    ndcg_at_k: float = 0.0
    abstain_accuracy: float
    false_positive_rate: float
    faithfulness: float | None = None
    faithfulness_evaluated_count: int = 0
    min_pos_vector_score: float = 0.0
    median_pos_vector_score: float = 0.0
    max_neg_vector_score: float = 0.0
    median_neg_vector_score: float = 0.0
    score_margin: float = 0.0
    embed_p95_ms: float = 0.0
    search_p95_ms: float = 0.0
    avg_returned_chars: float = 0.0
    composite_score: float = 0.0
    guardrail_violated: bool = False
    guardrail_reasons: list[str] = Field(default_factory=list)


class OptimizationRecommendation(BaseModel):
    """Actionable engineering recommendation derived from measured bad cases."""

    priority: str  # "P0" | "P1" | "P2"
    title: str
    target_file: str
    failure_category: str
    affected_queries: list[str] = Field(default_factory=list)
    root_cause: str
    recommended_change: str
    measured_impact: str


def compute_external_ndcg_at_k(
    sample: ExternalQuerySample,
    hits: list[TargetQueryHit],
) -> float:
    """Compute real nDCG@K from ranked retrieval hits using expected_doc_ids or expected_terms."""
    if sample.category == "negative":
        return 0.0 if hits else 1.0

    # Deduplicate hits by doc_id preserving rank order
    seen_docs: set[str] = set()
    unique_hits: list[TargetQueryHit] = []
    for h in hits:
        if h.doc_id not in seen_docs:
            seen_docs.add(h.doc_id)
            unique_hits.append(h)

    if sample.expected_doc_ids and not sample.expected_terms:
        expected_set = set(sample.expected_doc_ids)
        dcg = 0.0
        for rank, h in enumerate(unique_hits, start=1):
            if h.doc_id in expected_set:
                dcg += 1.0 / math.log2(rank + 1)
        if dcg == 0.0:
            return 0.0
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, len(expected_set) + 1))
        return round(min(1.0, dcg / idcg), 4) if idcg > 0.0 else 0.0

    if sample.expected_terms:
        # Marginal term coverage gain discounted by rank, normalized against ideal rank-1 coverage
        expected_lower = [t.lower() for t in sample.expected_terms if t.strip()]
        if not expected_lower:
            return 0.0
        covered: set[str] = set()
        dcg = 0.0
        for rank, h in enumerate(unique_hits, start=1):
            blob = f"{h.title} {h.content}".lower()
            newly_hit = [t for t in expected_lower if t not in covered and t in blob]
            if newly_hit:
                covered.update(newly_hit)
                dcg += len(newly_hit) / math.log2(rank + 1)
        if dcg == 0.0:
            return 0.0
        idcg = float(len(expected_lower)) / math.log2(2)
        return round(min(1.0, dcg / idcg), 4) if idcg > 0.0 else 0.0

    return 0.0


def build_safe_fts_query(raw: str) -> str:
    """Build a safe SQLite FTS5 OR query preserving ASCII identifiers and CJK bigrams."""
    cleaned = _FTS_STRIP_RE.sub(" ", str(raw or "")).strip()
    if not cleaned:
        return ""
    seen: set[str] = set()
    tokens: list[str] = []

    def add(tok: str) -> None:
        if not tok or tok in seen or len(tokens) >= 16:
            return
        seen.add(tok)
        tokens.append(tok)

    for part in cleaned.split():
        for m in _ASCII_TOKEN_RE.finditer(part):
            add(m.group(0))
        for m in _CJK_RUN_RE.finditer(part):
            run = m.group(0)
            if len(run) <= 4:
                add(run)
            for idx in range(len(run) - 1):
                add(run[idx : idx + 2])

    if not tokens:
        return ""
    return " OR ".join(f'"{tok.replace(chr(34), "")}"' for tok in tokens)


def percentile(values: list[float], q: float) -> float:
    """Deterministic linear-interpolated percentile."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    idx = q * (len(ordered) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 2)
    return round(ordered[lo] + (idx - lo) * (ordered[hi] - ordered[lo]), 2)


def load_flexible_dataset(dataset_path: Path) -> list[ExternalQuerySample]:
    """Parse JSONL evaluation datasets supporting both Saul-style and EvalSample schemas."""
    samples: list[ExternalQuerySample] = []
    for raw_line in dataset_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        item = json.loads(line)
        is_unans = bool(item.get("is_unanswerable", False))
        raw_cat = str(item.get("category", "")).lower()
        category = (
            "negative" if (is_unans or raw_cat in {"negative", "unanswerable"}) else "positive"
        )
        terms = [str(t) for t in item.get("expectedTerms", item.get("expected_terms", []))]
        doc_ids = [str(d) for d in item.get("expected_doc_ids", [])]
        samples.append(
            ExternalQuerySample(
                id=str(item["id"]),
                category=category,
                query=str(item["query"]),
                expected_terms=terms,
                expected_doc_ids=doc_ids,
            )
        )
    return samples


def split_stratified_dev_holdout(
    samples: list[ExternalQuerySample],
) -> tuple[list[ExternalQuerySample], list[ExternalQuerySample]]:
    """Stratify positives and negatives deterministically into Dev (~65%) and Holdout (~35%)."""
    positives = [s for s in samples if s.category == "positive"]
    negatives = [s for s in samples if s.category == "negative"]
    dev: list[ExternalQuerySample] = []
    holdout: list[ExternalQuerySample] = []

    for idx, s in enumerate(positives):
        if idx % 3 == 0:
            holdout.append(s.model_copy(update={"split": "holdout"}))
        else:
            dev.append(s.model_copy(update={"split": "dev"}))

    for idx, s in enumerate(negatives):
        if idx % 3 == 0:
            holdout.append(s.model_copy(update={"split": "holdout"}))
        else:
            dev.append(s.model_copy(update={"split": "dev"}))

    return dev, holdout


class ExternalTargetAdapter(ABC):
    """Interface implemented by external pluggable RAG targets (SQLite Hybrid, HTTP RAG)."""

    def __init__(self, profile: TargetProfile) -> None:
        self.profile = profile

    def param_space(self) -> ParamSpace | None:
        """Return an optional dynamic ParamSpace schema for this target."""
        return None

    def sample_corpus_docs(self, limit: int = 24) -> list[CorpusDocument]:
        """Optionally return corpus documents for Blind Examiner Holdout generation."""
        return []

    @abstractmethod
    def inspect(self) -> TargetHealth:
        """Return live availability, corpus stats, and publish destination."""

    @abstractmethod
    def baseline_config(self) -> ExternalSearchConfig | dict[str, Any]:
        """Return this target's baseline query-time parameters."""

    @abstractmethod
    def load_dev_samples(self) -> list[ExternalQuerySample]:
        """Load ONLY the Dev split for tuning rounds."""

    @abstractmethod
    def load_holdout_samples(self) -> list[ExternalQuerySample]:
        """Load ONLY the blind Holdout split (called solely by eval_holdout)."""

    @abstractmethod
    def evaluate_samples(
        self,
        samples: list[ExternalQuerySample],
        config: ExternalSearchConfig | dict[str, Any],
        baseline_chars: float | None = None,
    ) -> tuple[ExternalEvalMetrics, list[ExternalQueryTrace]]:
        """Evaluate samples under config and return aggregated metrics + per-query traces."""

    @abstractmethod
    def run_live_query(
        self,
        query: str,
        baseline_cfg: ExternalSearchConfig | dict[str, Any] | None = None,
        tuned_cfg: ExternalSearchConfig | dict[str, Any] | None = None,
    ) -> TargetLiveQueryResult:
        """Execute a live single-query comparison (Baseline vs Tuned)."""

    @abstractmethod
    def apply_config(
        self,
        config: ExternalSearchConfig | dict[str, Any],
        apply_mode: str = "config_file",
        thread_id: str = "",
        reviewer: str = "",
        idempotency_key: str | None = None,
    ) -> TargetApplyResult:
        """Persist or hot-apply an approved configuration to the target."""

    def render_patch_snippet(self, config: ExternalSearchConfig | dict[str, Any]) -> str:
        """Render a human-readable config/patch snippet for the dashboard."""
        if isinstance(config, ExternalSearchConfig):
            return json.dumps(config.normalized_dict(), indent=2, ensure_ascii=False)
        return json.dumps(config, indent=2, ensure_ascii=False)
