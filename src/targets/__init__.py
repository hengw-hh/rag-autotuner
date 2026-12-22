"""Pluggable RAG target adapters and unified registry for built-in, SQLite, and HTTP RAG systems."""

from src.targets.base import (
    ExternalEvalMetrics,
    ExternalFailureCategory,
    ExternalQuerySample,
    ExternalQueryTrace,
    ExternalSearchConfig,
    ExternalTargetAdapter,
    OptimizationRecommendation,
    TargetApplyResult,
    TargetHealth,
    TargetKind,
    TargetLiveQueryResult,
    TargetProfile,
    TargetQueryHit,
    build_safe_fts_query,
    load_flexible_dataset,
    split_stratified_dev_holdout,
)
from src.targets.registry import TargetRegistry

__all__ = [
    "ExternalEvalMetrics",
    "ExternalFailureCategory",
    "ExternalQuerySample",
    "ExternalQueryTrace",
    "ExternalSearchConfig",
    "ExternalTargetAdapter",
    "OptimizationRecommendation",
    "TargetApplyResult",
    "TargetHealth",
    "TargetKind",
    "TargetLiveQueryResult",
    "TargetProfile",
    "TargetQueryHit",
    "TargetRegistry",
    "build_safe_fts_query",
    "load_flexible_dataset",
    "split_stratified_dev_holdout",
]
