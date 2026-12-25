"""Strongly-typed RAG configuration contract with strict bounds."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

IndexProfile = Literal["chunk_512", "chunk_1024"]
FusionStrategy = Literal["weighted", "rrf"]


class RAGConfig(BaseModel):
    """Query-time hot parameters and pre-built dual-index selector."""

    model_config = ConfigDict(extra="forbid")

    index_profile: IndexProfile = "chunk_512"
    fusion_strategy: FusionStrategy = "weighted"
    rrf_k: int = Field(default=60, ge=10, le=200)
    bm25_weight: float = Field(default=0.2, ge=0.0, le=1.0)
    vector_weight: float = Field(default=0.8, ge=0.0, le=1.0)
    recall_top_k: int = Field(default=6, ge=5, le=30)
    rerank_top_k: int = Field(default=5, ge=1, le=10)
    rerank_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    enable_query_rewrite: bool = False
    max_context_tokens: int = Field(default=1200, ge=500, le=4000)

    @model_validator(mode="after")
    def validate_cross_field_constraints(self) -> RAGConfig:
        weight_sum = self.bm25_weight + self.vector_weight
        if abs(weight_sum - 1.0) > 1e-6:
            raise ValueError(
                f"bm25_weight ({self.bm25_weight}) + vector_weight ({self.vector_weight}) "
                f"must equal 1.0, got {weight_sum:.6f}"
            )
        if self.rerank_top_k > self.recall_top_k:
            raise ValueError(
                f"rerank_top_k ({self.rerank_top_k}) must be <= recall_top_k ({self.recall_top_k})"
            )
        return self

    def normalized_dict(self) -> dict[str, object]:
        """Return a canonical dict with rounded floats for deterministic deduplication."""
        data = self.model_dump()
        data["bm25_weight"] = round(float(data["bm25_weight"]), 4)
        data["vector_weight"] = round(float(data["vector_weight"]), 4)
        data["rerank_threshold"] = round(float(data["rerank_threshold"]), 4)
        return data

    def fingerprint(self) -> str:
        """Stable SHA-256 prefix uniquely identifying this parameter combination."""
        payload = json.dumps(self.normalized_dict(), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def from_yaml(cls, path: str | Path) -> RAGConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected mapping in YAML config: {path}")
        return cls.model_validate(raw)

    def to_yaml(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            yaml.safe_dump(self.normalized_dict(), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return target
