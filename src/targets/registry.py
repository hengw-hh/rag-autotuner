"""TargetRegistry managing built-in, auto-discovered, and user-registered RAG targets."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from src.api.security import redact_target_profile
from src.evaluator.runner import EvaluationRunner
from src.targets.base import ExternalTargetAdapter, TargetHealth, TargetProfile
from src.targets.builtin import BuiltInQdrantTarget
from src.targets.http_rag import HttpRagTarget
from src.targets.sqlite_hybrid import SqliteHybridTarget, discover_saul_home

DEFAULT_TARGETS_FILE = Path("configs/targets.json")
BUILTIN_TARGET_ID = "builtin-enterprise"
SAUL_TARGET_ID = "saul-local"


class TargetRegistry:
    """Thread-safe registry for pluggable RAG targets (Built-in, SQLite Hybrid, HTTP RAG)."""

    def __init__(
        self,
        runner: EvaluationRunner | None = None,
        registry_path: Path = DEFAULT_TARGETS_FILE,
        output_config_path: Path = Path("configs/tuned.yaml"),
        auto_discover_saul: bool = True,
    ) -> None:
        self.runner = runner or EvaluationRunner()
        self.registry_path = Path(registry_path)
        self.output_config_path = Path(output_config_path)
        self._lock = threading.RLock()
        self._profiles: dict[str, TargetProfile] = {}
        self._adapters: dict[str, BuiltInQdrantTarget | ExternalTargetAdapter] = {}

        self._register_defaults(auto_discover_saul=auto_discover_saul)
        self._load_persisted()

    def _register_defaults(self, auto_discover_saul: bool) -> None:
        builtin_profile = TargetProfile(
            target_id=BUILTIN_TARGET_ID,
            name="Built-in Enterprise RAG (Qdrant + BM25)",
            kind="builtin_qdrant",
            description="24 enterprise API/SOP docs, pre-built chunk_512/chunk_1024 dual indexes.",
            is_builtin=True,
            settings={
                "baseline_config_path": "configs/baseline.yaml",
                "dev_dataset_path": "data/eval_sets/dev.jsonl",
                "holdout_dataset_path": "data/eval_sets/holdout.jsonl",
                "output_config_path": str(self.output_config_path),
            },
        )
        self._profiles[BUILTIN_TARGET_ID] = builtin_profile
        self._adapters[BUILTIN_TARGET_ID] = BuiltInQdrantTarget(builtin_profile, runner=self.runner)

        if auto_discover_saul:
            saul_home = discover_saul_home()
            if saul_home is not None:
                db_path = saul_home / ".local" / "rag" / "saul-rag.sqlite"
                ds_path = saul_home / "scripts" / "eval" / "dataset-canon-recall.jsonl"
                js_path = saul_home / "scripts" / "rag" / "rag-store.mjs"
                if db_path.exists() and ds_path.exists():
                    saul_profile = TargetProfile(
                        target_id=SAUL_TARGET_ID,
                        name="Saul Local RAG (SQLite FTS5 + Ollama bge-m3)",
                        kind="sqlite_hybrid",
                        description=(
                            "Auto-discovered local Saul Goodman SQLite hybrid RAG store "
                            "with Ollama bge-m3 embeddings."
                        ),
                        is_builtin=False,
                        settings={
                            "db_path": str(db_path),
                            "dataset_path": str(ds_path),
                            "namespace": "canon",
                            "embedding_base_url": "http://127.0.0.1:11434/v1",
                            "embedding_model": "bge-m3",
                            "publish_config_path": "configs/targets/saul-local.tuned.json",
                            "js_source_path": str(js_path) if js_path.exists() else None,
                        },
                    )
                    self._profiles[SAUL_TARGET_ID] = saul_profile

    def _load_persisted(self) -> None:
        if not self.registry_path.exists():
            return
        try:
            raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                return
            for item in raw:
                profile = TargetProfile.model_validate(item)
                if profile.target_id != BUILTIN_TARGET_ID:
                    self._profiles[profile.target_id] = profile
        except Exception:
            return

    def _save_persisted(self) -> None:
        custom = [
            p.model_dump(mode="json")
            for tid, p in self._profiles.items()
            if tid not in {BUILTIN_TARGET_ID, SAUL_TARGET_ID}
        ]
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(
            json.dumps(custom, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def _build_adapter(
        self,
        profile: TargetProfile,
    ) -> BuiltInQdrantTarget | ExternalTargetAdapter:
        if profile.kind == "builtin_qdrant":
            return BuiltInQdrantTarget(profile, runner=self.runner)
        if profile.kind == "sqlite_hybrid":
            return SqliteHybridTarget(profile)
        if profile.kind == "http_rag":
            return HttpRagTarget(profile)
        raise ValueError(f"Unsupported target kind: {profile.kind}")

    def list_profiles(self) -> list[TargetProfile]:
        with self._lock:
            return list(self._profiles.values())

    def get_profile(self, target_id: str) -> TargetProfile:
        with self._lock:
            profile = self._profiles.get(target_id)
        if profile is None:
            raise KeyError(f"Target '{target_id}' not found")
        return profile

    def get_adapter(self, target_id: str) -> BuiltInQdrantTarget | ExternalTargetAdapter:
        with self._lock:
            if target_id not in self._profiles:
                raise KeyError(f"Target '{target_id}' not found")
            if target_id not in self._adapters:
                self._adapters[target_id] = self._build_adapter(self._profiles[target_id])
            return self._adapters[target_id]

    def register_target(
        self,
        profile: TargetProfile,
        adapter_override: BuiltInQdrantTarget | ExternalTargetAdapter | None = None,
        persist: bool = True,
    ) -> TargetProfile:
        if profile.target_id == BUILTIN_TARGET_ID:
            raise ValueError("Cannot overwrite built-in target")
        with self._lock:
            self._profiles[profile.target_id] = profile
            self._adapters[profile.target_id] = adapter_override or self._build_adapter(profile)
            if persist:
                self._save_persisted()
        return profile

    def delete_target(self, target_id: str) -> None:
        if target_id == BUILTIN_TARGET_ID:
            raise ValueError("Cannot delete built-in target")
        with self._lock:
            if target_id not in self._profiles:
                raise KeyError(f"Target '{target_id}' not found")
            self._profiles.pop(target_id, None)
            self._adapters.pop(target_id, None)
            self._save_persisted()

    def inspect_target(self, target_id: str) -> TargetHealth:
        return self.get_adapter(target_id).inspect()

    def list_with_health(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for profile in self.list_profiles():
            health = self.inspect_target(profile.target_id)
            out.append(
                {
                    "profile": redact_target_profile(profile.model_dump(mode="json")),
                    "health": health.model_dump(mode="json"),
                }
            )
        return out
