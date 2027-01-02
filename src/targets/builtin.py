"""Built-in Enterprise Qdrant + BM25 RAG target adapter."""

from __future__ import annotations

from pathlib import Path

from src.evaluator.runner import EvaluationRunner, load_eval_samples
from src.rag_engine.clients import is_mock_mode
from src.rag_engine.pipeline import RAGPipeline
from src.schemas.config import RAGConfig
from src.targets.base import TargetHealth, TargetLiveQueryResult, TargetProfile, TargetQueryHit


class BuiltInQdrantTarget:
    """Adapter exposing the built-in Enterprise Qdrant + BM25 RAG via the unified target API."""

    def __init__(
        self,
        profile: TargetProfile,
        runner: EvaluationRunner | None = None,
    ) -> None:
        self.profile = profile
        self.runner = runner or EvaluationRunner()
        s = profile.settings
        self.baseline_config_path = Path(
            str(s.get("baseline_config_path", "configs/baseline.yaml"))
        )
        self.dev_dataset_path = Path(str(s.get("dev_dataset_path", "data/eval_sets/dev.jsonl")))
        self.holdout_dataset_path = Path(
            str(s.get("holdout_dataset_path", "data/eval_sets/holdout.jsonl"))
        )
        self.output_config_path = Path(str(s.get("output_config_path", "configs/tuned.yaml")))

    @property
    def pipeline(self) -> RAGPipeline:
        return self.runner.pipeline

    def inspect(self) -> TargetHealth:
        store = self.pipeline.index_store
        doc_count = len(store.list_doc_ids())
        dev_n = (
            len(load_eval_samples(self.dev_dataset_path)) if self.dev_dataset_path.exists() else 0
        )
        hold_n = (
            len(load_eval_samples(self.holdout_dataset_path))
            if self.holdout_dataset_path.exists()
            else 0
        )
        presets = [
            {
                "label": "ERR_GW_4291 专有名词",
                "query": "What causes error code ERR_GW_4291 and how should we remediate it?",
            },
            {
                "label": "PostgreSQL Step 5 回滚",
                "query": (
                    "In the PostgreSQL Primary Failover SOP, what is the Step 5 emergency "
                    "rollback command and WAL lag threshold before restoring synchronous_commit=on?"
                ),
            },
            {
                "label": "RateLimit v3 干扰对比",
                "query": (
                    "What is the default requests/minute limit and burst capacity for "
                    "API Gateway Rate Limiting v3 sliding token bucket?"
                ),
            },
            {
                "label": "域外拒答测试",
                "query": (
                    "What is the corporate HR annual paid parental leave policy for "
                    "European subsidiaries?"
                ),
            },
        ]
        manifest = store.get_manifest("chunk_512")
        resolved_model = str(
            manifest.get("embedding_model")
            or (
                "deterministic-mock-256d"
                if self.pipeline.clients.mock_mode
                else self.pipeline.clients.embedding_model
            )
        )
        resolved_dim = store.get_vector_dim("chunk_512")
        return TargetHealth(
            target_id=self.profile.target_id,
            name=self.profile.name,
            kind=self.profile.kind,
            available=True,
            document_count=doc_count,
            embedding_model=resolved_model,
            embedding_dim=resolved_dim,
            dev_count=dev_n,
            holdout_count=hold_n,
            publish_destination=str(self.output_config_path),
            supports_source_patch=False,
            preset_queries=presets,
            details={
                "chunk_512_count": len(store.get_chunks("chunk_512")),
                "chunk_1024_count": len(store.get_chunks("chunk_1024")),
                "mock_mode": is_mock_mode(),
                "baseline_config_path": str(self.baseline_config_path),
                "tuned_exists": self.output_config_path.exists(),
            },
        )

    def run_live_query(
        self,
        query: str,
        baseline_cfg: RAGConfig | None = None,
        tuned_cfg: RAGConfig | None = None,
    ) -> TargetLiveQueryResult:
        b_cfg = baseline_cfg or RAGConfig.from_yaml(self.baseline_config_path)
        if tuned_cfg is None and self.output_config_path.exists():
            t_cfg = RAGConfig.from_yaml(self.output_config_path)
        else:
            t_cfg = tuned_cfg or RAGConfig(
                index_profile="chunk_1024",
                bm25_weight=0.50,
                vector_weight=0.50,
                recall_top_k=10,
                rerank_top_k=3,
                rerank_threshold=0.37,
                enable_query_rewrite=False,
                max_context_tokens=1500,
            )

        b_res = self.pipeline.run(query, b_cfg)
        t_res = self.pipeline.run(query, t_cfg)

        def _convert_hits(res: object) -> list[dict[str, object]]:
            out: list[dict[str, object]] = []
            for c in res.retrieved_chunks:  # type: ignore[attr-defined]
                out.append(
                    TargetQueryHit(
                        doc_id=c.doc_id,
                        doc_type=c.chunk_id.split("::")[1] if "::" in c.chunk_id else "chunk",
                        title=c.title,
                        content=c.content,
                        content_preview=c.content[:240].replace("\n", " "),
                        score=c.rerank_score,
                        vector_score=c.vector_score,
                        text_score=c.bm25_score,
                        entity_key=c.doc_id,
                    ).model_dump(mode="json")
                )
            return out

        return TargetLiveQueryResult(
            target_id=self.profile.target_id,
            query=query,
            embed_ms=0.0,
            baseline={
                "config": b_cfg.normalized_dict(),
                "search_ms": b_res.latency_ms,
                "hit_count": len(b_res.retrieved_chunks),
                "answer": b_res.answer,
                "abstained": b_res.abstained,
                "hits": _convert_hits(b_res),
            },
            tuned={
                "config": t_cfg.normalized_dict(),
                "search_ms": t_res.latency_ms,
                "hit_count": len(t_res.retrieved_chunks),
                "answer": t_res.answer,
                "abstained": t_res.abstained,
                "hits": _convert_hits(t_res),
            },
        )
