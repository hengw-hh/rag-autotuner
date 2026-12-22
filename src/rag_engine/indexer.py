"""Pre-built dual chunk index store (chunk_512 / chunk_1024) on local Qdrant disk + BM25."""

from __future__ import annotations

import atexit
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

from src.rag_engine.clients import EMBEDDING_DIM, ModelClients, get_model_clients, tokenize_for_bm25
from src.schemas.config import IndexProfile

DEFAULT_DOCS_DIR = Path("data/docs")
DEFAULT_STORAGE_DIR = Path(os.getenv("QDRANT_STORAGE_PATH", "data/qdrant_storage"))

PROFILE_SPECS: dict[IndexProfile, dict[str, int]] = {
    "chunk_512": {"chunk_size": 512, "chunk_overlap": 48},
    "chunk_1024": {"chunk_size": 1024, "chunk_overlap": 192},
}


@dataclass(frozen=True)
class ChunkRecord:
    """Indexed document chunk with positional metadata."""

    point_id: int
    chunk_id: str
    doc_id: str
    title: str
    content: str
    chunk_index: int
    total_chunks: int
    profile: IndexProfile


def split_markdown(
    doc_id: str,
    text: str,
    profile: IndexProfile,
) -> list[dict[str, Any]]:
    """Split a markdown document according to the chunk profile."""
    spec = PROFILE_SPECS[profile]
    chunk_size = spec["chunk_size"]
    overlap = spec["chunk_overlap"]

    lines = text.strip().splitlines()
    title = lines[0].lstrip("#").strip() if lines and lines[0].startswith("#") else doc_id
    full_text = text.strip()

    if len(full_text) <= chunk_size:
        return [
            {
                "chunk_id": f"{doc_id}::{profile}::0",
                "doc_id": doc_id,
                "title": title,
                "content": full_text,
                "chunk_index": 0,
                "total_chunks": 1,
            }
        ]

    raw_chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(full_text):
        end = min(len(full_text), start + chunk_size)
        if profile == "chunk_1024" and end < len(full_text):
            # Paragraph/newline aware boundary for chunk_1024 preserves tables & steps better
            newline_pos = full_text.rfind("\n", start + int(chunk_size * 0.65), end)
            if newline_pos > start:
                end = newline_pos
        piece = full_text[start:end].strip()
        if piece:
            # For chunk_1024, retain document title header on continuation chunks for context
            if profile == "chunk_1024" and start > 0 and not piece.startswith("#"):
                piece = f"# {title}\n{piece}"
            raw_chunks.append(piece)
        if end >= len(full_text):
            break
        start = max(start + 1, end - overlap) if profile == "chunk_1024" else start + step

    total = len(raw_chunks)
    return [
        {
            "chunk_id": f"{doc_id}::{profile}::{idx}",
            "doc_id": doc_id,
            "title": title,
            "content": content,
            "chunk_index": idx,
            "total_chunks": total,
        }
        for idx, content in enumerate(raw_chunks)
    ]


class DualIndexStore:
    """Manages pre-built chunk_512 and chunk_1024 Qdrant local disk collections & BM25 indexes."""

    def __init__(
        self,
        docs_dir: Path = DEFAULT_DOCS_DIR,
        storage_dir: Path = DEFAULT_STORAGE_DIR,
        clients: ModelClients | None = None,
    ) -> None:
        self.docs_dir = Path(docs_dir)
        self.storage_dir = Path(storage_dir)
        self.clients = clients or get_model_clients()
        self._lock = threading.RLock()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._qdrant = QdrantClient(path=str(self.storage_dir))

        self._chunks_by_profile: dict[IndexProfile, list[ChunkRecord]] = {}
        self._bm25_by_profile: dict[IndexProfile, BM25Okapi] = {}
        self._raw_docs: dict[str, str] = {}
        self._closed = False

        self.ensure_built()
        atexit.register(self.close)

    def _meta_path(self, profile: IndexProfile) -> Path:
        return self.storage_dir / f"{profile}_chunks.json"

    def _load_raw_docs(self) -> dict[str, str]:
        docs: dict[str, str] = {}
        for md_path in sorted(self.docs_dir.glob("*.md")):
            docs[md_path.stem] = md_path.read_text(encoding="utf-8")
        return docs

    def ensure_built(self, force_rebuild: bool = False) -> None:
        """Idempotently build or load both chunk_512 and chunk_1024 Qdrant + BM25 indexes."""
        with self._lock:
            self._raw_docs = self._load_raw_docs()
            for profile in ("chunk_512", "chunk_1024"):
                self._ensure_profile(profile, force_rebuild=force_rebuild)

    def _ensure_profile(self, profile: IndexProfile, force_rebuild: bool = False) -> None:
        collection_name = f"rag_{profile}"
        meta_path = self._meta_path(profile)

        collection_exists = self._qdrant.collection_exists(collection_name)
        if not force_rebuild and collection_exists and meta_path.exists():
            cached = json.loads(meta_path.read_text(encoding="utf-8"))
            records = [ChunkRecord(**item) for item in cached]
            if records:
                self._chunks_by_profile[profile] = records
                tokenized = [tokenize_for_bm25(r.content) or ["empty"] for r in records]
                self._bm25_by_profile[profile] = BM25Okapi(tokenized)
                return

        records: list[ChunkRecord] = []
        point_id = 1
        for doc_id, text in sorted(self._raw_docs.items()):
            pieces = split_markdown(doc_id=doc_id, text=text, profile=profile)
            for piece in pieces:
                records.append(
                    ChunkRecord(
                        point_id=point_id,
                        chunk_id=piece["chunk_id"],
                        doc_id=piece["doc_id"],
                        title=piece["title"],
                        content=piece["content"],
                        chunk_index=piece["chunk_index"],
                        total_chunks=piece["total_chunks"],
                        profile=profile,
                    )
                )
                point_id += 1

        embeddings = self.clients.embed_texts([r.content for r in records])
        vector_dim = len(embeddings[0]) if embeddings else EMBEDDING_DIM

        if self._qdrant.collection_exists(collection_name):
            self._qdrant.delete_collection(collection_name)

        self._qdrant.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
        )

        points = [
            PointStruct(
                id=rec.point_id,
                vector=vec,
                payload={
                    "chunk_id": rec.chunk_id,
                    "doc_id": rec.doc_id,
                    "title": rec.title,
                    "content": rec.content,
                    "chunk_index": rec.chunk_index,
                    "total_chunks": rec.total_chunks,
                    "profile": rec.profile,
                },
            )
            for rec, vec in zip(records, embeddings, strict=True)
        ]
        if points:
            self._qdrant.upsert(collection_name=collection_name, points=points)

        meta_path.write_text(
            json.dumps([rec.__dict__ for rec in records], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._chunks_by_profile[profile] = records
        tokenized = [tokenize_for_bm25(r.content) or ["empty"] for r in records]
        self._bm25_by_profile[profile] = BM25Okapi(tokenized)

    def get_chunks(self, profile: IndexProfile) -> list[ChunkRecord]:
        return list(self._chunks_by_profile[profile])

    def get_doc_chunks(self, doc_id: str, profile: IndexProfile) -> list[ChunkRecord]:
        return [c for c in self._chunks_by_profile[profile] if c.doc_id == doc_id]

    def get_raw_doc(self, doc_id: str) -> str | None:
        return self._raw_docs.get(doc_id)

    def list_doc_ids(self) -> list[str]:
        return sorted(self._raw_docs.keys())

    def search_bm25(
        self,
        query: str,
        profile: IndexProfile,
        top_k: int,
    ) -> list[tuple[ChunkRecord, float]]:
        """Run BM25 lexical search over the specified chunk profile."""
        with self._lock:
            records = self._chunks_by_profile[profile]
            bm25 = self._bm25_by_profile[profile]
            q_tokens = tokenize_for_bm25(query)
            if not q_tokens or not records:
                return []
            raw_scores = bm25.get_scores(q_tokens)
            max_score = float(max(raw_scores)) if len(raw_scores) > 0 else 0.0
            scored: list[tuple[ChunkRecord, float]] = []
            for rec, score in zip(records, raw_scores, strict=True):
                norm_score = float(score) / max_score if max_score > 0.0 else 0.0
                if norm_score > 0.0:
                    scored.append((rec, norm_score))
            scored.sort(key=lambda item: item[1], reverse=True)
            return scored[:top_k]

    def search_vector(
        self,
        query: str,
        profile: IndexProfile,
        top_k: int,
    ) -> list[tuple[ChunkRecord, float]]:
        """Run Qdrant dense vector search over the specified chunk profile."""
        with self._lock:
            collection_name = f"rag_{profile}"
            q_vec = self.clients.embed_query(query)
            response = self._qdrant.query_points(
                collection_name=collection_name,
                query=q_vec,
                limit=top_k,
            )
            by_id = {r.point_id: r for r in self._chunks_by_profile[profile]}
            results: list[tuple[ChunkRecord, float]] = []
            for hit in response.points:
                rec = by_id.get(int(hit.id))
                if rec is not None:
                    # Map cosine similarity [-1, 1] into [0, 1]
                    norm_score = max(0.0, min(1.0, (float(hit.score) + 1.0) / 2.0))
                    results.append((rec, norm_score))
            return results

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                try:
                    self._qdrant.close()
                except Exception:
                    pass


_STORE_CACHE: dict[tuple[str, str, bool], DualIndexStore] = {}
_CACHE_LOCK = threading.Lock()


def get_index_store(
    docs_dir: Path = DEFAULT_DOCS_DIR,
    storage_dir: Path = DEFAULT_STORAGE_DIR,
    clients: ModelClients | None = None,
) -> DualIndexStore:
    """Thread-safe singleton cache per (docs_dir, storage_dir, mock_mode) to avoid Qdrant locks."""
    resolved_clients = clients or get_model_clients()
    key = (
        str(Path(docs_dir).resolve()),
        str(Path(storage_dir).resolve()),
        resolved_clients.mock_mode,
    )
    with _CACHE_LOCK:
        if key not in _STORE_CACHE:
            _STORE_CACHE[key] = DualIndexStore(
                docs_dir=docs_dir,
                storage_dir=storage_dir,
                clients=resolved_clients,
            )
        return _STORE_CACHE[key]
