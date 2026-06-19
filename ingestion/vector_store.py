"""ChromaDB vector store for dense retrieval (in-memory or persisted under data/index/chroma)."""

from __future__ import annotations

from pathlib import Path

import chromadb
import numpy as np

from configs.settings import settings
from ingestion.chunker import Chunk

COLLECTION_NAME = "cloudflow_child_chunks"
KNOWN_ACL_TAGS = ("public", "engineering", "hr")


def _acl_metadata(acl_tags: list[str]) -> dict:
    meta: dict = {}
    for tag in KNOWN_ACL_TAGS:
        meta[f"acl_{tag}"] = tag in acl_tags
    return meta


def build_acl_filter(user_acl: list[str] | None) -> dict | None:
    """Build Chroma metadata filter for ACL-aware vector search."""
    if user_acl is None:
        return {"acl_public": True}

    allowed = set(user_acl) | {"public"}
    clauses = [{f"acl_{tag}": True} for tag in allowed if f"acl_{tag}" in {f"acl_{t}": True for t in KNOWN_ACL_TAGS}]
    # Only use known tags
    clauses = [{f"acl_{tag}": True} for tag in allowed if tag in KNOWN_ACL_TAGS]
    if not clauses:
        return {"acl_public": True}
    if len(clauses) == 1:
        return clauses[0]
    return {"$or": clauses}


class ChromaVectorStore:
    def __init__(self, persist_dir: Path | None = None, ephemeral: bool | None = None):
        self.persist_dir = persist_dir or (settings.index_dir / "chroma")
        use_ephemeral = settings.vector_db_ephemeral if ephemeral is None else ephemeral

        if use_ephemeral:
            self.client = chromadb.EphemeralClient()
        else:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(self.persist_dir))

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        try:
            self.client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_child_chunks(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        child_chunks = [c for c in chunks if c.chunk_type == "child"]
        if len(child_chunks) != len(embeddings):
            raise ValueError("Embeddings count must match child chunk count")

        ids = [c.chunk_id for c in child_chunks]
        documents = [c.text for c in child_chunks]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "section": c.section,
                "chunk_type": c.chunk_type,
                "parent_id": c.parent_id or "",
                **_acl_metadata(c.acl_tags),
            }
            for c in child_chunks
        ]

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
        )

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        user_acl: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Return (chunk_id, similarity_score) sorted best-first."""
        if self.collection.count() == 0:
            return []

        where = build_acl_filter(user_acl)
        query_kwargs: dict = {
            "query_embeddings": [query_embedding.tolist()],
            "n_results": min(top_k, self.collection.count()),
            "include": ["distances"],
        }
        if where:
            query_kwargs["where"] = where

        try:
            results = self.collection.query(**query_kwargs)
        except Exception:
            # Fallback if metadata filter fails (e.g. empty intersection)
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=min(top_k, self.collection.count()),
                include=["distances"],
            )

        ids = results["ids"][0]
        distances = results["distances"][0]
        # Cosine space: distance 0 = identical; convert to similarity-like score
        scored = [(cid, 1.0 - float(dist)) for cid, dist in zip(ids, distances)]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def load_from_embeddings(self, child_chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """Rebuild collection from saved numpy embeddings (migration / ephemeral boot)."""
        self.reset()
        self.upsert_child_chunks(child_chunks, embeddings)
