"""Hybrid BM25 + dense retrieval with optional ACL filtering."""

from __future__ import annotations

import numpy as np

from configs.settings import settings
from ingestion.chunker import Chunk
from ingestion.indexer import VectorIndex
from retrieval.fusion import reciprocal_rank_fusion


def _acl_allowed(chunk: Chunk, user_acl: list[str] | None) -> bool:
    if not user_acl:
        return "public" in chunk.acl_tags or len(chunk.acl_tags) == 0
    allowed = set(user_acl) | {"public"}
    return bool(allowed.intersection(chunk.acl_tags))


class HybridRetriever:
    def __init__(self, index: VectorIndex):
        self.index = index

    def _eligible_indices(self, user_acl: list[str] | None) -> list[int]:
        indices = []
        for i, chunk in enumerate(self.index._child_chunks):
            if _acl_allowed(chunk, user_acl):
                indices.append(i)
        return indices

    def dense_search(
        self,
        query: str,
        top_k: int,
        user_acl: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        if self.index.embeddings is None:
            return []

        eligible = set(self._eligible_indices(user_acl))
        query_emb = self.index.embed_query(query)
        scores = self.index.embeddings @ query_emb

        ranked = sorted(
            [(i, float(scores[i])) for i in eligible],
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]
        return [(self.index._child_chunks[i].chunk_id, score) for i, score in ranked]

    def sparse_search(
        self,
        query: str,
        top_k: int,
        user_acl: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        if self.index.bm25 is None:
            return []

        eligible = self._eligible_indices(user_acl)
        if not eligible:
            return []

        tokenized_query = query.lower().split()
        all_scores = self.index.bm25.get_scores(tokenized_query)

        ranked = sorted(
            [(i, float(all_scores[i])) for i in eligible],
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]
        return [(self.index._child_chunks[i].chunk_id, score) for i, score in ranked if score > 0]

    def hybrid_search(
        self,
        query: str,
        top_k: int | None = None,
        user_acl: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        top_k = top_k or settings.hybrid_top_k
        dense_ids = [cid for cid, _ in self.dense_search(query, top_k, user_acl)]
        sparse_ids = [cid for cid, _ in self.sparse_search(query, top_k, user_acl)]

        if not dense_ids and not sparse_ids:
            return []

        fused = reciprocal_rank_fusion([dense_ids, sparse_ids], k=settings.rrf_k, top_n=top_k)
        return fused

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        for chunk in self.index.chunks:
            if chunk.chunk_id == chunk_id:
                return chunk
        return None

    def expand_with_parents(self, chunk_ids: list[str]) -> list[Chunk]:
        """Return child chunks plus their parent context for generation."""
        parent_map = self.index.get_parent_map()
        seen: set[str] = set()
        result: list[Chunk] = []

        for cid in chunk_ids:
            chunk = self.get_chunk(cid)
            if not chunk or cid in seen:
                continue
            seen.add(cid)
            if chunk.chunk_type == "child" and chunk.parent_id:
                parent = parent_map.get(chunk.parent_id)
                if parent and parent.chunk_id not in seen:
                    result.append(parent)
                    seen.add(parent.chunk_id)
            result.append(chunk)
        return result
