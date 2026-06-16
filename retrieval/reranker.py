"""Cross-encoder reranking with lexical fallback when PyTorch unavailable."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass

from configs.settings import settings
from ingestion.chunker import Chunk
from retrieval.hybrid import HybridRetriever


@dataclass
class ScoredChunk:
    chunk: Chunk
    rrf_score: float
    rerank_score: float


def _lexical_score(query: str, text: str) -> float:
    """Token overlap + exact phrase boost — no neural net required."""
    q_tokens = set(re.findall(r"[a-z0-9_-]+", query.lower()))
    text_lower = text.lower()
    if not q_tokens:
        return 0.0
    hits = sum(1 for t in q_tokens if t in text_lower)
    overlap = hits / len(q_tokens)
    phrase_boost = 0.3 if query.lower() in text_lower else 0.0
    return overlap + phrase_boost


class Reranker:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.reranker_model
        self._model = None
        self._use_cross_encoder = sys.version_info < (3, 14)

    def _get_cross_encoder(self):
        if self._model is None and self._use_cross_encoder:
            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name)
            except Exception:
                self._use_cross_encoder = False
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[tuple[str, float]],
        retriever: HybridRetriever,
        top_k: int | None = None,
    ) -> list[ScoredChunk]:
        top_k = top_k or settings.final_top_k
        if not candidates:
            return []

        pairs = []
        chunks: list[Chunk] = []
        rrf_scores: list[float] = []

        for chunk_id, rrf_score in candidates:
            chunk = retriever.get_chunk(chunk_id)
            if chunk and chunk.chunk_type == "child":
                pairs.append([query, chunk.text])
                chunks.append(chunk)
                rrf_scores.append(rrf_score)

        if not pairs:
            return []

        model = self._get_cross_encoder()
        if model is not None:
            rerank_scores = model.predict(pairs)
        else:
            rerank_scores = [_lexical_score(query, c.text) for c in chunks]

        scored = [
            ScoredChunk(chunk=c, rrf_score=r, rerank_score=float(s))
            for c, r, s in zip(chunks, rrf_scores, rerank_scores)
        ]
        scored.sort(key=lambda x: x.rerank_score, reverse=True)
        return scored[:top_k]
