"""Cross-encoder reranking via fastembed ONNX (real joint query-passage scoring)."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from functools import lru_cache

from configs.settings import settings
from ingestion.chunker import Chunk
from retrieval.hybrid import HybridRetriever


@dataclass
class ScoredChunk:
    chunk: Chunk
    rrf_score: float
    rerank_score: float


def _lexical_score(query: str, text: str) -> float:
    """Emergency fallback only — NOT a cross-encoder."""
    q_tokens = set(re.findall(r"[a-z0-9_-]+", query.lower()))
    text_lower = text.lower()
    if not q_tokens:
        return 0.0
    hits = sum(1 for t in q_tokens if t in text_lower)
    overlap = hits / len(q_tokens)
    phrase_boost = 0.3 if query.lower() in text_lower else 0.0
    return overlap + phrase_boost


@lru_cache(maxsize=1)
def _load_reranker():
    """Load cross-encoder; prefer fastembed ONNX (works on Python 3.14 without PyTorch)."""
    model_name = settings.reranker_model

    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        model = TextCrossEncoder(model_name=model_name)
        # warmup
        list(model.rerank("warmup", ["warmup passage"]))
        print(f"  Reranker: fastembed cross-encoder ({model_name})")
        return ("fastembed", model)
    except Exception as exc:
        print(f"  fastembed reranker unavailable: {exc}")

    if sys.version_info < (3, 14):
        try:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(model_name)
            model.predict([["warmup", "warmup passage"]])
            print(f"  Reranker: sentence-transformers cross-encoder ({model_name})")
            return ("sentence-transformers", model)
        except Exception as exc:
            print(f"  sentence-transformers reranker unavailable: {exc}")

    print("  WARNING: falling back to lexical reranker (dev only — not production quality)")
    return ("lexical", None)


class Reranker:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.reranker_model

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

        chunks: list[Chunk] = []
        rrf_scores: list[float] = []

        for chunk_id, rrf_score in candidates:
            chunk = retriever.get_chunk(chunk_id)
            if chunk and chunk.chunk_type == "child":
                chunks.append(chunk)
                rrf_scores.append(rrf_score)

        if not chunks:
            return []

        backend, model = _load_reranker()
        texts = [c.text for c in chunks]

        if backend == "fastembed":
            rerank_scores = list(model.rerank(query, texts))
        elif backend == "sentence-transformers":
            pairs = [[query, t] for t in texts]
            rerank_scores = model.predict(pairs)
        else:
            rerank_scores = [_lexical_score(query, t) for t in texts]

        scored = [
            ScoredChunk(chunk=c, rrf_score=r, rerank_score=float(s))
            for c, r, s in zip(chunks, rrf_scores, rerank_scores)
        ]
        scored.sort(key=lambda x: x.rerank_score, reverse=True)
        return scored[:top_k]
