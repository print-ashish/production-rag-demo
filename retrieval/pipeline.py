"""Retrieval pipeline orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field

from configs.settings import settings
from ingestion.indexer import VectorIndex
from retrieval.hybrid import HybridRetriever
from retrieval.reranker import Reranker, ScoredChunk


@dataclass
class RetrievalResult:
    query: str
    rewritten_query: str
    chunks: list[ScoredChunk]
    mode: str = "hybrid_rerank"
    metadata: dict = field(default_factory=dict)


class RetrievalPipeline:
    def __init__(self, index: VectorIndex):
        self.index = index
        self.retriever = HybridRetriever(index)
        self.reranker = Reranker()

    def retrieve(
        self,
        query: str,
        user_acl: list[str] | None = None,
        mode: str = "hybrid_rerank",
    ) -> RetrievalResult:
        if mode == "vector_only":
            candidates = self.retriever.dense_search(query, settings.hybrid_top_k, user_acl)
        elif mode == "hybrid":
            candidates = self.retriever.hybrid_search(query, settings.hybrid_top_k, user_acl)
            return RetrievalResult(
                query=query,
                rewritten_query=query,
                chunks=[
                    ScoredChunk(chunk=self.retriever.get_chunk(cid), rrf_score=score, rerank_score=score)
                    for cid, score in candidates
                    if self.retriever.get_chunk(cid)
                ][: settings.final_top_k],
                mode=mode,
            )
        else:
            candidates = self.retriever.hybrid_search(query, settings.hybrid_top_k, user_acl)

        scored = self.reranker.rerank(query, candidates, self.retriever)
        return RetrievalResult(
            query=query,
            rewritten_query=query,
            chunks=scored,
            mode=mode,
        )
