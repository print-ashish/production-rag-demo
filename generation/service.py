"""End-to-end RAG orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field

from configs.settings import settings
from generation.conversation import ConversationStore, rewrite_query
from generation.generator import AnswerResult, generate_answer
from generation.logging_utils import RequestLogger, TimedOperation
from ingestion.indexer import VectorIndex, ingest_corpus
from retrieval.pipeline import RetrievalPipeline


@dataclass
class RAGResponse:
    answer: str
    citations: list[dict]
    confidence: float
    refused: bool
    query: str
    rewritten_query: str
    conversation_id: str
    retrieval_mode: str
    timings_ms: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


class RAGService:
    def __init__(self, index: VectorIndex | None = None):
        self.index = index or ingest_corpus()
        self.pipeline = RetrievalPipeline(self.index)
        self.conversations = ConversationStore()
        self.logger = RequestLogger()

    def ask(
        self,
        question: str,
        conversation_id: str | None = None,
        user_acl: list[str] | None = None,
        retrieval_mode: str = "hybrid_rerank",
    ) -> RAGResponse:
        timer = TimedOperation()
        conv = self.conversations.get_or_create(conversation_id)
        cid = conv.conversation_id

        timer.start("rewrite")
        rewritten = rewrite_query(question, conv.messages)
        timer.stop("rewrite")

        timer.start("retrieve")
        retrieval = self.pipeline.retrieve(rewritten, user_acl=user_acl, mode=retrieval_mode)
        timer.stop("retrieve")

        timer.start("generate")
        answer = generate_answer(question, retrieval.chunks)
        timer.stop("generate")

        self.conversations.add_message(cid, "user", question)
        self.conversations.add_message(cid, "assistant", answer.answer)

        response = RAGResponse(
            answer=answer.answer,
            citations=[
                {
                    "doc_id": c.doc_id,
                    "section": c.section,
                    "chunk_id": c.chunk_id,
                    "rerank_score": c.rerank_score,
                    "excerpt": c.excerpt,
                }
                for c in answer.citations
            ],
            confidence=answer.confidence,
            refused=answer.refused,
            query=question,
            rewritten_query=rewritten,
            conversation_id=cid,
            retrieval_mode=retrieval_mode,
            timings_ms=timer.timings,
            metadata={"chunk_ids": [sc.chunk.chunk_id for sc in retrieval.chunks]},
        )

        self.logger.log(
            {
                "query": question,
                "rewritten_query": rewritten,
                "conversation_id": cid,
                "retrieval_mode": retrieval_mode,
                "user_acl": user_acl,
                "chunk_ids": response.metadata["chunk_ids"],
                "rerank_scores": [c["rerank_score"] for c in response.citations],
                "confidence": response.confidence,
                "refused": response.refused,
                "timings_ms": response.timings_ms,
            }
        )

        return response

    def reindex(self, force: bool = True) -> int:
        self.index = ingest_corpus(force=force)
        self.pipeline = RetrievalPipeline(self.index)
        return len(self.index.chunks)
