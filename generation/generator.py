"""Grounded answer generation with citations and refusal."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from configs.settings import settings
from retrieval.reranker import ScoredChunk


@dataclass
class Citation:
    doc_id: str
    section: str
    chunk_id: str
    rerank_score: float
    excerpt: str


@dataclass
class AnswerResult:
    answer: str
    citations: list[Citation]
    confidence: float
    refused: bool
    refusal_reason: str | None = None
    metadata: dict = field(default_factory=dict)


SYSTEM_PROMPT = """You are a CloudFlow documentation assistant. Answer ONLY using the provided context.
Rules:
1. Cite sources inline as [doc_id: section].
2. If context is insufficient, say "I don't have enough information in the documentation to answer that."
3. Do not invent error codes, prices, or policies not present in context.
4. If sources conflict, mention both and note the discrepancy.
5. Be concise and accurate."""


def _format_context(scored_chunks: list[ScoredChunk]) -> str:
    blocks = []
    for i, sc in enumerate(scored_chunks, 1):
        c = sc.chunk
        blocks.append(
            f"[Source {i}] doc_id={c.doc_id} section={c.section} score={sc.rerank_score:.3f}\n{c.text}"
        )
    return "\n\n---\n\n".join(blocks)


def _extract_citations(scored_chunks: list[ScoredChunk]) -> list[Citation]:
    return [
        Citation(
            doc_id=sc.chunk.doc_id,
            section=sc.chunk.section,
            chunk_id=sc.chunk.chunk_id,
            rerank_score=sc.rerank_score,
            excerpt=sc.chunk.text[:300] + ("..." if len(sc.chunk.text) > 300 else ""),
        )
        for sc in scored_chunks
    ]


def _max_confidence(scored_chunks: list[ScoredChunk]) -> float:
    if not scored_chunks:
        return 0.0
    # Normalize cross-encoder logits to 0-1 via sigmoid
    import math

    raw = max(sc.rerank_score for sc in scored_chunks)
    return 1.0 / (1.0 + math.exp(-raw))


def _mock_answer(question: str, scored_chunks: list[ScoredChunk]) -> str:
    if not scored_chunks:
        return "I don't have enough information in the documentation to answer that."

    top = scored_chunks[0]
    cite = f"[{top.chunk.doc_id}: {top.chunk.section}]"
    sentences = re.split(r"(?<=[.!?])\s+", top.chunk.text)
    relevant = sentences[:2]
    body = " ".join(relevant)
    return f"Based on the documentation {cite}: {body}"


def generate_answer(
    question: str,
    scored_chunks: list[ScoredChunk],
    refusal_threshold: float | None = None,
) -> AnswerResult:
    threshold = refusal_threshold if refusal_threshold is not None else settings.refusal_threshold
    citations = _extract_citations(scored_chunks)
    confidence = _max_confidence(scored_chunks)

    if not scored_chunks or confidence < threshold:
        return AnswerResult(
            answer=(
                "I don't have enough information in the documentation to answer that confidently. "
                "Try rephrasing your question or check that you have access to the relevant docs."
            ),
            citations=citations,
            confidence=confidence,
            refused=True,
            refusal_reason="low_retrieval_confidence",
        )

    context = _format_context(scored_chunks)

    if settings.use_mock_llm or not settings.openai_api_key:
        answer_text = _mock_answer(question, scored_chunks)
    else:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=settings.openai_api_key)
            response = client.chat.completions.create(
                model=settings.llm_model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Context:\n{context}\n\nQuestion: {question}",
                    },
                ],
                temperature=0.1,
                max_tokens=600,
            )
            answer_text = response.choices[0].message.content.strip()
        except Exception as exc:
            answer_text = _mock_answer(question, scored_chunks)
            return AnswerResult(
                answer=answer_text,
                citations=citations,
                confidence=confidence,
                refused=False,
                metadata={"llm_fallback": str(exc)},
            )

    return AnswerResult(
        answer=answer_text,
        citations=citations,
        confidence=confidence,
        refused=False,
    )


def answer_to_dict(result: AnswerResult) -> dict:
    return {
        "answer": result.answer,
        "citations": [
            {
                "doc_id": c.doc_id,
                "section": c.section,
                "chunk_id": c.chunk_id,
                "rerank_score": c.rerank_score,
                "excerpt": c.excerpt,
            }
            for c in result.citations
        ],
        "confidence": result.confidence,
        "refused": result.refused,
        "refusal_reason": result.refusal_reason,
        "metadata": result.metadata,
    }
