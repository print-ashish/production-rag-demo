"""Structure-aware chunking with parent-child relationships."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field

from ingestion.parser import Document


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    section: str
    source_path: str
    updated_at: str
    acl_tags: list[str]
    chunk_type: str  # "child" or "parent"
    parent_id: str | None = None
    token_estimate: int = 0
    metadata: dict = field(default_factory=dict)


def _estimate_tokens(text: str) -> int:
    return len(text.split())


def _make_id(*parts: str) -> str:
    raw = "|".join(parts)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_document(
    doc: Document,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    parent_chunk_size: int = 1500,
) -> list[Chunk]:
    """Create parent chunks (section-level) and child chunks (fixed-size within sections)."""
    result: list[Chunk] = []

    for section_title, section_body in doc.sections:
        parent_text = f"## {section_title}\n\n{section_body}" if section_title else section_body
        parent_id = _make_id(doc.doc_id, section_title, "parent")

        parent_words = parent_text.split()
        if len(parent_words) > parent_chunk_size:
            parent_text = " ".join(parent_words[:parent_chunk_size])

        parent = Chunk(
            chunk_id=parent_id,
            doc_id=doc.doc_id,
            text=parent_text,
            section=section_title or "Introduction",
            source_path=doc.source_path,
            updated_at=doc.updated_at,
            acl_tags=doc.acl_tags,
            chunk_type="parent",
            parent_id=None,
            token_estimate=_estimate_tokens(parent_text),
            metadata={"title": doc.title},
        )
        result.append(parent)

        for i, child_text in enumerate(_split_text(section_body, chunk_size, chunk_overlap)):
            child_id = _make_id(doc.doc_id, section_title, str(i), child_text[:50])
            child = Chunk(
                chunk_id=child_id,
                doc_id=doc.doc_id,
                text=child_text,
                section=section_title or "Introduction",
                source_path=doc.source_path,
                updated_at=doc.updated_at,
                acl_tags=doc.acl_tags,
                chunk_type="child",
                parent_id=parent_id,
                token_estimate=_estimate_tokens(child_text),
                metadata={"title": doc.title, "child_index": i},
            )
            result.append(child)

    return result


def chunk_corpus(documents: list[Document], **kwargs) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for doc in documents:
        all_chunks.extend(chunk_document(doc, **kwargs))
    return all_chunks
