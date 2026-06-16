"""Document parsing and metadata extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass
class Document:
    doc_id: str
    source_path: str
    title: str
    content: str
    updated_at: str
    acl_tags: list[str] = field(default_factory=lambda: ["public"])
    sections: list[tuple[str, str]] = field(default_factory=list)


_META_PATTERNS = {
    "doc_id": re.compile(r"\*\*doc_id:\*\*\s*(\S+)", re.I),
    "updated_at": re.compile(r"\*\*updated_at:\*\*\s*(\S+)", re.I),
    "acl_tags": re.compile(r"\*\*acl_tags:\*\*\s*(.+)", re.I),
}


def _parse_metadata(text: str) -> dict:
    meta: dict = {}
    for key, pattern in _META_PATTERNS.items():
        match = pattern.search(text)
        if match:
            value = match.group(1).strip()
            if key == "acl_tags":
                meta[key] = [t.strip() for t in value.split(",")]
            else:
                meta[key] = value
    return meta


def _split_sections(content: str) -> list[tuple[str, str]]:
    """Split markdown by ## headers, preserving section titles."""
    sections: list[tuple[str, str]] = []
    parts = re.split(r"(?m)^##\s+(.+)$", content)
    if len(parts) == 1:
        return [("", content.strip())]

    preamble = parts[0].strip()
    if preamble:
        sections.append(("Introduction", preamble))

    for i in range(1, len(parts), 2):
        title = parts[i].strip()
        body = parts[i + 1].strip() if i + 1 < len(parts) else ""
        if body:
            sections.append((title, body))
    return sections


def load_document(path: Path) -> Document:
    text = path.read_text(encoding="utf-8")
    meta = _parse_metadata(text)
    title_match = re.search(r"^#\s+(.+)$", text, re.M)
    title = title_match.group(1).strip() if title_match else path.stem

    doc_id = meta.get("doc_id", path.stem)
    updated_at = meta.get("updated_at", datetime.utcnow().strftime("%Y-%m-%d"))
    acl_tags = meta.get("acl_tags", ["public"])

    sections = _split_sections(text)
    return Document(
        doc_id=doc_id,
        source_path=str(path),
        title=title,
        content=text,
        updated_at=updated_at,
        acl_tags=acl_tags,
        sections=sections,
    )


def load_corpus(corpus_dir: Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(corpus_dir.glob("**/*.md")):
        docs.append(load_document(path))
    return docs
