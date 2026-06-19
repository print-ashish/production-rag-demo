"""Embed chunks and persist to Chroma vector DB + BM25 sparse index."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from configs.settings import settings
from ingestion.chunker import Chunk
from ingestion.embedder import Embedder, create_embedder, load_embedder
from ingestion.parser import load_corpus
from ingestion.vector_store import ChromaVectorStore


class VectorIndex:
    """Hybrid index: ChromaDB (dense vectors) + BM25 (sparse) + chunk metadata."""

    def __init__(self, index_dir: Path | None = None):
        self.index_dir = index_dir or settings.index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.embedder: Embedder | None = None
        self.chunks: list[Chunk] = []
        self.bm25: BM25Okapi | None = None
        self._child_chunks: list[Chunk] = []
        self.vector_store = ChromaVectorStore()

    def _ensure_embedder(self) -> Embedder:
        if self.embedder is None:
            self.embedder = load_embedder(self.index_dir)
        return self.embedder

    def build(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._child_chunks = [c for c in chunks if c.chunk_type == "child"]
        texts = [c.text for c in self._child_chunks]

        print(f"  Embedding {len(texts)} child chunks...")
        self.embedder = create_embedder()
        embeddings = self.embedder.encode(texts)

        print(f"  Indexing vectors in ChromaDB ({'ephemeral' if settings.vector_db_ephemeral else 'persistent'})...")
        self.vector_store.reset()
        self.vector_store.upsert_child_chunks(self.chunks, embeddings)

        print("  Building BM25 index...")
        tokenized = [t.lower().split() for t in texts]
        self.bm25 = BM25Okapi(tokenized)

        print("  Saving metadata...")
        self._save(embeddings)
        print(f"  Done. Chroma collection: {self.vector_store.count} vectors.")

    def _save(self, embeddings: np.ndarray) -> None:
        assert self.embedder is not None and self.bm25 is not None

        meta_path = self.index_dir / "chunks.json"
        emb_path = self.index_dir / "embeddings.npy"
        bm25_path = self.index_dir / "bm25.pkl"
        backend_path = self.index_dir / "embedder.txt"

        serializable = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "text": c.text,
                "section": c.section,
                "source_path": c.source_path,
                "updated_at": c.updated_at,
                "acl_tags": c.acl_tags,
                "chunk_type": c.chunk_type,
                "parent_id": c.parent_id,
                "token_estimate": c.token_estimate,
                "metadata": c.metadata,
            }
            for c in self.chunks
        ]
        meta_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
        np.save(emb_path, embeddings)
        with bm25_path.open("wb") as f:
            pickle.dump(self.bm25, f)

        backend_path.write_text(self.embedder.name, encoding="utf-8")
        if self.embedder.name == "tfidf":
            self.embedder.save(self.index_dir / "embedder_model.pkl")
        else:
            self.embedder.save(self.index_dir / "embedder_model.txt")

    def load(self) -> bool:
        meta_path = self.index_dir / "chunks.json"
        bm25_path = self.index_dir / "bm25.pkl"
        emb_path = self.index_dir / "embeddings.npy"
        if not meta_path.exists() or not bm25_path.exists():
            return False

        from ingestion.chunker import Chunk as ChunkCls

        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        self.chunks = [ChunkCls(**item) for item in raw]
        self._child_chunks = [c for c in self.chunks if c.chunk_type == "child"]
        with bm25_path.open("rb") as f:
            self.bm25 = pickle.load(f)
        self.embedder = load_embedder(self.index_dir)

        # Boot Chroma: use persisted collection, or rebuild from numpy backup
        if self.vector_store.count == 0 and emb_path.exists():
            print("  Loading vectors into ChromaDB from saved embeddings...")
            embeddings = np.load(emb_path)
            self.vector_store.load_from_embeddings(self._child_chunks, embeddings)

        if self.vector_store.count == 0:
            return False

        return True

    def get_parent_map(self) -> dict[str, Chunk]:
        return {c.chunk_id: c for c in self.chunks if c.chunk_type == "parent"}

    def embed_query(self, query: str) -> np.ndarray:
        embedder = self._ensure_embedder()
        return embedder.encode([query])[0]

    def dense_search(
        self,
        query: str,
        top_k: int,
        user_acl: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        query_emb = self.embed_query(query)
        return self.vector_store.search(query_emb, top_k, user_acl=user_acl)


def ingest_corpus(corpus_dir: Path | None = None, force: bool = False) -> VectorIndex:
    from ingestion.chunker import chunk_corpus

    index = VectorIndex()
    if not force and index.load():
        print(f"  Index loaded (Chroma: {index.vector_store.count} vectors). Use --force to rebuild.")
        return index

    corpus_dir = corpus_dir or settings.data_dir
    print(f"  Loading corpus from {corpus_dir}...")
    documents = load_corpus(corpus_dir)
    print(f"  Loaded {len(documents)} documents.")

    chunks = chunk_corpus(
        documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        parent_chunk_size=settings.parent_chunk_size,
    )
    child_count = sum(1 for c in chunks if c.chunk_type == "child")
    parent_count = sum(1 for c in chunks if c.chunk_type == "parent")
    print(f"  Created {len(chunks)} chunks ({child_count} child, {parent_count} parent).")

    index.build(chunks)
    return index
