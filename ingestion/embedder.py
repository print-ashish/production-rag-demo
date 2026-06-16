"""Embedding backends with automatic fallback for Windows / Python 3.14."""

from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from configs.settings import settings


class Embedder(ABC):
    name: str

    @abstractmethod
    def encode(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized embeddings shape (n, dim)."""

    @abstractmethod
    def save(self, path: Path) -> None:
        pass

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> Embedder:
        pass


class SentenceTransformerEmbedder(Embedder):
    name = "sentence-transformers"

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, show_progress_bar=False, normalize_embeddings=True)

    def save(self, path: Path) -> None:
        path.write_text(self.model_name, encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> SentenceTransformerEmbedder:
        return cls(path.read_text(encoding="utf-8"))


class FastEmbedEmbedder(Embedder):
    name = "fastembed"

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self.model = TextEmbedding(model_name=model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = list(self.model.embed(texts))
        arr = np.array(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return arr / norms

    def save(self, path: Path) -> None:
        path.write_text(self.model_name, encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> FastEmbedEmbedder:
        return cls(path.read_text(encoding="utf-8"))


class TfidfEmbedder(Embedder):
    """Last-resort fallback — no neural net required."""

    name = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(max_features=512)
        self._fitted = False

    def encode(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            matrix = self.vectorizer.fit_transform(texts)
            self._fitted = True
        else:
            matrix = self.vectorizer.transform(texts)
        arr = matrix.toarray().astype(np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return arr / norms

    def save(self, path: Path) -> None:
        with path.open("wb") as f:
            pickle.dump(self.vectorizer, f)

    @classmethod
    def load(cls, path: Path) -> TfidfEmbedder:
        obj = cls()
        with path.open("rb") as f:
            obj.vectorizer = pickle.load(f)
        obj._fitted = True
        return obj


def create_embedder() -> Embedder:
    """Try backends in order of quality; print which one succeeded."""
    import sys

    errors: list[str] = []

    # sentence-transformers/PyTorch often segfaults on Python 3.14+ Windows
    skip_torch = sys.version_info >= (3, 14)
    if skip_torch:
        print("  Skipping sentence-transformers (Python 3.14+ — use fastembed instead).")

    if not skip_torch:
        try:
            print(f"  Loading embedder: sentence-transformers ({settings.embedding_model})...")
            emb = SentenceTransformerEmbedder(settings.embedding_model)
            _ = emb.encode(["warmup"])
            print("  Using sentence-transformers.")
            return emb
        except Exception as exc:
            errors.append(f"sentence-transformers: {exc}")

    try:
        print("  Loading embedder: fastembed (ONNX)...")
        emb = FastEmbedEmbedder()
        _ = emb.encode(["warmup"])
        print("  Using fastembed.")
        return emb
    except Exception as exc:
        errors.append(f"fastembed: {exc}")

    print("  Falling back to TF-IDF (no downloads required)...")
    emb = TfidfEmbedder()
    _ = emb.encode(["warmup"])
    print("  Using TF-IDF fallback.")
    return emb


def load_embedder(index_dir: Path) -> Embedder:
    meta = index_dir / "embedder.txt"
    if not meta.exists():
        return create_embedder()

    backend = meta.read_text(encoding="utf-8").strip()
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder.load(index_dir / "embedder_model.txt")
    if backend == "fastembed":
        return FastEmbedEmbedder.load(index_dir / "embedder_model.txt")
    if backend == "tfidf":
        return TfidfEmbedder.load(index_dir / "embedder_model.pkl")
    return create_embedder()
