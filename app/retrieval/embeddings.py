"""Sentence-transformers embedding wrapper with process-level caching.

Supports the two mandatory hackathon embedding choices:
- BAAI/bge-small-en-v1.5 (384-dim)
- all-MiniLM-L6-v2 (384-dim)
"""

from __future__ import annotations

from typing import Protocol

from sentence_transformers import SentenceTransformer

_MODEL_CACHE: dict[str, SentenceTransformer] = {}

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    """Minimal embedder protocol so unit tests can inject a lightweight fake if desired."""

    model_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Thin wrapper over SentenceTransformer with normalized embeddings."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        if model_name not in _MODEL_CACHE:
            _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
        self._model = _MODEL_CACHE[model_name]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vectors]

    def embed_query(self, query: str) -> list[float]:
        q = f"{BGE_QUERY_PREFIX}{query}" if "bge-" in self.model_name.lower() else query
        vec = self._model.encode([q], normalize_embeddings=True, show_progress_bar=False)[0]
        return vec.tolist()
