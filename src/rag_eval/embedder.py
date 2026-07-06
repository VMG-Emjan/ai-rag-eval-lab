"""Embedding provider wrapper (BAAI/bge-m3, local, CPU-capable).

Lazy-loaded so importing the package (and running non-embedding tests) does
not require the model download.
"""
from __future__ import annotations

from functools import lru_cache

from .config import get_settings


@lru_cache(maxsize=2)
def _model(name: str):
    from sentence_transformers import SentenceTransformer

    # device left to sentence-transformers default (CPU if no CUDA).
    return SentenceTransformer(name)


class Embedder:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or get_settings().RAG_EMBED_MODEL

    @property
    def dim(self) -> int:
        return _model(self.model_name).get_sentence_embedding_dimension()

    def encode(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        model = _model(self.model_name)
        vecs = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vecs]

    def encode_one(self, text: str, is_query: bool = False) -> list[float]:
        return self.encode([text], is_query=is_query)[0]
