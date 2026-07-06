"""Reranking stage (BAAI/bge-reranker-v2-m3, local, CPU via use_fp16=False).

Cross-encoder scores each (query, passage) pair. Lazy-loaded.
"""
from __future__ import annotations

from functools import lru_cache

from .config import get_settings


@lru_cache(maxsize=2)
def _reranker(name: str):
    from FlagEmbedding import FlagReranker

    # use_fp16=False keeps it CPU-safe (fp16 needs CUDA).
    return FlagReranker(name, use_fp16=False)


class Reranker:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or get_settings().RAG_RERANK_MODEL

    def rerank(
        self, query: str, passages: list[str], top_k: int
    ) -> list[tuple[int, float]]:
        """Return [(original_index, score), ...] sorted desc, truncated to top_k."""
        if not passages:
            return []
        model = _reranker(self.model_name)
        pairs = [[query, p] for p in passages]
        scores = model.compute_score(pairs, normalize=True)
        if not isinstance(scores, list):
            scores = [scores]
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(i, float(s)) for i, s in ranked[:top_k]]
