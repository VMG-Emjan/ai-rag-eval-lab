"""Deterministic retrieval + answer metrics.

All operate on lists of source_path strings vs. a relevant set. No LLM needed,
so these are always computed (never BLOCKED). Ragas metrics live separately in
ragas_eval.py and are BLOCKED when no evaluator is configured.
"""
from __future__ import annotations

import math


def _relevant_ranks(ranked: list[str], relevant: set[str]) -> list[int]:
    """1-based ranks (in order) where a relevant doc appears."""
    return [i + 1 for i, p in enumerate(ranked) if p in relevant]


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    topk = set(ranked[:k])
    return len(topk & relevant) / len(relevant)


def mrr_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    for i, p in enumerate(ranked[:k]):
        if p in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    dcg = 0.0
    for i, p in enumerate(ranked[:k]):
        if p in relevant:
            dcg += 1.0 / math.log2(i + 2)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg else 0.0


def citation_accuracy(citations: list[str], relevant: set[str]) -> float:
    """Fraction of cited paths that are actually relevant. Empty citations -> 0."""
    if not citations:
        return 0.0
    correct = sum(1 for c in citations if c in relevant)
    return correct / len(citations)


def abstention_correct(abstained: bool, must_abstain: bool) -> bool:
    return abstained == must_abstain


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    idx = (len(s) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return s[int(idx)]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
