"""End-to-end RAG pipeline.

Flow: embed query -> retrieve top-20 -> rerank to top-10 -> diversified context
top-5 -> generate or abstain -> validated citations -> trace + metrics. Both the
baseline (retrieval order) and reranked orderings are returned, AND the ACTUAL
context the model saw is recorded, so eval can measure what generation truly used
(not just the reranked candidate list).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .config import Settings, get_settings
from .embedder import Embedder
from .generator import generate
from .reranker import Reranker
from .telemetry import Telemetry, Trace
from .vectorstore import Hit, VectorStore


@dataclass
class QueryResult:
    question: str
    trace_id: str
    langfuse_trace_id: str | None
    answer: str
    abstained: bool
    citations: list[str]                 # validated source_paths the answer cited
    invalid_citation_ids: list[str]      # S# ids the model gave that weren't in context
    baseline_paths: list[str]            # retrieval order (source_path)
    reranked_paths: list[str]            # rerank order (source_path)
    context_paths: list[str]             # UNIQUE source files actually in the context
    context_chunks: list[dict] = field(default_factory=list)  # {source_path,heading,chunk_index}
    contexts: list[dict] = field(default_factory=list)
    retrieval_latency_ms: float = 0.0
    rerank_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    gen_model: str | None = None


def _diversify(hits: list[Hit], k: int) -> list[Hit]:
    """Pick k context chunks preferring UNIQUE source files first, then fill.

    Prevents one file's chunks from monopolising the context, so the context the
    model sees carries as many distinct relevant sources as possible.
    """
    chosen: list[Hit] = []
    seen: set[str] = set()
    # First pass: one chunk per unique source (best-ranked).
    for h in hits:
        p = h.payload.get("source_path", "")
        if p not in seen:
            seen.add(p)
            chosen.append(h)
        if len(chosen) >= k:
            return chosen
    # Second pass: fill remaining slots with next-best leftover chunks.
    for h in hits:
        if h not in chosen:
            chosen.append(h)
            if len(chosen) >= k:
                break
    return chosen[:k]


class Pipeline:
    def __init__(self, settings: Settings | None = None) -> None:
        self.s = settings or get_settings()
        self.embedder = Embedder(self.s.RAG_EMBED_MODEL)
        self.reranker = Reranker(self.s.RAG_RERANK_MODEL)
        self.store = VectorStore(self.s)
        self.telemetry = Telemetry(self.s)

    def query(self, question: str, query_filter=None) -> QueryResult:
        trace: Trace = self.telemetry.start_trace(question)
        t_all = time.perf_counter()

        # 1. Retrieve
        t0 = time.perf_counter()
        qvec = self.embedder.encode_one(question, is_query=True)
        hits: list[Hit] = self.store.search(
            qvec, top_k=self.s.RAG_TOP_K_RETRIEVE, query_filter=query_filter
        )
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)
        baseline_paths = [h.payload.get("source_path", "") for h in hits]
        self.telemetry.record_span(
            trace, "retrieval", t0,
            {"n_hits": len(hits), "top_k": self.s.RAG_TOP_K_RETRIEVE,
             "sources": [h.payload.get("source_path", "") for h in hits],
             "scores": [round(h.score, 4) for h in hits]},
        )

        # 2. Rerank -> top-10
        t1 = time.perf_counter()
        passages = [h.payload.get("content", "") for h in hits]
        ranked = self.reranker.rerank(question, passages, top_k=self.s.RAG_TOP_K_RERANK)
        rerank_ms = round((time.perf_counter() - t1) * 1000, 2)
        reranked_hits = [hits[i] for i, _ in ranked]
        rerank_scores = {i: sc for i, sc in ranked}
        reranked_paths = [h.payload.get("source_path", "") for h in reranked_hits]
        self.telemetry.record_span(
            trace, "rerank", t1,
            {"n_in": len(hits), "n_out": len(reranked_hits),
             "order": reranked_paths,
             "scores": [round(rerank_scores[i], 4) for i, _ in ranked]},
        )

        # 3. Diversified context -> top-5 unique-source-first
        context_hits = _diversify(reranked_hits, self.s.RAG_TOP_K_CONTEXT)
        contexts = [h.payload for h in context_hits]
        context_paths = _unique([c.get("source_path", "") for c in contexts])
        context_chunks = [
            {"source_path": c.get("source_path", ""), "heading": c.get("heading", ""),
             "chunk_index": c.get("chunk_index", "")}
            for c in contexts
        ]

        # 4. Generate or abstain (citations validated in generator, no fabrication)
        t2 = time.perf_counter()
        gen = generate(question, contexts, self.s)
        self.telemetry.record_span(
            trace, "generation", t2,
            {"abstained": gen.abstained, "model": gen.model,
             "input_tokens": gen.input_tokens, "output_tokens": gen.output_tokens,
             "citations": gen.citations, "invalid_citation_ids": gen.invalid_ids,
             "answer": gen.answer},
        )

        total_ms = round((time.perf_counter() - t_all) * 1000, 2)
        self.telemetry.finalize(trace, final_output=gen.answer, abstained=gen.abstained)
        self.telemetry.flush()

        return QueryResult(
            question=question,
            trace_id=trace.trace_id,
            langfuse_trace_id=trace.langfuse_trace_id,
            answer=gen.answer,
            abstained=gen.abstained,
            citations=gen.citations,
            invalid_citation_ids=gen.invalid_ids,
            baseline_paths=baseline_paths,
            reranked_paths=reranked_paths,
            context_paths=context_paths,
            context_chunks=context_chunks,
            contexts=contexts,
            retrieval_latency_ms=retrieval_ms,
            rerank_latency_ms=rerank_ms,
            total_latency_ms=total_ms,
            input_tokens=gen.input_tokens,
            output_tokens=gen.output_tokens,
            cost_usd=gen.cost_usd,
            gen_model=gen.model,
        )


def _unique(seq: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in seq:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out
