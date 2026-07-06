"""GraphRAG retriever with three comparable modes.

    pure-vector : existing Qdrant baseline (BGE-M3 -> Qdrant top-k -> BGE reranker)
    graph       : Neo4j vector-seeded graph expansion (NOT pure symbolic search)
    hybrid      : Qdrant vector + Neo4j graph fused with Reciprocal Rank Fusion,
                  then the SAME local reranker applied to the fused set.

All three share the identical embedding model, reranker, top-k, seed and corpus
snapshot, so the eval comparison is fair. Every result carries source_path +
content + provenance so retrieval can be scored at source-path granularity
against the same ground truth the Qdrant eval uses.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from rag_eval.config import Settings, get_settings
from rag_eval.embedder import Embedder
from rag_eval.reranker import Reranker
from rag_eval.vectorstore import VectorStore

from .config import GraphSettings, get_graph_settings
from .neo4j_store import Neo4jStore

MODES = ("pure-vector", "graph", "hybrid")


@dataclass
class GraphHit:
    id: str
    source_path: str
    content: str
    heading: str
    chunk_index: int
    score: float
    retrieval_mode: str
    graph_path: list[str] = field(default_factory=list)
    provenance: str = ""

    def as_dict(self) -> dict:
        return {
            "id": self.id, "source_path": self.source_path, "heading": self.heading,
            "chunk_index": self.chunk_index, "score": round(self.score, 6),
            "retrieval_mode": self.retrieval_mode, "graph_path": self.graph_path,
            "provenance": self.provenance,
        }


@dataclass
class RetrieveResult:
    mode: str
    hits: list[GraphHit]
    latency_ms: float

    def source_paths(self) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for h in self.hits:
            if h.source_path and h.source_path not in seen:
                seen.add(h.source_path)
                out.append(h.source_path)
        return out


def _rrf(rank_lists: list[list[str]], k: int) -> dict[str, float]:
    """Reciprocal Rank Fusion over lists of ids. Rank-based, not score-based, so
    Qdrant and Neo4j similarity distributions never need to be commensurable."""
    scores: dict[str, float] = {}
    for lst in rank_lists:
        for rank, cid in enumerate(lst):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return scores


class GraphRetriever:
    def __init__(
        self,
        settings: Settings | None = None,
        graph_settings: GraphSettings | None = None,
    ) -> None:
        self.s = settings or get_settings()
        self.gs = graph_settings or get_graph_settings()
        self.embedder = Embedder(self.s.RAG_EMBED_MODEL)
        self.reranker = Reranker(self.s.RAG_RERANK_MODEL)
        self.store = VectorStore(self.s)
        self.graph = Neo4jStore(self.gs)

    def close(self) -> None:
        self.graph.close()

    # ---- pure-vector (Qdrant baseline) ----
    def _qdrant_reranked(self, question: str, qvec: list[float]) -> list[GraphHit]:
        hits = self.store.search(qvec, top_k=self.s.RAG_TOP_K_RETRIEVE)
        passages = [h.payload.get("content", "") for h in hits]
        ranked = self.reranker.rerank(question, passages, top_k=self.s.RAG_TOP_K_RERANK)
        out: list[GraphHit] = []
        for i, sc in ranked:
            p = hits[i].payload
            out.append(GraphHit(
                id=hits[i].id, source_path=p.get("source_path", ""),
                content=p.get("content", ""), heading=p.get("heading", ""),
                chunk_index=p.get("chunk_index", -1), score=sc,
                retrieval_mode="pure-vector", provenance="qdrant+rerank"))
        return out

    # ---- graph (Neo4j vector-seeded expansion) ----
    def _graph_hits(self, qvec: list[float]) -> list[GraphHit]:
        seeds = self.graph.vector_search(qvec, top_k=self.gs.GRAPH_SEED_TOP_K)
        seed_ids = [r["id"] for r in seeds]
        out: list[GraphHit] = []
        seen: set[str] = set()
        for r in seeds:  # seeds first, in vector-similarity order
            seen.add(r["id"])
            out.append(GraphHit(
                id=r["id"], source_path=r["source_path"], content=r["content"],
                heading=r.get("heading", ""), chunk_index=r.get("chunk_index", -1),
                score=float(r["score"]), retrieval_mode="graph",
                graph_path=[], provenance="neo4j-vector-seed"))
        if seed_ids:
            for r in self.graph.graph_expand(seed_ids, limit=self.gs.GRAPH_EXPAND_LIMIT):
                if r["id"] in seen:
                    continue
                seen.add(r["id"])
                min_len = r.get("min_len", 1) or 1
                out.append(GraphHit(
                    id=r["id"], source_path=r["source_path"], content=r["content"],
                    heading=r.get("heading", ""), chunk_index=r.get("chunk_index", -1),
                    score=1.0 / (1 + min_len), retrieval_mode="graph",
                    graph_path=r.get("path_entities") or [],
                    provenance=f"neo4j-graph-expand:{min_len}hop"))
        return out

    # ---- hybrid (RRF fusion + rerank) ----
    def _hybrid_hits(self, question: str, qvec: list[float]) -> list[GraphHit]:
        vec = self._qdrant_reranked(question, qvec)
        graph = self._graph_hits(qvec)
        by_id: dict[str, GraphHit] = {}
        for h in vec + graph:
            by_id.setdefault(h.id, h)
        fused = _rrf([[h.id for h in vec], [h.id for h in graph]], k=self.gs.GRAPH_RRF_K)
        fused_ids = sorted(fused, key=lambda cid: fused[cid], reverse=True)
        cand = [by_id[cid] for cid in fused_ids if cid in by_id]
        # Apply the SAME reranker over the fused set for the final ordering.
        passages = [h.content for h in cand]
        ranked = self.reranker.rerank(question, passages, top_k=self.s.RAG_TOP_K_RERANK)
        out: list[GraphHit] = []
        for i, sc in ranked:
            h = cand[i]
            out.append(GraphHit(
                id=h.id, source_path=h.source_path, content=h.content,
                heading=h.heading, chunk_index=h.chunk_index, score=sc,
                retrieval_mode="hybrid", graph_path=h.graph_path,
                provenance=f"rrf+rerank({h.provenance})"))
        return out

    # ---- dispatch ----
    def retrieve(self, question: str, mode: str) -> RetrieveResult:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        t0 = time.perf_counter()
        qvec = self.embedder.encode_one(question, is_query=True)
        if mode == "pure-vector":
            hits = self._qdrant_reranked(question, qvec)
        elif mode == "graph":
            hits = self._graph_hits(qvec)
        else:
            hits = self._hybrid_hits(question, qvec)
        return RetrieveResult(mode=mode, hits=hits,
                              latency_ms=round((time.perf_counter() - t0) * 1000, 2))
