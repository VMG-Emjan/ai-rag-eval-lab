"""GraphRAG ingestion: corpus -> embed -> extract KG -> idempotent Neo4j upsert
-> stale sync -> vector index ONLINE.

Reuses rag_eval.loader (same corpus, same chunks) and rag_eval.hashing.point_id
so a Chunk has the SAME id in Neo4j and in Qdrant. Deterministic ids + MERGE mean
a second run over the same corpus changes NO node or relationship counts.

    python -m graph_rag.ingest --sync
"""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass, field

from rag_eval.config import get_settings
from rag_eval.embedder import Embedder
from rag_eval.hashing import point_id
from rag_eval.loader import Chunk, load_corpus

from .config import get_graph_settings
from .extractor import extract_chunk
from .neo4j_store import Neo4jStore


@dataclass
class GraphIngestReport:
    files: int
    chunks: int
    entities: int
    relationships: int
    nodes_before: int
    nodes_after: int
    relationships_before: int
    relationships_after: int
    stale_deleted: int
    orphans_pruned: dict
    corpus_fingerprint: str
    embedding_dim: int
    sync_ok: bool
    files_skipped: list[str] = field(default_factory=list)


def _doc_content_hash(chunks: list[Chunk]) -> str:
    h = hashlib.sha256()
    for c in sorted(chunks, key=lambda x: x.chunk_index):
        h.update(c.content_hash.encode("utf-8"))
    return h.hexdigest()[:16]


def _corpus_fingerprint(chunks: list[Chunk]) -> str:
    h = hashlib.sha256()
    for c in sorted(chunks, key=lambda x: (x.source_path, x.chunk_index)):
        h.update(c.content_hash.encode("utf-8"))
    return h.hexdigest()[:16]


def run_graph_ingest(sync: bool = True) -> GraphIngestReport:
    rs = get_settings()
    root = rs.workspace_root
    if not root.exists():
        raise FileNotFoundError(f"workspace root not found: {root}")

    load = load_corpus(root)
    chunks = load.chunks
    embedder = Embedder(rs.RAG_EMBED_MODEL)
    dim = embedder.dim
    vectors = embedder.encode([c.content for c in chunks], is_query=False) if chunks else []

    # Deterministic chunk ids (identical to the Qdrant point ids).
    chunk_ids = [point_id(c.source_path, c.chunk_index, c.content_hash) for c in chunks]

    # Group chunks per document for the Document node content hash.
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.source_path, []).append(c)
    doc_rows = [
        {"path": path, "document_type": cs[0].document_type, "date": cs[0].date,
         "agent": cs[0].agent, "content_hash": _doc_content_hash(cs)}
        for path, cs in by_doc.items()
    ]

    chunk_rows = [
        {"id": cid, "source_path": c.source_path, "heading": c.heading,
         "chunk_index": c.chunk_index, "content": c.content,
         "content_hash": c.content_hash, "embedding": vec}
        for cid, c, vec in zip(chunk_ids, chunks, vectors, strict=False)
    ]

    # Extract KG.
    entities: dict[str, dict] = {}
    mention_rows: list[dict] = []
    relation_rows: list[dict] = []
    for cid, c in zip(chunk_ids, chunks, strict=False):
        ex = extract_chunk(c, cid)
        for e in ex.entities:
            entities[e.id] = {"id": e.id, "canonical_name": e.canonical_name,
                              "name": e.name, "type": e.type}
        for eid in ex.mentions:
            mention_rows.append({"chunk_id": cid, "entity_id": eid})
        for r in ex.relations:
            relation_rows.append({
                "src_id": r.src_id, "dst_id": r.dst_id, "kind": r.kind,
                "source_chunk_id": r.source_chunk_id, "confidence": r.confidence,
                "extractor": r.extractor, "extractor_version": r.extractor_version})

    with Neo4jStore(get_graph_settings()) as store:
        store.verify_connectivity()
        store.ensure_constraints()
        store.ensure_vector_index(dim)

        nodes_before, rels_before = store.node_relationship_totals()

        store.upsert_documents(doc_rows)
        store.upsert_chunks(chunk_rows)
        store.upsert_entities(list(entities.values()))
        store.upsert_mentions(mention_rows)
        store.upsert_relations(relation_rows)

        stale_deleted = 0
        orphans = {"entities_pruned": 0, "documents_pruned": 0}
        if sync:
            current = store.all_chunk_ids()
            expected = set(chunk_ids)
            stale = sorted(current - expected)
            stale_deleted = store.delete_chunks(stale)
            orphans = store.prune_orphans()

        store.wait_index_online()
        nodes_after, rels_after = store.node_relationship_totals()
        c = store.counts()

        expected_chunks = set(chunk_ids)
        current_chunks = store.all_chunk_ids()
        sync_ok = (not sync) or (current_chunks == expected_chunks)

    return GraphIngestReport(
        files=load.files_read,
        chunks=len(chunks),
        entities=c.get("entities", 0),
        relationships=c.get("relationships", 0),
        nodes_before=nodes_before,
        nodes_after=nodes_after,
        relationships_before=rels_before,
        relationships_after=rels_after,
        stale_deleted=stale_deleted,
        orphans_pruned=orphans,
        corpus_fingerprint=_corpus_fingerprint(chunks),
        embedding_dim=dim,
        sync_ok=sync_ok,
        files_skipped=load.files_skipped,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="GraphRAG ingest into Neo4j")
    ap.add_argument("--sync", action="store_true", help="delete stale chunks + prune orphans")
    args = ap.parse_args()
    rep = run_graph_ingest(sync=args.sync)
    d = asdict(rep)
    print("=== GraphRAG ingest report ===")
    for k in ("files", "chunks", "entities", "relationships", "nodes_before",
              "nodes_after", "relationships_before", "relationships_after",
              "stale_deleted", "corpus_fingerprint", "embedding_dim", "sync_ok"):
        print(f"{k}: {d[k]}")
    print(f"orphans_pruned: {d['orphans_pruned']}")
    if d["files_skipped"]:
        print(f"files_skipped: {len(d['files_skipped'])}")


if __name__ == "__main__":
    main()
