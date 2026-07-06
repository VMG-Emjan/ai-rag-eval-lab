"""Ingestion orchestration: load allowlisted corpus -> embed -> idempotent upsert
-> stale-point sync.

Safe to run repeatedly: deterministic point IDs mean the second run upserts
identical points. Stale sync additionally DELETES points whose content changed
or whose source file disappeared, so the collection stays in lockstep with the
current corpus (expected == current, stale == 0, missing == 0).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings, get_settings
from .embedder import Embedder
from .hashing import point_id
from .loader import Chunk, load_corpus
from .vectorstore import VectorStore


@dataclass
class IngestReport:
    files_read: int
    files_skipped: list[str]
    chunks: int
    points_before: int
    points_after: int
    expected: int = 0
    stale_deleted: int = 0
    missing: int = 0
    corpus_fingerprint: str = ""
    sync_ok: bool = False
    stale_ids_sample: list[str] = field(default_factory=list)


def _expected_ids(chunks: list[Chunk]) -> set[str]:
    return {point_id(c.source_path, c.chunk_index, c.content_hash) for c in chunks}


def _corpus_fingerprint(chunks: list[Chunk]) -> str:
    h = hashlib.sha256()
    for c in sorted(chunks, key=lambda x: (x.source_path, x.chunk_index)):
        h.update(c.content_hash.encode("utf-8"))
    return h.hexdigest()[:16]


def run_ingest(settings: Settings | None = None, sync: bool = True) -> IngestReport:
    s = settings or get_settings()
    root = s.workspace_root
    if not root.exists():
        raise FileNotFoundError(f"workspace root not found: {root}")

    load = load_corpus(root)
    embedder = Embedder(s.RAG_EMBED_MODEL)
    store = VectorStore(s)
    store.ensure_collection(dim=embedder.dim)

    before = store.count()
    if load.chunks:
        vectors = embedder.encode([c.content for c in load.chunks], is_query=False)
        store.upsert(load.chunks, vectors)

    expected = _expected_ids(load.chunks)
    stale_deleted = 0
    missing = 0
    stale_sample: list[str] = []
    if sync:
        current = store.all_point_ids()
        stale = current - expected
        missing = len(expected - current)
        stale_sample = sorted(stale)[:10]
        stale_deleted = store.delete(sorted(stale))

    after = store.count()
    sync_ok = (not sync) or (after == len(expected) and missing == 0)

    return IngestReport(
        files_read=load.files_read,
        files_skipped=load.files_skipped,
        chunks=len(load.chunks),
        points_before=before,
        points_after=after,
        expected=len(expected),
        stale_deleted=stale_deleted,
        missing=missing,
        corpus_fingerprint=_corpus_fingerprint(load.chunks),
        sync_ok=sync_ok,
        stale_ids_sample=stale_sample,
    )


def sync_dry_run(settings: Settings | None = None) -> dict:
    """Report expected/current/stale/missing WITHOUT deleting anything."""
    s = settings or get_settings()
    load = load_corpus(s.workspace_root)
    expected = _expected_ids(load.chunks)
    store = VectorStore(s)
    if not store.client.collection_exists(s.RAG_COLLECTION):
        return {"expected": len(expected), "current": 0, "stale": 0, "missing": len(expected)}
    current = store.all_point_ids()
    return {
        "expected": len(expected),
        "current": len(current),
        "stale": len(current - expected),
        "missing": len(expected - current),
        "corpus_fingerprint": _corpus_fingerprint(load.chunks),
    }
