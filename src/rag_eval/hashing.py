"""Deterministic hashing for idempotent upserts.

content_hash identifies chunk text; the point ID is a UUIDv5 derived from
(source_path, chunk_index, content_hash), so re-ingesting identical corpus
yields identical IDs and Qdrant upsert becomes a no-op (no duplicates).
"""
from __future__ import annotations

import hashlib
import uuid

# Fixed namespace so IDs are stable across runs and machines.
_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def point_id(source_path: str, chunk_index: int, chash: str) -> str:
    key = f"{source_path}::{chunk_index}::{chash}"
    return str(uuid.uuid5(_NAMESPACE, key))
