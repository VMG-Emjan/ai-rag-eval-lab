"""Deterministic, local, $0 entity + relation extraction.

No LLM. No network. Given a corpus Chunk (from rag_eval.loader), we mine only
signals the corpus explicitly carries:

  - agent      : the chunk's `agent:` metadata
  - tag        : the chunk's tags
  - date       : the chunk's date
  - tech       : tokens inside single `backticks` (workflow ids, file names,
                 functions, image names — the domain's real technical entities)

Relations use the FIXED :RELATES_TO type with a `kind` property (never a dynamic
relationship type from text). Only corpus-supported edges are emitted:

  - agent -uses->        tech      (agent's chunk names a tech entity)
  - agent -tagged->      tag       (agent's chunk carries a tag)
  - tech  -co_occurs->   tech      (adjacent tech pair in the same chunk; a linear
                                    chain, NOT a clique, so edge count stays O(n))

Every entity/edge keeps provenance (source_chunk_id, extractor, version).
Cross-document reach comes from SHARED entities: two chunks that mention the same
tech/agent are one 0-hop expansion apart even with no RELATES_TO edge.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field

from rag_eval.loader import Chunk

EXTRACTOR_NAME = "deterministic-local"
EXTRACTOR_VERSION = "1"

_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")

# Tokens inside single backticks. Kept if 2..80 chars and not pure punctuation.
_BACKTICK_RE = re.compile(r"`([^`\n]{2,80})`")
_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


def _entity_id(etype: str, canonical: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, f"{etype}:{canonical}"))


def _canon(name: str) -> str:
    return re.sub(r"\s+", " ", name).strip().lower()


@dataclass(frozen=True)
class Entity:
    id: str
    canonical_name: str
    name: str
    type: str


@dataclass
class Relation:
    src_id: str
    dst_id: str
    kind: str
    source_chunk_id: str
    confidence: float = 1.0
    extractor: str = EXTRACTOR_NAME
    extractor_version: str = EXTRACTOR_VERSION


@dataclass
class ChunkExtraction:
    chunk_id: str
    entities: list[Entity] = field(default_factory=list)
    mentions: list[str] = field(default_factory=list)  # entity ids
    relations: list[Relation] = field(default_factory=list)


def _mk_entity(name: str, etype: str) -> Entity | None:
    canon = _canon(name)
    if not canon or not any(ch.isalnum() for ch in canon):
        return None
    return Entity(id=_entity_id(etype, canon), canonical_name=canon, name=name.strip(), type=etype)


def extract_chunk(chunk: Chunk, chunk_id: str) -> ChunkExtraction:
    """Extract entities + relations from a single chunk. Deterministic."""
    out = ChunkExtraction(chunk_id=chunk_id)
    seen: dict[str, Entity] = {}

    def add(name: str, etype: str) -> Entity | None:
        e = _mk_entity(name, etype)
        if e is None:
            return None
        if e.id not in seen:
            seen[e.id] = e
        return seen[e.id]

    agent_ent = add(chunk.agent, "agent") if chunk.agent else None
    for tag in chunk.tags:
        t = add(tag, "tag")
        if t and agent_ent:
            out.relations.append(Relation(agent_ent.id, t.id, "tagged", chunk_id))
    if chunk.date:
        add(chunk.date, "date")
    for d in _DATE_RE.findall(chunk.content):
        add(d, "date")

    tech_ents: list[Entity] = []
    for raw in _BACKTICK_RE.findall(chunk.content):
        te = add(raw, "tech")
        if te and te not in tech_ents:
            tech_ents.append(te)
            if agent_ent:
                out.relations.append(Relation(agent_ent.id, te.id, "uses", chunk_id))

    # Linear co-occurrence chain between adjacent tech entities (bounded O(n)).
    for a, b in zip(tech_ents, tech_ents[1:], strict=False):
        out.relations.append(Relation(a.id, b.id, "co_occurs", chunk_id))

    out.entities = list(seen.values())
    out.mentions = [e.id for e in out.entities]
    return out
