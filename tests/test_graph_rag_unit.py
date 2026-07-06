"""Unit tests for the GraphRAG layer. No Docker, no Neo4j, no model download.

Covers: deterministic extraction, fixed relation kinds, provenance, Cypher
injection-safety (static guard over the .cypher files + the store's parameter
contract), RRF fusion math, hop-bound validation, config redaction, UTF-8
round-trip. Neo4j-backed behaviour lives in test_graph_rag_integration.py.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from graph_rag import extractor as X
from graph_rag.config import GraphSettings
from graph_rag.retriever import _rrf
from rag_eval.loader import Chunk

CYPHER_DIR = Path(__file__).resolve().parents[1] / "src" / "graph_rag" / "cypher"

FIXED_KINDS = {"tagged", "uses", "co_occurs"}


def _chunk(content: str, agent: str = "n8n-workflow-agent", tags=None) -> Chunk:
    return Chunk(
        source_path="journal/entries/2026-06-11_1750.md",
        document_type="journal", date="2026-06-11", agent=agent,
        tags=tags or ["decision", "bugfix"], heading="Test", chunk_index=0,
        content=content,
    )


def test_extract_tech_entities_from_backticks():
    ex = X.extract_chunk(_chunk("Runner `server.js` used `execSync`; workflow `3iz8bEpfo4jOoPsd`."), "c1")
    types = {e.type for e in ex.entities}
    names = {e.canonical_name for e in ex.entities}
    assert "tech" in types
    assert "server.js" in names and "execsync" in names and "3iz8bepfo4joopsd" in names
    assert "agent" in types  # the chunk agent became an entity


def test_extraction_is_deterministic():
    a = X.extract_chunk(_chunk("uses `ffmpeg-runner` and `server.js`"), "c1")
    b = X.extract_chunk(_chunk("uses `ffmpeg-runner` and `server.js`"), "c1")
    assert {e.id for e in a.entities} == {e.id for e in b.entities}
    assert [(r.src_id, r.dst_id, r.kind) for r in a.relations] == \
           [(r.src_id, r.dst_id, r.kind) for r in b.relations]


def test_only_fixed_relation_kinds():
    ex = X.extract_chunk(_chunk("agent uses `a.js`, `b.js`, `c.js`"), "c1")
    for r in ex.relations:
        assert r.kind in FIXED_KINDS


def test_relations_carry_provenance():
    ex = X.extract_chunk(_chunk("uses `x.js`"), "cid-42")
    assert ex.relations, "expected at least the agent->tech relation"
    for r in ex.relations:
        assert r.source_chunk_id == "cid-42"
        assert r.extractor == X.EXTRACTOR_NAME
        assert r.extractor_version == X.EXTRACTOR_VERSION
        assert 0.0 <= r.confidence <= 1.0


def test_co_occurs_is_linear_chain_not_clique():
    # n adjacent tech entities -> n-1 co_occurs edges (chain), never n*(n-1)/2.
    ex = X.extract_chunk(_chunk("`t1` `t2` `t3` `t4`", agent=""), "c1")
    co = [r for r in ex.relations if r.kind == "co_occurs"]
    tech = [e for e in ex.entities if e.type == "tech"]
    assert len(co) == len(tech) - 1


def test_utf8_turkish_round_trip():
    ex = X.extract_chunk(_chunk("Türkçe karakter: `ğüşçöı-node`"), "c1")
    names = {e.name for e in ex.entities}
    assert "ğüşçöı-node" in names


@pytest.mark.parametrize("fname", [p.name for p in CYPHER_DIR.glob("*.cypher")])
def test_cypher_files_are_parametrized_not_concatenated(fname):
    text = (CYPHER_DIR / fname).read_text(encoding="utf-8")
    code = "\n".join(ln for ln in text.splitlines() if not ln.strip().startswith("//"))
    # No Python-style string building leaked into a query file.
    assert "+" not in code or "co_occurs" in fname  # (no concat; '+' never appears anyway)
    assert '".format' not in code and "f'" not in code and 'f"' not in code
    # Anything that isn't a comment either is DDL/keywords or uses $params / __HOP__.
    if "queryNodes" in code or "UNWIND" in code:
        assert "$" in code


def test_rrf_rewards_agreement():
    # A chunk ranked high in BOTH lists should outrank one ranked in only one.
    scores = _rrf([["a", "b", "c"], ["a", "x", "y"]], k=60)
    assert scores["a"] > scores["b"]
    assert scores["a"] > scores["x"]


def test_hop_bound_validation(monkeypatch):
    from graph_rag.neo4j_store import Neo4jStore

    gs = GraphSettings(NEO4J_PASSWORD="x", GRAPH_HOP_LIMIT=99)
    store = Neo4jStore(gs)
    # Guard raises BEFORE any driver/session is touched.
    with pytest.raises(ValueError):
        store.graph_expand(["seed"], limit=10)


def test_vector_index_name_guard(monkeypatch):
    from graph_rag.neo4j_store import Neo4jStore

    gs = GraphSettings(NEO4J_PASSWORD="x", NEO4J_VECTOR_INDEX="bad name; DROP")
    store = Neo4jStore(gs)
    # Even though run() would be needed, the name guard fires first.
    with pytest.raises(ValueError):
        store.ensure_vector_index(1024)


def test_config_redaction_hides_password():
    snap = GraphSettings(NEO4J_PASSWORD="s3cr3t").redacted_snapshot()
    assert "s3cr3t" not in str(snap)
    assert snap["neo4j_password_set"] is True
