"""Neo4j-backed integration tests. Marked `integration` — the unit CI job skips
them; the Neo4j CI job (and a local `docker compose up -d --wait neo4j`) runs them.

Uses test-only node ids and synthetic embeddings, so the real corpus graph is
never touched and no BGE-M3 download is needed. Everything created here is cleaned
up in teardown.

Neo4j allows only ONE vector index per (label, property), so we REUSE whatever
index already exists on (:Chunk).embedding (created by a prior ingest, or by us on
a fresh DB) and size our synthetic embeddings to that index's dimension. The test
query embedding EXACTLY matches a test chunk's vector (cosine ~1.0), so that chunk
tops the results even when real corpus chunks share the index.
"""
from __future__ import annotations

import uuid

import pytest

pytestmark = pytest.mark.integration

FALLBACK_DIM = 8
FALLBACK_INDEX = "chunk_embeddings"


def _settings():
    from graph_rag.config import GraphSettings

    return GraphSettings()


@pytest.fixture()
def ctx():
    from graph_rag.neo4j_store import Neo4jStore

    s = _settings()
    if not s.NEO4J_PASSWORD:
        pytest.skip("NEO4J_PASSWORD not set")
    st = Neo4jStore(s)
    try:
        st.verify_connectivity()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Neo4j unreachable: {exc}")

    st.ensure_constraints()
    existing = st.chunk_vector_index()
    if existing is None:  # fresh DB (e.g. CI): create the index ourselves
        st.s.NEO4J_VECTOR_INDEX = FALLBACK_INDEX
        st.ensure_vector_index(FALLBACK_DIM)
        st.wait_index_online(timeout_s=30)
        index_name, dim = FALLBACK_INDEX, FALLBACK_DIM
    else:
        index_name, dim = existing
        st.s.NEO4J_VECTOR_INDEX = index_name

    run = uuid.uuid4().hex[:8]
    c1, c2, ent = f"test-{run}-c1", f"test-{run}-c2", f"test-{run}-ent"
    path = f"test/{run}.md"

    def emb(seed: float) -> list[float]:
        v = [seed] + [0.0] * (dim - 1)
        return v

    yield st, c1, c2, ent, path, dim, emb
    st.run("UNWIND $ids AS id MATCH (c:Chunk {id: id}) DETACH DELETE c", ids=[c1, c2])
    st.run("MATCH (e:Entity {id: $id}) DETACH DELETE e", id=ent)
    st.run("MATCH (d:Document {path: $p}) DETACH DELETE d", p=path)
    st.close()


def _seed(st, c1, c2, ent, path, dim, emb):
    st.upsert_documents([{"path": path, "document_type": "test", "date": "2026-01-01",
                          "agent": "t", "content_hash": "h"}])
    # c1 embedding == the query we will use (cosine 1.0 -> always top-1);
    # c2 orthogonal but SHARES entity `ent` so graph expansion reaches it.
    e1 = emb(1.0)
    e2 = [0.0, 1.0] + [0.0] * (dim - 2)
    st.upsert_chunks([
        {"id": c1, "source_path": path, "heading": "A", "chunk_index": 0,
         "content": "alpha shares entity", "content_hash": "a", "embedding": e1},
        {"id": c2, "source_path": path, "heading": "B", "chunk_index": 1,
         "content": "beta shares entity", "content_hash": "b", "embedding": e2},
    ])
    st.upsert_entities([{"id": ent, "canonical_name": "shared", "name": "shared", "type": "tech"}])
    st.upsert_mentions([{"chunk_id": c1, "entity_id": ent}, {"chunk_id": c2, "entity_id": ent}])


def test_vector_index_online(ctx):
    st, *_ = ctx
    assert st.wait_index_online(timeout_s=30) == "ONLINE"


def test_ingest_idempotent_counts(ctx):
    st, c1, c2, ent, path, dim, emb = ctx
    _seed(st, c1, c2, ent, path, dim, emb)
    n1, r1 = st.node_relationship_totals()
    _seed(st, c1, c2, ent, path, dim, emb)  # second run, same ids
    n2, r2 = st.node_relationship_totals()
    assert (n2, r2) == (n1, r1), "second ingest must not change node/rel totals"


def test_vector_search_returns_source_and_content(ctx):
    st, c1, c2, ent, path, dim, emb = ctx
    _seed(st, c1, c2, ent, path, dim, emb)
    rows = st.vector_search(emb(1.0), top_k=3)
    top = rows[0]
    assert top["id"] == c1  # exact-match cosine 1.0 beats any corpus chunk
    assert top["source_path"] == path and top["content"]


def test_graph_expand_reaches_shared_entity_chunk_with_path(ctx):
    st, c1, c2, ent, path, dim, emb = ctx
    _seed(st, c1, c2, ent, path, dim, emb)
    reached = {r["id"]: r for r in st.graph_expand([c1], limit=10)}
    assert c2 in reached, "0-hop shared-entity expansion should reach c2 from c1"
    assert reached[c2]["path_entities"], "expansion must return the graph path (provenance)"


def test_malicious_id_param_does_not_delete_or_inject(ctx):
    st, c1, c2, ent, path, dim, emb = ctx
    _seed(st, c1, c2, ent, path, dim, emb)
    before, _ = st.node_relationship_totals()
    evil = "x') DETACH DELETE (c) //"
    rows = st.vector_search(emb(1.0), top_k=2)
    st.graph_expand([evil], limit=5)  # hostile string is data, never Cypher
    after, _ = st.node_relationship_totals()
    assert after == before
    assert rows
