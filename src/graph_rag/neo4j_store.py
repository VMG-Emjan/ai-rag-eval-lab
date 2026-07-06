"""Neo4j driver wrapper: parametrized Cypher only.

Loads the canonical .cypher files from graph_rag/cypher/ so the queries shown in
the repo are the queries actually executed (no drift). The ONLY value ever
injected into query text is the vector-index dimension and the graph hop bound —
both validated int()s, never user input. Every corpus/query value travels as a
bound parameter.
"""
from __future__ import annotations

import time
from pathlib import Path

from .config import GraphSettings, get_graph_settings

_CYPHER_DIR = Path(__file__).parent / "cypher"


def _load(name: str) -> str:
    return (_CYPHER_DIR / name).read_text(encoding="utf-8")


class Neo4jStore:
    def __init__(self, settings: GraphSettings | None = None) -> None:
        self.s = settings or get_graph_settings()
        self._driver = None

    @property
    def driver(self):
        if self._driver is None:
            from neo4j import GraphDatabase

            self._driver = GraphDatabase.driver(
                self.s.NEO4J_URI, auth=(self.s.NEO4J_USER, self.s.NEO4J_PASSWORD)
            )
        return self._driver

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def __enter__(self) -> Neo4jStore:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- low level ----
    def run(self, query: str, **params) -> list[dict]:
        with self.driver.session(database=self.s.NEO4J_DATABASE) as sess:
            return [r.data() for r in sess.run(query, **params)]

    def verify_connectivity(self) -> None:
        self.driver.verify_connectivity()

    # ---- schema ----
    def ensure_constraints(self) -> None:
        text = _load("constraints.cypher")
        # Strip // comment lines FIRST so a ';' inside a comment can't split a
        # statement, then split the remaining DDL on ';'.
        code = "\n".join(ln for ln in text.splitlines() if not ln.strip().startswith("//"))
        for stmt in code.split(";"):
            stmt = stmt.strip()
            if stmt:
                self.run(stmt)

    def ensure_vector_index(self, dim: int) -> None:
        # dim comes from Embedder.dim (an int); cast + validate before formatting.
        dim = int(dim)
        if dim <= 0 or dim > 8192:
            raise ValueError(f"refusing to build vector index with dim={dim}")
        index = self.s.NEO4J_VECTOR_INDEX
        if not index.replace("_", "").isalnum():
            raise ValueError(f"unsafe index name: {index!r}")
        self.run(
            f"CREATE VECTOR INDEX {index} IF NOT EXISTS "
            "FOR (c:Chunk) ON c.embedding "
            "OPTIONS { indexConfig: { "
            f"`vector.dimensions`: {dim}, "
            "`vector.similarity_function`: 'cosine' } }"
        )

    def chunk_vector_index(self) -> tuple[str, int] | None:
        """Return (name, dimensions) of the existing vector index on (:Chunk).embedding,
        or None. Neo4j allows only ONE index per (label, property), so callers that
        need to query must reuse whatever already exists."""
        rows = self.run(
            "SHOW VECTOR INDEXES YIELD name, labelsOrTypes, properties, options "
            "WHERE labelsOrTypes = ['Chunk'] AND properties = ['embedding'] "
            "RETURN name, options"
        )
        if not rows:
            return None
        dim = int(rows[0]["options"]["indexConfig"]["vector.dimensions"])
        return rows[0]["name"], dim

    def wait_index_online(self, timeout_s: float = 60.0) -> str:
        """Block until the vector index is ONLINE. Never eval a POPULATING index."""
        index = self.s.NEO4J_VECTOR_INDEX
        deadline = time.time() + timeout_s
        state = "UNKNOWN"
        while time.time() < deadline:
            rows = self.run(
                "SHOW VECTOR INDEXES YIELD name, state WHERE name = $name RETURN state",
                name=index,
            )
            if rows:
                state = rows[0]["state"]
                if state == "ONLINE":
                    return state
            time.sleep(1.0)
        raise TimeoutError(f"vector index {index!r} not ONLINE (last state={state})")

    # ---- upserts (batched, parametrized) ----
    def upsert_documents(self, rows: list[dict]) -> None:
        if rows:
            self.run(_load("upsert_documents.cypher"), rows=rows)

    def upsert_chunks(self, rows: list[dict], batch: int = 200) -> None:
        q = _load("upsert_chunks.cypher")
        for i in range(0, len(rows), batch):
            self.run(q, rows=rows[i : i + batch])

    def upsert_entities(self, rows: list[dict], batch: int = 500) -> None:
        q = _load("upsert_entities.cypher")
        for i in range(0, len(rows), batch):
            self.run(q, rows=rows[i : i + batch])

    def upsert_mentions(self, rows: list[dict], batch: int = 1000) -> None:
        q = _load("upsert_mentions.cypher")
        for i in range(0, len(rows), batch):
            self.run(q, rows=rows[i : i + batch])

    def upsert_relations(self, rows: list[dict], batch: int = 1000) -> None:
        q = _load("upsert_relations.cypher")
        for i in range(0, len(rows), batch):
            self.run(q, rows=rows[i : i + batch])

    # ---- stale sync ----
    def all_chunk_ids(self) -> set[str]:
        return {r["id"] for r in self.run("MATCH (c:Chunk) RETURN c.id AS id")}

    def delete_chunks(self, ids: list[str]) -> int:
        if not ids:
            return 0
        self.run("UNWIND $ids AS id MATCH (c:Chunk {id: id}) DETACH DELETE c", ids=ids)
        return len(ids)

    def prune_orphans(self) -> dict:
        """Delete Entities with no MENTIONS and Documents with no chunks."""
        e = self.run(
            "MATCH (e:Entity) WHERE NOT (e)<-[:MENTIONS]-() DETACH DELETE e RETURN count(e) AS n"
        )
        d = self.run(
            "MATCH (d:Document) WHERE NOT (d)-[:HAS_CHUNK]->() DETACH DELETE d RETURN count(d) AS n"
        )
        return {"entities_pruned": e[0]["n"] if e else 0,
                "documents_pruned": d[0]["n"] if d else 0}

    def counts(self) -> dict:
        rows = self.run(
            "MATCH (d:Document) WITH count(d) AS docs "
            "MATCH (c:Chunk) WITH docs, count(c) AS chunks "
            "OPTIONAL MATCH (e:Entity) WITH docs, chunks, count(e) AS entities "
            "OPTIONAL MATCH ()-[r:RELATES_TO]->() RETURN docs, chunks, entities, count(r) AS relationships"
        )
        return rows[0] if rows else {"docs": 0, "chunks": 0, "entities": 0, "relationships": 0}

    def node_relationship_totals(self) -> tuple[int, int]:
        n = self.run("MATCH (n) RETURN count(n) AS n")[0]["n"]
        r = self.run("MATCH ()-[r]->() RETURN count(r) AS r")[0]["r"]
        return n, r

    # ---- retrieval ----
    def vector_search(self, query_embedding: list[float], top_k: int) -> list[dict]:
        return self.run(
            _load("vector_search.cypher"),
            index_name=self.s.NEO4J_VECTOR_INDEX,
            top_k=int(top_k),
            query_embedding=query_embedding,
        )

    # Discriminative entity types used as expansion bridges (date/tag excluded
    # to avoid generic-entity fan-out noise).
    LINK_TYPES = ["tech", "agent"]

    def graph_expand(self, seed_ids: list[str], limit: int) -> list[dict]:
        hop = int(self.s.GRAPH_HOP_LIMIT)
        if hop < 0 or hop > 5:
            raise ValueError(f"hop limit out of range: {hop}")
        query = _load("graph_expand.cypher").replace("__HOP__", str(hop))
        return self.run(query, seed_ids=seed_ids, limit=int(limit),
                        link_types=self.LINK_TYPES)
