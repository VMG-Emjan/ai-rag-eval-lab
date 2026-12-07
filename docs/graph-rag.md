# Graph-RAG

[← Back to README](../README.md)

## Graph-RAG (Neo4j + Cypher)

A **knowledge-graph** retrieval layer (`src/graph_rag/`) runs alongside the Qdrant
vector baseline, to close the *"Neo4j / KG-native graph-RAG retrieval (Cypher,
Neo4j GenAI)"* skill gap. It builds a KG from the same corpus, does **vector-seeded
graph expansion** over it, and compares three retrievers on a **multi-hop** golden
set — with machine-produced evidence.

```
Markdown corpus
      │  (rag_eval.loader — same chunks, same ids as Qdrant)
      ▼
Document ──HAS_CHUNK──▶ Chunk ──MENTIONS──▶ Entity
                          │                    │
                          │ Neo4j vector       └─RELATES_TO {kind}─▶ Entity
                          │ index (BGE-M3)
                          ▼
                Neo4j vector seeds
                          │
                          ▼   Cypher  (:Chunk)-[:MENTIONS]->(:Entity)
                Cypher 0..H hop        -[:RELATES_TO*0..H]->(:Entity)<-[:MENTIONS]-(:Chunk)
                expansion
                          │
Qdrant pure-vector ───────┼──────▶ RRF fusion ──▶ local reranker ──▶ eval + proof
```

**Three comparable modes** (identical embedder, reranker, top-k, seed, corpus):

| Mode | Definition |
|------|------------|
| `pure-vector` | the existing Qdrant baseline (BGE-M3 → Qdrant → BGE reranker) |
| `graph` | **Neo4j vector-seeded graph expansion** (not pure symbolic search) |
| `hybrid` | Qdrant vector + Neo4j graph fused with Reciprocal Rank Fusion, then reranked |

**Run it** (needs Docker: Qdrant server profile + Neo4j):

```powershell
docker compose up -d --wait
.\.venv\Scripts\python.exe -m graph_rag.ingest --sync
.\.venv\Scripts\python.exe -m graph_rag.evaluate `
  --golden data\golden\graph_multihop.jsonl --modes pure-vector graph hybrid
```

Each run writes `artifacts/graphrag_<run-id>/`: `graph-comparison.{json,md}`,
`graph-paths.json`, `proof-manifest.json`. The Markdown table is generated
**from the JSON**, never hand-edited.

**Measured result (this corpus — real numbers, `artifacts/graphrag_2026-07-06_184735/`):**

| Mode | Hit@5 | Recall@5 | MRR@10 | p95 latency |
|------|------:|---------:|-------:|------------:|
| pure-vector | 1.000 | 0.938 | 0.938 | 34 058 ms |
| graph | 1.000 | 0.875 | 0.812 | **418 ms** |
| hybrid | 1.000 | **1.000** | 0.938 | 72 312 ms |

Honest reading, not spin:

- **Hybrid recovers a doc pure-vector misses.** On `gh-04`, pure-vector recall@5 =
  0.5 (found 1 of 2 relevant docs); **hybrid = 1.0** — graph expansion bridged the
  second doc via a shared `` `rejectcandidate` `` entity across two journal entries.
  Aggregate recall@5 rises 0.938 → **1.000**. That is the multi-hop KG payoff.
- **Graph mode is ~80× cheaper** (p95 418 ms vs 34 s) at equal hit-rate, because it
  skips the CPU cross-encoder rerank over 20 candidates.
- **The strict per-question holdout win gate is NOT met** (`win_check.passed = false`).
  On this small (55-doc) corpus BGE-M3 already puts both relevant docs in the top-5
  for every holdout question (pure-vector holdout recall@5 = 1.000), so there is no
  headroom for graph to *strictly beat* it there. This is reported, not hidden or
  edited away.
- Diagnosis applied (per the handoff): early runs bridged through generic `date`/`tag`
  entities (noise fan-out); expansion now bridges only through discriminative
  `tech`/`agent` entities (`$link_types`), which is what makes the `gh-04` recovery work.

**Honesty for this layer:**

- `graph` mode is **Neo4j vector-seeded graph expansion**, stated as such — not
  a claim of pure symbolic KG search.
- Embeddings are produced **locally with BGE-M3**. The `neo4j-genai` plugin is
  **installed/enabled** so its functions are visible, but the `$0` run makes **no
  external GenAI provider call** — the README never says "GenAI embedding executed".
- Answer faithfulness is **BLOCKED** in the `$0` run (no local judge); acceptance
  rests on deterministic retrieval metrics only. BLOCKED is never scored as pass.
- `neo4j:5.26.27-community` is pinned (not the rolling `:5-community`) for a
  reproducible proof.
- All Cypher is **parametrized**; user/query values are never concatenated into
  query text (the only injected values are a validated index dimension and hop
  bound). See `src/graph_rag/cypher/*.cypher`.
- The multi-hop golden set (`data/golden/graph_multihop.jsonl`, 8 questions, 4
  development + 4 frozen holdout) is corpus-grounded but a **DRAFT — not
  human-approved**; its SHA-256 is snapshotted in `graph_multihop.sha256`.

**Keywords:** Neo4j · Cypher · knowledge graph · GraphRAG · graph-RAG ·
vector index · multi-hop retrieval · neo4j-genai · KG-native retrieval.

[← Back to README](../README.md)
