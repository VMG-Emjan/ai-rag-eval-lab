# rag-eval-lab

> 🇹🇷 **Türkçe sürüm:** Bu projenin Türkçe belgeli hâli [Releases → Türkçe sürüm](https://github.com/VMG-Emjan/ai-rag-eval-lab/releases/tag/turkce) altında. *(A Turkish-language edition is available under Releases.)*

Runnable, **measured** RAG + evaluation + observability proof over the agent
workspace corpus. This exists to close the "RAG + eval + observability" skill
gap recorded in `is-bulma-agent/MEMORY.md` with an A-grade portfolio artifact —
not documentation, but code that runs and produces numbers.

## Architecture

```
corpus (allowlist)                  RAG pipeline                     evidence
─────────────────                   ──────────────                   ────────
knowledge/*.md          loader ─▶ embed(bge-m3) ─▶ Qdrant           artifacts/<run-id>/
journal/entries/*.md    (heading-  ▲                 │               ├─ eval-results.json
                         aware,     │            retrieve top-20     ├─ eval-report.md
                         secret-    │                 │               ├─ latency-cost.csv
                         reject)    │            rerank ─▶ top-10     ├─ config-snapshot.json
                                    │                 │               ├─ trace-ids.json
                                    │            context top-5       └─ test-output.txt
                                    │                 │
                                    │            generate│abstain ─▶ citations
                                    │                 │
                                    └── Langfuse spans (retrieval + generation)
                                        └─ fallback: local JSON telemetry
```

**Two profiles.** `local` = embedded persistent Qdrant (no Docker, for smoke/CI).
`server` = Docker Qdrant (production-shaped). See `scripts/qdrant-server.ps1`.

**Absence-safe by design.** No generation LLM → pipeline abstains (never
fabricates). No evaluator → Ragas metrics report **BLOCKED** (never 0). No
Langfuse → structured JSON telemetry. No Docker daemon → server profile is
reported as blocked, never faked.

## Models (verified against model cards)

| Role | Model | License | TR/EN | CPU |
|------|-------|---------|-------|-----|
| Embedding | `BAAI/bge-m3` | MIT | 100+ langs incl. Turkish | yes |
| Reranker | `BAAI/bge-reranker-v2-m3` | Apache-2.0 | multilingual | yes (`use_fp16=False`) |

Generation + evaluator LLMs are provider-configurable (`none` / `anthropic` /
`openai`) via `.env`. Default is `none` → abstain / BLOCKED.

## Setup

```powershell
cd ai-rag-eval-lab
.\scripts\setup.ps1        # venv + pip install -e .[dev] + .env from example
```

First run downloads the two HF models (~4.6 GB) — needs internet.

## Commands

```powershell
.\scripts\smoke.ps1        # ingest corpus (local Qdrant) + sample queries + idempotency check
.\scripts\eval.ps1         # golden-set eval + pytest -> artifacts/<run-id>/
.\scripts\qdrant-server.ps1  # (A-path) start Docker Qdrant; blocks if daemon down
py -m pytest -q            # unit tests (no model download needed)
uvicorn rag_eval.api:app   # FastAPI: /health /ingest /query
```

## Golden set

`data/golden/golden_set.jsonl` — 28 questions over the real corpus:
12 direct-fact, 5 multi-document, 5 metadata-filter, 6 unanswerable/abstain.
Fields: `id, question, reference_answer, relevant_source_paths, category,
must_abstain`. **This set is a DRAFT — it is not human-approved. A-grade
evidence requires human review of the golden set.**

## Metrics & acceptance targets

Always computed (deterministic, no LLM): Recall@5, MRR@10, nDCG@10, citation
accuracy, abstention accuracy, retrieval p50/p95 (retrieval-only **and**
rerank-inclusive). Baseline retrieval and reranked retrieval are compared
side-by-side; failing metrics are shown, not hidden.

Ragas (LLM-judged, BLOCKED without evaluator): faithfulness, answer relevancy,
answer correctness, context precision, context recall.

| Target | Value |
|--------|-------|
| Golden set | ≥ 25 |
| Recall@5 | ≥ 0.80 |
| MRR@10 | ≥ 0.70 |
| Citation accuracy | ≥ 0.90 |
| Abstention accuracy | ≥ 0.80 |
| Faithfulness | ≥ 0.85 |
| Answer relevancy | ≥ 0.75 |
| Reranked MRR@10 | not worse than baseline |
| Retrieval p95 (warm, retrieval-only) | ≤ 1 s |
| trace_id coverage (live) | 100% |
| token/cost fill (if provider gives usage) | ≥ 95% |

Targets are set here, **before** seeing results. Changing a target is a PLAN
decision, not a post-hoc edit.

## Evidence levels

- **C** — design/docs only.
- **B** — code + tests + local smoke run; live Langfuse/evaluator absent. ← this repo targets B out of the box.
- **A** — Docker Qdrant server profile ran, golden set human-approved, full eval
  passed, tests green, real Langfuse trace IDs, measured latency/cost. This repo
  does **not** self-declare A; a human / the is-bulma-agent CAPABILITY_AUDIT assigns it.

## Known limits

- Corpus is small: `knowledge/*.md` are empty templates; real content lives in
  `journal/entries/*.md` (~49 entries). Golden set is journal-weighted, and the
  BRAND.md abstain case tests that empty templates yield abstain.
- CPU cross-encoder reranking may exceed the 1 s p95 target; retrieval-only p95
  is the gated metric and rerank-inclusive p95 is reported separately.
- Docker daemon was **not running** at build time → the `server` profile (A-path)
  is blocked until Docker Desktop is started.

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

## Security / privacy

- Only the two allowlisted globs are indexed. `.env`, `.mcp.json`, settings,
  credentials and every other file are refused at the loader.
- Document text is treated as data; embedded instructions are ignored.
- `.env` is gitignored; only `.env.example` (no real secrets) is committed.
- Config snapshots serialize secrets as booleans only — never values.
- Sending corpus content to Langfuse cloud requires explicit human approval;
  trace payloads are redacted by default (`RAG_TRACE_REDACT=true`).
