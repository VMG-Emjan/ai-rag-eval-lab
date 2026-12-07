# Architecture

[← Back to README](../README.md)

## Overview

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

## Known limits

- Corpus is small: `knowledge/*.md` are empty templates; real content lives in
  `journal/entries/*.md` (~49 entries). Golden set is journal-weighted, and the
  BRAND.md abstain case tests that empty templates yield abstain.
- CPU cross-encoder reranking may exceed the 1 s p95 target; retrieval-only p95
  is the gated metric and rerank-inclusive p95 is reported separately.
- Docker daemon was **not running** at build time → the `server` profile (A-path)
  is blocked until Docker Desktop is started.

[← Back to README](../README.md)
