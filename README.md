<div align="center">

<img src="docs/assets/logo.svg" alt="rag-eval-lab logo" width="120">

# rag-eval-lab

**A RAG pipeline that proves its quality with numbers, not claims.**

Retrieval, reranking, cited answers, evaluation and tracing over a real Markdown corpus.<br />
Every run writes its metrics to disk, failing gates included, and missing parts are reported as blocked instead of faked.

[![CI](https://img.shields.io/github/actions/workflow/status/VMG-Emjan/ai-rag-eval-lab/ci.yml?branch=master&style=flat-square&label=CI)](https://github.com/VMG-Emjan/ai-rag-eval-lab/actions/workflows/ci.yml)
[![Python 3.11–3.12](https://img.shields.io/badge/Python-3.11%E2%80%933.12-3776ab?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Qdrant 1.12](https://img.shields.io/badge/Qdrant-1.12.1-dc244c?style=flat-square)](docker-compose.yml)
[![Neo4j 5.26](https://img.shields.io/badge/Neo4j-5.26-4581c3?style=flat-square&logo=neo4j&logoColor=white)](docker-compose.yml)
[![Tests](https://img.shields.io/badge/tests-58%20passing-2ea44f?style=flat-square)](tests)
[![Golden set](https://img.shields.io/badge/golden%20set-28%20%2B%208%20questions-f4c430?style=flat-square)](data/golden)

<sub>**English** · [Türkçe sürüm (Releases)](https://github.com/VMG-Emjan/ai-rag-eval-lab/releases/tag/turkce)</sub>

<a href="#get-started"><img alt="Get started" src="https://img.shields.io/badge/Get%20started-4493F8?style=for-the-badge" height="40"></a> <a href="docs/evaluation.md"><img alt="Evaluation" src="https://img.shields.io/badge/Evaluation-24292f?style=for-the-badge" height="40"></a> <a href="docs/graph-rag.md"><img alt="Graph-RAG" src="https://img.shields.io/badge/Graph--RAG-24292f?style=for-the-badge" height="40"></a>

<br />

<img src="docs/assets/hero.svg" alt="A Markdown corpus is chunked, embedded with BGE-M3 and retrieved from Qdrant plus Neo4j graph expansion, reranked, answered with citations or abstained, then evaluated and traced. Outputs: per-run evidence artifacts, abstain instead of guessing, BLOCKED instead of a zero score." width="1000" />

<sub>One question in, a cited answer or an honest abstain out, and a measurement for every step.</sub>

<img src="docs/assets/readme/screen-api-docs.jpg" alt="The FastAPI Swagger page of rag-eval-lab 0.1.0 with the endpoints GET /health, POST /ingest and POST /query." width="1000" />

<sub>Real screen: the API's own <code>/docs</code> page from <code>uvicorn rag_eval.api:app</code> running locally (no Qdrant, no LLM; nothing was called).</sub>

</div>

## What rag-eval-lab does

Most RAG demos show an answer and stop there. rag-eval-lab runs a full retrieval pipeline over an agent
workspace corpus (Markdown journal and knowledge files) and measures it against a golden set: ranking
quality, the context the generator actually sees, citations, abstention, latency and cost. Every run writes
dated artifacts, and failing metrics are shown, not hidden.

It is **absence-safe by design**: with no generation LLM it abstains, with no evaluator the Ragas metrics
report BLOCKED, with no Langfuse it writes local JSON telemetry. [Architecture →](docs/architecture.md)

| Part | What it does |
|---|---|
| Loader | Indexes only two allowlisted globs, heading-aware chunks, refuses secret files |
| Retrieval | `BAAI/bge-m3` embeddings, Qdrant (embedded or Docker server), top-20 candidates |
| Reranker | `BAAI/bge-reranker-v2-m3` on CPU, diversified context |
| Generation | Provider-configurable (`none` / `anthropic` / `openai`); validated citations, abstain otherwise |
| Evaluation | Recall@5, MRR@10, nDCG@10, citation and abstention accuracy, p50/p95, plus Ragas when a judge is set |
| Graph-RAG | Neo4j knowledge graph with Cypher multi-hop expansion; pure-vector, graph and hybrid modes compared |
| Observability | Langfuse spans with real trace IDs, or local JSON telemetry |
| API | FastAPI: `/health`, `/ingest`, `/query` |

## Get started

You need Python 3.11 or 3.12 on Windows (the scripts are PowerShell). Docker is optional and only needed
for the server profile and Graph-RAG.

```powershell
git clone https://github.com/VMG-Emjan/ai-rag-eval-lab.git
cd ai-rag-eval-lab
.\scripts\setup.ps1        # venv + pip install -e .[dev] + .env from example
```

The first run downloads the two Hugging Face models (~4.6 GB). Then:

```powershell
py -m pytest -q            # unit tests (no model download needed)
.\scripts\smoke.ps1        # ingest corpus (local Qdrant) + sample queries + idempotency check
.\scripts\eval.ps1         # golden-set eval + pytest -> artifacts/<run-id>/
uvicorn rag_eval.api:app   # FastAPI: /health /ingest /query
```

Graph-RAG needs Docker (Qdrant server profile + Neo4j):

```powershell
docker compose up -d --wait
.\.venv\Scripts\python.exe -m graph_rag.ingest --sync
.\.venv\Scripts\python.exe -m graph_rag.evaluate `
  --golden data\golden\graph_multihop.jsonl --modes pure-vector graph hybrid
```

All commands and settings: [setup and commands](docs/setup.md).

## Showcases

### Does a knowledge graph beat pure vector search?

<img src="docs/assets/readme/graph-rag.svg" alt="Three retrieval modes on the 8-question multi-hop golden set: pure-vector recall@5 0.938, graph 0.875 at 418 ms p95, hybrid 1.000. Hybrid recovers a second relevant document on gh-04; the strict holdout win gate is not met." width="800" />

<img src="docs/assets/readme/screen-ci-run.jpg" alt="GitHub Actions run #6 of ci.yml on master: status Success, total 2m 14s, jobs unit and neo4j-integration both green." width="800" />

<sub>Real screen: the repository's GitHub Actions run #6, where the <code>neo4j-integration</code> job runs the graph tests against a real Neo4j container. The benchmark numbers above come from the dated artifacts, not from CI.</sub>

> *"Compare pure-vector, graph and hybrid retrieval on the multi-hop questions."*

Same embedder, reranker, top-k, seed and corpus in all three modes. Hybrid lifts recall@5 from 0.938 to
**1.000** by bridging a second document through a shared entity, and graph mode answers at a p95 of
418 ms because it skips the CPU cross-encoder. The strict holdout win gate is **not met** on this small
corpus, and that is reported as is. Data: `artifacts/graphrag_2026-07-06_184735/`.
[Full Graph-RAG write-up →](docs/graph-rag.md)

### Finding the real reason quality gates failed

<img src="docs/assets/readme/fixes.svg" alt="Before and after the root-cause fixes on 28 questions: context recall 0.444 to 0.970, multi-doc context recall 0.167 to 0.867, citation precision 0.717 (fake) to 0.850, abstention 0.893 to 1.000; citation, Langfuse ingestion and faithfulness still fail." width="800" />

<img src="docs/assets/readme/screen-pytest.jpg" alt="Terminal output of pytest -m not integration: 58 collected, 5 deselected, 53 passed, including 10 tests in tests/test_fixes.py." width="800" />

<sub>Real output of <code>pytest -m "not integration" -v</code> on this machine: 53 passed (the 10 in <code>tests/test_fixes.py</code> pin the root-cause fixes); the 5 integration tests need Neo4j and run in CI.</sub>

The first diagnosis blamed the generation model. A code and artifact review found other causes: eval
measured a different list than the generator saw, the reranker pushed multi-doc sources out of context, a
fallback invented citations, Qdrant kept stale points, and Ragas compared different sample sets. After the
fixes, context recall rose from 0.444 to **0.970**; three gates still fail and are reported as failing.
[DIAGNOSIS.md](DIAGNOSIS.md) · [FIX_RESULTS.md](FIX_RESULTS.md)

### An index that stays in sync with the corpus

<img src="docs/assets/readme/sync.svg" alt="Qdrant sync evidence: dry run finds 3 stale points of 310, apply deletes them leaving 307, a rerun deletes nothing." width="800" />

Point IDs are deterministic, so a second ingest adds no duplicates (`smoke.ps1` asserts it). When content
changes, a dry run lists stale points first, then the sync deletes them: 310 points became 307, and a rerun
changed nothing.

## How it works

```
corpus (allowlist) ─▶ loader ─▶ embed (bge-m3) ─▶ Qdrant top-20 ─▶ rerank ─▶ context ─▶ generate | abstain ─▶ citations
                                                       ▲                                      │
                               Neo4j graph expansion ──┘ (hybrid: RRF fusion)                 └─▶ Langfuse / JSON spans
                                                                                                    └─▶ artifacts/<run-id>/
```

Two profiles: `local` uses an embedded persistent Qdrant (no Docker, for smoke tests and CI), `server`
uses Docker Qdrant. Embeddings and reranking run locally on CPU; generation and the Ragas judge are set in
`.env`. [Architecture and models →](docs/architecture.md)

## Quality

- **58 tests**: 53 unit tests and 5 Neo4j integration tests, both run by [GitHub Actions](.github/workflows/ci.yml) on every push and pull request, with Ruff lint.
- **Acceptance targets set before results**: Recall@5 ≥ 0.80, MRR@10 ≥ 0.70, citation ≥ 0.90, faithfulness ≥ 0.85 and more. [Targets →](docs/evaluation.md#metrics--acceptance-targets)
- **Failing gates are published**: citation 0.850, Ragas faithfulness 0.552 and Langfuse ingestion 0.857 are below target in [FIX_RESULTS.md](FIX_RESULTS.md).
- **Pinned dependencies and images** (`pyproject.toml`, `neo4j:5.26.27-community`, `qdrant/qdrant:v1.12.1`) for reproducible runs.
- **All Cypher is parametrized**; a test checks every `.cypher` file. [Security and privacy →](docs/security.md)

## Known limitations

- The golden sets (28 questions, 8 multi-hop) are **drafts, not human-approved**.
- The corpus is small: `knowledge/*.md` are empty templates; real content is ~49 journal entries.
- CPU cross-encoder reranking is slow (rerank-inclusive p95 is reported separately from the gated retrieval-only p95).
- The corpus itself and the run artifacts are not in this repository (`artifacts/` is gitignored).

More in [architecture](docs/architecture.md#known-limits) and [evaluation](docs/evaluation.md#evidence-levels).

## Documentation

| Page | Contents |
|---|---|
| [Architecture](docs/architecture.md) | Overview, pipeline diagram, models and licenses, known limits |
| [Setup and commands](docs/setup.md) | Install, scripts, API, unit tests |
| [Evaluation](docs/evaluation.md) | Golden set, metrics, acceptance targets, evidence levels |
| [Graph-RAG](docs/graph-rag.md) | Neo4j knowledge graph, three retrieval modes, measured results |
| [Security and privacy](docs/security.md) | Allowlist, secrets handling, trace redaction |
| [DIAGNOSIS.md](DIAGNOSIS.md) · [FIX_RESULTS.md](FIX_RESULTS.md) | Quality gate diagnosis and root-cause fix results |
