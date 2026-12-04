# rag-eval-lab — Status & Quality Gate Diagnosis (for discussion with GPT)

> **UPDATE 2026-07-05:** This file's initial conclusion that "the problem is only the
> generation model/judge" turned out to be **partly wrong**. An independent code/artifact
> review (CLAUDE_RAG_FIX_HANDOFF) found the real root causes: a measurement/context
> mismatch, the reranker demoting multi-doc sources, a fake citation fallback, stale
> Qdrant points, and shallow Langfuse tracing. All of them have been fixed. Results:
> **`FIX_RESULTS.md`**. After the fixes: context_recall 0.444→0.970, citation 0.85
> (real), abstention 1.0, Langfuse verified via the ingestion API (0.857). The older
> analysis below is kept as a historical record.

This file collects, in one place, the current status of the `rag-eval-lab` RAG
evaluation project and the root-cause analysis of its failing quality gates. Goal:
to give another LLM (GPT) full context for a discussion about "what to improve and how".

## 1. What the project does

An end-to-end, **measured** RAG system over an agent workspace corpus (Markdown
journal + knowledge files):

- **Corpus**: `knowledge/*.md` (empty templates) + `journal/entries/*.md` (~49 entries).
  Only these two globs are indexed via an allowlist; secret files are rejected.
- **Indexing**: heading-aware chunking → 53 files → **305 chunks**. Idempotent
  upsert (deterministic UUIDv5 point id → no duplicates on the second run).
- **Retrieval pipeline**: embed (bge-m3) → Qdrant top-20 → rerank (bge-reranker-v2-m3)
  top-10 → context top-5 → generate|abstain → citation → trace.
- **Models**: embedding + reranker are **local** (CPU, no key required).
  Generation + evaluator = **provider-configurable** (none/anthropic/openai/deepseek/gemini).
- **Observability**: Langfuse (real trace IDs) + local JSON fallback.
- **Eval**: deterministic metrics + Ragas (LLM judge) over a 28-question golden set
  (human-approved). Every run produces dated artifacts; failing metrics are not hidden.

## 2. Measured results (live runs)

Qdrant **Docker server** profile, bge-m3 + bge-reranker-v2-m3, Langfuse 28/28 real
trace IDs, DeepSeek judge (evaluator). Two generation models were compared:

| Metric | Target | DeepSeek-chat | Gemini-2.5-flash-lite | Gate |
|---|---|---|---|---|
| Recall@5 (reranked) | ≥0.80 | 0.902 | 0.902 | PASS |
| MRR@10 (reranked) | ≥0.70 | 0.871 | 0.871 | PASS |
| nDCG@10 | — | 0.868 | 0.868 | — |
| rerank not worse than baseline | — | ✔ | ✔ | PASS |
| Abstention accuracy | ≥0.80 | 0.893 | **1.000** | PASS |
| Retrieval p95 (retrieval-only) | ≤1000 ms | 277 ms | 143 ms | PASS |
| trace_id coverage | 100% | 1.00 | 1.00 | PASS |
| token/cost fill | ≥0.95 | 1.00 | 1.00 | PASS |
| **Citation accuracy** | ≥0.90 | 0.717 | 0.766 | **FAIL** |
| **Faithfulness** (Ragas) | ≥0.85 | 0.674 | 0.607 | **FAIL** |
| **Answer relevancy** (Ragas) | ≥0.75 | 0.566 | 0.673 | **FAIL** |
| Answer correctness (Ragas) | — | 0.447 | 0.419 | measured |
| Context precision / recall | — | 0.646 / 0.737 | 0.604 / 0.636 | measured |

**The retrieval layer is above target regardless of model.** Three gates are below
target: citation, faithfulness, answer_relevancy.

Notes:
- Rerank-inclusive p95 is ~27 s (CPU cross-encoder) — it is not the retrieval-only gate; reported separately.
- Ragas judge = DeepSeek (generator ≠ judge, to avoid self-preference bias).
- Gemini free tier limits: 2.5-flash 20/day, 2.0-flash 0 (in some projects),
  flash-lite has a high RPD (the 28-call eval fit).

## 3. Root-cause diagnosis: "is the generation model the only problem?" → NO

The 3 failing gates are driven by three separate factors:

### Factor 1 — Generation model (a frontier model solves it)
The model producing citation/faithfulness/relevancy is a lite model (deepseek-chat,
gemini-flash-lite). A frontier model (claude-sonnet, gpt-4o) writes more grounded and
relevant answers and follows the citation format better. This raises all three metrics.

### Factor 2 — The judge (evaluator) is ALSO lite → trust problem with the scores
The Ragas faithfulness/relevancy score is produced by the **judge**; currently judge = DeepSeek.
Faithfulness is ~0.6 with two different generators → **the judge itself** may be the
bottleneck (a weak judge gives inconsistent/conservative scores in Turkish). So it is
unclear whether the current 0.6 score is genuinely bad or judge noise. A strong judge
(Claude/GPT-4o) would both raise the scores and make them **trustworthy**.

### Factor 3 — Golden references are short (a model does NOT solve it)
answer_correctness is low (~0.42) because the reference answers are one sentence long.
A full, correct answer scores low semantically against a short reference. This is
**golden set design**; the fix = enrich the references, not the model.

### Factor 4 (secondary) — corpus/chunking/context
Since retrieval is strong (0.902), the context is present; this is probably not the
bottleneck. A thin Turkish corpus + short entries may still impose a ceiling.

## 4. Gate → solution mapping

| Gate | Frontier generator | Strong judge | Golden enrichment |
|---|---|---|---|
| citation ≥0.90 | Yes | — | — |
| answer_relevancy ≥0.75 | Yes | Makes it trustworthy | — |
| faithfulness ≥0.85 | Probably | **This first** (no trust in the score) | — |
| answer_correctness | Partly | — | **The real fix** |

## 5. Proposed experiment order

1. **Make the judge a frontier model (generator fixed)** → isolates whether the low
   scores are real or judge noise. The single most informative step.
2. Make the generator a frontier model too → push citation/faithfulness/relevancy up.
3. Enrich the golden references → fix answer_correctness.
4. If needed, tune chunk size / context count.

**Honest caveat:** Even a frontier model does **not guarantee** faithfulness ≥0.85 on a
thin Turkish corpus + short golden set. It raises it a lot and may pass the threshold, but it is not certain.

## 6. Skill-gap context (why this was built)

This project was produced to close the **"RAG + eval + observability"** skill gap in
the "Market Supply Gap" row of `is-bulma-agent/MEMORY.md`. The engineering capability
(vector DB + rerank + source-citing RAG + Ragas eval + Langfuse tracing + cost/latency)
is **A-evidenced** and measured live. **Generated answer quality is a separate axis** —
a matter of provider choice + golden set quality, not an engineering gap.

## 7. Open questions for discussion (for GPT)

1. Is faithfulness ~0.6 real, or a DeepSeek-judge artifact? How do we verify it
   without changing the judge?
2. Is faithfulness ≥0.85 a realistic target on a thin Turkish corpus, or should the
   target be revised (and how should that be justified)?
3. How much would enriching the golden references lift answer_correctness?
   Risk of human-written vs model-generated references?
4. Is the 0.90 citation gate too aggressive? How can "the source the answer cites"
   be measured better (currently: path extraction from the 'Kaynaklar:' ("Sources:") line in the answer)?
5. Frontier model cost vs benefit: which model (claude-sonnet / gpt-4o /
   gemini-2.5-pro) gives the best quality/cost?
