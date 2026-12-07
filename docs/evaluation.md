# Evaluation

[← Back to README](../README.md)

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

[← Back to README](../README.md)
