# Root-Cause Fix Results (response to CLAUDE_RAG_FIX_HANDOFF)

Date: 2026-07-05 · Generator+judge: DeepSeek (`deepseek-chat`) · Qdrant: Docker server
· context=8 · Langfuse: live, verified via the ingestion API.

## 1. Root-cause summary

The handoff's main thesis was confirmed: **"retrieval is not the bottleneck, the problem
is only the model" was WRONG.** Once the instrumentation was fixed, the real root causes emerged:

- **Measurement/context mismatch**: eval measured retrieval over the file-deduplicated
  *candidate list*, while generation saw chunk-top5. The aggregate
  Recall@5=0.902 was hiding the multi_doc collapse (context_recall 0.167).
- **The reranker demotes the correct sources in multi-doc**: in md-02 the relevant
  docs were at rank 2 & 5 in retrieve-20, but rerank pushed them down to 8 & 6,
  dropping them out of context-top5 → context_recall 0.0.
- **Fake citation**: if the model did not write a source, the first context was
  automatically assigned as the citation (fabricating evidence).
- **Stale Qdrant**: old points were not deleted when content changed (310 vs 307).
- **Ragas used different sample sets**: the two models were measured on different
  questions → invalid comparison; NaNs were silently averaged.
- **Shallow Langfuse**: only trace IDs were produced; no output/usage/score;
  ingestion was not verified.

## 2. Changed files

- `src/rag_eval/vectorstore.py` — `all_point_ids()`, `delete()` (for stale sync)
- `src/rag_eval/ingest.py` — stale sync + dry-run + corpus fingerprint + sync report
- `src/rag_eval/generator.py` — S1..Sn source IDs + date/heading, strict prompt,
  citation parse + validation, **fake fallback removed**, 429 backoff
- `src/rag_eval/pipeline.py` — context diversification (unique sources first),
  real `context_paths`/`context_chunks` recording, validated citations
- `src/rag_eval/ragas_eval.py` — fixed sample universe (context vs answer groups),
  per-metric coverage/NaN, BLOCKED threshold
- `src/rag_eval/evaluate.py` — ranking vs context separation, category breakdown, failing
  IDs, citation sub-metrics, rich debug artifact, Langfuse ingestion verify
- `src/rag_eval/telemetry.py` — root trace io + observation io/usage + score +
  throttled ingestion verify + always dump_json
- `tests/test_fixes.py` (new), `tests/test_edge_cases.py` (signature updated),
  `data/golden/golden_set.jsonl` (df-09 acceptable source)

## 3. Backup

`_backup/2026-07-05_170204/` — all changed `src` + `tests` + README/DIAGNOSIS
(no git at the time, timestamped copy).

## 4. Test output

`pytest -q`: **35 passed** (24 previous + 11 new regression tests: diversify, citation
no-fabrication, invalid-id reject, Turkish round-trip, sync report, ragas coverage).

## 5. Qdrant synchronization evidence

```
DRY-RUN  expected=307 current=310 stale=3 missing=0  fp=db8c8bad53f1c17b
APPLY    points_after=307 stale_deleted=3 missing=0 sync_ok=True
RERUN    points_after=307 stale_deleted=0 missing=0 sync_ok=True
```

## 6. Pilot (df-09, md-01, md-02)

- **md-02 solved**: context_recall 0.0 → **1.0** (context 5→8; the sources demoted by
  rerank to rank 6/8 are now in the context).
- df-09: context_recall 1.0.
- md-01: 0.333 → 0.667 (one relevant doc, 2130, is outside retrieve-20 in embedding — rank 15;
  a real embedding-recall gap that widening the context does not solve).
- Langfuse ingestion (pilot): 3/3 verified.

## 7. Full eval (28 questions, with all fixes)

| Metric | Before (buggy) | Fixed | Target | Gate |
|---|---|---|---|---|
| Ranking Recall@5 | 0.902 | 0.902 | ≥0.80 | PASS |
| Ranking MRR@10 | 0.871 | 0.871 | ≥0.70 | PASS |
| **Context Recall (what it sees)** | 0.444 | **0.970** | ≥0.80 | PASS |
| multi_doc context recall | 0.167 | **0.867** | ≥0.70 | PASS |
| Citation source_precision | fake 0.717 | **0.850** | ≥0.90 | FAIL |
| Citation source_recall | — | 0.879 | — | — |
| Abstention | 0.893 | **1.000** | ≥0.80 | PASS |
| Retrieval p95 | 277 ms | 155 ms | ≤1000 | PASS |
| trace_id coverage (minted) | 1.0 | 1.0 | 100% | PASS |
| **Langfuse ingestion (confirmed)** | (none) | **0.857** (24/28) | 100% | FAIL |
| token/cost fill | 1.0 | 1.0 | ≥0.95 | PASS |
| Ragas faithfulness (DeepSeek judge) | 0.674 | 0.552 | ≥0.85 | FAIL |
| Ragas answer_relevancy | 0.566 | 0.513 | ≥0.75 | FAIL |

The category breakdown and failing IDs are in the artifacts (`eval-results.json`,
`eval-report.md`). Failing citation: df-12, md-01, md-02, md-03, md-05, mf-05.
Failing context_recall: md-01.

## 8. Langfuse verification

- Root trace input/output + 3 observations (retrieval/rerank/generation) io+usage +
  eval scores are attached.
- Ingestion was **verified by fetching from the API**: 14/28 without throttling (rate limit),
  **24/28 = 0.857** with throttle+retry. `trace_id_coverage` (minted=1.0) and
  `langfuse_ingestion.coverage` (confirmed=0.857) are now reported separately.
- Remaining 4: free-tier API limit / async delay; no evidence of loss but no confirmation
  either → honestly reported as FAIL.

## 9. Remaining risks + next controlled experiment

1. **Citation 0.85 (<0.90)**: the correct docs are in the context, but deepseek-chat sometimes
   cites the wrong source (df-09: draft 1500/1530; md-02: 2300/2320). → a frontier
   generator (claude-sonnet/gpt-4o) would probably fix this. Propose a controlled A/B.
2. **md-01 embedding recall**: 2130 is outside retrieve-20 (rank 15). → raise `RAG_TOP_K_RETRIEVE`
   to 40 or improve chunking; a targeted single-question experiment.
3. **Low Ragas faithfulness/relevancy + unreliable DeepSeek judge**: coverage is 1.0
   but judge quality is unknown. → **first make the judge a frontier model** (generator
   fixed); isolate whether the scores are real or judge noise. Keep producer≠judge
   (generator=X, judge=Y).
4. **Langfuse ingestion 0.857**: free-tier limit. → slower verify or a paid
   plan; required for 100% confirmed.

**Recommended order**: (a) make the judge frontier → trust in Ragas scores, (b) make the generator
frontier → citation + faithfulness, (c) enrich the golden references →
answer_correctness, (d) raise retrieve-k for md-01.
