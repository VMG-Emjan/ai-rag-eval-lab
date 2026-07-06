# Kök-Neden Düzeltme Sonuçları (CLAUDE_RAG_FIX_HANDOFF yanıtı)

Tarih: 2026-07-05 · Generator+judge: DeepSeek (`deepseek-chat`) · Qdrant: Docker server
· context=8 · Langfuse: canlı, ingestion API ile doğrulandı.

## 1. Kök neden özeti

Handoff'un ana tezi doğrulandı: **"retrieval darboğaz değil, sorun sadece model"
YANLIŞTI.** Enstrümantasyon düzeltilince gerçek kök nedenler ortaya çıktı:

- **Ölçüm/context uyumsuzluğu**: eval, retrieval'ı dosya-dedup edilmiş *aday
  listesi* üzerinden ölçüyordu; generation ise chunk-top5 görüyordu. Aggregate
  Recall@5=0.902, multi_doc çöküşünü (context_recall 0.167) gizliyordu.
- **Reranker multi-doc'ta doğru kaynakları demote ediyor**: md-02'de relevant
  docs retrieve-20'de rank 2 & 5 iken rerank onları 8 & 6'ya düşürüp context-top5
  dışına atıyordu → context_recall 0.0.
- **Sahte citation**: model kaynak yazmazsa ilk context otomatik citation
  atanıyordu (kanıt uyduruyordu).
- **Qdrant stale**: içerik değişince eski point silinmiyordu (310 vs 307).
- **Ragas farklı örnek kümesi**: iki model farklı sorularda ölçülüyordu → geçersiz
  karşılaştırma; NaN'lar sessizce ortalanıyordu.
- **Sığ Langfuse**: sadece trace-id üretiliyordu; output/usage/score yoktu;
  ingestion doğrulanmıyordu.

## 2. Değiştirilen dosyalar

- `src/rag_eval/vectorstore.py` — `all_point_ids()`, `delete()` (stale sync için)
- `src/rag_eval/ingest.py` — stale sync + dry-run + corpus fingerprint + sync report
- `src/rag_eval/generator.py` — S1..Sn kaynak kimlikleri + date/heading, sıkı prompt,
  citation parse + validation, **sahte fallback kaldırıldı**, 429 backoff
- `src/rag_eval/pipeline.py` — context diversification (benzersiz kaynak öncelikli),
  gerçek `context_paths`/`context_chunks` kaydı, validated citations
- `src/rag_eval/ragas_eval.py` — sabit örnek evreni (context vs answer grupları),
  per-metric coverage/NaN, BLOCKED eşiği
- `src/rag_eval/evaluate.py` — ranking vs context ayrımı, kategori kırılımı, failing
  ID'ler, citation alt-metrikleri, zengin debug artefakt, langfuse ingestion verify
- `src/rag_eval/telemetry.py` — root trace io + observation io/usage + score +
  throttle'lı ingestion verify + her zaman dump_json
- `tests/test_fixes.py` (yeni), `tests/test_edge_cases.py` (imza güncel),
  `data/golden/golden_set.jsonl` (df-09 acceptable kaynak)

## 3. Yedek

`_backup/2026-07-05_170204/` — değiştirilen tüm `src` + `tests` + README/DIAGNOSIS
(git yok, zaman-damgalı kopya).

## 4. Test çıktısı

`pytest -q`: **35 passed** (24 önceki + 11 yeni regression: diversify, citation
no-fabrication, invalid-id reject, Türkçe round-trip, sync report, ragas coverage).

## 5. Qdrant senkronizasyon kanıtı

```
DRY-RUN  expected=307 current=310 stale=3 missing=0  fp=db8c8bad53f1c17b
APPLY    points_after=307 stale_deleted=3 missing=0 sync_ok=True
RERUN    points_after=307 stale_deleted=0 missing=0 sync_ok=True
```

## 6. Pilot (df-09, md-01, md-02)

- **md-02 çözüldü**: context_recall 0.0 → **1.0** (context 5→8; rerank-demote edilen
  rank 6/8 kaynaklar artık context'te).
- df-09: context_recall 1.0.
- md-01: 0.333 → 0.667 (bir relevant, 2130, embedding'de retrieve-20 dışı — rank 15;
  gerçek embedding-recall boşluğu, context genişletme çözmez).
- Langfuse ingestion (pilot): 3/3 doğrulandı.

## 7. Tam eval (28 soru, tüm fix'lerle)

| Metrik | Bug'lı önce | Fix'li | Hedef | Gate |
|---|---|---|---|---|
| Ranking Recall@5 | 0.902 | 0.902 | ≥0.80 | PASS |
| Ranking MRR@10 | 0.871 | 0.871 | ≥0.70 | PASS |
| **Context Recall (gördüğü)** | 0.444 | **0.970** | ≥0.80 | PASS |
| multi_doc context recall | 0.167 | **0.867** | ≥0.70 | PASS |
| Citation source_precision | sahte 0.717 | **0.850** | ≥0.90 | FAIL |
| Citation source_recall | — | 0.879 | — | — |
| Abstention | 0.893 | **1.000** | ≥0.80 | PASS |
| Retrieval p95 | 277 ms | 155 ms | ≤1000 | PASS |
| trace_id coverage (minted) | 1.0 | 1.0 | %100 | PASS |
| **Langfuse ingestion (confirmed)** | (yoktu) | **0.857** (24/28) | %100 | FAIL |
| token/cost fill | 1.0 | 1.0 | ≥0.95 | PASS |
| Ragas faithfulness (DeepSeek judge) | 0.674 | 0.552 | ≥0.85 | FAIL |
| Ragas answer_relevancy | 0.566 | 0.513 | ≥0.75 | FAIL |

Kategori kırılımı ve failing ID'ler artefaktta (`eval-results.json`,
`eval-report.md`). Failing citation: df-12, md-01, md-02, md-03, md-05, mf-05.
Failing context_recall: md-01.

## 8. Langfuse doğrulama

- Root trace input/output + 3 observation (retrieval/rerank/generation) io+usage +
  eval score'ları ekleniyor.
- Ingestion **API'den fetch ile doğrulandı**: throttlesuz 14/28 (rate-limit),
  throttle+retry ile **24/28 = 0.857**. `trace_id_coverage` (minted=1.0) ile
  `langfuse_ingestion.coverage` (confirmed=0.857) artık ayrı raporlanıyor.
- Kalan 4: free-tier API limiti / async gecikme; kayıp kanıtı yok ama teyit yok →
  dürüstçe FAIL.

## 9. Kalan riskler + sonraki kontrollü deney

1. **Citation 0.85 (<0.90)**: doğru docs context'te ama deepseek-chat bazen yanlış
   kaynağı cite ediyor (df-09: draft 1500/1530; md-02: 2300/2320). → frontier
   generator (claude-sonnet/gpt-4o) muhtemelen düzeltir. Kontrollü A/B öner.
2. **md-01 embedding-recall**: 2130 retrieve-20 dışı (rank 15). → `RAG_TOP_K_RETRIEVE`
   40'a çıkar veya chunking'i iyileştir; tek soruluk hedefli deney.
3. **Ragas faithfulness/relevancy düşük + DeepSeek judge güvenilmez**: coverage 1.0
   ama judge kalitesi bilinmiyor. → **önce judge'ı frontier model yap** (generator
   sabit); skorların gerçek mi judge-gürültüsü mü olduğunu izole et. Producer≠judge
   korunsun (generator=X, judge=Y).
4. **Langfuse ingestion 0.857**: free-tier limit. → daha yavaş verify veya ücretli
   plan; %100 confirmed için gerekli.

**Öneri sırası**: (a) judge'ı frontier yap → Ragas skorlarına güven, (b) generator'ı
frontier yap → citation + faithfulness, (c) golden reference'ları zenginleştir →
answer_correctness, (d) md-01 için retrieve-k artır.
