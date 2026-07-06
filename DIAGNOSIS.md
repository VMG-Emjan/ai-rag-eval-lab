# rag-eval-lab — Durum & Kalite Gate Teşhisi (GPT tartışması için)

> **GÜNCELLEME 2026-07-05:** Bu dosyanın "sorun sadece generation modeli/judge"
> yönündeki ilk sonucu **kısmen yanlış çıktı**. Bağımsız kod/artefakt incelemesi
> (CLAUDE_RAG_FIX_HANDOFF) gerçek kök nedenleri buldu: ölçüm/context uyumsuzluğu,
> reranker'ın multi-doc kaynakları demote etmesi, sahte citation fallback, Qdrant
> stale point, sığ Langfuse. Hepsi düzeltildi. Sonuçlar: **`FIX_RESULTS.md`**.
> Düzeltme sonrası context_recall 0.444→0.970, citation 0.85 (gerçek), abstention
> 1.0, Langfuse ingestion API ile doğrulandı (0.857). Aşağıdaki eski analiz
> tarihsel kayıt olarak bırakıldı.

Bu dosya, `rag-eval-lab` RAG değerlendirme projesinin mevcut durumunu ve
başarısız kalite gate'lerinin kök-neden analizini tek yerde toplar. Amaç:
bir başka LLM (GPT) ile "neyi nasıl iyileştirmeli" tartışmasına tam bağlam vermek.

## 1. Proje ne yapıyor

Bir agent workspace corpus'u (Markdown journal + knowledge dosyaları) üzerinde
uçtan uca, **ölçülmüş** bir RAG sistemi:

- **Corpus**: `knowledge/*.md` (boş şablonlar) + `journal/entries/*.md` (~49 giriş).
  Allowlist ile sadece bu iki glob indekslenir; secret dosyalar reddedilir.
- **İndeksleme**: heading-aware chunking → 53 dosya → **305 chunk**. İdempotent
  upsert (deterministik UUIDv5 point id → ikinci koşuda duplicate yok).
- **Retrieval hattı**: embed (bge-m3) → Qdrant top-20 → rerank (bge-reranker-v2-m3)
  top-10 → context top-5 → generate|abstain → citation → trace.
- **Modeller**: embedding + reranker **local** (CPU, anahtar gerekmez).
  Generation + evaluator = **provider-configurable** (none/anthropic/openai/deepseek/gemini).
- **Observability**: Langfuse (gerçek trace-id) + local JSON fallback.
- **Eval**: 28-soruluk golden set (insan onaylı) üzerinde deterministik metrikler
  + Ragas (LLM-judge). Her koşu tarihli artefakt üretir; başarısız metrik gizlenmez.

## 2. Ölçülen sonuçlar (canlı koşular)

Qdrant **Docker server** profili, bge-m3 + bge-reranker-v2-m3, Langfuse 28/28 gerçek
trace-id, DeepSeek judge (evaluator). İki generation modeli karşılaştırıldı:

| Metrik | Hedef | DeepSeek-chat | Gemini-2.5-flash-lite | Gate |
|---|---|---|---|---|
| Recall@5 (reranked) | ≥0.80 | 0.902 | 0.902 | PASS |
| MRR@10 (reranked) | ≥0.70 | 0.871 | 0.871 | PASS |
| nDCG@10 | — | 0.868 | 0.868 | — |
| rerank not worse than baseline | — | ✔ | ✔ | PASS |
| Abstention accuracy | ≥0.80 | 0.893 | **1.000** | PASS |
| Retrieval p95 (retrieval-only) | ≤1000 ms | 277 ms | 143 ms | PASS |
| trace_id coverage | %100 | 1.00 | 1.00 | PASS |
| token/cost fill | ≥0.95 | 1.00 | 1.00 | PASS |
| **Citation accuracy** | ≥0.90 | 0.717 | 0.766 | **FAIL** |
| **Faithfulness** (Ragas) | ≥0.85 | 0.674 | 0.607 | **FAIL** |
| **Answer relevancy** (Ragas) | ≥0.75 | 0.566 | 0.673 | **FAIL** |
| Answer correctness (Ragas) | — | 0.447 | 0.419 | ölçüldü |
| Context precision / recall | — | 0.646 / 0.737 | 0.604 / 0.636 | ölçüldü |

**Retrieval katmanı model-bağımsız hedef üstü.** Üç gate hedef altında: citation,
faithfulness, answer_relevancy.

Notlar:
- Rerank-dahil p95 ~27 s (CPU cross-encoder) — retrieval-only gate'i değil; ayrı raporlanır.
- Ragas judge = DeepSeek (generator ≠ judge, self-preference bias'tan kaçınmak için).
- Gemini free tier limitleri: 2.5-flash 20/gün, 2.0-flash 0 (bazı projelerde),
  flash-lite yüksek RPD (28-çağrı eval sığdı).

## 3. Kök-neden teşhisi: "tek sorun generation modeli mi?" → HAYIR

Başarısız 3 gate üç ayrı faktörden besleniyor:

### Faktör 1 — Generation modeli (frontier model çözer)
citation/faithfulness/relevancy'yi üreten model lite (deepseek-chat, gemini-flash-lite).
Frontier model (claude-sonnet, gpt-4o) daha bağlı/ilgili yazar, citation formatını
daha iyi tutturur. Bu üç metriği de yükseltir.

### Faktör 2 — Judge (evaluator) DE lite → skorlara güven sorunu
Ragas faithfulness/relevancy puanını **judge** üretir; şu an judge = DeepSeek.
faithfulness iki farklı generator'da da ~0.6 → **judge'ın kendisi darboğaz** olabilir
(zayıf judge Türkçe'de tutarsız/muhafazakâr puanlar). Yani mevcut 0.6 skoru gerçekten
kötü mü, yoksa judge gürültüsü mü belirsiz. Güçlü judge (Claude/GPT-4o) skorları hem
yükseltir hem **güvenilir** kılar.

### Faktör 3 — Golden reference'lar kısa (model ÇÖZMEZ)
answer_correctness ~0.42 düşük çünkü referans cevaplar tek cümlelik. Dolu doğru cevap
kısa referansa karşı düşük semantik skor alır. Bu **golden set tasarımı**; fix =
referansları zenginleştirmek, model değil.

### Faktör 4 (ikincil) — corpus/chunking/context
Retrieval güçlü (0.902) olduğu için context mevcut; bu muhtemelen darboğaz değil.
İnce Türkçe corpus + kısa girişler yine de tavan koyabilir.

## 4. Gate → çözüm eşlemesi

| Gate | Frontier generator | Güçlü judge | Golden zenginleştirme |
|---|---|---|---|
| citation ≥0.90 | Evet | — | — |
| answer_relevancy ≥0.75 | Evet | Güvenilir kılar | — |
| faithfulness ≥0.85 | Muhtemelen | **Önce bu** (skora güven yok) | — |
| answer_correctness | Kısmen | — | **Asıl fix** |

## 5. Önerilen deney sırası

1. **Judge'ı frontier model yap (generator sabit)** → düşük skorlar gerçek mi,
   judge-gürültüsü mü izole eder. En bilgilendirici tek adım.
2. Generator'ı da frontier yap → citation/faithfulness/relevancy'yi yukarı çek.
3. Golden reference'ları zenginleştir → answer_correctness'i düzelt.
4. Gerekirse chunk boyutu / context sayısı ayarı.

**Dürüst uyarı:** Frontier model bile ince Türkçe corpus + kısa golden üzerinde
faithfulness ≥0.85'i **garanti etmez**. Çok yükseltir, eşiği geçebilir, kesin değil.

## 6. Skill-açığı bağlamı (neden yapıldı)

Bu proje, `is-bulma-agent/MEMORY.md` "Pazar Arz Açığı" satırındaki **"RAG + eval +
observability"** skill gap'ini kapatmak için üretildi. Mühendislik yeteneği (vector DB
+ rerank + kaynak-gösteren RAG + Ragas eval + Langfuse tracing + cost/latency) **A-kanıtlı**
ve canlı ölçülü. **Generation cevap kalitesi ayrı bir eksen** — provider seçimi + golden
kalitesi meselesi, mühendislik eksikliği değil.

## 7. Tartışılacak açık sorular (GPT'ye)

1. faithfulness ~0.6 gerçek mi, DeepSeek-judge artefaktı mı? Judge'ı değiştirmeden
   nasıl doğrularız?
2. İnce Türkçe corpus'ta faithfulness ≥0.85 gerçekçi bir hedef mi, yoksa hedefi mi
   revize etmeli (ve nasıl gerekçelendirmeli)?
3. Golden reference'ları zenginleştirmek answer_correctness'i ne kadar taşır?
   Insan-yazımı vs model-üretimi referans riski?
4. citation gate'i 0.90 çok mu agresif? "cevabın andığı kaynak" tanımı daha iyi
   nasıl ölçülür (şu an: cevaptaki 'Kaynaklar:' satırından path çıkarımı)?
5. Frontier model maliyeti vs kazanç: hangi model (claude-sonnet / gpt-4o /
   gemini-2.5-pro) en iyi kalite/maliyet?
