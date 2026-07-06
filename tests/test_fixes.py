"""Regression tests for the root-cause fixes (handoff items 1-8)."""

from rag_eval.config import Settings
from rag_eval.generator import generate, parse_citations, source_id
from rag_eval.loader import chunk_markdown
from rag_eval.pipeline import _diversify
from rag_eval.ragas_eval import RAGAS_METRICS, blocked_result
from rag_eval.vectorstore import Hit


def _hit(path, score):
    return Hit(id=path, score=score, payload={"source_path": path, "content": f"c-{path}"})


# --- #2 context diversification ---
def test_diversify_prefers_unique_sources_first():
    hits = [_hit("a.md", 0.9), _hit("a.md", 0.8), _hit("a.md", 0.7),
            _hit("b.md", 0.6), _hit("c.md", 0.5)]
    chosen = _diversify(hits, 3)
    paths = [h.payload["source_path"] for h in chosen]
    assert paths == ["a.md", "b.md", "c.md"]  # not [a,a,a]


def test_diversify_fills_when_not_enough_unique():
    hits = [_hit("a.md", 0.9), _hit("a.md", 0.8), _hit("b.md", 0.6)]
    chosen = _diversify(hits, 3)
    paths = sorted(h.payload["source_path"] for h in chosen)
    assert paths == ["a.md", "a.md", "b.md"]  # unique first (a,b) then fill (a)


# --- #4 citation: no fabrication, validation ---
def test_parse_citations_none_when_no_kaynaklar():
    ctx = [{"source_path": "x.md"}]
    assert parse_citations("cevap metni.", ctx) == ([], [], [])


def test_parse_citations_maps_valid_ids():
    ctx = [{"source_path": "a.md"}, {"source_path": "b.md"}]
    paths, raw, invalid = parse_citations("cevap.\nKaynaklar: S1, S2", ctx)
    assert paths == ["a.md", "b.md"]
    assert invalid == []


def test_parse_citations_rejects_unknown_id():
    ctx = [{"source_path": "a.md"}]
    paths, raw, invalid = parse_citations("cevap.\nKaynaklar: S1, S9", ctx)
    assert paths == ["a.md"]
    assert "S9" in invalid  # hallucinated id rejected, not cited


def test_no_fabricated_citation_when_generation_disabled():
    s = Settings(RAG_GEN_PROVIDER="none")
    r = generate("q?", [{"source_path": "a.md", "content": "c"}], s)
    assert r.abstained and r.citations == []  # never invents a source


def test_source_id_sequence():
    assert source_id(0) == "S1" and source_id(4) == "S5"


# --- #5 ragas coverage structure ---
def test_blocked_result_has_coverage_and_all_metrics():
    r = blocked_result()
    for m in RAGAS_METRICS:
        assert r[m] == "BLOCKED"
        assert r["_coverage"][m]["coverage"] == 0.0


# --- #8 Turkish round-trip through chunking ---
def test_turkish_chars_survive_chunking():
    text = "# Başlık\n\nÇğıöşü İçerik doğru ölçüldü."
    c = chunk_markdown(text, "journal/entries/2026-06-10_1200.md")[0]
    assert "Çğıöşü" in c.content and "ölçüldü" in c.content


# --- #1 ingest sync report shape (no Qdrant needed for the dataclass) ---
def test_ingest_report_has_sync_fields():
    from rag_eval.ingest import IngestReport
    r = IngestReport(files_read=1, files_skipped=[], chunks=1, points_before=0,
                     points_after=1, expected=1, stale_deleted=0, missing=0, sync_ok=True)
    assert r.sync_ok and r.stale_deleted == 0 and r.missing == 0
