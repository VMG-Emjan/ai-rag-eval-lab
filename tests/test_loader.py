from pathlib import Path

from rag_eval.loader import chunk_markdown, is_allowed, load_corpus


def test_allowlist_accepts_only_two_globs():
    assert is_allowed("knowledge/BRAND.md")
    assert is_allowed("journal/entries/2026-06-10_2330.md")
    assert not is_allowed("knowledge/secrets/.env")
    assert not is_allowed("orchestrator/PRIORITIES.md")
    assert not is_allowed("journal/entries/notes.txt")


def test_secret_files_rejected_even_if_md():
    assert not is_allowed("knowledge/api_key.md")
    assert not is_allowed("journal/entries/credentials.md")
    assert not is_allowed("knowledge/.mcp.json")


def test_heading_aware_chunking_carries_heading():
    text = "# Title\n\nintro para.\n\n## Section A\n\nbody a.\n\n## Section B\n\nbody b."
    chunks = chunk_markdown(text, "journal/entries/2026-06-10_1200.md")
    headings = {c.heading for c in chunks}
    assert "Section A" in headings
    assert "Section B" in headings
    # chunk_index is contiguous from 0
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_payload_has_required_fields():
    text = "# H\n\nsome content here."
    c = chunk_markdown(text, "journal/entries/2026-06-10_1200.md")[0]
    p = c.payload()
    for field in ("source_path", "document_type", "date", "agent", "tags",
                  "heading", "chunk_index", "content_hash"):
        assert field in p
    assert p["date"] == "2026-06-10"  # extracted from filename
    assert p["document_type"] == "journal"


def test_empty_corpus_returns_empty(tmp_path: Path):
    (tmp_path / "knowledge").mkdir()
    (tmp_path / "journal" / "entries").mkdir(parents=True)
    res = load_corpus(tmp_path)
    assert res.chunks == []
    assert res.files_read == 0
