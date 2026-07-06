from rag_eval.loader import chunk_markdown


def test_size_cap_splits_long_sections():
    body = "\n\n".join([f"paragraph {i} " + "x" * 300 for i in range(6)])
    text = f"# Big\n\n{body}"
    chunks = chunk_markdown(text, "journal/entries/2026-06-10_1200.md", max_chars=500)
    assert len(chunks) > 1
    assert all(len(c.content) <= 600 for c in chunks)


def test_tags_extracted():
    text = "---\ntags: [decision, billing, stripe]\n---\n# T\n\nbody"
    c = chunk_markdown(text, "journal/entries/2026-06-13_1729.md")[0]
    assert "billing" in c.tags or "stripe" in c.tags


def test_empty_text_yields_no_chunks():
    assert chunk_markdown("", "journal/entries/2026-06-10_1200.md") == []
    assert chunk_markdown("   \n\n  ", "journal/entries/2026-06-10_1200.md") == []
