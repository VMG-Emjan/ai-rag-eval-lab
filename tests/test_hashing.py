from rag_eval.hashing import content_hash, point_id


def test_content_hash_deterministic():
    assert content_hash("merhaba") == content_hash("merhaba")
    assert content_hash("a") != content_hash("b")


def test_point_id_deterministic_and_idempotent():
    a = point_id("journal/entries/x.md", 0, content_hash("chunk"))
    b = point_id("journal/entries/x.md", 0, content_hash("chunk"))
    assert a == b  # same inputs -> same id -> upsert no-op (no duplicates)


def test_point_id_varies_with_position():
    h = content_hash("chunk")
    assert point_id("x.md", 0, h) != point_id("x.md", 1, h)
    assert point_id("x.md", 0, h) != point_id("y.md", 0, h)
