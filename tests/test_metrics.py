from rag_eval import metrics as M


def test_recall_at_k():
    ranked = ["a", "b", "c", "d", "e", "f"]
    assert M.recall_at_k(ranked, {"a", "z"}, 5) == 0.5
    assert M.recall_at_k(ranked, {"f"}, 5) == 0.0
    assert M.recall_at_k(ranked, set(), 5) == 0.0


def test_mrr_at_k():
    assert M.mrr_at_k(["x", "a", "b"], {"a"}, 10) == 0.5
    assert M.mrr_at_k(["a"], {"a"}, 10) == 1.0
    assert M.mrr_at_k(["x", "y"], {"a"}, 10) == 0.0


def test_ndcg_at_k_monotonic():
    top = M.ndcg_at_k(["a", "x", "y"], {"a"}, 10)
    low = M.ndcg_at_k(["x", "y", "a"], {"a"}, 10)
    assert top > low
    assert M.ndcg_at_k(["a"], {"a"}, 10) == 1.0


def test_ndcg_never_exceeds_one_after_dedup():
    from rag_eval.evaluate import _dedup_paths
    # same file appears as 3 chunks at top ranks; must not inflate nDCG > 1
    ranked = ["a", "a", "a", "b", "c"]
    deduped = _dedup_paths(ranked)
    assert deduped == ["a", "b", "c"]
    assert M.ndcg_at_k(deduped, {"a"}, 10) <= 1.0
    assert M.ndcg_at_k(deduped, {"a", "b"}, 10) <= 1.0


def test_citation_accuracy():
    assert M.citation_accuracy(["a", "b"], {"a", "b"}) == 1.0
    assert M.citation_accuracy(["a", "z"], {"a"}) == 0.5
    assert M.citation_accuracy([], {"a"}) == 0.0


def test_abstention_correct():
    assert M.abstention_correct(True, True)
    assert M.abstention_correct(False, False)
    assert not M.abstention_correct(True, False)


def test_percentile():
    vals = [10, 20, 30, 40, 50]
    assert M.percentile(vals, 50) == 30
    assert M.percentile([5], 95) == 5
    assert M.percentile([], 95) == 0.0
