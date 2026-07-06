"""Edge-case coverage: empty corpus, corrupt JSONL, evaluator absent,
Langfuse absent, generation absent. None may crash."""
import json
from pathlib import Path

import pytest

from rag_eval.config import Settings
from rag_eval.evaluate import load_golden
from rag_eval.generator import ABSTAIN_MARKER, generate
from rag_eval.ragas_eval import RAGAS_METRICS, evaluate_ragas


def test_generation_absent_abstains():
    s = Settings(RAG_GEN_PROVIDER="none")
    r = generate("soru?", [{"source_path": "x", "content": "y"}], s)
    assert r.abstained
    assert r.answer == ABSTAIN_MARKER
    assert r.model is None


def test_generation_no_context_abstains():
    s = Settings(RAG_GEN_PROVIDER="anthropic", ANTHROPIC_API_KEY="k")
    r = generate("soru?", [], s)  # empty context -> abstain, no API call
    assert r.abstained


def test_ragas_blocked_when_no_evaluator():
    s = Settings(RAG_EVAL_PROVIDER="none")
    ctx = [{"id": "1", "question": "q", "contexts": ["c"], "reference": "r"}]
    ans = [{"id": "1", "question": "q", "answer": "a", "contexts": ["c"], "reference": "r"}]
    res = evaluate_ragas(ctx, ans, s)
    for m in RAGAS_METRICS:
        assert res[m] == "BLOCKED"  # BLOCKED, never 0


def test_langfuse_absent_flag():
    s = Settings(LANGFUSE_ENABLED=False)
    assert not s.langfuse_configured


def test_corrupt_jsonl_raises_clear_error(tmp_path: Path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"id":"ok","question":"q"}\n{not valid json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt JSONL at line 2"):
        load_golden(p)


def test_golden_bom_tolerated(tmp_path: Path):
    p = tmp_path / "bom.jsonl"
    # deliberately prepend a UTF-8 BOM; loader must still parse
    p.write_bytes(b"\xef\xbb\xbf" + json.dumps(
        {"id": "1", "question": "q", "relevant_source_paths": [], "must_abstain": True}
    ).encode("utf-8") + b"\n")
    items = load_golden(p)
    assert items[0].id == "1"


def test_config_snapshot_hides_secret_values():
    s = Settings(RAG_GEN_PROVIDER="anthropic", ANTHROPIC_API_KEY="super-secret")
    snap = s.redacted_snapshot()
    flat = json.dumps(snap)
    assert "super-secret" not in flat  # secret value never serialized
