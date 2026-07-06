"""Ragas LLM-judged metrics with explicit coverage accounting.

Two metric groups over a FIXED sample universe (so two generators are compared
on the same questions, not on whichever subset each happened to answer):

  context group (no answer needed): context_precision, context_recall
  answer  group (needs an answer)  : faithfulness, answer_relevancy, answer_correctness

For every metric we report mean (over valid rows), coverage, n, and nan_count.
BLOCKED (not zero) when no evaluator is configured. NaN rows are never silently
averaged away — they lower coverage and can BLOCK/FAIL a gate.
"""
from __future__ import annotations

import math

from .config import Settings, get_settings

CONTEXT_METRICS = ("context_precision", "context_recall")
ANSWER_METRICS = ("faithfulness", "answer_relevancy", "answer_correctness")
RAGAS_METRICS = ANSWER_METRICS + CONTEXT_METRICS

MIN_COVERAGE = 0.80  # below this, a metric gate is BLOCKED


def blocked_result() -> dict:
    out = {m: "BLOCKED" for m in RAGAS_METRICS}
    out["_coverage"] = {m: {"mean": "BLOCKED", "coverage": 0.0, "n": 0, "nan": 0}
                        for m in RAGAS_METRICS}
    out["_per_question"] = {}
    return out


def _ragas_backends(s: Settings):
    from langchain_openai import ChatOpenAI
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    if s.RAG_EVAL_PROVIDER == "deepseek":
        chat = ChatOpenAI(model=s.RAG_EVAL_MODEL, api_key=s.DEEPSEEK_API_KEY,
                          base_url=s.DEEPSEEK_BASE_URL, temperature=0)
    elif s.RAG_EVAL_PROVIDER == "gemini":
        chat = ChatOpenAI(model=s.RAG_EVAL_MODEL, api_key=s.GEMINI_API_KEY,
                          base_url=s.GEMINI_BASE_URL, temperature=0)
    elif s.RAG_EVAL_PROVIDER == "openai":
        chat = ChatOpenAI(model=s.RAG_EVAL_MODEL, api_key=s.OPENAI_API_KEY, temperature=0)
    else:
        from langchain_anthropic import ChatAnthropic
        chat = ChatAnthropic(model=s.RAG_EVAL_MODEL, api_key=s.ANTHROPIC_API_KEY, temperature=0)

    emb = HuggingFaceEmbeddings(model_name=s.RAG_EMBED_MODEL)
    return LangchainLLMWrapper(chat), LangchainEmbeddingsWrapper(emb)


def evaluate_ragas(context_samples: list[dict], answer_samples: list[dict],
                   settings: Settings | None = None) -> dict:
    """context_samples: [{id, question, contexts:[str], reference}]
    answer_samples : [{id, question, answer, contexts:[str], reference}]
    """
    s = settings or get_settings()
    if not s.evaluator_enabled:
        return blocked_result()
    try:
        return _run(context_samples, answer_samples, s)
    except Exception as exc:
        res = blocked_result()
        res["_error"] = str(exc)
        return res


def _run(context_samples, answer_samples, s: Settings) -> dict:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        answer_correctness, answer_relevancy, context_precision,
        context_recall, faithfulness,
    )

    llm, embeddings = _ragas_backends(s)
    per_q: dict[str, dict] = {}
    coverage: dict[str, dict] = {}
    means: dict[str, object] = {}

    def _agg(df, metric, ids):
        vals = []
        for i, rid in enumerate(ids):
            v = float(df[metric].iloc[i]) if metric in df.columns else float("nan")
            per_q.setdefault(rid, {})[metric] = None if math.isnan(v) else round(v, 4)
            if not math.isnan(v):
                vals.append(v)
        n = len(ids)
        cov = round(len(vals) / n, 4) if n else 0.0
        coverage[metric] = {"mean": round(sum(vals) / len(vals), 4) if vals else None,
                            "coverage": cov, "n": n, "nan": n - len(vals)}
        means[metric] = (coverage[metric]["mean"] if cov >= MIN_COVERAGE
                         else "BLOCKED")

    if context_samples:
        ds = Dataset.from_list([
            {"question": x["question"], "answer": x.get("answer", ""),
             "contexts": x["contexts"], "ground_truth": x.get("reference", "")}
            for x in context_samples])
        r = evaluate(ds, metrics=[context_precision, context_recall],
                     llm=llm, embeddings=embeddings)
        df = r.to_pandas()
        ids = [x["id"] for x in context_samples]
        for m in CONTEXT_METRICS:
            _agg(df, m, ids)
    else:
        for m in CONTEXT_METRICS:
            coverage[m] = {"mean": None, "coverage": 0.0, "n": 0, "nan": 0}
            means[m] = "BLOCKED"

    if answer_samples:
        ds = Dataset.from_list([
            {"question": x["question"], "answer": x["answer"],
             "contexts": x["contexts"], "ground_truth": x.get("reference", "")}
            for x in answer_samples])
        r = evaluate(ds, metrics=[faithfulness, answer_relevancy, answer_correctness],
                     llm=llm, embeddings=embeddings)
        df = r.to_pandas()
        ids = [x["id"] for x in answer_samples]
        for m in ANSWER_METRICS:
            _agg(df, m, ids)
    else:
        for m in ANSWER_METRICS:
            coverage[m] = {"mean": None, "coverage": 0.0, "n": 0, "nan": 0}
            means[m] = "BLOCKED"

    out = dict(means)
    out["_coverage"] = coverage
    out["_per_question"] = per_q
    return out
