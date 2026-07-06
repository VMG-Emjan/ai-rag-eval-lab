"""Golden-set evaluation runner. Produces dated, non-overwriting, DEBUGGABLE
artifacts.

Measures two distinct things and never conflates them:
  - ranking quality on the reranked CANDIDATE list (Recall/MRR/nDCG on deduped paths)
  - context quality on what GENERATION ACTUALLY SAW (context_recall@5 on context_paths)
Reports aggregate AND per-category scores plus the failing question IDs, so a weak
category (e.g. multi_doc) can't hide inside the aggregate. Citation is scored with
format/context/precision/recall sub-metrics against relevant + acceptable sources.
Ragas runs on a fixed sample universe with explicit coverage. Langfuse ingestion is
verified by fetching traces back. Nothing is self-approved.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import orjson

from . import metrics as M
from .config import Settings, get_settings
from .pipeline import Pipeline
from .ragas_eval import evaluate_ragas
from .telemetry import Telemetry

TARGETS = {
    "golden_min": 25,
    "recall_at_5": 0.80,
    "mrr_at_10": 0.70,
    "context_recall_at_5": 0.80,
    "citation_accuracy": 0.90,
    "abstention_accuracy": 0.80,
    "faithfulness": 0.85,
    "answer_relevancy": 0.75,
    "retrieval_p95_ms": 1000.0,
    "trace_id_coverage": 1.0,
    "langfuse_ingestion_coverage": 1.0,
    "token_cost_fill": 0.95,
    "multi_doc_context_recall": 0.70,
}


@dataclass
class GoldenItem:
    id: str
    question: str
    reference_answer: str
    relevant_source_paths: list[str]
    category: str
    must_abstain: bool
    acceptable_source_paths: list[str] = field(default_factory=list)


def load_golden(path: Path) -> list[GoldenItem]:
    items: list[GoldenItem] = []
    with open(path, "r", encoding="utf-8-sig") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"corrupt JSONL at line {line_no}: {exc}") from exc
            items.append(GoldenItem(
                id=d["id"], question=d["question"],
                reference_answer=d.get("reference_answer", ""),
                relevant_source_paths=d.get("relevant_source_paths", []),
                category=d.get("category", ""), must_abstain=bool(d.get("must_abstain", False)),
                acceptable_source_paths=d.get("acceptable_source_paths", []),
            ))
    return items


def _dedup_paths(paths: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for p in paths:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def run_eval(golden_path: Path, settings: Settings | None = None) -> dict:
    s = settings or get_settings()
    items = load_golden(golden_path)
    pipe = Pipeline(s)
    tele = Telemetry(s)
    run_id = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")

    per_q = []
    # aggregate accumulators
    rank_recall5, rank_mrr10, rank_ndcg10 = [], [], []
    ctx_recall5 = []
    cite_precision, cite_recall, cite_ctx_validity, cite_format = [], [], [], []
    abstention_hits = []
    retrieval_latencies, rerank_latencies = [], []
    trace_ids, langfuse_ids, token_filled = [], [], []
    # per-category context recall
    cat_ctx_recall: dict[str, list[float]] = defaultdict(list)
    failing_ids: dict[str, list[str]] = defaultdict(list)
    # ragas fixed universe
    context_samples, answer_samples = [], []

    for it in items:
        rel = set(it.relevant_source_paths)
        allowed = rel | set(it.acceptable_source_paths)
        r = pipe.query(it.question)

        rank = _dedup_paths(r.reranked_paths)
        base = _dedup_paths(r.baseline_paths)
        answerable = (not it.must_abstain) and bool(rel)

        # ranking (candidate list) + context (what model saw) metrics
        rr5 = M.recall_at_k(rank, rel, 5)
        rm10 = M.mrr_at_k(rank, rel, 10)
        rn10 = M.ndcg_at_k(rank, rel, 10)
        # context recall = fraction of relevant docs actually PRESENT in the context
        # the model saw (any position), regardless of context size.
        cr5 = (len(set(r.context_paths) & rel) / len(rel)) if rel else 0.0
        if answerable:
            rank_recall5.append(rr5); rank_mrr10.append(rm10); rank_ndcg10.append(rn10)
            ctx_recall5.append(cr5)
            cat_ctx_recall[it.category].append(cr5)
            if cr5 < 1.0:
                failing_ids["context_recall"].append(it.id)

        # abstention
        abst_ok = M.abstention_correct(r.abstained, it.must_abstain)
        abstention_hits.append(1.0 if abst_ok else 0.0)
        if not abst_ok:
            failing_ids["abstention"].append(it.id)

        # citation sub-metrics (only on answered answerable questions)
        q_cite = {}
        if answerable and not r.abstained:
            cited = list(r.citations)
            invalid = list(r.invalid_citation_ids)
            fmt = 1.0 if ("Kaynaklar" in r.answer) else 0.0
            cite_format.append(fmt)
            denom = len(cited) + len(invalid)
            ctx_val = (len(cited) / denom) if denom else 0.0
            cite_ctx_validity.append(ctx_val)
            prec = (len([c for c in cited if c in allowed]) / len(cited)) if cited else 0.0
            rec = (len([c for c in cited if c in rel]) / len(rel)) if rel else 0.0
            cite_precision.append(prec); cite_recall.append(rec)
            q_cite = {"format": fmt, "context_validity": round(ctx_val, 3),
                      "source_precision": round(prec, 3), "source_recall": round(rec, 3)}
            if prec < TARGETS["citation_accuracy"]:
                failing_ids["citation"].append(it.id)

        retrieval_latencies.append(r.retrieval_latency_ms)
        rerank_latencies.append(r.retrieval_latency_ms + r.rerank_latency_ms)
        trace_ids.append(r.trace_id)
        langfuse_ids.append(r.langfuse_trace_id)
        token_filled.append(1.0 if (r.input_tokens or r.output_tokens) else 0.0)

        # ragas fixed universe: context metrics on ALL answerable; answer metrics on answered
        if answerable:
            ctxs = [c.get("content", "") for c in r.contexts]
            context_samples.append({"id": it.id, "question": it.question,
                                    "contexts": ctxs, "reference": it.reference_answer})
            if not r.abstained:
                answer_samples.append({"id": it.id, "question": it.question,
                                      "answer": r.answer, "contexts": ctxs,
                                      "reference": it.reference_answer})

        # attach eval-relevant scores to the live trace
        tele.add_scores(r.trace_id, {"context_recall@5": cr5, "ranking_recall@5": rr5})

        per_q.append({
            "id": it.id, "category": it.category, "question": it.question,
            "reference_answer": it.reference_answer,
            "relevant_source_paths": it.relevant_source_paths,
            "acceptable_source_paths": it.acceptable_source_paths,
            "must_abstain": it.must_abstain, "abstained": r.abstained,
            "answer": r.answer,
            "citations": r.citations, "invalid_citation_ids": r.invalid_citation_ids,
            "context_paths": r.context_paths, "context_chunks": r.context_chunks,
            "ranking": {"recall@5": round(rr5, 3), "mrr@10": round(rm10, 3), "ndcg@10": round(rn10, 3)},
            "context_recall@5": round(cr5, 3),
            "citation_metrics": q_cite,
            "retrieval_latency_ms": r.retrieval_latency_ms,
            "rerank_latency_ms": r.rerank_latency_ms,
            "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
            "trace_id": r.trace_id, "langfuse_trace_id": r.langfuse_trace_id,
        })

    ragas = evaluate_ragas(context_samples, answer_samples, s)
    # merge per-question ragas into per_q artefact
    rp = ragas.get("_per_question", {})
    for q in per_q:
        if q["id"] in rp:
            q["ragas"] = rp[q["id"]]

    lf_verify = tele.verify_ingestion([t for t in langfuse_ids if t])

    summary = {
        "run_id": run_id,
        "golden_count": len(items),
        "answerable_count": len(context_samples),
        "answered_count": len(answer_samples),
        "ranking": {"recall@5": M.mean(rank_recall5), "mrr@10": M.mean(rank_mrr10),
                    "ndcg@10": M.mean(rank_ndcg10)},
        "context_recall@5": M.mean(ctx_recall5),
        "context_recall_by_category": {k: round(M.mean(v), 3) for k, v in cat_ctx_recall.items()},
        "citation": {"source_precision": M.mean(cite_precision),
                     "source_recall": M.mean(cite_recall),
                     "context_validity": M.mean(cite_ctx_validity),
                     "format_validity": M.mean(cite_format)},
        "abstention_accuracy": M.mean(abstention_hits),
        "retrieval_latency_p50_ms": M.percentile(retrieval_latencies, 50),
        "retrieval_latency_p95_ms": M.percentile(retrieval_latencies, 95),
        "rerank_inclusive_p95_ms": M.percentile(rerank_latencies, 95),
        "trace_id_coverage": M.mean([1.0 if t else 0.0 for t in trace_ids]),
        "langfuse_ingestion": lf_verify,
        "token_cost_fill": M.mean(token_filled) if s.generation_enabled else "BLOCKED",
        "ragas": {k: v for k, v in ragas.items() if not k.startswith("_")},
        "ragas_coverage": ragas.get("_coverage", {}),
        "failing_question_ids": {k: v for k, v in failing_ids.items()},
    }
    tele.flush()

    gate = _gates(summary)
    summary["gate"] = gate
    artifacts_dir = Path("artifacts") / run_id
    _write_artifacts(artifacts_dir, run_id, s, summary, per_q, gate)
    summary["artifacts_dir"] = str(artifacts_dir)
    return summary


def _num(v):
    return v if isinstance(v, (int, float)) else None


def _gates(s: dict) -> dict:
    g = {}
    g["golden_min"] = s["golden_count"] >= TARGETS["golden_min"]
    g["recall_at_5"] = s["ranking"]["recall@5"] >= TARGETS["recall_at_5"]
    g["mrr_at_10"] = s["ranking"]["mrr@10"] >= TARGETS["mrr_at_10"]
    g["context_recall_at_5"] = s["context_recall@5"] >= TARGETS["context_recall_at_5"]
    mdr = s["context_recall_by_category"].get("multi_doc")
    g["multi_doc_context_recall"] = (mdr is None) or (mdr >= TARGETS["multi_doc_context_recall"])
    g["citation_accuracy"] = s["citation"]["source_precision"] >= TARGETS["citation_accuracy"]
    g["abstention_accuracy"] = s["abstention_accuracy"] >= TARGETS["abstention_accuracy"]
    g["retrieval_p95"] = s["retrieval_latency_p95_ms"] <= TARGETS["retrieval_p95_ms"]
    g["trace_id_coverage"] = s["trace_id_coverage"] >= TARGETS["trace_id_coverage"]
    g["langfuse_ingestion"] = s["langfuse_ingestion"]["coverage"] >= TARGETS["langfuse_ingestion_coverage"]
    for m in ("faithfulness", "answer_relevancy"):
        v = s["ragas"].get(m)
        g[m] = "BLOCKED" if not isinstance(v, (int, float)) else v >= TARGETS[m]
    return g


def _write_artifacts(out: Path, run_id, s: Settings, summary, per_q, gate) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval-results.json").write_bytes(
        orjson.dumps({"summary": summary, "per_question": per_q}, option=orjson.OPT_INDENT_2))
    snap = s.redacted_snapshot()
    snap["eval_provider"] = s.RAG_EVAL_PROVIDER
    try:
        import ragas as _r
        snap["ragas_version"] = _r.__version__
    except Exception:
        snap["ragas_version"] = "unknown"
    (out / "config-snapshot.json").write_bytes(orjson.dumps(snap, option=orjson.OPT_INDENT_2))
    (out / "trace-ids.json").write_bytes(orjson.dumps(
        {"trace_ids": [q["trace_id"] for q in per_q],
         "langfuse_trace_ids": [q["langfuse_trace_id"] for q in per_q],
         "langfuse_ingestion": summary["langfuse_ingestion"]}, option=orjson.OPT_INDENT_2))

    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "category", "retrieval_ms", "rerank_ms", "input_tokens", "output_tokens"])
    for q in per_q:
        w.writerow([q["id"], q["category"], q["retrieval_latency_ms"],
                    q["rerank_latency_ms"], q["input_tokens"], q["output_tokens"]])
    (out / "latency-cost.csv").write_text(buf.getvalue(), encoding="utf-8")
    (out / "eval-report.md").write_text(_report_md(run_id, summary, gate), encoding="utf-8")


def _fmt(v):
    if isinstance(v, bool):
        return "PASS" if v else "FAIL"
    if v == "BLOCKED" or v is None:
        return "BLOCKED" if v == "BLOCKED" else "n/a"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def _report_md(run_id, s, gate) -> str:
    rk = s["ranking"]
    L = [f"# Eval Report — {run_id}", "",
         f"Golden: **{s['golden_count']}** | answerable: {s['answerable_count']} | answered: {s['answered_count']}", "",
         "## Retrieval — candidate ranking vs context actually seen", "",
         "| Metric | Value |", "|---|---|",
         f"| Ranking Recall@5 (reranked list) | {_fmt(rk['recall@5'])} |",
         f"| Ranking MRR@10 | {_fmt(rk['mrr@10'])} |",
         f"| Ranking nDCG@10 | {_fmt(rk['ndcg@10'])} |",
         f"| **Context Recall@5 (what generation saw)** | {_fmt(s['context_recall@5'])} |", "",
         "### Context Recall@5 by category", "", "| Category | Value |", "|---|---|"]
    for cat, v in s["context_recall_by_category"].items():
        L.append(f"| {cat} | {_fmt(v)} |")
    L += ["", "## Citation (answered answerable questions)", "", "| Sub-metric | Value |", "|---|---|",
          f"| source_precision (gate) | {_fmt(s['citation']['source_precision'])} |",
          f"| source_recall | {_fmt(s['citation']['source_recall'])} |",
          f"| context_validity | {_fmt(s['citation']['context_validity'])} |",
          f"| format_validity | {_fmt(s['citation']['format_validity'])} |", "",
          "## Answer / abstention / latency / observability", "", "| Metric | Value |", "|---|---|",
          f"| Abstention accuracy | {_fmt(s['abstention_accuracy'])} |",
          f"| Retrieval p50 / p95 (ms) | {_fmt(s['retrieval_latency_p50_ms'])} / {_fmt(s['retrieval_latency_p95_ms'])} |",
          f"| Rerank-inclusive p95 (ms) | {_fmt(s['rerank_inclusive_p95_ms'])} |",
          f"| trace_id coverage | {_fmt(s['trace_id_coverage'])} |",
          f"| **Langfuse ingestion coverage** | {s['langfuse_ingestion']['confirmed']}/{s['langfuse_ingestion']['checked']} = {_fmt(s['langfuse_ingestion']['coverage'])} |",
          f"| token/cost fill | {_fmt(s['token_cost_fill'])} |", "",
          "## Ragas (LLM-judged, with coverage)", "", "| Metric | Mean | Coverage | n | NaN |", "|---|---|---|---|---|"]
    cov = s["ragas_coverage"]
    for m in ("faithfulness", "answer_relevancy", "answer_correctness", "context_precision", "context_recall"):
        c = cov.get(m, {})
        L.append(f"| {m} | {_fmt(s['ragas'].get(m))} | {_fmt(c.get('coverage'))} | {c.get('n','?')} | {c.get('nan','?')} |")
    L += ["", "## Acceptance gates", "", "| Gate | Result |", "|---|---|"]
    for k, v in gate.items():
        L.append(f"| {k} | {_fmt(v)} |")
    if s["failing_question_ids"]:
        L += ["", "## Failing question IDs (not hidden in aggregate)", ""]
        for k, ids in s["failing_question_ids"].items():
            L.append(f"- **{k}**: {', '.join(ids) if ids else '—'}")
    L += ["", "> Machine-produced. NOT a self-approval. Failing metrics shown. "
          "Evidence level assigned externally (human / is-bulma CAPABILITY_AUDIT)."]
    return "\n".join(L)
