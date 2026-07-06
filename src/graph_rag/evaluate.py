"""GraphRAG comparison eval: pure-vector vs graph vs hybrid on a multi-hop golden
set. Extends the rag_eval metric contract (recall@k, mrr@k) at source-path
granularity against the SAME relevant_source_paths ground truth — it does not
invent a second, conflicting scoring system.

Answer faithfulness is deliberately NOT computed here: with no local generator +
trustworthy local judge in the $0 run it would be a fabricated number, so it is
reported as BLOCKED. Retrieval acceptance rests on deterministic retrieval
metrics only.

    python -m graph_rag.evaluate --golden data/golden/graph_multihop.jsonl \
        --modes pure-vector graph hybrid
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path

import orjson

from rag_eval import metrics as M
from rag_eval.config import get_settings

from .config import get_graph_settings
from .retriever import GraphRetriever


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_multihop(path: Path) -> list[dict]:
    items = []
    with open(path, encoding="utf-8-sig") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"corrupt JSONL line {ln}: {exc}") from exc
    return items


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    return "BLOCKED_NO_GIT_REPOSITORY"


def run_comparison(golden_path: Path, modes: list[str]) -> dict:
    s = get_settings()
    gs = get_graph_settings()
    items = load_multihop(golden_path)
    run_id = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")

    retr = GraphRetriever(s, gs)
    per_q: list[dict] = []
    graph_paths: list[dict] = []
    # accumulators[mode][split] -> {"recall5":[], "mrr10":[], "hit5":[], "lat":[]}
    acc: dict[str, dict[str, dict[str, list[float]]]] = {
        m: {"all": _blank(), "development": _blank(), "holdout": _blank()} for m in modes
    }

    try:
        for it in items:
            rel = set(it.get("relevant_source_paths", []))
            split = it.get("split", "development")
            row = {"id": it["id"], "question": it["question"], "category": it.get("category", ""),
                   "split": split, "relevant_source_paths": sorted(rel), "modes": {}}
            for m in modes:
                res = retr.retrieve(it["question"], m)
                ranked = res.source_paths()
                r5 = M.recall_at_k(ranked, rel, 5)
                mrr = M.mrr_at_k(ranked, rel, 10)
                hit5 = 1.0 if r5 > 0 else 0.0
                for scope in ("all", split):
                    acc[m][scope]["recall5"].append(r5)
                    acc[m][scope]["mrr10"].append(mrr)
                    acc[m][scope]["hit5"].append(hit5)
                    acc[m][scope]["lat"].append(res.latency_ms)
                row["modes"][m] = {
                    "recall@5": round(r5, 4), "mrr@10": round(mrr, 4),
                    "hit@5": hit5, "ranked_source_paths": ranked[:5],
                    "latency_ms": res.latency_ms}
                if m in ("graph", "hybrid"):
                    for h in res.hits[:5]:
                        if h.graph_path:
                            graph_paths.append({"question_id": it["id"], "mode": m,
                                                "source_path": h.source_path,
                                                "graph_path": h.graph_path,
                                                "provenance": h.provenance})
            per_q.append(row)
    finally:
        retr.close()

    summary = _summarize(modes, acc)
    win = _win_check(modes, per_q, summary)

    out_dir = Path("artifacts") / f"graphrag_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    comparison = {"run_id": run_id, "golden_count": len(items), "modes": modes,
                  "summary": summary, "win_check": win, "per_question": per_q}
    (out_dir / "graph-comparison.json").write_bytes(
        orjson.dumps(comparison, option=orjson.OPT_INDENT_2))
    (out_dir / "graph-paths.json").write_bytes(
        orjson.dumps(graph_paths, option=orjson.OPT_INDENT_2))
    (out_dir / "graph-comparison.md").write_text(
        _report_md(run_id, modes, summary, win, per_q), encoding="utf-8")

    manifest = {
        "timestamp": dt.datetime.now().isoformat(),
        "run_id": run_id,
        "skill_gap": "neo4j-kg-native-graph-rag",
        "golden_set_sha256": _sha256_file(golden_path),
        "golden_set_path": str(golden_path),
        "embedding_model": s.RAG_EMBED_MODEL,
        "reranker_model": s.RAG_RERANK_MODEL,
        "neo4j_image": "neo4j:5.26.27-community",
        "qdrant_image": "qdrant/qdrant:v1.12.1",
        "top_k_retrieve": s.RAG_TOP_K_RETRIEVE,
        "top_k_rerank": s.RAG_TOP_K_RERANK,
        "seed": s.RAG_SEED,
        "graph_config": gs.redacted_snapshot(),
        "modes": modes,
        "win_check": win,
        "faithfulness": "BLOCKED_NO_LOCAL_JUDGE",
        "commands": [
            "docker compose up -d --wait",
            "python -m graph_rag.ingest --sync",
            f"python -m graph_rag.evaluate --golden {golden_path} --modes {' '.join(modes)}",
        ],
        "git_commit": _git_commit(),
        "api_cost_usd": 0,
        "api_cost_note": "All embeddings/reranking local (BGE-M3 + BGE reranker). "
                         "Neo4j GenAI plugin installed but no external provider called.",
        "blocked_capabilities": ["answer_faithfulness (no local judge/generator)"],
    }
    (out_dir / "proof-manifest.json").write_bytes(
        orjson.dumps(manifest, option=orjson.OPT_INDENT_2))

    comparison["artifacts_dir"] = str(out_dir)
    return comparison


def _blank() -> dict[str, list[float]]:
    return {"recall5": [], "mrr10": [], "hit5": [], "lat": []}


def _summarize(modes: list[str], acc: dict) -> dict:
    out: dict[str, dict] = {}
    for m in modes:
        out[m] = {}
        for scope in ("all", "development", "holdout"):
            a = acc[m][scope]
            out[m][scope] = {
                "n": len(a["recall5"]),
                "hit_rate@5": round(M.mean(a["hit5"]), 4),
                "recall@5": round(M.mean(a["recall5"]), 4),
                "mrr@10": round(M.mean(a["mrr10"]), 4),
                "latency_p50_ms": round(M.percentile(a["lat"], 50), 2),
                "latency_p95_ms": round(M.percentile(a["lat"], 95), 2),
            }
    return out


def _win_check(modes: list[str], per_q: list[dict], summary: dict) -> dict:
    """Success = at least one FROZEN HOLDOUT question where graph or hybrid beats
    pure-vector on recall@5 or mrr@10, AND aggregate holdout multi-hop recall@5
    for graph/hybrid is not worse than pure-vector."""
    wins: list[dict] = []
    if "pure-vector" in modes:
        for q in per_q:
            if q["split"] != "holdout":
                continue
            pv = q["modes"].get("pure-vector", {})
            for m in ("graph", "hybrid"):
                if m not in q["modes"]:
                    continue
                mm = q["modes"][m]
                if (mm["recall@5"] > pv.get("recall@5", 0)) or (mm["mrr@10"] > pv.get("mrr@10", 0)):
                    wins.append({"question_id": q["id"], "mode": m,
                                 "pure_vector": {"recall@5": pv.get("recall@5"), "mrr@10": pv.get("mrr@10")},
                                 m: {"recall@5": mm["recall@5"], "mrr@10": mm["mrr@10"]}})
    pv_hold = summary.get("pure-vector", {}).get("holdout", {}).get("recall@5", 0.0)
    not_worse = {m: summary.get(m, {}).get("holdout", {}).get("recall@5", 0.0) >= pv_hold
                 for m in modes if m != "pure-vector"}
    return {
        "holdout_wins": wins,
        "has_holdout_win": bool(wins),
        "aggregate_holdout_recall5": {m: summary.get(m, {}).get("holdout", {}).get("recall@5", 0.0)
                                      for m in modes},
        "graph_hybrid_not_worse_than_pure_vector": not_worse,
        "passed": bool(wins) and all(not_worse.values()),
    }


def _fmt(v) -> str:
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def _report_md(run_id, modes, summary, win, per_q) -> str:
    L = [f"# GraphRAG Comparison — {run_id}", "",
         "Modes: `" + "` `".join(modes) + "`. Machine-produced from "
         "`graph-comparison.json`. Failing questions are shown, not hidden.", "",
         "## Aggregate (all questions)", "",
         "| Mode | Hit-rate@5 | Recall@5 | MRR@10 | p50 ms | p95 ms |",
         "|---|---:|---:|---:|---:|---:|"]
    for m in modes:
        a = summary[m]["all"]
        L.append(f"| {m} | {_fmt(a['hit_rate@5'])} | {_fmt(a['recall@5'])} | "
                 f"{_fmt(a['mrr@10'])} | {_fmt(a['latency_p50_ms'])} | {_fmt(a['latency_p95_ms'])} |")
    L += ["", "## Frozen holdout split", "",
          "| Mode | n | Hit-rate@5 | Recall@5 | MRR@10 |", "|---|---:|---:|---:|---:|"]
    for m in modes:
        h = summary[m]["holdout"]
        L.append(f"| {m} | {h['n']} | {_fmt(h['hit_rate@5'])} | {_fmt(h['recall@5'])} | {_fmt(h['mrr@10'])} |")
    L += ["", "## Win check (acceptance)", "",
          f"- Holdout win (graph/hybrid > pure-vector): **{win['has_holdout_win']}**",
          f"- graph/hybrid holdout recall@5 not worse than pure-vector: "
          f"**{win['graph_hybrid_not_worse_than_pure_vector']}**",
          f"- **PASSED: {win['passed']}**", ""]
    if win["holdout_wins"]:
        L += ["### Holdout wins", ""]
        for w in win["holdout_wins"]:
            m = w["mode"]
            L.append(f"- `{w['question_id']}` — **{m}** recall@5={w[m]['recall@5']} "
                     f"mrr@10={w[m]['mrr@10']} vs pure-vector "
                     f"recall@5={w['pure_vector']['recall@5']} mrr@10={w['pure_vector']['mrr@10']}")
    L += ["", "## Per-question (recall@5 by mode)", "",
          "| id | split | " + " | ".join(modes) + " |",
          "|---|---|" + "---|" * len(modes)]
    for q in per_q:
        cells = " | ".join(_fmt(q["modes"][m]["recall@5"]) for m in modes)
        L.append(f"| {q['id']} | {q['split']} | {cells} |")
    L += ["", "> Answer faithfulness = BLOCKED ($0 run, no local judge). "
          "Retrieval metrics are deterministic and real."]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="GraphRAG 3-mode comparison eval")
    ap.add_argument("--golden", required=True, type=Path)
    ap.add_argument("--modes", nargs="+", default=list(("pure-vector", "graph", "hybrid")))
    args = ap.parse_args()
    res = run_comparison(args.golden, args.modes)
    print(f"run_id: {res['run_id']}  golden: {res['golden_count']}")
    print(f"artifacts: {res['artifacts_dir']}")
    print(f"win_check.passed: {res['win_check']['passed']}")


if __name__ == "__main__":
    main()
