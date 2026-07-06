"""FastAPI surface: /health, /ingest, /query.

Absence-safe: reports capability flags at /health; never leaks secret values.
"""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from .config import get_settings
from .ingest import run_ingest
from .pipeline import Pipeline

app = FastAPI(title="rag-eval-lab", version="0.1.0")
_pipeline: Pipeline | None = None


def _get_pipeline() -> Pipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = Pipeline(get_settings())
    return _pipeline


class QueryIn(BaseModel):
    question: str


@app.get("/health")
def health() -> dict:
    s = get_settings()
    snap = s.redacted_snapshot()
    snap["status"] = "ok"
    snap["workspace_exists"] = s.workspace_root.exists()
    return snap


@app.post("/ingest")
def ingest() -> dict:
    report = run_ingest(get_settings())
    return {
        "files_read": report.files_read,
        "files_skipped": report.files_skipped,
        "chunks": report.chunks,
        "points_before": report.points_before,
        "points_after": report.points_after,
    }


@app.post("/query")
def query(body: QueryIn) -> dict:
    r = _get_pipeline().query(body.question)
    return {
        "question": r.question,
        "answer": r.answer,
        "abstained": r.abstained,
        "citations": r.citations,
        "trace_id": r.trace_id,
        "langfuse_trace_id": r.langfuse_trace_id,
        "retrieval_latency_ms": r.retrieval_latency_ms,
        "rerank_latency_ms": r.rerank_latency_ms,
        "total_latency_ms": r.total_latency_ms,
    }
