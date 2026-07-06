"""Observability: Langfuse tracing when configured, else local JSON telemetry.

A single ROOT trace per query carries the query input and the final (redacted)
output. Under it, three observations are recorded: retrieval and rerank (spans,
with returned sources + scores) and generation (a generation observation with
model, io, token usage, latency). Eval scores are attached to the trace after
scoring. `verify_ingestion` fetches traces back from the Langfuse API to confirm
they actually landed — so a merely-minted local UUID is NOT counted as
observability coverage.

Corpus text is redacted from REMOTE payloads by default (RAG_TRACE_REDACT).
Sending content to Langfuse cloud is a human-approved action. Local JSON
telemetry (for debugging) is always available and never leaves the machine.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import orjson

from .config import Settings, get_settings


@dataclass
class SpanRec:
    name: str
    latency_ms: float
    metadata: dict


@dataclass
class Trace:
    trace_id: str
    query: str
    spans: list[SpanRec] = field(default_factory=list)
    langfuse_trace_id: str | None = None
    _lf_trace: object = None  # langfuse trace handle


class Telemetry:
    def __init__(self, settings: Settings | None = None) -> None:
        self.s = settings or get_settings()
        self._lf = self._init_langfuse() if self.s.langfuse_configured else None

    def _init_langfuse(self):
        try:
            from langfuse import Langfuse

            return Langfuse(
                public_key=self.s.LANGFUSE_PUBLIC_KEY,
                secret_key=self.s.LANGFUSE_SECRET_KEY,
                host=self.s.LANGFUSE_HOST,
            )
        except Exception:
            return None  # never crash on tracing init

    # ---- redaction helpers ----
    def _redact_text(self, text: str) -> str:
        return "[REDACTED]" if self.s.RAG_TRACE_REDACT else text

    def _redact_meta(self, meta: dict) -> dict:
        if not self.s.RAG_TRACE_REDACT:
            return meta
        out = {}
        for k, v in meta.items():
            if k in ("answer", "content", "contexts"):
                out[k] = "[REDACTED]"
            else:
                out[k] = v
        return out

    # ---- lifecycle ----
    def start_trace(self, query: str) -> Trace:
        tid = str(uuid.uuid4())
        tr = Trace(trace_id=tid, query=query)
        if self._lf is not None:
            try:
                tr._lf_trace = self._lf.trace(
                    id=tid, name="rag_query", input=self._redact_text(query)
                )
                tr.langfuse_trace_id = tid
            except Exception:
                tr._lf_trace = None
        return tr

    def record_span(self, trace: Trace, name: str, start: float, metadata: dict) -> None:
        latency = round((time.perf_counter() - start) * 1000, 2)
        trace.spans.append(SpanRec(name=name, latency_ms=latency, metadata=metadata))
        if trace._lf_trace is None:
            return
        try:
            red = self._redact_meta(metadata)
            if name == "generation":
                trace._lf_trace.generation(
                    name="generation",
                    model=metadata.get("model"),
                    input=self._redact_text(trace.query),
                    output=red.get("answer"),
                    usage={
                        "input": metadata.get("input_tokens", 0),
                        "output": metadata.get("output_tokens", 0),
                    },
                    metadata={"latency_ms": latency,
                              "citations": metadata.get("citations"),
                              "invalid_citation_ids": metadata.get("invalid_citation_ids")},
                )
            else:
                trace._lf_trace.span(
                    name=name,
                    input=self._redact_text(trace.query) if name == "retrieval" else None,
                    output={"sources": red.get("sources") or red.get("order")},
                    metadata={"latency_ms": latency, "scores": red.get("scores")},
                )
        except Exception:
            pass  # tracing failure must not break the query

    def finalize(self, trace: Trace, final_output: str, abstained: bool) -> None:
        if trace._lf_trace is None:
            return
        try:
            trace._lf_trace.update(
                output=self._redact_text(final_output),
                metadata={"abstained": abstained},
            )
        except Exception:
            pass

    def add_scores(self, trace_id: str, scores: dict) -> None:
        """Attach eval metric scores to an existing trace."""
        if self._lf is None:
            return
        for name, value in scores.items():
            if not isinstance(value, (int, float)):
                continue
            try:
                self._lf.score(trace_id=trace_id, name=name, value=float(value))
            except Exception:
                pass

    def flush(self) -> None:
        if self._lf is not None:
            try:
                self._lf.flush()
            except Exception:
                pass

    def verify_ingestion(self, trace_ids: list[str], throttle: float = 0.4,
                         settle: float = 3.0) -> dict:
        """Fetch traces back from the Langfuse API to confirm real ingestion.

        Throttled + retried so the verify pass itself doesn't trip the API rate
        limit (which would understate ingestion). Returns
        {checked, confirmed, coverage, errors}. A minted UUID alone does NOT count.
        """
        import time

        if self._lf is None or not trace_ids:
            return {"checked": 0, "confirmed": 0, "coverage": 0.0, "errors": 0}
        self.flush()
        time.sleep(settle)  # let async ingestion land before fetching
        confirmed = 0
        errors = 0
        for tid in trace_ids:
            ok = False
            for attempt in range(4):
                try:
                    t = self._lf.fetch_trace(tid)
                    if t is not None and getattr(t, "data", t) is not None:
                        ok = True
                    break
                except Exception as exc:
                    if "rate limit" in str(exc).lower() and attempt < 3:
                        time.sleep(2 ** attempt + 1)
                        continue
                    errors += 1
                    break
            confirmed += 1 if ok else 0
            time.sleep(throttle)
        return {
            "checked": len(trace_ids),
            "confirmed": confirmed,
            "coverage": round(confirmed / len(trace_ids), 4) if trace_ids else 0.0,
            "errors": errors,
        }

    # ---- local JSON fallback / debug (never leaves the machine) ----
    def dump_json(self, trace: Trace, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"trace_{trace.trace_id}.json"
        record = {
            "trace_id": trace.trace_id,
            "langfuse_trace_id": trace.langfuse_trace_id,
            "query": trace.query,
            "spans": [
                {"name": sp.name, "latency_ms": sp.latency_ms, "metadata": sp.metadata}
                for sp in trace.spans
            ],
        }
        path.write_bytes(orjson.dumps(record, option=orjson.OPT_INDENT_2))
        return path
