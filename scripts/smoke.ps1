# smoke.ps1 — local persistent Qdrant, ingest corpus, run sample queries.
# No Docker required. Proves ingest idempotency (count stable on 2nd run).
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = ".\.venv\Scripts\python.exe"

& $py -c @"
from rag_eval.ingest import run_ingest
r1 = run_ingest()
print(f'ingest#1: files={r1.files_read} chunks={r1.chunks} points={r1.points_after}')
r2 = run_ingest()
print(f'ingest#2: points_before={r2.points_before} points_after={r2.points_after}')
assert r2.points_after == r1.points_after, 'DUPLICATE DETECTED: idempotency broken'
print('idempotency: OK (no duplicates)')

from rag_eval.pipeline import Pipeline
p = Pipeline()
for q in ['Hangi agentlar aktif?', 'RAG eval acigi nedir?', 'What are the KPIs?']:
    res = p.query(q)
    print(f'Q: {q!r} -> abstained={res.abstained} cites={res.citations} '
          f'retr_ms={res.retrieval_latency_ms} trace={res.trace_id[:8]}')
print('smoke: OK')
"@
