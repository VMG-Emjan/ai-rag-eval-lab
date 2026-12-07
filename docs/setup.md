# Setup and commands

[← Back to README](../README.md)

## Setup

```powershell
cd ai-rag-eval-lab
.\scripts\setup.ps1        # venv + pip install -e .[dev] + .env from example
```

First run downloads the two HF models (~4.6 GB) — needs internet.

## Commands

```powershell
.\scripts\smoke.ps1        # ingest corpus (local Qdrant) + sample queries + idempotency check
.\scripts\eval.ps1         # golden-set eval + pytest -> artifacts/<run-id>/
.\scripts\qdrant-server.ps1  # (A-path) start Docker Qdrant; blocks if daemon down
py -m pytest -q            # unit tests (no model download needed)
uvicorn rag_eval.api:app   # FastAPI: /health /ingest /query
```

[← Back to README](../README.md)
