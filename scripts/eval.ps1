# eval.ps1 — run golden-set eval + pytest, write artifacts/<run-id>/.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = ".\.venv\Scripts\python.exe"

$golden = "data\golden\golden_set.jsonl"
if (-not (Test-Path $golden)) { throw "golden set not found: $golden" }

# Ensure corpus is ingested first.
& $py -c "from rag_eval.ingest import run_ingest; r=run_ingest(); print('ingested points:', r.points_after)"

# Run eval; capture the run-id it prints.
$runId = & $py -c @"
from pathlib import Path
from rag_eval.evaluate import run_eval
s = run_eval(Path('data/golden/golden_set.jsonl'))
print(s['run_id'])
"@
$runId = ($runId | Select-Object -Last 1).Trim()
Write-Host "eval run-id: $runId"

# Capture pytest output into the same artifact folder.
$artDir = "artifacts\$runId"
if (-not (Test-Path $artDir)) { New-Item -ItemType Directory -Path $artDir | Out-Null }
& $py -m pytest -q > "$artDir\test-output.txt" 2>&1
Write-Host "pytest output -> $artDir\test-output.txt"
Write-Host "artifacts -> $artDir"
Get-Content "$artDir\eval-report.md"
