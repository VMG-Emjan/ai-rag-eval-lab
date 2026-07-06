# qdrant-server.ps1 — start Docker Qdrant for the production-shaped profile.
# Reports the daemon as a blocker if it is not running; does NOT fake success.
$ErrorActionPreference = "Stop"

docker info --format '{{.ServerVersion}}' | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Error "Docker daemon not running. Start Docker Desktop, then re-run. (A-level Qdrant server profile is BLOCKED until then.)"
    exit 1
}

$name = "qdrant-rageval"
$existing = docker ps -aq -f "name=$name"
if ($existing) {
    docker start $name | Out-Null
} else {
    docker run -d --name $name -p 6333:6333 -p 6334:6334 `
        -v "${PWD}\.qdrant_server:/qdrant/storage" qdrant/qdrant:v1.12.1 | Out-Null
}
Write-Host "Qdrant server up on http://localhost:6333"
Write-Host "Set RAG_QDRANT_PROFILE=server in .env, then re-run ingest + eval."
