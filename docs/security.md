# Security and privacy

[← Back to README](../README.md)

## Security / privacy

- Only the two allowlisted globs are indexed. `.env`, `.mcp.json`, settings,
  credentials and every other file are refused at the loader.
- Document text is treated as data; embedded instructions are ignored.
- `.env` is gitignored; only `.env.example` (no real secrets) is committed.
- Config snapshots serialize secrets as booleans only — never values.
- Sending corpus content to Langfuse cloud requires explicit human approval;
  trace payloads are redacted by default (`RAG_TRACE_REDACT=true`).

[← Back to README](../README.md)
