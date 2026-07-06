// Idempotent Document upsert. Every value is a query PARAMETER — no user input
// is ever concatenated into the query text.
// $rows: [{path, document_type, date, agent, content_hash}]
UNWIND $rows AS row
MERGE (d:Document {path: row.path})
SET d.document_type = row.document_type,
    d.date          = row.date,
    d.agent         = row.agent,
    d.content_hash  = row.content_hash
