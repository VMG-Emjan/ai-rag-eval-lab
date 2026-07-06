// Idempotent Chunk upsert + HAS_CHUNK edge to its Document.
// Chunk.id is the SAME deterministic UUIDv5 used for the Qdrant point id, so the
// graph and the vector store address chunks identically.
// $rows: [{id, source_path, heading, chunk_index, content, content_hash, embedding}]
UNWIND $rows AS row
MERGE (d:Document {path: row.source_path})
MERGE (c:Chunk {id: row.id})
SET c.source_path  = row.source_path,
    c.heading      = row.heading,
    c.chunk_index  = row.chunk_index,
    c.content      = row.content,
    c.content_hash = row.content_hash,
    c.embedding    = row.embedding
MERGE (d)-[:HAS_CHUNK]->(c)
