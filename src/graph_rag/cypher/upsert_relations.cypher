// Entity -[:RELATES_TO]-> Entity. The relationship TYPE is fixed (RELATES_TO);
// the semantic kind lives in the `kind` PROPERTY. We never build a dynamic
// relationship type from raw corpus text (that would be an injection + schema
// explosion vector). Provenance travels on the edge.
// $rows: [{src_id, dst_id, kind, source_chunk_id, confidence, extractor, extractor_version}]
UNWIND $rows AS row
MATCH (a:Entity {id: row.src_id})
MATCH (b:Entity {id: row.dst_id})
MERGE (a)-[r:RELATES_TO {kind: row.kind, source_chunk_id: row.source_chunk_id}]->(b)
SET r.confidence        = row.confidence,
    r.extractor         = row.extractor,
    r.extractor_version = row.extractor_version
