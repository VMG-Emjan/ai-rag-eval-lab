// Chunk -[:MENTIONS]-> Entity. Shared entities across chunks are what make
// vector-seeded graph expansion reach related chunks in OTHER documents.
// $rows: [{chunk_id, entity_id}]
UNWIND $rows AS row
MATCH (c:Chunk {id: row.chunk_id})
MATCH (e:Entity {id: row.entity_id})
MERGE (c)-[:MENTIONS]->(e)
