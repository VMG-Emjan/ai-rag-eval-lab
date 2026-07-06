// Idempotent Entity upsert. Entity.id is deterministic (type + canonical_name).
// $rows: [{id, canonical_name, name, type}]
UNWIND $rows AS row
MERGE (e:Entity {id: row.id})
SET e.canonical_name = row.canonical_name,
    e.name           = row.name,
    e.type           = row.type
