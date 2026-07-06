// Uniqueness constraints. Deterministic IDs + these constraints make every
// MERGE idempotent: re-ingesting the same corpus never creates duplicate nodes.
// Statements are split on ';' by neo4j_store and run one at a time.
CREATE CONSTRAINT doc_path IF NOT EXISTS FOR (d:Document) REQUIRE d.path IS UNIQUE;
CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE;
CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE;
