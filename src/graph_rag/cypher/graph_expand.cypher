// Vector-seeded graph expansion.
//
// Start from the chunks returned by the Neo4j vector index ($seed_ids), walk to
// the entities they MENTION, then across 0..H RELATES_TO hops to related
// entities, and back down to the chunks that mention THOSE entities. This reaches
// context in OTHER documents that pure vector similarity misses.
//
//   *0..H  →  0 hops = a chunk sharing the SAME entity;
//             1..H hops = a chunk about a RELATED entity.
//
// The hop bound {0..H} is the ONLY non-parameter value: Cypher cannot parametrize
// a variable-length bound, so neo4j_store injects a validated int() there and
// nothing else. Every other value ($seed_ids, $limit) is a bound parameter.
//
// Bridging only happens through DISCRIMINATIVE entities ($link_types, e.g.
// tech/agent). Generic entities (date, tag) stay in the graph for provenance but
// are NOT used as expansion bridges — otherwise every entry sharing a date would
// fan out as noise and bury the meaningful multi-hop signal.
//
// Params: $seed_ids (list<string>), $limit (int), $link_types (list<string>).
UNWIND $seed_ids AS sid
MATCH p = (seed:Chunk {id: sid})-[:MENTIONS]->(e0:Entity)
          -[:RELATES_TO*0..__HOP__]->(e1:Entity)<-[:MENTIONS]-(c:Chunk)
WHERE c.id <> sid AND e0.type IN $link_types AND e1.type IN $link_types
WITH c, seed, p, length(p) AS plen,
     [n IN nodes(p) WHERE n:Entity | n.canonical_name] AS path_entities
RETURN c.id AS id,
       c.source_path AS source_path,
       c.heading AS heading,
       c.chunk_index AS chunk_index,
       c.content AS content,
       collect(DISTINCT seed.id)[0] AS seed_id,
       min(plen) AS min_len,
       collect(DISTINCT path_entities)[0] AS path_entities,
       count(DISTINCT seed.id) AS seed_hits
ORDER BY min_len ASC, seed_hits DESC
LIMIT $limit
