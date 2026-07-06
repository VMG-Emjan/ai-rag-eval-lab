// Neo4j-native KNN over the Chunk.embedding vector index.
// All inputs are parameters: $index_name (string), $top_k (int),
// $query_embedding (list<float>, locally produced by BGE-M3).
CALL db.index.vector.queryNodes($index_name, $top_k, $query_embedding)
YIELD node, score
RETURN node.id AS id,
       node.source_path AS source_path,
       node.heading AS heading,
       node.chunk_index AS chunk_index,
       node.content AS content,
       score
ORDER BY score DESC
