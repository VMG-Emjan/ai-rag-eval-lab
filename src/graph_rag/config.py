"""GraphRAG configuration. Reads the same gitignored .env as rag_eval.

Secret values (the Neo4j password) are never echoed into artifacts; only the
URI/user/index NAMES and the numeric retrieval knobs are surfaced.
"""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class GraphSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = ""
    NEO4J_DATABASE: str = "neo4j"
    NEO4J_VECTOR_INDEX: str = "chunk_embeddings"

    # Retrieval knobs (all safe integers; never user-supplied at query time).
    GRAPH_HOP_LIMIT: int = 2
    GRAPH_SEED_TOP_K: int = 10
    GRAPH_EXPAND_LIMIT: int = 50
    GRAPH_RRF_K: int = 60

    @property
    def configured(self) -> bool:
        return bool(self.NEO4J_PASSWORD)

    def redacted_snapshot(self) -> dict:
        """Config for artifacts — password becomes a boolean, never a value."""
        return {
            "neo4j_uri": self.NEO4J_URI,
            "neo4j_user": self.NEO4J_USER,
            "neo4j_database": self.NEO4J_DATABASE,
            "neo4j_vector_index": self.NEO4J_VECTOR_INDEX,
            "neo4j_password_set": bool(self.NEO4J_PASSWORD),
            "hop_limit": self.GRAPH_HOP_LIMIT,
            "seed_top_k": self.GRAPH_SEED_TOP_K,
            "expand_limit": self.GRAPH_EXPAND_LIMIT,
            "rrf_k": self.GRAPH_RRF_K,
        }


_gsettings: GraphSettings | None = None


def get_graph_settings(reload: bool = False) -> GraphSettings:
    global _gsettings
    if _gsettings is None or reload:
        _gsettings = GraphSettings()
    return _gsettings
