"""Central configuration. Loaded from environment / .env.

Every optional dependency (generation LLM, evaluator, Langfuse, Docker) is
absence-safe: missing config degrades to abstain / BLOCKED / JSON-fallback,
never a crash.
"""
from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Corpus
    RAG_WORKSPACE_ROOT: str = ""

    # Qdrant
    RAG_QDRANT_PROFILE: str = "local"  # local | server
    RAG_QDRANT_PATH: str = ".qdrant_local"
    RAG_QDRANT_URL: str = "http://localhost:6333"
    RAG_COLLECTION: str = "agent_corpus"

    # Models
    RAG_EMBED_MODEL: str = "BAAI/bge-m3"
    RAG_RERANK_MODEL: str = "BAAI/bge-reranker-v2-m3"

    # Retrieval
    RAG_TOP_K_RETRIEVE: int = 20
    RAG_TOP_K_RERANK: int = 10
    RAG_TOP_K_CONTEXT: int = 5
    RAG_SEED: int = 42

    # Generation
    RAG_GEN_PROVIDER: str = "none"  # none | anthropic | openai | deepseek
    RAG_GEN_MODEL: str = "claude-haiku-4-5-20251001"
    ANTHROPIC_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    DEEPSEEK_API_KEY: str = ""
    DEEPSEEK_BASE_URL: str = "https://api.deepseek.com"
    GEMINI_API_KEY: str = ""
    GEMINI_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta/openai/"

    # Evaluator
    RAG_EVAL_PROVIDER: str = "none"
    RAG_EVAL_MODEL: str = "claude-haiku-4-5-20251001"

    # Langfuse
    LANGFUSE_ENABLED: bool = False
    LANGFUSE_HOST: str = "https://cloud.langfuse.com"
    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: str = ""
    RAG_TRACE_REDACT: bool = True

    # ---- Derived capability flags (never expose secret VALUES) ----
    @property
    def workspace_root(self) -> Path:
        return Path(self.RAG_WORKSPACE_ROOT).expanduser()

    @property
    def generation_enabled(self) -> bool:
        return self._provider_key(self.RAG_GEN_PROVIDER) != ""

    @property
    def evaluator_enabled(self) -> bool:
        return self._provider_key(self.RAG_EVAL_PROVIDER) != ""

    def _provider_key(self, provider: str) -> str:
        if provider == "anthropic":
            return self.ANTHROPIC_API_KEY
        if provider == "openai":
            return self.OPENAI_API_KEY
        if provider == "deepseek":
            return self.DEEPSEEK_API_KEY
        if provider == "gemini":
            return self.GEMINI_API_KEY
        return ""

    @property
    def langfuse_configured(self) -> bool:
        return bool(
            self.LANGFUSE_ENABLED
            and self.LANGFUSE_PUBLIC_KEY
            and self.LANGFUSE_SECRET_KEY
        )

    def redacted_snapshot(self) -> dict:
        """Config snapshot for artifacts. Secret values become booleans only."""
        return {
            "qdrant_profile": self.RAG_QDRANT_PROFILE,
            "collection": self.RAG_COLLECTION,
            "embed_model": self.RAG_EMBED_MODEL,
            "rerank_model": self.RAG_RERANK_MODEL,
            "top_k_retrieve": self.RAG_TOP_K_RETRIEVE,
            "top_k_rerank": self.RAG_TOP_K_RERANK,
            "top_k_context": self.RAG_TOP_K_CONTEXT,
            "seed": self.RAG_SEED,
            "gen_provider": self.RAG_GEN_PROVIDER,
            "gen_model": self.RAG_GEN_MODEL if self.generation_enabled else None,
            "generation_enabled": self.generation_enabled,
            "eval_provider": self.RAG_EVAL_PROVIDER,
            "evaluator_enabled": self.evaluator_enabled,
            "langfuse_configured": self.langfuse_configured,
            "trace_redact": self.RAG_TRACE_REDACT,
        }


_settings: Settings | None = None


def get_settings(reload: bool = False) -> Settings:
    global _settings
    if _settings is None or reload:
        _settings = Settings()
    return _settings
