"""Qdrant vector store with idempotent upsert.

Two profiles:
  - local : embedded persistent QdrantClient(path=...) — no Docker needed.
  - server: QdrantClient(url=...) — requires a running Docker Qdrant.

Point IDs are deterministic (see hashing.point_id), so re-ingesting the same
corpus upserts identical points: no duplicates.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import Settings, get_settings
from .hashing import point_id
from .loader import Chunk


@dataclass
class Hit:
    id: str
    score: float
    payload: dict


class VectorStore:
    def __init__(self, settings: Settings | None = None) -> None:
        self.s = settings or get_settings()
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from qdrant_client import QdrantClient

            if self.s.RAG_QDRANT_PROFILE == "server":
                self._client = QdrantClient(url=self.s.RAG_QDRANT_URL)
            else:
                self._client = QdrantClient(path=self.s.RAG_QDRANT_PATH)
        return self._client

    def ensure_collection(self, dim: int) -> None:
        from qdrant_client.models import Distance, VectorParams

        name = self.s.RAG_COLLECTION
        if self.client.collection_exists(name):
            return
        self.client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        from qdrant_client.models import PointStruct

        points = [
            PointStruct(
                id=point_id(c.source_path, c.chunk_index, c.content_hash),
                vector=vec,
                payload=c.payload(),
            )
            for c, vec in zip(chunks, vectors)
        ]
        self.client.upsert(collection_name=self.s.RAG_COLLECTION, points=points)
        return len(points)

    def count(self) -> int:
        return self.client.count(
            collection_name=self.s.RAG_COLLECTION, exact=True
        ).count

    def all_point_ids(self) -> set[str]:
        """Scroll the whole collection and return every stored point id."""
        ids: set[str] = set()
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.s.RAG_COLLECTION,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            ids.update(str(p.id) for p in points)
            if offset is None:
                break
        return ids

    def delete(self, ids: list[str]) -> int:
        if not ids:
            return 0
        from qdrant_client.models import PointIdsList

        self.client.delete(
            collection_name=self.s.RAG_COLLECTION,
            points_selector=PointIdsList(points=ids),
        )
        return len(ids)

    def search(
        self, query_vector: list[float], top_k: int, query_filter=None
    ) -> list[Hit]:
        res = self.client.query_points(
            collection_name=self.s.RAG_COLLECTION,
            query=query_vector,
            limit=top_k,
            with_payload=True,
            query_filter=query_filter,
        ).points
        return [Hit(id=str(p.id), score=float(p.score), payload=p.payload or {}) for p in res]
