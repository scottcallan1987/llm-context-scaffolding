"""Tier 2: Episodic Memory - session-scoped events in Qdrant.

Stores episodes (decisions, errors, file reads, votes) during a task.
Supports semantic similarity queries, auto-expiry, and context rebuilding.
"""

import hashlib
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

DEFAULT_EXPIRY_DAYS = 28


@dataclass
class Episode:
    """A single episodic memory entry."""

    id: str
    session_id: str
    category: str  # MemoryCategory value
    content: str
    importance: float = 1.0
    created_at: datetime = field(default_factory=datetime.now)
    expires_at: Optional[datetime] = None
    access_count: int = 0
    embedding: Optional[list[float]] = None

    def __post_init__(self):
        if self.expires_at is None:
            self.expires_at = self.created_at + timedelta(days=DEFAULT_EXPIRY_DAYS)

    def to_dict(self) -> dict:
        """Serialize to dict for Qdrant payload."""
        return {
            "id": self.id,
            "session_id": self.session_id,
            "category": self.category,
            "content": self.content,
            "importance": self.importance,
            "created_at": self.created_at.isoformat(),
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "access_count": self.access_count,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Episode":
        """Deserialize from Qdrant payload."""
        return cls(
            id=data["id"],
            session_id=data["session_id"],
            category=data["category"],
            content=data["content"],
            importance=data.get("importance", 1.0),
            created_at=datetime.fromisoformat(data["created_at"]),
            expires_at=(
                datetime.fromisoformat(data["expires_at"])
                if data.get("expires_at")
                else None
            ),
            access_count=data.get("access_count", 0),
        )

    @property
    def token_estimate(self) -> int:
        """Rough token estimate for this episode's content."""
        return len(self.content) // 4 + 1


class EpisodicMemoryStore:
    """Manages session-scoped episodic memories in Qdrant.

    Uses Qdrant + Ollama embedding pattern for vector storage.
    """

    COLLECTION = "cortex_episodic"
    EMBEDDING_DIM = 768

    def __init__(
        self,
        qdrant_host: str = "http://localhost:6333",
        ollama_host: str = "http://localhost:11434",
        embedding_model: str = "nomic-embed-text",
    ):
        self.qdrant_host = qdrant_host.rstrip("/")
        self.ollama_host = ollama_host.rstrip("/")
        self.embedding_model = embedding_model
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=60.0)
        return self._client

    async def _get_embedding(self, text: str) -> list[float]:
        """Get embedding via Ollama API."""
        client = await self._get_client()
        try:
            response = await client.post(
                f"{self.ollama_host}/api/embeddings",
                json={"model": self.embedding_model, "prompt": text},
            )
            response.raise_for_status()
            return response.json().get("embedding", [])
        except Exception:
            logger.exception("Failed to get embedding")
            return []

    async def ensure_collection(self) -> None:
        """Ensure the Qdrant collection exists."""
        client = await self._get_client()

        try:
            response = await client.get(
                f"{self.qdrant_host}/collections/{self.COLLECTION}"
            )
            if response.status_code == 200:
                return
        except Exception:
            pass

        try:
            await client.put(
                f"{self.qdrant_host}/collections/{self.COLLECTION}",
                json={
                    "vectors": {
                        "size": self.EMBEDDING_DIM,
                        "distance": "Cosine",
                    }
                },
            )
        except Exception:
            logger.exception("Failed to create collection %s", self.COLLECTION)

    async def store(self, episode: Episode) -> None:
        """Store an episode in Qdrant."""
        embedding = await self._get_embedding(episode.content)
        if not embedding:
            return

        episode.embedding = embedding

        client = await self._get_client()
        point_id = int(hashlib.md5(episode.id.encode()).hexdigest()[:8], 16)

        try:
            await client.put(
                f"{self.qdrant_host}/collections/{self.COLLECTION}/points",
                json={
                    "points": [
                        {
                            "id": point_id,
                            "vector": embedding,
                            "payload": episode.to_dict(),
                        }
                    ]
                },
            )
        except Exception:
            logger.exception("Failed to store episode %s", episode.id)

    async def query(
        self,
        text: str,
        session_id: Optional[str] = None,
        limit: int = 5,
    ) -> list[Episode]:
        """Query episodes by semantic similarity."""
        embedding = await self._get_embedding(text)
        if not embedding:
            return []

        client = await self._get_client()

        search_body: dict = {
            "vector": embedding,
            "limit": limit,
            "with_payload": True,
        }

        if session_id:
            search_body["filter"] = {
                "must": [
                    {"key": "session_id", "match": {"value": session_id}}
                ]
            }

        try:
            response = await client.post(
                f"{self.qdrant_host}/collections/{self.COLLECTION}/points/search",
                json=search_body,
            )
            response.raise_for_status()
            results = response.json().get("result", [])
            return [
                Episode.from_dict(r.get("payload", {}))
                for r in results
            ]
        except Exception:
            logger.exception("Failed to query episodes")
            return []

    async def get_session(self, session_id: str) -> list[Episode]:
        """Get all episodes for a given session."""
        client = await self._get_client()

        try:
            response = await client.post(
                f"{self.qdrant_host}/collections/{self.COLLECTION}/points/scroll",
                json={
                    "filter": {
                        "must": [
                            {"key": "session_id", "match": {"value": session_id}}
                        ]
                    },
                    "limit": 100,
                    "with_payload": True,
                },
            )
            response.raise_for_status()
            points = response.json().get("result", {}).get("points", [])
            episodes = [
                Episode.from_dict(p.get("payload", {}))
                for p in points
            ]
            episodes.sort(key=lambda e: e.created_at)
            return episodes
        except Exception:
            logger.exception("Failed to get session %s", session_id)
            return []

    async def rebuild_context(
        self, session_id: str, max_tokens: int = 4000
    ) -> list[Episode]:
        """Get most important episodes for rebuilding working memory.

        Returns episodes sorted by importance, fitting within max_tokens.
        """
        episodes = await self.get_session(session_id)
        if not episodes:
            return []

        # Sort by importance (highest first)
        episodes.sort(key=lambda e: e.importance, reverse=True)

        selected = []
        running_tokens = 0

        for episode in episodes:
            if running_tokens + episode.token_estimate <= max_tokens:
                selected.append(episode)
                running_tokens += episode.token_estimate

        return selected

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None
