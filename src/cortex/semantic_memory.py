"""Tier 3: Semantic Memory - persistent project-lifetime knowledge.

Stores knowledge units (patterns, architectural intent, contracts).
Supports WriteBack-RAG enrichment: after successful tasks, distills and
writes back compact knowledge for future retrieval.
"""

import hashlib
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import httpx

logger = logging.getLogger(__name__)


@dataclass
class KnowledgeUnit:
    """A unit of persistent semantic knowledge."""

    id: str
    content: str
    source_type: str  # "task_completion", "git_history", "architectural_intent"
    source_ref: str  # task ID or commit hash
    importance: float = 1.0
    created_at: datetime = field(default_factory=datetime.now)
    last_accessed: Optional[datetime] = None
    access_count: int = 0
    embedding: Optional[list[float]] = None

    def to_dict(self) -> dict:
        """Serialize to dict for Qdrant payload."""
        return {
            "id": self.id,
            "content": self.content,
            "source_type": self.source_type,
            "source_ref": self.source_ref,
            "importance": self.importance,
            "created_at": self.created_at.isoformat(),
            "last_accessed": (
                self.last_accessed.isoformat() if self.last_accessed else None
            ),
            "access_count": self.access_count,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "KnowledgeUnit":
        """Deserialize from Qdrant payload."""
        return cls(
            id=data["id"],
            content=data["content"],
            source_type=data["source_type"],
            source_ref=data["source_ref"],
            importance=data.get("importance", 1.0),
            created_at=datetime.fromisoformat(data["created_at"]),
            last_accessed=(
                datetime.fromisoformat(data["last_accessed"])
                if data.get("last_accessed")
                else None
            ),
            access_count=data.get("access_count", 0),
        )


class SemanticMemoryStore:
    """Manages persistent semantic knowledge in Qdrant.

    Uses Qdrant + Ollama embedding pattern for vector storage.
    """

    COLLECTION = "cortex_semantic"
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

    async def store(self, unit: KnowledgeUnit) -> None:
        """Store a knowledge unit in Qdrant."""
        embedding = await self._get_embedding(unit.content)
        if not embedding:
            return

        unit.embedding = embedding

        client = await self._get_client()
        point_id = int(hashlib.md5(unit.id.encode()).hexdigest()[:8], 16)

        try:
            await client.put(
                f"{self.qdrant_host}/collections/{self.COLLECTION}/points",
                json={
                    "points": [
                        {
                            "id": point_id,
                            "vector": embedding,
                            "payload": unit.to_dict(),
                        }
                    ]
                },
            )
        except Exception:
            logger.exception("Failed to store knowledge unit %s", unit.id)

    async def query(
        self,
        text: str,
        limit: int = 5,
        source_type: Optional[str] = None,
    ) -> list[KnowledgeUnit]:
        """Query knowledge units by semantic similarity."""
        embedding = await self._get_embedding(text)
        if not embedding:
            return []

        client = await self._get_client()

        search_body: dict = {
            "vector": embedding,
            "limit": limit,
            "with_payload": True,
        }

        if source_type:
            search_body["filter"] = {
                "must": [
                    {"key": "source_type", "match": {"value": source_type}}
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
                KnowledgeUnit.from_dict(r.get("payload", {}))
                for r in results
            ]
        except Exception:
            logger.exception("Failed to query semantic memory")
            return []

    async def write_back(
        self,
        task_summary: str,
        files_changed: list[str],
        decisions: list[str],
    ) -> KnowledgeUnit:
        """WriteBack-RAG: distill task completion into compact knowledge unit.

        After a successful task, compresses the key learnings into a
        persistent knowledge unit that future tasks can retrieve.

        Args:
            task_summary: Summary of what the task accomplished.
            files_changed: List of files that were modified.
            decisions: Key decisions made during the task.

        Returns:
            The created KnowledgeUnit.
        """
        # Build compact content from task completion data
        files_str = ", ".join(files_changed) if files_changed else "none"
        decisions_str = "; ".join(decisions) if decisions else "none"

        content = (
            f"Task: {task_summary}\n"
            f"Files: {files_str}\n"
            f"Decisions: {decisions_str}"
        )

        unit = KnowledgeUnit(
            id=str(uuid.uuid4()),
            content=content,
            source_type="task_completion",
            source_ref=f"writeback_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            importance=2.0,  # WriteBack units get elevated importance
        )

        await self.store(unit)
        return unit

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None
