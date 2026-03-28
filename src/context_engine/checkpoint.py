"""Semantic Checkpoint Manager.

After each plan step completes, writes a ~200-token checkpoint to Qdrant
collection `checkpoints`. Future steps retrieve these instead of
raw conversation history. The agent's "memory" of what it did is
compressed, queryable, and never rots.
"""

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import httpx

CHECKPOINT_COLLECTION = "scaffolding_checkpoints"
CHECKPOINT_VECTOR_SIZE = 768


@dataclass
class SemanticCheckpoint:
    """A compressed record of what happened during a plan step."""

    step_id: str
    step_description: str
    summary: str
    files_changed: list[str]
    tests_results: dict[str, str]  # test_name -> PASS/FAIL
    decisions: list[str]
    task_id: str
    timestamp: str = ""
    checkpoint_id: str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.utcnow().isoformat()
        if not self.checkpoint_id:
            self.checkpoint_id = str(uuid.uuid4())

    def to_text(self) -> str:
        """Produce compact text for embedding (~200 tokens)."""
        test_lines = ", ".join(
            f"{name} {status}" for name, status in self.tests_results.items()
        )
        files_str = ", ".join(self.files_changed)
        decisions_str = "; ".join(self.decisions) if self.decisions else "None"

        return (
            f"Step {self.step_id} complete: {self.step_description}\n"
            f"Summary: {self.summary}\n"
            f"Changed: {files_str}\n"
            f"Tests: {test_lines}\n"
            f"Decisions: {decisions_str}"
        )

    def to_dict(self) -> dict:
        """Serialize to dict for Qdrant payload."""
        return {
            "checkpoint_id": self.checkpoint_id,
            "step_id": self.step_id,
            "step_description": self.step_description,
            "summary": self.summary,
            "files_changed": self.files_changed,
            "tests_results": self.tests_results,
            "decisions": self.decisions,
            "task_id": self.task_id,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SemanticCheckpoint":
        """Deserialize from Qdrant payload."""
        return cls(
            step_id=data["step_id"],
            step_description=data["step_description"],
            summary=data["summary"],
            files_changed=data["files_changed"],
            tests_results=data["tests_results"],
            decisions=data["decisions"],
            task_id=data["task_id"],
            timestamp=data.get("timestamp", ""),
            checkpoint_id=data.get("checkpoint_id", ""),
        )


class CheckpointManager:
    """Manages semantic checkpoints in Qdrant."""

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
            return []

    async def ensure_collection(self) -> None:
        """Ensure the checkpoints Qdrant collection exists."""
        client = await self._get_client()

        try:
            response = await client.get(
                f"{self.qdrant_host}/collections/{CHECKPOINT_COLLECTION}"
            )
            if response.status_code == 200:
                return
        except Exception:
            pass

        try:
            await client.put(
                f"{self.qdrant_host}/collections/{CHECKPOINT_COLLECTION}",
                json={
                    "vectors": {
                        "size": CHECKPOINT_VECTOR_SIZE,
                        "distance": "Cosine",
                    }
                },
            )
        except Exception:
            pass

    async def write_checkpoint(
        self, checkpoint: SemanticCheckpoint
    ) -> Optional[str]:
        """Write a checkpoint to Qdrant.

        Args:
            checkpoint: The semantic checkpoint to store

        Returns:
            The checkpoint_id if successful, None otherwise
        """
        text = checkpoint.to_text()
        embedding = await self._get_embedding(text)
        if not embedding:
            return None

        client = await self._get_client()
        try:
            await client.put(
                f"{self.qdrant_host}/collections/{CHECKPOINT_COLLECTION}/points",
                json={
                    "points": [
                        {
                            "id": checkpoint.checkpoint_id,
                            "vector": embedding,
                            "payload": checkpoint.to_dict(),
                        }
                    ]
                },
            )
            return checkpoint.checkpoint_id
        except Exception:
            return None

    async def read_checkpoints(
        self, task_id: str, limit: int = 20
    ) -> list[SemanticCheckpoint]:
        """Read all checkpoints for a given task.

        Args:
            task_id: The task identifier to filter by
            limit: Maximum number of checkpoints to return

        Returns:
            List of checkpoints ordered by timestamp
        """
        client = await self._get_client()
        try:
            response = await client.post(
                f"{self.qdrant_host}/collections/{CHECKPOINT_COLLECTION}/points/scroll",
                json={
                    "filter": {
                        "must": [
                            {
                                "key": "task_id",
                                "match": {"value": task_id},
                            }
                        ]
                    },
                    "limit": limit,
                    "with_payload": True,
                },
            )
            response.raise_for_status()
            points = response.json().get("result", {}).get("points", [])
            checkpoints = []
            for point in points:
                payload = point.get("payload", {})
                checkpoints.append(SemanticCheckpoint.from_dict(payload))
            # Sort by timestamp
            checkpoints.sort(key=lambda c: c.timestamp)
            return checkpoints
        except Exception:
            return []

    async def search_relevant(
        self, query_text: str, limit: int = 5
    ) -> list[SemanticCheckpoint]:
        """Search for checkpoints relevant to a query.

        Args:
            query_text: Text to search for semantically
            limit: Maximum number of results

        Returns:
            List of relevant checkpoints ordered by similarity
        """
        embedding = await self._get_embedding(query_text)
        if not embedding:
            return []

        client = await self._get_client()
        try:
            response = await client.post(
                f"{self.qdrant_host}/collections/{CHECKPOINT_COLLECTION}/points/search",
                json={
                    "vector": embedding,
                    "limit": limit,
                    "with_payload": True,
                },
            )
            response.raise_for_status()
            results = response.json().get("result", [])
            return [
                SemanticCheckpoint.from_dict(r.get("payload", {}))
                for r in results
            ]
        except Exception:
            return []

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None
