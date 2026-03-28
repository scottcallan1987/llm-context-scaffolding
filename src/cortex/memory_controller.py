"""Memory Controller: orchestrates the 3-tier cognitive cortex.

Handles:
- Adding entries to working memory
- Promoting evicted entries to episodic memory
- Crystallizing repeated patterns from episodic to semantic
- Cross-tier queries
"""

import logging
import uuid
from typing import Optional

from .episodic_memory import Episode, EpisodicMemoryStore
from .semantic_memory import KnowledgeUnit, SemanticMemoryStore
from .working_memory import (
    CompressionResult,
    MemoryCategory,
    MemoryEntry,
    WorkingMemory,
)

logger = logging.getLogger(__name__)


class MemoryController:
    """Central controller for the 3-tier cognitive cortex."""

    def __init__(
        self,
        working_memory: Optional[WorkingMemory] = None,
        episodic_store: Optional[EpisodicMemoryStore] = None,
        semantic_store: Optional[SemanticMemoryStore] = None,
        session_id: Optional[str] = None,
    ):
        self.working = working_memory or WorkingMemory()
        self.episodic = episodic_store
        self.semantic = semantic_store
        self.session_id = session_id or str(uuid.uuid4())[:8]
        self._promotion_count = 0
        self._crystallization_count = 0

    async def record(
        self,
        category: MemoryCategory,
        content: str,
        importance: float = 1.0,
    ) -> Optional[CompressionResult]:
        """Record a new memory entry. May trigger compression and promotion."""
        entry = MemoryEntry(
            id=str(uuid.uuid4())[:8],
            category=category,
            content=content,
            importance=importance,
        )
        result = self.working.add(entry)

        # If compression happened, promote evicted entries to episodic
        if result and result.evicted and self.episodic:
            await self._promote(result.evicted)

        return result

    async def _promote(self, entries: list[MemoryEntry]) -> None:
        """Promote evicted working memory entries to episodic memory."""
        for entry in entries:
            episode = Episode(
                id=str(uuid.uuid4())[:8],
                session_id=self.session_id,
                category=entry.category.value,
                content=entry.content,
                importance=entry.importance,
            )
            try:
                await self.episodic.store(episode)
                self._promotion_count += 1
            except Exception as e:
                logger.warning("Failed to promote entry: %s", e)

    async def crystallize(
        self,
        summary: str,
        files: list[str],
        decisions: list[str],
    ) -> Optional[KnowledgeUnit]:
        """Crystallize task completion into semantic memory (WriteBack)."""
        if not self.semantic:
            return None
        try:
            unit = await self.semantic.write_back(summary, files, decisions)
            self._crystallization_count += 1
            return unit
        except Exception as e:
            logger.warning("Crystallization failed: %s", e)
            return None

    async def query_all_tiers(self, query: str, limit: int = 5) -> dict:
        """Query across all memory tiers."""
        results: dict = {
            "working": [],
            "episodic": [],
            "semantic": [],
        }

        # Tier 1: Working memory (keyword search)
        query_lower = query.lower()
        for entry in self.working.get_entries():
            if query_lower in entry.content.lower():
                results["working"].append(entry)

        # Tier 2: Episodic (semantic search)
        if self.episodic:
            try:
                episodes = await self.episodic.query(query, limit=limit)
                results["episodic"] = episodes
            except Exception:
                pass

        # Tier 3: Semantic (semantic search)
        if self.semantic:
            try:
                units = await self.semantic.query(query, limit=limit)
                results["semantic"] = units
            except Exception:
                pass

        return results

    def get_stats(self) -> dict:
        """Get memory system statistics."""
        return {
            "working_entries": len(self.working.get_entries()),
            "working_tokens": self.working.current_tokens,
            "working_utilization": round(self.working.utilization, 2),
            "compressions": self.working.compression_count,
            "promotions": self._promotion_count,
            "crystallizations": self._crystallization_count,
            "session_id": self.session_id,
        }

    async def close(self) -> None:
        """Clean up resources."""
        if self.episodic:
            await self.episodic.close()
        if self.semantic:
            await self.semantic.close()
