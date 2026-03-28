"""Tier 1: Working Memory - the active context scratchpad.

Tracks what's currently in the model's context window.
Provides autonomous compression when context grows too large.
Compressed insights get promoted to Tier 2 (episodic memory).
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


class MemoryCategory(Enum):
    DECISION = "decision"
    ERROR = "error"
    ACTION = "action"
    FILE_READ = "file_read"
    TOOL_RESULT = "tool_result"
    PLAN_STEP = "plan_step"


# Priority order: decisions > errors > actions > tool results > file reads
CATEGORY_PRIORITY = {
    MemoryCategory.DECISION: 5,
    MemoryCategory.ERROR: 4,
    MemoryCategory.PLAN_STEP: 3,
    MemoryCategory.ACTION: 2,
    MemoryCategory.TOOL_RESULT: 1,
    MemoryCategory.FILE_READ: 0,
}


@dataclass
class MemoryEntry:
    """A single item in working memory."""
    id: str
    category: MemoryCategory
    content: str
    importance: float = 1.0  # 0.0 to 5.0
    created_at: datetime = field(default_factory=datetime.now)
    token_estimate: int = 0

    def __post_init__(self):
        if self.token_estimate == 0:
            self.token_estimate = len(self.content) // 4 + 1


@dataclass
class CompressionResult:
    """Result of a compression operation."""
    entries_before: int
    entries_after: int
    tokens_before: int
    tokens_after: int
    evicted: list[MemoryEntry] = field(default_factory=list)
    summary: str = ""


class WorkingMemory:
    """Manages the active context window as a priority-based memory."""

    def __init__(self, max_tokens: int = 8000, compression_threshold: float = 0.8):
        self.max_tokens = max_tokens
        self.compression_threshold = compression_threshold
        self._entries: list[MemoryEntry] = []
        self._compression_count = 0

    @property
    def current_tokens(self) -> int:
        return sum(e.token_estimate for e in self._entries)

    @property
    def utilization(self) -> float:
        return self.current_tokens / self.max_tokens if self.max_tokens > 0 else 0

    @property
    def compression_count(self) -> int:
        return self._compression_count

    def add(self, entry: MemoryEntry) -> Optional[CompressionResult]:
        """Add entry to working memory. Triggers compression if threshold exceeded."""
        self._entries.append(entry)
        if self.utilization >= self.compression_threshold:
            return self.compress()
        return None

    def get_entries(self, category: Optional[MemoryCategory] = None) -> list[MemoryEntry]:
        """Get entries, optionally filtered by category."""
        if category:
            return [e for e in self._entries if e.category == category]
        return list(self._entries)

    def compress(self) -> CompressionResult:
        """Compress working memory by evicting lowest-priority entries."""
        self._compression_count += 1
        entries_before = len(self._entries)
        tokens_before = self.current_tokens

        # Sort by priority (category priority * importance), keep highest
        scored = [
            (CATEGORY_PRIORITY.get(e.category, 0) * e.importance, e)
            for e in self._entries
        ]
        scored.sort(key=lambda x: x[0], reverse=True)

        # Keep entries until we're at 50% capacity
        target = self.max_tokens // 2
        kept = []
        evicted = []
        running_tokens = 0

        for score, entry in scored:
            if running_tokens + entry.token_estimate <= target:
                kept.append(entry)
                running_tokens += entry.token_estimate
            else:
                evicted.append(entry)

        self._entries = kept

        return CompressionResult(
            entries_before=entries_before,
            entries_after=len(kept),
            tokens_before=tokens_before,
            tokens_after=self.current_tokens,
            evicted=evicted,
            summary=f"Compressed {entries_before} -> {len(kept)} entries, "
                     f"{tokens_before} -> {self.current_tokens} tokens",
        )

    def clear(self) -> list[MemoryEntry]:
        """Clear all entries, returning them for archival."""
        entries = list(self._entries)
        self._entries.clear()
        return entries

    def to_context_string(self) -> str:
        """Render working memory as a context string for the model."""
        if not self._entries:
            return ""
        lines = ["## Working Memory"]
        for entry in self._entries:
            prefix = f"[{entry.category.value}]"
            lines.append(f"- {prefix} {entry.content}")
        return "\n".join(lines)
