"""Sleep-inspired memory consolidation.

During idle periods, consolidate memories:
- Merge duplicate/similar memories
- Strengthen important ones (high access count)
- Decay stale ones (old, rarely accessed)
- Based on SleepGate paper (Mar 2026): 99.5% retrieval accuracy

Uses cosine similarity to detect duplicates.
Half-life decay: importance halves every 90 days.
"""

import logging
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)

DECAY_HALF_LIFE_DAYS = 90
SIMILARITY_MERGE_THRESHOLD = 0.85


@dataclass
class ConsolidationResult:
    """Result of a consolidation run."""

    merged: int = 0
    strengthened: int = 0
    decayed: int = 0
    removed: int = 0
    duration_seconds: float = 0.0

    @property
    def total_actions(self) -> int:
        return self.merged + self.strengthened + self.decayed + self.removed


def compute_decay(
    importance: float,
    days_old: float,
    half_life: float = DECAY_HALF_LIFE_DAYS,
) -> float:
    """Compute decayed importance using half-life formula."""
    if days_old <= 0:
        return importance
    decay_factor = math.pow(0.5, days_old / half_life)
    return importance * decay_factor


def should_merge(
    similarity: float,
    threshold: float = SIMILARITY_MERGE_THRESHOLD,
) -> bool:
    """Determine if two memories are similar enough to merge."""
    return similarity >= threshold


class SleepConsolidation:
    """Runs memory consolidation during idle periods."""

    def __init__(
        self,
        half_life_days: float = DECAY_HALF_LIFE_DAYS,
        merge_threshold: float = SIMILARITY_MERGE_THRESHOLD,
        min_importance: float = 0.05,
    ):
        self.half_life_days = half_life_days
        self.merge_threshold = merge_threshold
        self.min_importance = min_importance

    def apply_decay(
        self,
        entries: list[dict],
        now: Optional[datetime] = None,
    ) -> ConsolidationResult:
        """Apply time-based decay to a list of memory entries.

        Each entry dict must have: 'importance' (float), 'created_at' (datetime).
        Modifies entries in place. Returns result stats.
        """
        now = now or datetime.now()
        result = ConsolidationResult()
        to_remove = []

        for entry in entries:
            created = entry.get("created_at", now)
            if isinstance(created, str):
                try:
                    created = datetime.fromisoformat(created)
                except ValueError:
                    continue

            days_old = (now - created).total_seconds() / 86400
            original = entry["importance"]
            decayed = compute_decay(original, days_old, self.half_life_days)

            if decayed < self.min_importance:
                to_remove.append(entry)
                result.removed += 1
            elif decayed < original:
                entry["importance"] = round(decayed, 4)
                result.decayed += 1

        for entry in to_remove:
            entries.remove(entry)

        return result

    def strengthen_accessed(
        self,
        entries: list[dict],
        boost: float = 0.1,
    ) -> ConsolidationResult:
        """Strengthen memories that have been accessed frequently.

        Each entry dict must have: 'access_count' (int), 'importance' (float).
        """
        result = ConsolidationResult()
        for entry in entries:
            access_count = entry.get("access_count", 0)
            if access_count > 0:
                # Logarithmic boost based on access count
                boost_amount = boost * math.log1p(access_count)
                entry["importance"] = min(5.0, entry["importance"] + boost_amount)
                result.strengthened += 1
        return result

    def find_merge_candidates(
        self,
        entries: list[dict],
        embeddings: list[list[float]],
    ) -> list[tuple[int, int, float]]:
        """Find pairs of entries that are similar enough to merge.

        Returns list of (idx_a, idx_b, similarity) tuples.
        """
        candidates = []
        n = len(entries)
        for i in range(n):
            for j in range(i + 1, n):
                sim = self._cosine_similarity(embeddings[i], embeddings[j])
                if should_merge(sim, self.merge_threshold):
                    candidates.append((i, j, sim))
        # Sort by similarity descending
        candidates.sort(key=lambda x: x[2], reverse=True)
        return candidates

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two vectors."""
        if len(a) != len(b) or not a:
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
