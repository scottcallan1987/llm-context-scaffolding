"""Consensus replay with Ebbinghaus forgetting curves.

Stores ensemble disagreements and replays them at scheduled intervals.
Critical disagreements (caught real bugs) replay more frequently.
Over time, the local model learns to predict WHERE the ensemble will disagree.
"""

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional


class Criticality(Enum):
    LOW = 1       # Minor style/preference disagreement
    MEDIUM = 2    # Meaningful technical disagreement
    HIGH = 3      # Caught a real bug or security issue
    CRITICAL = 4  # Prevented a production incident


# Ebbinghaus intervals in days, adjusted by criticality
BASE_INTERVALS = [1, 3, 7, 14, 30, 60, 120]


@dataclass
class ReplayEntry:
    """A stored disagreement scheduled for replay."""
    id: str
    debate_id: str
    topic: str
    disagreement_summary: str
    dissenting_roles: list[str] = field(default_factory=list)
    resolution: str = ""
    criticality: Criticality = Criticality.MEDIUM
    replay_count: int = 0
    created_at: datetime = field(default_factory=datetime.now)
    next_replay_at: Optional[datetime] = None
    last_replayed_at: Optional[datetime] = None

    def __post_init__(self):
        if self.next_replay_at is None:
            self.next_replay_at = self._compute_next_replay()

    def _compute_next_replay(self) -> datetime:
        """Compute next replay time using Ebbinghaus curve."""
        base = self.last_replayed_at or self.created_at
        interval = get_replay_interval(self.replay_count, self.criticality)
        return base + timedelta(days=interval)

    def mark_replayed(self) -> None:
        """Mark this entry as replayed and schedule next."""
        self.replay_count += 1
        self.last_replayed_at = datetime.now()
        self.next_replay_at = self._compute_next_replay()

    def to_context_string(self) -> str:
        """Render as context for the model."""
        return (
            f"Past disagreement ({self.criticality.name}):\n"
            f"Topic: {self.topic}\n"
            f"Disagreement: {self.disagreement_summary}\n"
            f"Resolution: {self.resolution}\n"
            f"Dissenting: {', '.join(self.dissenting_roles)}"
        )


def get_replay_interval(replay_count: int, criticality: Criticality) -> float:
    """Get the next replay interval in days.

    Higher criticality = shorter intervals (replay more often).
    More replays = longer intervals (Ebbinghaus spacing).
    """
    if replay_count >= len(BASE_INTERVALS):
        base = BASE_INTERVALS[-1] * (2 ** (replay_count - len(BASE_INTERVALS) + 1))
    else:
        base = BASE_INTERVALS[replay_count]

    # Criticality multiplier: CRITICAL=0.5x, HIGH=0.75x, MEDIUM=1x, LOW=1.5x
    multipliers = {
        Criticality.CRITICAL: 0.5,
        Criticality.HIGH: 0.75,
        Criticality.MEDIUM: 1.0,
        Criticality.LOW: 1.5,
    }
    multiplier = multipliers.get(criticality, 1.0)
    return base * multiplier


class ConsensusReplayManager:
    """Manages storage and scheduling of consensus replays."""

    def __init__(self):
        self._entries: dict[str, ReplayEntry] = {}

    def store(self, entry: ReplayEntry) -> None:
        """Store a new replay entry."""
        self._entries[entry.id] = entry

    def get_due_replays(self, now: Optional[datetime] = None) -> list[ReplayEntry]:
        """Get all entries due for replay."""
        now = now or datetime.now()
        return [
            e for e in self._entries.values()
            if e.next_replay_at and e.next_replay_at <= now
        ]

    def get_by_criticality(self, min_criticality: Criticality) -> list[ReplayEntry]:
        """Get entries at or above a criticality level."""
        return [
            e for e in self._entries.values()
            if e.criticality.value >= min_criticality.value
        ]

    def replay(self, entry_id: str) -> Optional[ReplayEntry]:
        """Mark an entry as replayed and reschedule."""
        entry = self._entries.get(entry_id)
        if entry:
            entry.mark_replayed()
        return entry

    def get_context_for_step(self, topic: str, max_entries: int = 3) -> list[str]:
        """Get relevant past disagreements as context strings.

        Simple keyword matching. In production, use semantic search.
        """
        topic_lower = topic.lower()
        relevant = []
        for entry in self._entries.values():
            if (topic_lower in entry.topic.lower() or
                topic_lower in entry.disagreement_summary.lower()):
                relevant.append((entry.criticality.value, entry))

        relevant.sort(key=lambda x: x[0], reverse=True)
        return [e.to_context_string() for _, e in relevant[:max_entries]]
