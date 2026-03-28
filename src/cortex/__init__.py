"""Cognitive Cortex: 3-tier memory system.

Tier 1 - Working Memory: active context scratchpad with compression.
Tier 2 - Episodic Memory: session-scoped events in Qdrant.
Tier 3 - Semantic Memory: persistent project-lifetime knowledge with WriteBack.
Git Distiller: intent-to-code mappings from commit history.
Memory Controller: orchestrates all 3 tiers.
Consolidation: sleep-inspired memory merging, decay, and strengthening.
"""

from src.cortex.consolidation import (
    ConsolidationResult,
    SleepConsolidation,
    compute_decay,
    should_merge,
)
from src.cortex.git_distiller import GitDistiller, GitMapping
from src.cortex.memory_controller import MemoryController
from src.cortex.working_memory import (
    CompressionResult,
    MemoryCategory,
    MemoryEntry,
    WorkingMemory,
)

__all__ = [
    "CompressionResult",
    "ConsolidationResult",
    "GitDistiller",
    "GitMapping",
    "MemoryCategory",
    "MemoryController",
    "MemoryEntry",
    "SleepConsolidation",
    "WorkingMemory",
    "compute_decay",
    "should_merge",
]
