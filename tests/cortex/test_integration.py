"""Integration test: full lifecycle of the 3-tier cognitive cortex."""

from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from src.cortex.consolidation import SleepConsolidation
from src.cortex.episodic_memory import Episode
from src.cortex.memory_controller import MemoryController
from src.cortex.semantic_memory import KnowledgeUnit
from src.cortex.working_memory import MemoryCategory, WorkingMemory


@pytest.fixture
def mock_episodic():
    """Mock episodic store that actually accumulates stored episodes."""
    store = AsyncMock()
    store._stored: list[Episode] = []

    async def _store(episode):
        store._stored.append(episode)

    store.store = AsyncMock(side_effect=_store)
    store.query = AsyncMock(return_value=[])
    store.close = AsyncMock()
    return store


@pytest.fixture
def mock_semantic():
    """Mock semantic store that tracks write_back calls."""
    store = AsyncMock()
    store._units: list[KnowledgeUnit] = []

    async def _write_back(summary, files, decisions):
        unit = KnowledgeUnit(
            id=f"ku-{len(store._units) + 1}",
            content=f"Task: {summary}",
            source_type="task_completion",
            source_ref="integration-test",
        )
        store._units.append(unit)
        return unit

    store.write_back = AsyncMock(side_effect=_write_back)
    store.query = AsyncMock(return_value=[])
    store.close = AsyncMock()
    return store


@pytest.mark.asyncio
async def test_full_lifecycle(mock_episodic, mock_semantic):
    """End-to-end lifecycle: record -> compress -> promote -> crystallize -> query."""

    # 1. Create controller with small working memory to trigger compression easily
    wm = WorkingMemory(max_tokens=200, compression_threshold=0.7)
    controller = MemoryController(
        working_memory=wm,
        episodic_store=mock_episodic,
        semantic_store=mock_semantic,
        session_id="integ-test",
    )

    # 2. Record entries across categories
    await controller.record(MemoryCategory.DECISION, "Use Qdrant for vector storage", importance=3.0)
    await controller.record(MemoryCategory.ACTION, "Created working_memory.py", importance=1.0)
    await controller.record(MemoryCategory.ERROR, "ImportError: missing httpx", importance=2.0)
    await controller.record(MemoryCategory.PLAN_STEP, "Step 1: implement tier 1", importance=1.5)

    stats = controller.get_stats()
    assert stats["working_entries"] >= 1  # Some might have been compressed already

    # 3. Fill up working memory to trigger compression and promotion
    for i in range(15):
        await controller.record(
            MemoryCategory.FILE_READ,
            f"Read file content block {i}: " + "x" * 40,
            importance=0.5,
        )

    # 4. Verify compression happened
    stats = controller.get_stats()
    assert stats["compressions"] >= 1, "At least one compression should have occurred"

    # 5. Verify evicted entries were promoted to episodic
    assert stats["promotions"] > 0, "Evicted entries should be promoted"
    assert mock_episodic.store.call_count > 0
    assert len(mock_episodic._stored) > 0

    # Check promoted episodes have correct session_id
    for ep in mock_episodic._stored:
        assert ep.session_id == "integ-test"

    # 6. Crystallize a task completion to semantic memory
    unit = await controller.crystallize(
        summary="Built cognitive cortex memory system",
        files=["working_memory.py", "episodic_memory.py", "semantic_memory.py"],
        decisions=["3-tier architecture", "Qdrant for vector DB"],
    )
    assert unit is not None
    assert unit.source_type == "task_completion"
    assert controller._crystallization_count == 1

    # 7. Query across all tiers
    # Add something queryable to working memory
    await controller.record(MemoryCategory.DECISION, "Qdrant is the best choice")

    # Mock episodic to return a result for "Qdrant"
    mock_episodic.query.return_value = [
        Episode(
            id="ep-found",
            session_id="integ-test",
            category="decision",
            content="Selected Qdrant vector DB",
        )
    ]
    mock_semantic.query.return_value = [
        KnowledgeUnit(
            id="ku-found",
            content="Qdrant integration pattern",
            source_type="task_completion",
            source_ref="ref",
        )
    ]

    results = await controller.query_all_tiers("Qdrant")
    assert len(results["working"]) >= 1
    assert len(results["episodic"]) == 1
    assert len(results["semantic"]) == 1

    # 8. Verify final stats
    final_stats = controller.get_stats()
    assert final_stats["promotions"] > 0
    assert final_stats["crystallizations"] == 1
    assert final_stats["session_id"] == "integ-test"

    # Cleanup
    await controller.close()
    mock_episodic.close.assert_called_once()
    mock_semantic.close.assert_called_once()


@pytest.mark.asyncio
async def test_consolidation_on_promoted_entries(mock_episodic, mock_semantic):
    """Test that consolidation can process entries that were promoted to episodic."""

    # Build some entries that look like promoted episodes
    now = datetime(2026, 3, 27)
    entries = [
        {
            "importance": 1.0,
            "created_at": now - timedelta(days=90),
            "access_count": 10,
            "content": "old decision about Qdrant",
        },
        {
            "importance": 1.0,
            "created_at": now - timedelta(days=5),
            "access_count": 0,
            "content": "recent file read",
        },
        {
            "importance": 0.1,
            "created_at": now - timedelta(days=300),
            "access_count": 0,
            "content": "ancient low-importance entry",
        },
    ]

    consolidation = SleepConsolidation()

    # Apply decay
    decay_result = consolidation.apply_decay(entries, now=now)
    assert decay_result.removed >= 1  # Ancient entry should be removed
    assert decay_result.decayed >= 1  # 90-day-old entry should decay

    # Strengthen accessed entries
    strengthen_result = consolidation.strengthen_accessed(entries)
    # The old-but-accessed entry should be strengthened
    accessed_entries = [e for e in entries if e.get("access_count", 0) > 0]
    if accessed_entries:
        assert strengthen_result.strengthened >= 1

    # Find merge candidates with mock embeddings
    if len(entries) >= 2:
        embeddings = [[1.0, 0.0]] * len(entries)  # Identical embeddings = should merge
        candidates = consolidation.find_merge_candidates(entries, embeddings)
        assert len(candidates) >= 1


@pytest.mark.asyncio
async def test_working_memory_only_mode():
    """Controller works with just working memory, no external stores."""
    controller = MemoryController(session_id="wm-only")

    await controller.record(MemoryCategory.DECISION, "standalone decision")
    await controller.record(MemoryCategory.ACTION, "standalone action")

    results = await controller.query_all_tiers("standalone")
    assert len(results["working"]) == 2
    assert results["episodic"] == []
    assert results["semantic"] == []

    unit = await controller.crystallize("test", [], [])
    assert unit is None

    stats = controller.get_stats()
    assert stats["working_entries"] == 2
    assert stats["promotions"] == 0
    assert stats["crystallizations"] == 0

    await controller.close()  # Should not error
