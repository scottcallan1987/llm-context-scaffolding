"""Tests for the Memory Controller."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.cortex.episodic_memory import Episode
from src.cortex.memory_controller import MemoryController
from src.cortex.semantic_memory import KnowledgeUnit
from src.cortex.working_memory import MemoryCategory, WorkingMemory


@pytest.fixture
def mock_episodic():
    store = AsyncMock()
    store.store = AsyncMock()
    store.query = AsyncMock(return_value=[])
    store.close = AsyncMock()
    return store


@pytest.fixture
def mock_semantic():
    store = AsyncMock()
    store.write_back = AsyncMock(
        return_value=KnowledgeUnit(
            id="ku-1",
            content="test knowledge",
            source_type="task_completion",
            source_ref="test-ref",
        )
    )
    store.query = AsyncMock(return_value=[])
    store.close = AsyncMock()
    return store


@pytest.fixture
def controller(mock_episodic, mock_semantic):
    wm = WorkingMemory(max_tokens=200, compression_threshold=0.8)
    return MemoryController(
        working_memory=wm,
        episodic_store=mock_episodic,
        semantic_store=mock_semantic,
        session_id="test-session",
    )


class TestMemoryControllerRecord:
    @pytest.mark.asyncio
    async def test_record_adds_to_working_memory(self, controller):
        result = await controller.record(MemoryCategory.DECISION, "use async/await")
        # Small entry, no compression
        assert result is None
        entries = controller.working.get_entries()
        assert len(entries) == 1
        assert entries[0].content == "use async/await"

    @pytest.mark.asyncio
    async def test_record_returns_none_when_no_compression(self, controller):
        result = await controller.record(MemoryCategory.ACTION, "short")
        assert result is None

    @pytest.mark.asyncio
    async def test_stats_after_record(self, controller):
        await controller.record(MemoryCategory.DECISION, "decision one")
        stats = controller.get_stats()
        assert stats["working_entries"] == 1
        assert stats["session_id"] == "test-session"
        assert stats["promotions"] == 0
        assert stats["crystallizations"] == 0


class TestMemoryControllerPromotion:
    @pytest.mark.asyncio
    async def test_compression_triggers_promotion(self, controller, mock_episodic):
        """Fill working memory past threshold to trigger compression + promotion."""
        # max_tokens=200, threshold=0.8, so compression at 160 tokens
        # Each entry ~ content_len/4 + 1 tokens
        for i in range(20):
            await controller.record(
                MemoryCategory.FILE_READ,
                f"file content number {i} with enough text to use tokens " * 2,
                importance=0.5,
            )

        # At least one promotion should have happened
        assert mock_episodic.store.call_count > 0
        assert controller._promotion_count > 0

    @pytest.mark.asyncio
    async def test_promotion_skipped_without_episodic(self):
        """Without episodic store, evicted entries are just lost."""
        wm = WorkingMemory(max_tokens=100, compression_threshold=0.5)
        ctrl = MemoryController(working_memory=wm, session_id="no-ep")

        for i in range(15):
            await ctrl.record(
                MemoryCategory.FILE_READ,
                f"content {i} " * 10,
                importance=0.5,
            )
        # No error, promotions stay at 0
        assert ctrl._promotion_count == 0


class TestMemoryControllerCrystallize:
    @pytest.mark.asyncio
    async def test_crystallize_creates_knowledge_unit(self, controller, mock_semantic):
        unit = await controller.crystallize(
            summary="Implemented cortex memory tiers",
            files=["working_memory.py", "episodic_memory.py"],
            decisions=["Use Qdrant for vector storage"],
        )
        assert unit is not None
        assert unit.id == "ku-1"
        mock_semantic.write_back.assert_called_once()
        assert controller._crystallization_count == 1

    @pytest.mark.asyncio
    async def test_crystallize_returns_none_without_semantic(self):
        ctrl = MemoryController(session_id="no-sem")
        unit = await ctrl.crystallize("test", [], [])
        assert unit is None

    @pytest.mark.asyncio
    async def test_crystallize_handles_failure(self, controller, mock_semantic):
        mock_semantic.write_back.side_effect = Exception("Qdrant down")
        unit = await controller.crystallize("test", [], [])
        assert unit is None
        assert controller._crystallization_count == 0


class TestMemoryControllerQuery:
    @pytest.mark.asyncio
    async def test_query_all_tiers(self, controller, mock_episodic, mock_semantic):
        # Add a working memory entry that matches
        await controller.record(MemoryCategory.DECISION, "use Qdrant for vectors")

        # Mock episodic and semantic returns
        mock_episodic.query.return_value = [
            Episode(
                id="ep-1",
                session_id="old",
                category="decision",
                content="chose Qdrant",
            )
        ]
        mock_semantic.query.return_value = [
            KnowledgeUnit(
                id="ku-1",
                content="Qdrant pattern",
                source_type="task_completion",
                source_ref="ref",
            )
        ]

        results = await controller.query_all_tiers("Qdrant")
        assert len(results["working"]) == 1
        assert len(results["episodic"]) == 1
        assert len(results["semantic"]) == 1

    @pytest.mark.asyncio
    async def test_query_working_only(self):
        ctrl = MemoryController(session_id="wm-only")
        await ctrl.record(MemoryCategory.ACTION, "ran pytest")
        results = await ctrl.query_all_tiers("pytest")
        assert len(results["working"]) == 1
        assert results["episodic"] == []
        assert results["semantic"] == []

    @pytest.mark.asyncio
    async def test_query_handles_store_errors(self, controller, mock_episodic, mock_semantic):
        mock_episodic.query.side_effect = Exception("connection refused")
        mock_semantic.query.side_effect = Exception("timeout")

        await controller.record(MemoryCategory.DECISION, "test entry")
        results = await controller.query_all_tiers("test")
        # Working memory still works
        assert len(results["working"]) == 1
        assert results["episodic"] == []
        assert results["semantic"] == []


class TestMemoryControllerLifecycle:
    @pytest.mark.asyncio
    async def test_close(self, controller, mock_episodic, mock_semantic):
        await controller.close()
        mock_episodic.close.assert_called_once()
        mock_semantic.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_default_construction(self):
        ctrl = MemoryController()
        assert ctrl.working is not None
        assert ctrl.episodic is None
        assert ctrl.semantic is None
        assert len(ctrl.session_id) == 8
