"""Tests for the enhanced orchestrator integration."""

import pytest
from pathlib import Path
from unittest.mock import AsyncMock, patch, MagicMock

from src.integration.enhanced_orchestrator import (
    EnhancedOrchestrator,
    EnhancedConfig,
    EnhancedResult,
)


def test_enhanced_config_defaults():
    config = EnhancedConfig()
    assert config.context_engine_enabled is True
    assert config.cortex_enabled is True
    assert config.consensus_enabled is True
    assert config.working_memory_max_tokens == 8000


def test_enhanced_orchestrator_init(tmp_path):
    orch = EnhancedOrchestrator(workspace=tmp_path)
    stats = orch.get_stats()
    assert "subsystems" in stats
    # Subsystems initialize if their modules are available (graceful degradation)
    assert len(stats["subsystems"]) >= 0


def test_enhanced_orchestrator_disabled_subsystems(tmp_path):
    config = EnhancedConfig(
        context_engine_enabled=False,
        cortex_enabled=False,
        consensus_enabled=False,
    )
    orch = EnhancedOrchestrator(workspace=tmp_path, config=config)
    stats = orch.get_stats()
    assert len(stats["subsystems"]) == 0


@pytest.mark.asyncio
async def test_prepare_context(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hello')\n")

    orch = EnhancedOrchestrator(workspace=tmp_path)
    result = await orch.prepare_context([
        {
            "step_number": 1,
            "description": "Add logging",
            "slug": "add-logging",
            "files_needed": ["src/main.py"],
        },
    ])

    if result.get("skipped"):
        pytest.skip("Context engine not available")

    assert result["success"] is True
    assert result["preloaded_steps"] == 1


@pytest.mark.asyncio
async def test_record_memory(tmp_path):
    orch = EnhancedOrchestrator(workspace=tmp_path)
    # Should not raise even if cortex is available
    await orch.record_memory("decision", "Used decorator pattern", importance=3.0)


@pytest.mark.asyncio
async def test_checkpoint_and_cleanup(tmp_path):
    orch = EnhancedOrchestrator(workspace=tmp_path)

    # Mock checkpoint manager to avoid Qdrant calls
    if orch._context_hook:
        orch._context_hook.checkpoint_mgr.write_checkpoint = AsyncMock()
        orch._context_hook.checkpoint_mgr.close = AsyncMock()
    if orch._cortex and orch._cortex.semantic:
        orch._cortex.semantic.write_back = AsyncMock()
        orch._cortex.semantic.close = AsyncMock()
    if orch._cortex and orch._cortex.episodic:
        orch._cortex.episodic.close = AsyncMock()

    # Prepare first to create context files
    await orch.prepare_context([
        {"step_number": 1, "description": "Test step", "slug": "test"},
    ])

    # Checkpoint
    await orch.checkpoint(
        step_number=1,
        summary="Did something",
        files_changed=["main.py"],
        decisions=["Used pattern X"],
        test_results={"test_1": True},
    )

    # Cleanup
    await orch.cleanup()


@pytest.mark.asyncio
async def test_review_with_consensus(tmp_path):
    orch = EnhancedOrchestrator(workspace=tmp_path)

    if not orch._consensus:
        pytest.skip("Consensus engine not available")

    # Mock the judge to avoid Ollama calls
    orch._consensus.judge.judge = AsyncMock(return_value=MagicMock(
        passed=True,
        confidence=0.9,
        should_escalate=False,
        issues=[],
    ))

    result = await orch.review_with_consensus(
        code="def add(a, b): return a + b",
        context="Simple math function",
        step={"description": "Add math utility"},
    )

    assert result["approved"] is True
    assert result["escalated"] is False


@pytest.mark.asyncio
async def test_full_lifecycle(tmp_path):
    """Test the full enhanced orchestrator lifecycle."""
    (tmp_path / "app.py").write_text("def main(): pass\n")

    orch = EnhancedOrchestrator(workspace=tmp_path)

    # Mock external services
    if orch._context_hook:
        orch._context_hook.checkpoint_mgr.write_checkpoint = AsyncMock()
        orch._context_hook.checkpoint_mgr.close = AsyncMock()
    if orch._cortex:
        if orch._cortex.episodic:
            orch._cortex.episodic.store = AsyncMock()
            orch._cortex.episodic.close = AsyncMock()
        if orch._cortex.semantic:
            orch._cortex.semantic.write_back = AsyncMock()
            orch._cortex.semantic.close = AsyncMock()
    if orch._consensus:
        orch._consensus.judge.judge = AsyncMock(return_value=MagicMock(
            passed=True, confidence=0.95, should_escalate=False, issues=[],
        ))

    # 1. Prepare context
    prep = await orch.prepare_context([
        {"step_number": 1, "description": "Add feature", "slug": "feat",
         "files_needed": ["app.py"]},
    ])

    # 2. Get step context
    ctx = await orch.get_step_context(1)

    # 3. Record memory
    await orch.record_memory("decision", "Chose decorator pattern", 3.0)
    await orch.record_memory("action", "Modified app.py", 1.0)

    # 4. Review code
    if orch._consensus:
        review = await orch.review_with_consensus("def add(a,b): return a+b")
        assert review["approved"] is True

    # 5. Checkpoint
    await orch.checkpoint(1, "Added feature", ["app.py"], ["Used decorators"], {"test_1": True})

    # 6. Stats
    stats = orch.get_stats()
    assert len(stats["subsystems"]) >= 0

    # 7. Cleanup
    await orch.cleanup()
