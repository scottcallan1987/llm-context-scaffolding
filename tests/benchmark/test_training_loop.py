import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from pathlib import Path

from src.benchmark.training_loop import (
    AutoResearchLoop,
    LoopConfig,
    LoopIteration,
)
from src.benchmark.runner import RunnerConfig


def test_loop_config_defaults():
    config = LoopConfig()
    assert config.max_iterations == 0
    assert config.pause_between_iterations == 10


@pytest.mark.asyncio
async def test_loop_single_iteration(tmp_path):
    """Loop with max_iterations=1 should run one iteration and stop."""
    config = LoopConfig(
        max_iterations=1,
        pause_between_iterations=0,
        workspace=str(tmp_path),
        runner_config=RunnerConfig(models=["qwen3.5:4b"]),
    )
    loop = AutoResearchLoop(config)

    # Mock the runner's _execute_task
    loop.runner._execute_task = AsyncMock(
        return_value={
            "output": "42",
            "tokens_used": 1000,
            "duration": 0.5,
        }
    )

    # Mock the researcher
    from src.benchmark.researcher import ResearchFinding

    loop.researcher.research_technique = AsyncMock(
        return_value=[
            ResearchFinding(
                id="f1",
                title="Test technique",
                source="test",
                summary="A test",
                technique="Do X",
                target_dimension="multifile_coherence",
            ),
        ]
    )

    iterations = await loop.run()
    assert len(iterations) == 1
    assert iterations[0].weakness != ""
    assert iterations[0].findings_count >= 0


@pytest.mark.asyncio
async def test_loop_stop(tmp_path):
    """Loop should stop when stop() is called."""
    config = LoopConfig(
        max_iterations=100,
        pause_between_iterations=0,
        workspace=str(tmp_path),
        runner_config=RunnerConfig(models=["qwen3.5:4b"]),
    )
    loop = AutoResearchLoop(config)
    loop.runner._execute_task = AsyncMock(
        return_value={
            "output": "42",
            "tokens_used": 1000,
            "duration": 0.5,
        }
    )
    loop.researcher.research_technique = AsyncMock(return_value=[])

    # Stop after first iteration completes
    original_run_iteration = loop._run_iteration

    async def stop_after_first(iteration):
        result = await original_run_iteration(iteration)
        loop.stop()
        return result

    loop._run_iteration = stop_after_first

    iterations = await loop.run()
    assert len(iterations) == 1


def test_loop_summary():
    config = LoopConfig()
    loop = AutoResearchLoop(config)
    assert "No iterations" in loop.get_summary()
