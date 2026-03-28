import pytest
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock

from src.benchmark.runner import AutoResearchRunner, RunnerConfig
from src.benchmark.suite import BenchmarkDimension


def test_runner_config_defaults():
    config = RunnerConfig()
    assert config.time_budget_seconds == 300
    assert config.models == ["qwen3.5:4b"]
    assert config.auto_merge is True


def test_runner_registers_all_dimensions():
    runner = AutoResearchRunner(
        workspace=Path("/tmp/test"),
        config=RunnerConfig(),
    )
    dims = runner.suite.get_dimensions()
    assert len(dims) == 6  # All 6 dimensions should have tasks


@pytest.mark.asyncio
async def test_runner_baseline_run(tmp_path):
    runner = AutoResearchRunner(
        workspace=tmp_path,
        config=RunnerConfig(models=["qwen3.5:4b"]),
    )
    runner._execute_task = AsyncMock(return_value={
        "output": "42",
        "tokens_used": 5000,
        "duration": 2.5,
    })

    run = await runner.run_baseline()
    assert run.id is not None
    assert run.model == "qwen3.5:4b"
    assert len(run.results) > 0
    assert run.composite_score() >= 0


@pytest.mark.asyncio
async def test_runner_benchmark_with_technique(tmp_path):
    runner = AutoResearchRunner(
        workspace=tmp_path,
        config=RunnerConfig(models=["qwen3.5:4b"]),
    )
    runner._execute_task = AsyncMock(return_value={
        "output": "42",
        "tokens_used": 3000,
        "duration": 1.5,
    })

    run = await runner.run_benchmark(technique="zero-context")
    assert run.technique == "zero-context"


@pytest.mark.asyncio
async def test_runner_compare(tmp_path):
    runner = AutoResearchRunner(
        workspace=tmp_path,
        config=RunnerConfig(models=["qwen3.5:4b"]),
    )
    runner._execute_task = AsyncMock(return_value={
        "output": "42",
        "tokens_used": 5000,
        "duration": 2.5,
    })

    baseline = await runner.run_baseline()
    after = await runner.run_benchmark(technique="test")
    report = runner.compare(baseline.id, after.id)
    assert report.baseline_id == baseline.id
    assert report.summary != ""


@pytest.mark.asyncio
async def test_runner_export_results(tmp_path):
    runner = AutoResearchRunner(
        workspace=tmp_path,
        config=RunnerConfig(models=["qwen3.5:4b"]),
    )
    runner._execute_task = AsyncMock(return_value={
        "output": "42",
        "tokens_used": 5000,
        "duration": 2.5,
    })

    await runner.run_baseline()
    tsv_path = runner.export_results()
    assert tsv_path.exists()
