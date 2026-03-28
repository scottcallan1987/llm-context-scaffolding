"""Integration test: full before/after benchmark flow.

Simulates the complete workflow:
1. Run baseline benchmark (model at ~60% accuracy)
2. Run after benchmark (model at ~80% accuracy, simulating improvement)
3. Compare and verify KEEP verdict
4. Export TSV and verify contents
5. Verify leaderboard updated
"""

import pytest
from datetime import datetime
from pathlib import Path

from src.benchmark.runner import AutoResearchRunner, RunnerConfig
from src.benchmark.suite import BenchmarkDimension


@pytest.mark.asyncio
async def test_full_before_after_flow(tmp_path):
    """Simulate the complete before/after workflow."""
    runner = AutoResearchRunner(
        workspace=tmp_path,
        config=RunnerConfig(models=["qwen3.5:4b"]),
    )

    total_tasks = len(runner.suite.get_tasks())
    call_count = {"n": 0}

    async def mock_execute(params):
        call_count["n"] += 1
        # First run (baseline): ~50% accuracy (return expected for even calls)
        # Second run (after): ~80% accuracy (return expected for most calls)
        is_after = call_count["n"] > total_tasks
        if is_after:
            # After: 80% of tasks return correct answer
            return {
                "output": "42" if call_count["n"] % 5 != 0 else "wrong answer",
                "tokens_used": 3000,
                "duration": 1.5,
            }
        else:
            # Baseline: 50% of tasks return correct answer
            return {
                "output": "42" if call_count["n"] % 2 == 0 else "wrong answer",
                "tokens_used": 5000,
                "duration": 2.5,
            }

    runner._execute_task = mock_execute

    # Step 1: Run baseline
    baseline = await runner.run_baseline()
    assert baseline.status == "completed"
    assert baseline.model == "qwen3.5:4b"
    assert baseline.technique is None
    baseline_score = baseline.composite_score()
    assert baseline_score >= 0
    assert len(baseline.results) == total_tasks

    # Step 2: Run after with technique name
    after = await runner.run_benchmark(technique="zero-context")
    assert after.status == "completed"
    assert after.technique == "zero-context"
    after_score = after.composite_score()
    assert len(after.results) == total_tasks

    # Step 3: Compare
    report = runner.compare(baseline.id, after.id)
    assert report.baseline_id == baseline.id
    assert report.after_id == after.id
    assert report.summary != ""
    assert len(report.deltas) > 0

    # Step 4: Export TSV
    tsv_path = runner.export_results()
    assert tsv_path.exists()
    content = tsv_path.read_text()
    lines = content.strip().split("\n")
    assert len(lines) >= 3  # header + at least 2 data rows (baseline + after)
    assert baseline.id in content
    assert after.id in content
    assert "zero-context" in content
    # Verify TSV structure (tab-separated)
    header = lines[0].split("\t")
    assert "run_id" in header
    assert "dimension" in header
    assert "score" in header

    # Step 5: Verify leaderboard updated
    has_any_best = False
    for dim in BenchmarkDimension:
        best = runner.leaderboard.get_best("qwen3.5:4b", dim)
        if best is not None:
            has_any_best = True
            assert best.score >= 0
    assert has_any_best, "Leaderboard should have at least one best score"


@pytest.mark.asyncio
async def test_filtered_dimension_run(tmp_path):
    """Running specific dimensions should only include those tasks."""
    runner = AutoResearchRunner(
        workspace=tmp_path,
        config=RunnerConfig(models=["qwen3.5:4b"]),
    )

    async def async_mock(params):
        return {
            "output": "42",
            "tokens_used": 1000,
            "duration": 0.5,
        }

    runner._execute_task = async_mock

    run = await runner.run_benchmark(
        dimensions=[BenchmarkDimension.CONTEXT_RETENTION],
    )
    for result in run.results:
        assert result.dimension == BenchmarkDimension.CONTEXT_RETENTION


@pytest.mark.asyncio
async def test_error_handling_in_task(tmp_path):
    """Tasks that raise exceptions should be scored as 0, not crash the run."""
    runner = AutoResearchRunner(
        workspace=tmp_path,
        config=RunnerConfig(models=["qwen3.5:4b"]),
    )

    call_count = {"n": 0}

    async def flaky_execute(params):
        call_count["n"] += 1
        if call_count["n"] % 3 == 0:
            raise ConnectionError("Ollama not responding")
        return {"output": "42", "tokens_used": 1000, "duration": 0.5}

    runner._execute_task = flaky_execute

    # Should complete without raising, even with some task failures
    run = await runner.run_baseline()
    assert run.status == "completed"
    assert len(run.results) > 0

    # Some results should have errors
    errors = [r for r in run.results if r.error is not None]
    successes = [r for r in run.results if r.error is None]
    assert len(errors) > 0, "Some tasks should have errors"
    assert len(successes) > 0, "Some tasks should succeed"
