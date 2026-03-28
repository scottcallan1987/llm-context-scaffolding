import pytest
from datetime import datetime
from pathlib import Path

from src.benchmark.suite import BenchmarkDimension, BenchmarkResult
from src.benchmark.leaderboard import (
    BenchmarkRun,
    Leaderboard,
    ComparisonReport,
)


def test_benchmark_run_composite_score():
    run = BenchmarkRun(
        id="run-1",
        model="qwen3.5:4b",
        started_at=datetime.now(),
    )
    run.add_result(BenchmarkResult(
        task_id="t1",
        dimension=BenchmarkDimension.CONTEXT_RETENTION,
        score=0.8, max_score=1.0, passed=True,
    ))
    run.add_result(BenchmarkResult(
        task_id="t2",
        dimension=BenchmarkDimension.MULTIFILE_COHERENCE,
        score=0.6, max_score=1.0, passed=True,
    ))
    composite = run.composite_score()
    assert 0.6 <= composite <= 0.8  # Average of two dimensions


def test_benchmark_run_dimension_score():
    run = BenchmarkRun(id="run-1", model="qwen3.5:4b", started_at=datetime.now())
    run.add_result(BenchmarkResult(
        task_id="t1", dimension=BenchmarkDimension.CONTEXT_RETENTION,
        score=0.8, max_score=1.0, passed=True,
    ))
    run.add_result(BenchmarkResult(
        task_id="t2", dimension=BenchmarkDimension.CONTEXT_RETENTION,
        score=0.6, max_score=1.0, passed=True,
    ))
    assert run.dimension_score(BenchmarkDimension.CONTEXT_RETENTION) == pytest.approx(0.7)
    assert run.dimension_score(BenchmarkDimension.AUTONOMY) is None


def test_benchmark_run_add_result_accumulates():
    run = BenchmarkRun(id="run-1", model="qwen3.5:4b", started_at=datetime.now())
    run.add_result(BenchmarkResult(
        task_id="t1", dimension=BenchmarkDimension.CONTEXT_RETENTION,
        score=0.8, tokens_used=3000, duration_seconds=1.5,
    ))
    run.add_result(BenchmarkResult(
        task_id="t2", dimension=BenchmarkDimension.AUTONOMY,
        score=0.6, tokens_used=5000, duration_seconds=2.5,
    ))
    assert run.tokens_used == 8000
    assert run.duration_seconds == pytest.approx(4.0)


def test_leaderboard_tracks_best(tmp_path):
    lb = Leaderboard(storage_path=tmp_path)
    run = BenchmarkRun(id="run-1", model="qwen3.5:4b", started_at=datetime.now())
    run.add_result(BenchmarkResult(
        task_id="t1", dimension=BenchmarkDimension.CONTEXT_RETENTION,
        score=0.8, max_score=1.0, passed=True,
    ))
    lb.record_run(run)

    best = lb.get_best("qwen3.5:4b", BenchmarkDimension.CONTEXT_RETENTION)
    assert best is not None
    assert best.score == pytest.approx(0.8)


def test_leaderboard_updates_best(tmp_path):
    lb = Leaderboard(storage_path=tmp_path)

    run1 = BenchmarkRun(id="run-1", model="qwen3.5:4b", started_at=datetime.now())
    run1.add_result(BenchmarkResult(
        task_id="t1", dimension=BenchmarkDimension.CONTEXT_RETENTION,
        score=0.6, max_score=1.0, passed=True,
    ))
    lb.record_run(run1)

    run2 = BenchmarkRun(id="run-2", model="qwen3.5:4b", started_at=datetime.now())
    run2.add_result(BenchmarkResult(
        task_id="t1", dimension=BenchmarkDimension.CONTEXT_RETENTION,
        score=0.9, max_score=1.0, passed=True,
    ))
    lb.record_run(run2)

    best = lb.get_best("qwen3.5:4b", BenchmarkDimension.CONTEXT_RETENTION)
    assert best.score == pytest.approx(0.9)
    assert best.run_id == "run-2"


def test_comparison_report_improved(tmp_path):
    lb = Leaderboard(storage_path=tmp_path)

    baseline = BenchmarkRun(id="baseline", model="qwen3.5:4b", started_at=datetime.now())
    baseline.add_result(BenchmarkResult(
        task_id="t1", dimension=BenchmarkDimension.CONTEXT_RETENTION,
        score=0.6, max_score=1.0, passed=True,
    ))
    lb.record_run(baseline)

    after = BenchmarkRun(
        id="after", model="qwen3.5:4b", technique="zero-context",
        started_at=datetime.now(),
    )
    after.add_result(BenchmarkResult(
        task_id="t1", dimension=BenchmarkDimension.CONTEXT_RETENTION,
        score=0.85, max_score=1.0, passed=True,
    ))
    lb.record_run(after)

    report = lb.compare(baseline_id="baseline", after_id="after")
    assert report.improved is True
    assert report.deltas[BenchmarkDimension.CONTEXT_RETENTION] == pytest.approx(0.25)
    assert "KEEP" in report.summary


def test_comparison_report_regression(tmp_path):
    lb = Leaderboard(storage_path=tmp_path)

    baseline = BenchmarkRun(id="baseline", model="qwen3.5:4b", started_at=datetime.now())
    baseline.add_result(BenchmarkResult(
        task_id="t1", dimension=BenchmarkDimension.CONTEXT_RETENTION,
        score=0.8, max_score=1.0, passed=True,
    ))
    lb.record_run(baseline)

    after = BenchmarkRun(id="after", model="qwen3.5:4b", started_at=datetime.now())
    after.add_result(BenchmarkResult(
        task_id="t1", dimension=BenchmarkDimension.CONTEXT_RETENTION,
        score=0.5, max_score=1.0, passed=True,
    ))
    lb.record_run(after)

    report = lb.compare(baseline_id="baseline", after_id="after")
    assert report.improved is False
    assert "DISCARD" in report.summary


def test_leaderboard_tsv_export(tmp_path):
    lb = Leaderboard(storage_path=tmp_path)
    run = BenchmarkRun(id="run-1", model="qwen3.5:4b", started_at=datetime.now())
    run.add_result(BenchmarkResult(
        task_id="t1", dimension=BenchmarkDimension.CONTEXT_RETENTION,
        score=0.8, max_score=1.0, passed=True, tokens_used=5000, duration_seconds=2.5,
    ))
    lb.record_run(run)

    tsv_path = tmp_path / "results.tsv"
    lb.export_tsv(tsv_path)
    assert tsv_path.exists()
    content = tsv_path.read_text()
    assert "run-1" in content
    assert "context_retention" in content
    assert "0.8" in content
    # Verify it's tab-separated
    lines = content.strip().split("\n")
    assert len(lines) == 2  # header + 1 data row
    assert "\t" in lines[0]
