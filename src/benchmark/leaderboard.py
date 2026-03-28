"""Leaderboard and comparison reporting for the benchmark suite."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.benchmark.suite import BenchmarkDimension, BenchmarkResult


@dataclass
class BenchmarkRun:
    """A complete benchmark run with all results."""

    id: str
    model: str
    started_at: datetime
    completed_at: Optional[datetime] = None
    technique: Optional[str] = None
    git_commit: Optional[str] = None
    git_branch: Optional[str] = None
    status: str = "running"
    results: list[BenchmarkResult] = field(default_factory=list)
    tokens_used: int = 0
    duration_seconds: float = 0.0

    def add_result(self, result: BenchmarkResult) -> None:
        """Append result, accumulate tokens_used and duration_seconds."""
        self.results.append(result)
        self.tokens_used += result.tokens_used
        self.duration_seconds += result.duration_seconds

    def composite_score(self) -> float:
        """Average of per-dimension averages (equal weights)."""
        if not self.results:
            return 0.0
        dim_scores: dict[BenchmarkDimension, list[float]] = {}
        for r in self.results:
            dim_scores.setdefault(r.dimension, []).append(r.score)
        dim_avgs = [sum(scores) / len(scores) for scores in dim_scores.values()]
        return sum(dim_avgs) / len(dim_avgs)

    def dimension_score(self, dimension: BenchmarkDimension) -> Optional[float]:
        """Average score for a specific dimension. None if no results."""
        scores = [r.score for r in self.results if r.dimension == dimension]
        if not scores:
            return None
        return sum(scores) / len(scores)


@dataclass
class LeaderboardEntry:
    """Best score entry for a model+dimension pair."""

    model: str
    dimension: BenchmarkDimension
    score: float
    run_id: str
    streak: int = 0
    updated_at: datetime = field(default_factory=datetime.now)


@dataclass
class ComparisonReport:
    """Before/after comparison between two benchmark runs."""

    baseline_id: str
    after_id: str
    deltas: dict[BenchmarkDimension, float]
    improved: bool
    regression_dimensions: list[BenchmarkDimension]
    summary: str


class Leaderboard:
    """Tracks best benchmark scores and compares runs."""

    def __init__(self, storage_path: Path) -> None:
        self._storage_path = storage_path
        self._storage_path.mkdir(parents=True, exist_ok=True)
        self._runs: dict[str, BenchmarkRun] = {}
        self._bests: dict[tuple[str, BenchmarkDimension], LeaderboardEntry] = {}

    def record_run(self, run: BenchmarkRun) -> None:
        """Store run and update best scores per model+dimension."""
        self._runs[run.id] = run
        for dim in BenchmarkDimension:
            score = run.dimension_score(dim)
            if score is None:
                continue
            key = (run.model, dim)
            existing = self._bests.get(key)
            if existing is None or score > existing.score:
                streak = (existing.streak + 1) if existing is not None and score > existing.score else 1
                self._bests[key] = LeaderboardEntry(
                    model=run.model,
                    dimension=dim,
                    score=score,
                    run_id=run.id,
                    streak=streak,
                    updated_at=datetime.now(),
                )

    def get_best(self, model: str, dimension: BenchmarkDimension) -> Optional[LeaderboardEntry]:
        """Get the best score entry for a model+dimension pair."""
        return self._bests.get((model, dimension))

    def compare(self, baseline_id: str, after_id: str) -> ComparisonReport:
        """Calculate deltas between two runs. KEEP if improved, DISCARD otherwise."""
        baseline = self._runs[baseline_id]
        after = self._runs[after_id]

        all_dims = set()
        for r in baseline.results:
            all_dims.add(r.dimension)
        for r in after.results:
            all_dims.add(r.dimension)

        deltas: dict[BenchmarkDimension, float] = {}
        regression_dimensions: list[BenchmarkDimension] = []

        for dim in all_dims:
            baseline_score = baseline.dimension_score(dim) or 0.0
            after_score = after.dimension_score(dim) or 0.0
            delta = after_score - baseline_score
            deltas[dim] = delta
            if delta < -0.01:
                regression_dimensions.append(dim)

        has_improvement = any(d > 0.01 for d in deltas.values())
        has_regression = len(regression_dimensions) > 0
        improved = has_improvement and not has_regression

        verdict = "KEEP" if improved else "DISCARD"
        dim_details = ", ".join(
            f"{dim.value}: {delta:+.3f}" for dim, delta in sorted(deltas.items(), key=lambda x: x[0].value)
        )
        summary = f"{verdict} | {baseline_id} -> {after_id} | {dim_details}"

        return ComparisonReport(
            baseline_id=baseline_id,
            after_id=after_id,
            deltas=deltas,
            improved=improved,
            regression_dimensions=regression_dimensions,
            summary=summary,
        )

    def export_tsv(self, path: Path) -> None:
        """Write TSV with benchmark results."""
        columns = ["run_id", "model", "technique", "dimension", "score", "tokens_used", "duration_s", "timestamp"]
        lines = ["\t".join(columns)]
        for run in self._runs.values():
            for result in run.results:
                row = [
                    run.id,
                    run.model,
                    run.technique or "",
                    result.dimension.value,
                    str(result.score),
                    str(result.tokens_used),
                    str(result.duration_seconds),
                    run.started_at.isoformat(),
                ]
                lines.append("\t".join(row))
        path.write_text("\n".join(lines) + "\n")
