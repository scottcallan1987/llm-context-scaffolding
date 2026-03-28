"""Core benchmark suite classes."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional


class BenchmarkDimension(Enum):
    """Dimensions along which model performance is measured."""

    CONTEXT_RETENTION = "context_retention"
    MULTIFILE_COHERENCE = "multifile_coherence"
    ARCHITECTURAL_REASONING = "architectural_reasoning"
    AUTONOMY = "autonomy"
    FIX_ITERATIONS = "fix_iterations"
    NOVEL_SOLVING = "novel_solving"


@dataclass
class BenchmarkTask:
    """A single benchmark task definition."""

    id: str
    dimension: BenchmarkDimension
    prompt: str
    expected_answer: Optional[str]
    context_tokens: int
    context_text: str
    setup_code: str
    validation_fn: Optional[Callable] = None
    time_budget_seconds: int = 300
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkResult:
    """Result from running a single benchmark task."""

    task_id: str
    dimension: BenchmarkDimension
    score: float
    max_score: float = 1.0
    tokens_used: int = 0
    duration_seconds: float = 0.0
    model_output: str = ""
    expected: str = ""
    passed: bool = False
    error: Optional[str] = None

    @property
    def normalized_score(self) -> float:
        """Return score normalized to 0-1 range."""
        if self.max_score == 0:
            return 0.0
        return self.score / self.max_score


class BenchmarkSuite:
    """Registry and runner for benchmark tasks across all dimensions."""

    def __init__(self) -> None:
        self._tasks: dict[BenchmarkDimension, list[BenchmarkTask]] = {
            dim: [] for dim in BenchmarkDimension
        }

    def register_tasks(self, tasks: list[BenchmarkTask]) -> None:
        """Register a list of benchmark tasks, grouping by dimension."""
        for task in tasks:
            self._tasks[task.dimension].append(task)

    def get_tasks(
        self, dimension: Optional[BenchmarkDimension] = None
    ) -> list[BenchmarkTask]:
        """Get tasks, optionally filtered by dimension."""
        if dimension is not None:
            return list(self._tasks.get(dimension, []))
        result: list[BenchmarkTask] = []
        for dim_tasks in self._tasks.values():
            result.extend(dim_tasks)
        return result

    def get_dimensions(self) -> list[BenchmarkDimension]:
        """Return dimensions that have at least one registered task."""
        return [dim for dim, tasks in self._tasks.items() if tasks]
