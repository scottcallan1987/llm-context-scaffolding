from src.benchmark.suite import (
    BenchmarkDimension,
    BenchmarkTask,
    BenchmarkResult,
    BenchmarkSuite,
)
from src.benchmark.tasks.context_retention import (
    create_context_retention_tasks,
)


def test_benchmark_dimension_enum():
    assert BenchmarkDimension.CONTEXT_RETENTION.value == "context_retention"
    assert BenchmarkDimension.MULTIFILE_COHERENCE.value == "multifile_coherence"
    assert BenchmarkDimension.ARCHITECTURAL_REASONING.value == "architectural_reasoning"
    assert BenchmarkDimension.AUTONOMY.value == "autonomy"
    assert BenchmarkDimension.FIX_ITERATIONS.value == "fix_iterations"
    assert BenchmarkDimension.NOVEL_SOLVING.value == "novel_solving"


def test_context_retention_tasks_created():
    tasks = create_context_retention_tasks()
    assert len(tasks) >= 5
    for task in tasks:
        assert task.dimension == BenchmarkDimension.CONTEXT_RETENTION
        assert task.context_tokens > 0
        assert task.expected_answer is not None
        assert task.prompt is not None


def test_benchmark_suite_registers_tasks():
    suite = BenchmarkSuite()
    suite.register_tasks(create_context_retention_tasks())
    tasks = suite.get_tasks(BenchmarkDimension.CONTEXT_RETENTION)
    assert len(tasks) >= 5


def test_benchmark_result_scoring():
    result = BenchmarkResult(
        task_id="test-1",
        dimension=BenchmarkDimension.CONTEXT_RETENTION,
        score=0.85,
        max_score=1.0,
        tokens_used=5000,
        duration_seconds=2.5,
        model_output="the answer is 42",
        expected="42",
        passed=True,
    )
    assert result.normalized_score == 0.85
    assert result.passed is True


def test_context_retention_fact_is_in_context():
    """The generated context should actually contain the fact."""
    tasks = create_context_retention_tasks()
    for task in tasks:
        expected = task.expected_answer
        assert expected in task.context_text, (
            f"Expected answer '{expected}' not found in context for task {task.id}"
        )


from src.benchmark.tasks.multifile_coherence import create_multifile_tasks
from src.benchmark.tasks.architectural_reasoning import create_architecture_tasks
from src.benchmark.tasks.autonomy import create_autonomy_tasks
from src.benchmark.tasks.fix_iterations import create_fix_tasks
from src.benchmark.tasks.novel_solving import create_novel_tasks


def test_multifile_tasks():
    tasks = create_multifile_tasks()
    assert len(tasks) >= 3
    for task in tasks:
        assert task.dimension == BenchmarkDimension.MULTIFILE_COHERENCE


def test_architecture_tasks():
    tasks = create_architecture_tasks()
    assert len(tasks) >= 3
    for task in tasks:
        assert task.dimension == BenchmarkDimension.ARCHITECTURAL_REASONING
        assert task.expected_answer


def test_autonomy_tasks():
    tasks = create_autonomy_tasks()
    assert len(tasks) >= 2
    for task in tasks:
        assert task.dimension == BenchmarkDimension.AUTONOMY
        assert task.time_budget_seconds >= 300


def test_fix_tasks():
    tasks = create_fix_tasks()
    assert len(tasks) >= 3
    for task in tasks:
        assert task.dimension == BenchmarkDimension.FIX_ITERATIONS
        assert "bug" in task.metadata


def test_novel_tasks():
    tasks = create_novel_tasks()
    assert len(tasks) >= 3
    for task in tasks:
        assert task.dimension == BenchmarkDimension.NOVEL_SOLVING
