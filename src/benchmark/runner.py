"""Benchmark runner: orchestrates benchmark execution and comparison."""

from __future__ import annotations

import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.benchmark.suite import (
    BenchmarkDimension,
    BenchmarkResult,
    BenchmarkSuite,
    BenchmarkTask,
)
from src.benchmark.leaderboard import BenchmarkRun, ComparisonReport, Leaderboard
from src.benchmark.tasks.architectural_reasoning import create_architecture_tasks
from src.benchmark.tasks.autonomy import create_autonomy_tasks
from src.benchmark.tasks.context_retention import create_context_retention_tasks
from src.benchmark.tasks.fix_iterations import create_fix_tasks
from src.benchmark.tasks.multifile_coherence import create_multifile_tasks
from src.benchmark.tasks.novel_solving import create_novel_tasks


def _log(msg: str) -> None:
    """Print with immediate flush for real-time progress."""
    print(msg, flush=True)


@dataclass
class RunnerConfig:
    """Configuration for the benchmark runner."""

    models: list[str] = field(default_factory=lambda: ["qwen3.5:4b"])
    time_budget_seconds: int = 300
    task_timeout_seconds: int = 120
    auto_merge: bool = True
    results_dir: str = "autoresearch_results"
    ollama_host: str = "http://localhost:11434"
    qdrant_host: str = "http://localhost:6333"
    num_ctx: int = 32768
    max_context_tokens: int = 25000
    context_enhanced: bool = False  # When True, use context engine to enrich prompts


class AutoResearchRunner:
    """Orchestrates benchmark execution, scoring, and comparison."""

    def __init__(self, workspace: Path | str, config: RunnerConfig | None = None) -> None:
        self.workspace = Path(workspace)
        self.config = config or RunnerConfig()
        self.suite = BenchmarkSuite()
        self.leaderboard = Leaderboard(self.workspace / self.config.results_dir)

        # Register all task generators
        self.suite.register_tasks(create_context_retention_tasks())
        self.suite.register_tasks(create_multifile_tasks())
        self.suite.register_tasks(create_architecture_tasks())
        self.suite.register_tasks(create_autonomy_tasks())
        self.suite.register_tasks(create_fix_tasks())
        self.suite.register_tasks(create_novel_tasks())

    async def run_baseline(self) -> BenchmarkRun:
        """Run a baseline benchmark (no technique applied)."""
        return await self.run_benchmark(technique=None)

    async def run_benchmark(
        self,
        technique: Optional[str] = None,
        dimensions: Optional[list[BenchmarkDimension]] = None,
    ) -> BenchmarkRun:
        """Run benchmark across all or specified dimensions."""
        run_id = str(uuid.uuid4())[:8]
        model = self.config.models[0]

        run = BenchmarkRun(
            id=run_id,
            model=model,
            started_at=datetime.now(),
            technique=technique,
        )

        # Get tasks, optionally filtered by dimensions
        if dimensions:
            tasks: list[BenchmarkTask] = []
            for dim in dimensions:
                tasks.extend(self.suite.get_tasks(dim))
        else:
            tasks = self.suite.get_tasks()

        # Skip tasks whose context exceeds our max
        filtered_tasks = []
        skipped = 0
        for task in tasks:
            if task.context_tokens > self.config.max_context_tokens:
                skipped += 1
                _log(f"  [SKIP] {task.id:35s} context={task.context_tokens:,} tokens > max {self.config.max_context_tokens:,}")
                run.add_result(BenchmarkResult(
                    task_id=task.id,
                    dimension=task.dimension,
                    score=0.0,
                    max_score=1.0,
                    passed=False,
                    error=f"Skipped: context {task.context_tokens} > max {self.config.max_context_tokens}",
                ))
            else:
                filtered_tasks.append(task)

        total = len(filtered_tasks)
        _log(f"\nRunning {total} tasks ({skipped} skipped for context size)")
        _log(f"Model: {model} | Context: {self.config.num_ctx} | Timeout: {self.config.task_timeout_seconds}s")
        _log("=" * 80)

        for i, task in enumerate(filtered_tasks, 1):
            _log(f"  [{i:2d}/{total}] {task.id:35s} ({task.dimension.value}) ...", )
            task_start = time.time()

            result = await self._run_single_task(task, model)
            run.add_result(result)

            elapsed = time.time() - task_start
            status = "PASS" if result.passed else "FAIL"
            err = f" ERR: {result.error[:40]}" if result.error else ""
            _log(
                f"         -> {status}  score={result.score:.2f}  "
                f"tokens={result.tokens_used:,}  time={elapsed:.1f}s{err}"
            )

        run.completed_at = datetime.now()
        run.status = "completed"
        run.duration_seconds = (run.completed_at - run.started_at).total_seconds()

        self.leaderboard.record_run(run)

        # Print summary
        _log("\n" + "=" * 80)
        _log(f"RUN COMPLETE: {run.id}")
        _log(f"Composite Score: {run.composite_score():.4f}")
        _log(f"Tokens Used: {run.tokens_used:,}")
        _log(f"Duration: {run.duration_seconds:.1f}s")
        _log("")
        for dim in BenchmarkDimension:
            score = run.dimension_score(dim)
            if score is not None:
                bar_len = int(score * 40)
                bar = "#" * bar_len + "." * (40 - bar_len)
                _log(f"  {dim.value:30s} {score:.4f} |{bar}|")

        return run

    async def _run_single_task(self, task: BenchmarkTask, model: str) -> BenchmarkResult:
        """Execute a single benchmark task and score the result."""
        # Build prompt with context
        # Only apply context enrichment to dimensions that benefit from structural analysis
        _enrichable = {BenchmarkDimension.MULTIFILE_COHERENCE, BenchmarkDimension.NOVEL_SOLVING}
        use_enrichment = (
            self.config.context_enhanced
            and task.dimension in _enrichable
            and task.context_text
        )

        if use_enrichment:
            from src.benchmark.context_enrichment import enrich_task_prompt
            full_prompt = enrich_task_prompt(task)
        elif task.context_text:
            full_prompt = f"Context:\n{task.context_text}\n\n{task.prompt}"
        else:
            full_prompt = task.prompt

        try:
            response = await self._execute_task({
                "model": model,
                "prompt": full_prompt,
                "time_budget": min(task.time_budget_seconds, self.config.task_timeout_seconds),
            })

            output = response.get("output", "")
            tokens_used = response.get("tokens_used", 0)
            duration = response.get("duration", 0.0)

            # Score the result
            score = self._score_output(task, output)

            return BenchmarkResult(
                task_id=task.id,
                dimension=task.dimension,
                score=score,
                max_score=1.0,
                tokens_used=tokens_used,
                duration_seconds=duration,
                model_output=output,
                expected=task.expected_answer or "",
                passed=score > 0.5,
            )
        except Exception as exc:
            return BenchmarkResult(
                task_id=task.id,
                dimension=task.dimension,
                score=0.0,
                max_score=1.0,
                tokens_used=0,
                duration_seconds=0.0,
                model_output="",
                expected=task.expected_answer or "",
                passed=False,
                error=str(exc),
            )

    def _score_output(self, task: BenchmarkTask, output: str) -> float:
        """Score model output against expected answer or validation function."""
        if task.validation_fn is not None:
            return task.validation_fn(output)

        if task.expected_answer is not None:
            output_lower = output.lower()

            # If expected answer contains commas, check each part individually
            # (e.g., "utils.py, service.py, main.py" -> check each file mentioned)
            if "," in task.expected_answer:
                parts = [p.strip().lower() for p in task.expected_answer.split(",")]
                found = sum(1 for p in parts if p in output_lower)
                return found / len(parts)

            # Simple substring check for non-list answers
            if task.expected_answer.lower() in output_lower:
                return 1.0
            return 0.0

        # No expected answer and no validation function
        return 0.0

    async def _execute_task(self, params: dict) -> dict:
        """Execute a task against the Ollama API."""
        import aiohttp

        url = f"{self.config.ollama_host}/api/generate"
        timeout = aiohttp.ClientTimeout(total=params.get("time_budget", self.config.task_timeout_seconds))
        payload = {
            "model": params["model"],
            "prompt": params["prompt"],
            "stream": False,
            "options": {
                "num_ctx": self.config.num_ctx,
            },
        }

        start = time.time()
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, json=payload) as resp:
                data = await resp.json()

        duration = time.time() - start
        return {
            "output": data.get("response", ""),
            "tokens_used": data.get("eval_count", 0) + data.get("prompt_eval_count", 0),
            "duration": duration,
        }

    def compare(self, baseline_id: str, after_id: str) -> ComparisonReport:
        """Compare two benchmark runs via the leaderboard."""
        return self.leaderboard.compare(baseline_id, after_id)

    def export_results(self, path: Optional[Path] = None) -> Path:
        """Export all results to a TSV file."""
        if path is None:
            results_dir = self.workspace / self.config.results_dir
            results_dir.mkdir(parents=True, exist_ok=True)
            path = results_dir / "results.tsv"
        self.leaderboard.export_tsv(path)
        return path
