"""Karpathy-style autoresearch training loop.

The loop:
1. BENCHMARK - measure current capability
2. IDENTIFY - find weakest dimension
3. RESEARCH - search for techniques
4. PROPOSE - generate improvement (via Ollama)
5. TEST - re-benchmark with enhancement
6. KEEP/DISCARD - improved? keep. not? discard.
7. REPEAT - forever

Based on Karpathy's autoresearch: fixed time budget, git-branch
isolation, single canonical metric, never stop.
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from .suite import BenchmarkDimension
from .researcher import AutoResearcher, ExperimentResult, ResearchFinding
from .runner import AutoResearchRunner, RunnerConfig

logger = logging.getLogger(__name__)


def _log(msg: str) -> None:
    print(msg, flush=True)


@dataclass
class LoopConfig:
    """Configuration for the autoresearch training loop."""

    max_iterations: int = 0  # 0 = infinite
    pause_between_iterations: int = 10  # seconds
    runner_config: RunnerConfig = field(default_factory=RunnerConfig)
    smcp_url: str = "http://localhost:8090"
    workspace: str = "."


@dataclass
class LoopIteration:
    """Record of one loop iteration."""

    iteration: int
    weakness: str
    findings_count: int
    experiment: Optional[ExperimentResult] = None
    duration_seconds: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)


class AutoResearchLoop:
    """The main autoresearch training loop."""

    def __init__(self, config: LoopConfig):
        self.config = config
        self.runner = AutoResearchRunner(
            workspace=config.workspace,
            config=config.runner_config,
        )
        self.researcher = AutoResearcher(
            smcp_url=config.smcp_url,
            ollama_host=config.runner_config.ollama_host,
        )
        self._iterations: list[LoopIteration] = []
        self._running = False
        self._baseline_id: Optional[str] = None

    async def run(self) -> list[LoopIteration]:
        """Run the autoresearch loop.

        Returns list of iteration records when stopped.
        """
        self._running = True
        iteration = 0

        # Step 0: Establish baseline
        _log("\n" + "=" * 80)
        _log("AUTORESEARCH LOOP STARTING")
        _log("=" * 80)

        _log("\n[BASELINE] Running initial benchmark...")
        baseline = await self.runner.run_baseline()
        self._baseline_id = baseline.id
        _log(f"[BASELINE] Composite: {baseline.composite_score():.4f}")

        while self._running:
            iteration += 1
            if self.config.max_iterations > 0 and iteration > self.config.max_iterations:
                _log(
                    f"\n[LOOP] Max iterations ({self.config.max_iterations}) reached. Stopping."
                )
                break

            iter_start = time.time()
            _log(f"\n{'=' * 80}")
            _log(f"ITERATION {iteration}")
            _log(f"{'=' * 80}")

            try:
                record = await self._run_iteration(iteration)
                self._iterations.append(record)

                _log(
                    f"\n[ITERATION {iteration}] "
                    f"Weakness: {record.weakness} | "
                    f"Findings: {record.findings_count} | "
                    f"Verdict: {record.experiment.verdict if record.experiment else 'N/A'} | "
                    f"Duration: {record.duration_seconds:.1f}s"
                )

            except Exception as e:
                _log(f"\n[ERROR] Iteration {iteration} failed: {e}")
                logger.exception("Iteration %d failed", iteration)

            # Pause between iterations
            if self._running and self.config.pause_between_iterations > 0:
                _log(f"\n[PAUSE] Waiting {self.config.pause_between_iterations}s...")
                await asyncio.sleep(self.config.pause_between_iterations)

        _log(f"\n[LOOP] Completed {len(self._iterations)} iterations")
        return self._iterations

    async def _run_iteration(self, iteration: int) -> LoopIteration:
        """Run a single iteration of the loop."""
        start = time.time()

        # 1. Get current scores
        _log(f"\n[{iteration}] BENCHMARK - Measuring current capability...")
        current = await self.runner.run_benchmark(technique=f"iter-{iteration}-measure")
        scores = {}
        for dim in BenchmarkDimension:
            score = current.dimension_score(dim)
            if score is not None:
                scores[dim.value] = score

        # 2. Identify weakness
        weakness = await self.researcher.identify_weakness(scores)
        _log(
            f"[{iteration}] IDENTIFY - Weakest dimension: {weakness} ({scores.get(weakness, 0):.4f})"
        )

        # 3. Research techniques
        _log(f"[{iteration}] RESEARCH - Searching for techniques...")
        findings = await self.researcher.research_technique(weakness, max_results=3)

        record = LoopIteration(
            iteration=iteration,
            weakness=weakness,
            findings_count=len(findings),
        )

        if not findings:
            _log(f"[{iteration}] No findings. Skipping experiment.")
            record.duration_seconds = time.time() - start
            return record

        # 4. Pick best finding and test
        best = findings[0]  # TODO: rank by relevance
        _log(f"[{iteration}] TEST - Testing: {best.title[:60]}")

        # Run benchmark with the technique name for tracking
        after = await self.runner.run_benchmark(technique=best.technique[:60])

        # 5. Compare
        report = self.runner.compare(current.id, after.id)
        _log(f"[{iteration}] VERDICT: {report.summary}")

        record.experiment = ExperimentResult(
            finding=best,
            baseline_id=current.id,
            after_id=after.id,
            improved=report.improved,
            deltas={d.value: v for d, v in report.deltas.items()},
            verdict="KEEP" if report.improved else "DISCARD",
        )

        record.duration_seconds = time.time() - start
        return record

    def stop(self) -> None:
        """Stop the loop after the current iteration."""
        self._running = False

    def get_history(self) -> list[LoopIteration]:
        """Get all iteration records."""
        return list(self._iterations)

    def get_summary(self) -> str:
        """Get a summary of the loop's progress."""
        if not self._iterations:
            return "No iterations completed."

        total = len(self._iterations)
        kept = sum(1 for i in self._iterations if i.experiment and i.experiment.improved)
        discarded = sum(
            1 for i in self._iterations if i.experiment and not i.experiment.improved
        )
        no_findings = sum(1 for i in self._iterations if not i.experiment)

        return (
            f"Iterations: {total} | "
            f"Kept: {kept} | Discarded: {discarded} | No findings: {no_findings}"
        )
