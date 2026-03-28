#!/usr/bin/env python3
"""Context Scaffolding - Reproducible Benchmark Runner.

Runs the 6-dimension coding benchmark with and without context
scaffolding, generates before/after comparison, and exports results.

Usage:
    python setup.py          # First time: setup infrastructure + models
    python benchmark.py      # Run benchmarks and generate results

Results are saved to results/ directory.
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.benchmark.runner import AutoResearchRunner, RunnerConfig
from src.benchmark.suite import BenchmarkDimension


def _log(msg):
    print(msg, flush=True)


def _load_config():
    """Load config from setup.py output."""
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    if not os.path.exists(config_path):
        _log("ERROR: config.json not found. Run 'python setup.py' first.")
        sys.exit(1)
    with open(config_path) as f:
        return json.load(f)


async def _run_model(model, ollama_host, workspace, results_dir):
    """Run baseline + scaffolded benchmark for one model."""
    _log(f"\n{'=' * 70}")
    _log(f"MODEL: {model}")
    _log(f"{'=' * 70}")

    # Determine context window based on model size
    if "27b" in model:
        num_ctx = 8192
        max_context = 6000
        timeout = 300
    else:
        num_ctx = 32768
        max_context = 25000
        timeout = 120

    # --- BASELINE (no scaffolding) ---
    _log(f"\n--- BASELINE (no scaffolding) ---")
    runner_baseline = AutoResearchRunner(
        workspace=workspace,
        config=RunnerConfig(
            models=[model],
            ollama_host=ollama_host,
            num_ctx=num_ctx,
            max_context_tokens=max_context,
            task_timeout_seconds=timeout,
            context_enhanced=False,
        ),
    )
    baseline = await runner_baseline.run_benchmark(technique="baseline")

    # --- SCAFFOLDED (with context enrichment) ---
    _log(f"\n--- SCAFFOLDED (with context enrichment) ---")
    runner_scaffolded = AutoResearchRunner(
        workspace=workspace,
        config=RunnerConfig(
            models=[model],
            ollama_host=ollama_host,
            num_ctx=num_ctx,
            max_context_tokens=max_context,
            task_timeout_seconds=timeout,
            context_enhanced=True,
        ),
    )
    scaffolded = await runner_scaffolded.run_benchmark(technique="scaffolded")

    # --- EXPORT per-model TSV ---
    # Each runner has its own leaderboard with its recorded runs.
    # Export both baseline and scaffolded results into a single per-model TSV.
    # Record the baseline run into the scaffolded runner's leaderboard so both
    # runs appear in one export.
    runner_scaffolded.leaderboard.record_run(baseline)
    model_safe = model.replace(":", "_").replace("/", "_")
    tsv_path = os.path.join(results_dir, f"{model_safe}_results.tsv")
    runner_scaffolded.export_results(path=Path(tsv_path))
    _log(f"  Results exported: {tsv_path}")

    # --- COMPARISON ---
    report = runner_scaffolded.compare(baseline.id, scaffolded.id)
    _log(f"\n--- COMPARISON ---")
    _log(report.summary)

    return {
        "model": model,
        "baseline": baseline,
        "scaffolded": scaffolded,
        "report": report,
    }


def _generate_comparison_md(all_results, output_path):
    """Generate a markdown comparison report."""
    lines = [
        "# Benchmark Results",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Cross-Model Comparison",
        "",
    ]

    # Header
    models = [r["model"] for r in all_results]
    header = "| Dimension |"
    separator = "|-----------|"
    for m in models:
        header += f" {m} baseline | {m} scaffolded |"
        separator += ":---:|:---:|"
    lines.append(header)
    lines.append(separator)

    # Rows
    for dim in BenchmarkDimension:
        row = f"| {dim.value} |"
        for r in all_results:
            b_score = r["baseline"].dimension_score(dim)
            s_score = r["scaffolded"].dimension_score(dim)
            b_str = f"{b_score:.3f}" if b_score is not None else "N/A"
            s_str = f"{s_score:.3f}" if s_score is not None else "N/A"
            row += f" {b_str} | {s_str} |"
        lines.append(row)

    # Composites
    row = "| **Composite** |"
    for r in all_results:
        b = r["baseline"].composite_score()
        s = r["scaffolded"].composite_score()
        row += f" **{b:.3f}** | **{s:.3f}** |"
    lines.append(row)

    # Key findings
    lines.extend([
        "",
        "## Key Findings",
        "",
    ])
    for r in all_results:
        b_mf = r["baseline"].dimension_score(BenchmarkDimension.MULTIFILE_COHERENCE)
        s_mf = r["scaffolded"].dimension_score(BenchmarkDimension.MULTIFILE_COHERENCE)
        if b_mf is not None and s_mf is not None:
            lines.append(
                f"- **{r['model']}** multi-file coherence: "
                f"{b_mf:.0%} (baseline) -> {s_mf:.0%} (scaffolded)"
            )
        b_comp = r["baseline"].composite_score()
        s_comp = r["scaffolded"].composite_score()
        lines.append(
            f"- **{r['model']}** composite: "
            f"{b_comp:.3f} (baseline) -> {s_comp:.3f} (scaffolded)"
        )

    with open(output_path, "w") as f:
        f.write("\n".join(lines))

    _log(f"\nComparison report: {output_path}")


async def main():
    _log("=" * 70)
    _log("Context Scaffolding - Reproducible Benchmark")
    _log("=" * 70)

    config = _load_config()
    models = config["models"]
    ollama_host = config.get("ollama_host", "http://localhost:11434")
    workspace = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(workspace, "results")
    os.makedirs(results_dir, exist_ok=True)

    _log(f"Models: {', '.join(models)}")
    _log(f"Ollama: {ollama_host}")

    start = time.time()
    all_results = []

    for model in models:
        result = await _run_model(model, ollama_host, workspace, results_dir)
        all_results.append(result)

    elapsed = time.time() - start

    # Generate cross-model comparison
    comparison_path = os.path.join(results_dir, "comparison.md")
    _generate_comparison_md(all_results, comparison_path)

    # Final summary
    _log(f"\n{'=' * 70}")
    _log(f"ALL BENCHMARKS COMPLETE ({elapsed:.0f}s)")
    _log(f"{'=' * 70}")

    _log(f"\n{'Model':20s} {'Baseline':>10s} {'Scaffolded':>12s} {'Delta':>8s}")
    _log(f"{'-'*20} {'-'*10} {'-'*12} {'-'*8}")
    for r in all_results:
        b = r["baseline"].composite_score()
        s = r["scaffolded"].composite_score()
        d = s - b
        sign = "+" if d >= 0 else ""
        _log(f"{r['model']:20s} {b:>10.3f} {s:>12.3f} {sign}{d:>7.3f}")

    _log(f"\nResults saved to: {results_dir}/")
    _log(f"Comparison report: {comparison_path}")


if __name__ == "__main__":
    asyncio.run(main())
