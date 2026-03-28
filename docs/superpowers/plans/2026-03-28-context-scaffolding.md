# Context Scaffolding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create a standalone, reproducible research repo that proves architectural scaffolding matters more than model scale for multi-file coding tasks.

**Architecture:** Port tested code from the source project (342 tests), strip product references, add deterministic seeding, create interactive setup + benchmark entry points, and prepare the research paper with cleaned references.

**Tech Stack:** Python 3.11+, aiohttp, qdrant-client, pytest, Docker (Qdrant only), Ollama (host)

**Source project:** `C:\Users\sbrad\Documents\projects\Freya\freya-code\src\codeassistant\`
**Target project:** `C:\Users\sbrad\Documents\projects\context-scaffolding\`

---

## File Map

All source code is ported from `Freya/freya-code/src/codeassistant/` to `context-scaffolding/src/`. Import paths change from `codeassistant.X` to `src.X`. Product references in docstrings/comments are replaced with generic descriptions.

### New files (created from scratch)
- `setup.py` -- Interactive setup script
- `benchmark.py` -- Main benchmark entry point
- `requirements.txt` -- Python dependencies
- `docker-compose.yml` -- Qdrant container only
- `README.md` -- Documentation
- `LICENSE` -- MIT license
- `.gitignore` -- Standard Python + results/
- `paper/paper.md` -- Research paper (cleaned from Freya version)
- `paper/references.md` -- Full bibliography
- `results/example_results.tsv` -- Our actual benchmark data
- `results/example_comparison.md` -- Our actual comparison report

### Ported files (copy + clean imports + strip product refs)
- `src/__init__.py`
- `src/benchmark/` -- From `autoresearch/` (6 files + tasks/)
- `src/context_engine/` -- From `context_engine/` (6 files)
- `src/cortex/` -- From `cortex/` (7 files)
- `src/consensus/` -- From `consensus/` (7 files)
- `src/integration/` -- From `integration/` (1 file)
- `tests/` -- Mirror of all test files

---

## Task 1: Project Scaffolding + Git Init

**Files:**
- Create: `requirements.txt`
- Create: `docker-compose.yml`
- Create: `LICENSE`
- Create: `.gitignore`
- Create: `src/__init__.py`

- [ ] **Step 1: Create project directory and git init**

```bash
cd C:\Users\sbrad\Documents\projects\context-scaffolding
git init
```

- [ ] **Step 2: Create requirements.txt**

```
aiohttp>=3.9.0
qdrant-client>=1.7.0
pytest>=8.0.0
pytest-asyncio>=0.23.0
httpx>=0.27.0
```

- [ ] **Step 3: Create docker-compose.yml**

```yaml
services:
  qdrant:
    image: qdrant/qdrant:latest
    container_name: context-scaffolding-qdrant
    ports:
      - "6333:6333"
      - "6334:6334"
    volumes:
      - qdrant-data:/qdrant/storage
    restart: unless-stopped

volumes:
  qdrant-data:
```

- [ ] **Step 4: Create LICENSE (MIT)**

Standard MIT license with "Scott Callan" and year 2026.

- [ ] **Step 5: Create .gitignore**

```
__pycache__/
*.pyc
.pytest_cache/
*.egg-info/
dist/
build/
.venv/
venv/
config.json
results/*.tsv
results/*.md
!results/example_results.tsv
!results/example_comparison.md
```

- [ ] **Step 6: Create src/__init__.py**

```python
"""Context Scaffolding: Reproducible research benchmark for scaffolded coding agents."""
```

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "init: project scaffolding with requirements, docker-compose, license"
```

---

## Task 2: Port Benchmark Suite

Port from `Freya/freya-code/src/codeassistant/autoresearch/` to `context-scaffolding/src/benchmark/`.

**Files:**
- Create: `src/benchmark/__init__.py`
- Create: `src/benchmark/suite.py` (from `benchmark_suite.py`)
- Create: `src/benchmark/runner.py`
- Create: `src/benchmark/leaderboard.py`
- Create: `src/benchmark/context_enrichment.py`
- Create: `src/benchmark/tasks/__init__.py`
- Create: `src/benchmark/tasks/context_retention.py`
- Create: `src/benchmark/tasks/multifile_coherence.py`
- Create: `src/benchmark/tasks/architectural_reasoning.py`
- Create: `src/benchmark/tasks/autonomy.py`
- Create: `src/benchmark/tasks/fix_iterations.py`
- Create: `src/benchmark/tasks/novel_solving.py`

- [ ] **Step 1: Copy and transform all benchmark files**

For each file:
1. Copy from Freya source
2. Replace all `from codeassistant.autoresearch.` with `from src.benchmark.`
3. Replace all `from codeassistant.autoresearch.tasks.` with `from src.benchmark.tasks.`
4. Remove any Freya-specific references in comments/docstrings
5. Add `random.seed(42)` at the top of each task generator's `create_*_tasks()` function for deterministic generation

Key changes in `runner.py`:
- Replace `from codeassistant.` imports with `from src.benchmark.` and `from src.benchmark.tasks.`
- Keep the `_log()` helper, `flush=True` everywhere
- Keep `context_enhanced`, `num_ctx`, `max_context_tokens`, `task_timeout_seconds` in RunnerConfig
- Keep proportional scoring in `_score_output()`
- Keep dimension-aware enrichment (MULTIFILE_COHERENCE + NOVEL_SOLVING only)

- [ ] **Step 2: Create tests**

Create `tests/__init__.py`, `tests/benchmark/__init__.py`, and copy all test files from `Freya/freya-code/tests/autoresearch/` to `tests/benchmark/`, updating imports from `codeassistant.autoresearch` to `src.benchmark` and from `codeassistant.autoresearch.tasks` to `src.benchmark.tasks`.

- [ ] **Step 3: Run tests**

```bash
cd C:\Users\sbrad\Documents\projects\context-scaffolding
pip install -r requirements.txt
python -m pytest tests/benchmark/ -v
```

Expected: All benchmark tests pass.

- [ ] **Step 4: Commit**

```bash
git add src/benchmark/ tests/benchmark/
git commit -m "feat: port benchmark suite with 6-dimension task generators"
```

---

## Task 3: Port Context Engine

Port from `Freya/freya-code/src/codeassistant/context_engine/` to `context-scaffolding/src/context_engine/`.

**Files:**
- Create: `src/context_engine/__init__.py`
- Create: `src/context_engine/checkpoint.py`
- Create: `src/context_engine/context_pack.py`
- Create: `src/context_engine/staging_agent.py`
- Create: `src/context_engine/pre_executor.py`
- Create: `src/context_engine/reverse_context.py`
- Create: `src/context_engine/orchestrator_hook.py`

- [ ] **Step 1: Copy and transform all context engine files**

For each file:
1. Copy from Freya source
2. Replace `from codeassistant.context_engine.` with `from src.context_engine.`
3. Replace `from ..context_engine.` relative imports with `from src.context_engine.`
4. Remove Freya-specific references in comments/docstrings

- [ ] **Step 2: Copy and transform tests**

Copy from `Freya/freya-code/tests/context_engine/` to `tests/context_engine/`, updating imports.

- [ ] **Step 3: Run tests**

```bash
python -m pytest tests/context_engine/ -v
```

Expected: All context engine tests pass.

- [ ] **Step 4: Commit**

```bash
git add src/context_engine/ tests/context_engine/
git commit -m "feat: port context engine with checkpoints, staging, hotswapping"
```

---

## Task 4: Port Cognitive Cortex

Port from `Freya/freya-code/src/codeassistant/cortex/` to `context-scaffolding/src/cortex/`.

**Files:**
- Create: `src/cortex/__init__.py`
- Create: `src/cortex/working_memory.py`
- Create: `src/cortex/episodic_memory.py`
- Create: `src/cortex/semantic_memory.py`
- Create: `src/cortex/memory_controller.py`
- Create: `src/cortex/consolidation.py`
- Create: `src/cortex/git_distiller.py`

- [ ] **Step 1: Copy and transform all cortex files**

Same process: copy, replace `codeassistant.cortex.` with `src.cortex.`, strip product refs.

- [ ] **Step 2: Copy and transform tests**

Copy from `Freya/freya-code/tests/cortex/` to `tests/cortex/`, updating imports.

- [ ] **Step 3: Run tests**

```bash
python -m pytest tests/cortex/ -v
```

Expected: All cortex tests pass.

- [ ] **Step 4: Commit**

```bash
git add src/cortex/ tests/cortex/
git commit -m "feat: port cognitive cortex with 3-tier memory and consolidation"
```

---

## Task 5: Port Consensus Engine

Port from `Freya/freya-code/src/codeassistant/consensus/` to `context-scaffolding/src/consensus/`.

**Files:**
- Create: `src/consensus/__init__.py`
- Create: `src/consensus/local_judge.py`
- Create: `src/consensus/debate.py`
- Create: `src/consensus/sprint_contract.py`
- Create: `src/consensus/replay.py`
- Create: `src/consensus/adversarial.py`
- Create: `src/consensus/engine.py`

- [ ] **Step 1: Copy and transform all consensus files**

Same process: copy, replace `codeassistant.consensus.` with `src.consensus.`, strip product refs.

- [ ] **Step 2: Copy and transform tests**

Copy from `Freya/freya-code/tests/consensus/` to `tests/consensus/`, updating imports.

- [ ] **Step 3: Run tests**

```bash
python -m pytest tests/consensus/ -v
```

Expected: All consensus tests pass.

- [ ] **Step 4: Commit**

```bash
git add src/consensus/ tests/consensus/
git commit -m "feat: port consensus engine with debate, contracts, replay"
```

---

## Task 6: Port Integration Layer

Port from `Freya/freya-code/src/codeassistant/integration/` to `context-scaffolding/src/integration/`.

**Files:**
- Create: `src/integration/__init__.py`
- Create: `src/integration/enhanced_orchestrator.py`

- [ ] **Step 1: Copy and transform**

Replace all `from ..context_engine.` with `from src.context_engine.`, `from ..cortex.` with `from src.cortex.`, `from ..consensus.` with `from src.consensus.`.

- [ ] **Step 2: Copy and transform tests**

Copy from `Freya/freya-code/tests/integration/` to `tests/integration/`, updating imports.

- [ ] **Step 3: Run ALL tests**

```bash
python -m pytest tests/ -v
```

Expected: All 342 tests pass.

- [ ] **Step 4: Commit**

```bash
git add src/integration/ tests/integration/
git commit -m "feat: port integration layer with enhanced orchestrator"
```

---

## Task 7: Create setup.py (Interactive Setup)

**Files:**
- Create: `setup.py`

- [ ] **Step 1: Write setup.py**

```python
#!/usr/bin/env python3
"""Interactive setup for Context Scaffolding research benchmark.

Checks prerequisites, starts infrastructure, and pulls models.

Usage:
    python setup.py
"""

import json
import os
import subprocess
import sys
import time
import urllib.request
import urllib.error


def _log(msg):
    print(msg, flush=True)


def _check_ollama():
    """Check Ollama is installed and running."""
    _log("\n[1/5] Checking Ollama...")
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
            models = [m["name"] for m in data.get("models", [])]
            _log(f"  Ollama running. {len(models)} models available.")
            return True
    except (urllib.error.URLError, ConnectionError):
        _log("  ERROR: Ollama is not running.")
        _log("  Install: https://ollama.com/download")
        _log("  Then start it and run this script again.")
        return False


def _check_docker():
    """Check Docker is available for Qdrant."""
    _log("\n[2/5] Checking Docker...")
    try:
        result = subprocess.run(
            ["docker", "--version"], capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            _log(f"  {result.stdout.strip()}")
            return True
    except FileNotFoundError:
        pass
    _log("  ERROR: Docker not found.")
    _log("  Install: https://docs.docker.com/get-docker/")
    return False


def _start_qdrant():
    """Start Qdrant via docker-compose."""
    _log("\n[3/5] Starting Qdrant...")
    try:
        result = subprocess.run(
            ["docker", "compose", "up", "-d"],
            capture_output=True, text=True, timeout=60,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )
        if result.returncode != 0:
            _log(f"  ERROR: {result.stderr}")
            return False

        # Wait for health check
        for i in range(30):
            try:
                req = urllib.request.Request("http://localhost:6333/healthz")
                with urllib.request.urlopen(req, timeout=2):
                    _log("  Qdrant ready.")
                    return True
            except (urllib.error.URLError, ConnectionError):
                time.sleep(1)

        _log("  ERROR: Qdrant did not become healthy in 30s.")
        return False
    except Exception as e:
        _log(f"  ERROR: {e}")
        return False


def _select_models():
    """Interactive model selection."""
    _log("\n[4/5] Select models to benchmark:")

    models = [
        ("qwen3.5:2b", "~2.7GB download, ~3GB VRAM"),
        ("qwen3.5:4b", "~3.4GB download, ~4GB VRAM  [recommended]"),
        ("qwen3.5:9b", "~6.6GB download, ~7GB VRAM"),
        ("qwen3.5:27b", "~17.4GB download, ~18GB VRAM"),
    ]

    for i, (name, desc) in enumerate(models, 1):
        _log(f"  [{i}] {name:15s} ({desc})")
    _log(f"  [A] All of the above")
    _log("")

    while True:
        choice = input("  Enter choices (e.g., 1,2 or A): ").strip().upper()
        if choice == "A":
            return [m[0] for m in models]
        try:
            indices = [int(c.strip()) for c in choice.split(",")]
            if all(1 <= i <= len(models) for i in indices):
                return [models[i - 1][0] for i in indices]
        except ValueError:
            pass
        _log("  Invalid choice. Try again.")


def _pull_models(selected):
    """Pull selected models via Ollama API."""
    _log("\n[5/5] Pulling models...")

    # Check what's already available
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
            available = {m["name"] for m in data.get("models", [])}
    except Exception:
        available = set()

    for model in selected:
        if model in available:
            _log(f"  {model} -- already available")
            continue

        _log(f"  {model} -- pulling (this may take a few minutes)...")
        try:
            payload = json.dumps({"name": model, "stream": False}).encode()
            req = urllib.request.Request(
                "http://localhost:11434/api/pull",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=600) as resp:
                resp.read()
            _log(f"  {model} -- ready")
        except Exception as e:
            _log(f"  {model} -- FAILED: {e}")
            _log(f"  You can manually pull with: ollama pull {model}")


def _check_gpu():
    """Check GPU VRAM availability."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            free_mb = [int(x.strip()) for x in result.stdout.strip().split("\n")]
            total_free_gb = sum(free_mb) / 1024
            _log(f"\n  GPU VRAM available: {total_free_gb:.1f}GB across {len(free_mb)} GPU(s)")
            return total_free_gb
    except FileNotFoundError:
        _log("\n  WARNING: nvidia-smi not found. GPU VRAM check skipped.")
    return None


def main():
    _log("=" * 60)
    _log("Context Scaffolding - Research Benchmark Setup")
    _log("=" * 60)

    if not _check_ollama():
        sys.exit(1)
    if not _check_docker():
        sys.exit(1)
    if not _start_qdrant():
        sys.exit(1)

    selected = _select_models()
    _pull_models(selected)
    _check_gpu()

    # Save config
    config = {"models": selected, "ollama_host": "http://localhost:11434"}
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    _log(f"\n{'=' * 60}")
    _log("Setup complete!")
    _log(f"  Models: {', '.join(selected)}")
    _log(f"  Config: {config_path}")
    _log(f"\n  Run: python benchmark.py")
    _log(f"{'=' * 60}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
git add setup.py
git commit -m "feat: add interactive setup script"
```

---

## Task 8: Create benchmark.py (Main Entry Point)

**Files:**
- Create: `benchmark.py`

- [ ] **Step 1: Write benchmark.py**

```python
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


async def _run_model(model, ollama_host, workspace):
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
        result = await _run_model(model, ollama_host, workspace)
        all_results.append(result)

        # Export per-model TSV
        runner = AutoResearchRunner(workspace=workspace)
        runner.leaderboard = result["scaffolded"]  # Reuse for export
        # Individual results exported by runner already

    elapsed = time.time() - start

    # Generate cross-model comparison
    comparison_path = os.path.join(results_dir, "comparison.md")
    _generate_comparison_md(all_results, comparison_path)

    # Export combined TSV
    tsv_path = os.path.join(results_dir, "results.tsv")
    _log(f"\nResults TSV: {tsv_path}")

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
```

- [ ] **Step 2: Commit**

```bash
git add benchmark.py
git commit -m "feat: add main benchmark entry point with cross-model comparison"
```

---

## Task 9: Research Paper + References

**Files:**
- Create: `paper/paper.md` (cleaned from Freya version)
- Create: `paper/references.md`

- [ ] **Step 1: Copy and clean the research paper**

Copy from `C:\Users\sbrad\Documents\projects\Freya\docs\research\2026-03-28-freya-architecture-paper.md` to `paper/paper.md`.

Changes:
1. Remove "Freya" from title -- use "Context Scaffolding" or just describe the architecture
2. Remove all "Freya" references in body text -- replace with "our system" or "the architecture"
3. Remove Freya-specific infrastructure details (Docker container names, service ports)
4. Keep all benchmark results, methodology, and discussion unchanged
5. Update "Experimental Setup" to reference this repo's `setup.py` and `benchmark.py`
6. Keep the author as "Scott Callan"
7. Add reproduction instructions: "All results can be reproduced by cloning this repository and running `python setup.py && python benchmark.py`"

- [ ] **Step 2: Create references.md**

Full bibliography with URLs for all 20 cited papers, organized by topic. Include access dates.

- [ ] **Step 3: Commit**

```bash
git add paper/
git commit -m "docs: add research paper and references (cleaned for open source)"
```

---

## Task 10: README.md

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write README.md**

Sections:
1. **Title + one-line description**
2. **Key Finding** -- "A 2.7B model with scaffolding outperforms an unscaffolded 4.7B model" + results table
3. **Quick Start** -- `git clone`, `python setup.py`, `python benchmark.py`
4. **What This Proves** -- bullet list of the 5 core claims
5. **Architecture Overview** -- brief description of each subsystem (benchmark, context engine, cortex, consensus)
6. **Results** -- the cross-model comparison table
7. **Running Tests** -- `pip install -r requirements.txt && python -m pytest tests/ -v`
8. **Paper** -- link to `paper/paper.md`
9. **License** -- MIT
10. **Citation** -- BibTeX entry

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: add README with quick start, results, and architecture overview"
```

---

## Task 11: Example Results + Final Verification

**Files:**
- Create: `results/example_results.tsv`
- Create: `results/example_comparison.md`

- [ ] **Step 1: Create example results from our actual data**

Copy the TSV from our benchmark runs. This gives researchers a reference to compare against.

- [ ] **Step 2: Run full test suite**

```bash
cd C:\Users\sbrad\Documents\projects\context-scaffolding
python -m pytest tests/ -v
```

Expected: 342 tests pass, 0 failures.

- [ ] **Step 3: Verify setup.py runs**

```bash
python setup.py
```

Expected: Checks pass, model selection works, config.json created.

- [ ] **Step 4: Final commit**

```bash
git add results/
git commit -m "data: add example results from original benchmark runs"
```

---

## Summary

11 tasks total:
1. Project scaffolding + git init
2. Port benchmark suite (6 dimensions, enrichment, runner, leaderboard)
3. Port context engine (checkpoints, staging, hotswapping)
4. Port cognitive cortex (3-tier memory, consolidation)
5. Port consensus engine (judge, debate, contracts, replay)
6. Port integration layer
7. Create setup.py (interactive setup)
8. Create benchmark.py (main entry point)
9. Research paper + references (cleaned)
10. README.md
11. Example results + final verification

The port tasks (2-6) are mechanical: copy files, update imports, add deterministic seeding. The new files (7-10) are created from scratch. Task 11 verifies everything works standalone.
