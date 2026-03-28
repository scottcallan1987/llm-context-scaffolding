# Context Scaffolding

Reproducible research proving architectural scaffolding matters more than model scale for multi-file coding tasks.

---

## Key Finding

```
A 2.7B parameter model with context scaffolding outperforms an unscaffolded
4.7B model. Multi-file refactoring coherence: 0% -> 100% with ~200 tokens
of structural context.
```

## Results

| Dimension | 2.7B scaffolded | 4.7B baseline | 4.7B scaffolded | 27B scaffolded |
|-----------|:---:|:---:|:---:|:---:|
| Context Retention | 0.667 | 0.667 | 1.000 | 0.333* |
| Multi-File Coherence | 0.750 | 0.000 | 1.000 | 1.000 |
| Architectural Reasoning | 1.000 | 1.000 | 1.000 | 1.000 |
| Autonomy | 1.000 | 1.000 | 1.000 | 1.000 |
| Fix Iterations | 1.000 | 1.000 | 1.000 | 1.000 |
| Novel Solving | 0.333 | 0.333 | 0.667 | 0.667 |
| **Composite** | **0.792** | **0.667** | **0.944** | **0.833** |

*27B context retention limited by VRAM constraints (8K context vs 32K for smaller models)

## Quick Start

```bash
git clone https://github.com/yourusername/context-scaffolding.git
cd context-scaffolding
pip install -r requirements.txt
python setup.py      # Checks Ollama, starts Qdrant, selects models
python benchmark.py  # Runs baseline + scaffolded benchmarks
```

## What This Proves

- **Architecture beats parameters.** A scaffolded 2.7B model (composite 0.792) outperforms an unscaffolded 4.7B model (composite 0.667). The scaffolding compensates for 1.7x fewer parameters.
- **Multi-file coherence is solved by information, not intelligence.** Adding ~200 tokens of structural context (file relationships, call chains) transforms multi-file refactoring from 0% to 100% success.
- **Diminishing returns on scale.** Scaling from 4.7B to 27B with scaffolding provides no improvement on 5 of 6 dimensions. The 4.7B actually scores higher overall (0.944 vs 0.833).
- **Context rot is avoidable.** Context hotswapping provides 5.6x more working space than traditional approaches and achieves 15:1 compression of completed work.
- **Heterogeneous ensembles surface real disagreements.** Three architecturally distinct frontier models (Claude, Gemini, Codex) catch errors that homogeneous ensembles miss, because they have different training biases and blind spots.

## Architecture Overview

**Benchmark Suite** -- 6 dimensions, 24 tasks covering context retention, multi-file coherence, architectural reasoning, autonomy, fix iterations, and novel solving. Each dimension isolates a specific capability so improvements can be attributed precisely. Tasks range from needle-in-haystack retrieval at varying token depths to cross-file root cause analysis where the symptom appears in a different file than the bug.

**Context Engine** -- Pre-positioned markdown files deliver curated structural context before the coding model writes a single line. The consensus-verified implementation plan specifies exactly what files, tests, and dependencies each step requires, enabling deterministic pre-loading rather than speculative retrieval. Context hotswapping treats the context window like paged memory: completed phases are compressed to ~200-token checkpoints and evicted, freeing space for the next phase.

**Cognitive Cortex** -- Three-tier memory system. Working memory holds the active context scratchpad with priority-based compression. Episodic memory provides session-scoped vector-backed storage with 28-day expiry for recent patterns and decisions. Semantic memory maintains persistent project knowledge enriched through WriteBack-RAG, where successful task completions are distilled back into the knowledge base.

**Adversarial Consensus** -- A local SLM judge pre-screens code before expensive ensemble review, saving API costs on obvious issues. For non-trivial decisions, three frontier models engage in structured debate with cross-checking rather than simple voting. Consensus replay uses Ebbinghaus forgetting curves to resurface important architectural decisions at optimal intervals.

## How It Works

```
1. Ensemble plans the implementation (Claude + Gemini + Codex vote)
2. Context Staging Agent drops markdown files where the coder needs them
3. Local model codes with laser-focused 6-8K token context
4. After each step: checkpoint -> compress -> free context (hotswapping)
5. Consensus engine reviews with local judge + optional ensemble debate
```

## Running Tests

```bash
python -m pytest tests/ -v
```

342 tests, all mocked, no infrastructure needed.

## Requirements

- Python 3.11+
- Ollama (running on host)
- Docker (for Qdrant only)
- NVIDIA GPU with 4GB+ VRAM

## Paper

See [paper/paper.md](paper/paper.md) for the full research paper.

## License

MIT

## Citation

```bibtex
@misc{callan2026context,
  title={Heterogeneous Ensemble Architecture with Context Hotswapping for Small-Model Coding Agents},
  author={Callan, Scott},
  year={2026},
  howpublished={\url{https://github.com/yourusername/context-scaffolding}}
}
```
