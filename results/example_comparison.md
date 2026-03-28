# Benchmark Results

Generated from original experiments on dual NVIDIA RTX 4000 Ada Generation GPUs (40GB total VRAM).

## Cross-Model Comparison

All models from the Qwen 3.5 family. Baseline = no scaffolding. Scaffolded = context enrichment enabled.

| Dimension | 2.7B scaffolded | 4.7B baseline | 4.7B scaffolded | 27B scaffolded |
|-----------|:---:|:---:|:---:|:---:|
| Context Retention | 0.667 | 0.667 | 1.000 | 0.333* |
| **Multi-File Coherence** | **0.750** | **0.000** | **1.000** | **1.000** |
| Architectural Reasoning | 1.000 | 1.000 | 1.000 | 1.000 |
| Autonomy | 1.000 | 1.000 | 1.000 | 1.000 |
| Fix Iterations | 1.000 | 1.000 | 1.000 | 1.000 |
| Novel Solving | 0.333 | 0.333 | 0.667 | 0.667 |
| **Composite** | **0.792** | **0.667** | **0.944** | **0.833** |

*27B context retention limited by VRAM constraints (8K context vs 32K for smaller models).

## Key Findings

1. **Multi-file coherence: 0% to 100%.** The 4.7B model scores 0% on multi-file refactoring without scaffolding and 100% with ~200 tokens of structural context added to each prompt.

2. **2.7B with scaffolding beats unscaffolded 4.7B.** The scaffolded 2.7B model (composite 0.792) outperforms the unscaffolded 4.7B model (composite 0.667). A model with 1.7x fewer parameters achieves higher overall performance.

3. **Diminishing returns on model scale.** The 27B model (0.833) does not improve over the 4.7B (0.944) when scaffolding is present. The 4.7B is the sweet spot.

4. **Three dimensions saturate at 100%.** Architectural reasoning, autonomy, and fix iterations score 100% across all model sizes with scaffolding.

5. **Novel solving is the hardest dimension.** Both 4.7B and 27B score 0.667 (1 of 3 tasks times out). This dimension requires cross-file root cause analysis.

## Context Hotswapping Results

| Metric | Traditional | Hotswapping | Improvement |
|--------|------------|-------------|-------------|
| Peak utilization | 93% | 61% | 32% reduction |
| Free working space | 561 tokens | 3,167 tokens | 5.6x more |
| Checkpoint compression | 1:1 | 15:1 | 15x |
| Context quality trend | Degrading | Improving | Inverted |

## Run IDs

- 4.7B baseline: `5c797d71`
- 4.7B scaffolded (multifile only): `b2ba80cc`
- 2.7B scaffolded: `ca3285d8`
- 27B scaffolded: `1c6b410d`

## Hardware

- 2x NVIDIA RTX 4000 Ada Generation (20GB each, 40GB total)
- Ollama (host, not Docker)
- 27B model split across both GPUs (~12GB each)
