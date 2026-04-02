# The Geometric Anatomy of Capability Acquisition in Transformers

Reproduction code and data for the paper ["The Geometric Anatomy of Capability Acquisition in Transformers"](https://arxiv.org/abs/2602.15997) by Jayadev Billa.

## Quick Start

```bash
# Install dependencies
uv sync

# Full reproduction (~5 days on 1 GPU, ~2 days on 3 GPUs)
uv run python scripts/reproduce_all.py --stage 1 --device cuda:0
uv run python scripts/reproduce_all.py --stage 2 --device cuda:0
uv run python scripts/reproduce_all.py --stage 3          # CPU only
uv run python scripts/reproduce_all.py --stage 4          # CPU only

# Split Stage 1 across GPUs:
uv run python scripts/reproduce_all.py --stage 1 --size nano micro small --device cuda:0
uv run python scripts/reproduce_all.py --stage 1 --size medium large --device cuda:0
uv run python scripts/reproduce_all.py --stage 1 --size xlarge --device cuda:0
```

## Repository Structure

```
src/geometric/                  # Core library
├── algo/                       # Algorithmic experiment (model, tokenizer, tasks, training, measures)
├── benchmarks/                 # Pythia benchmark definitions
├── measures/                   # Geometric measure implementations (Hessian, grad cov, etc.)
└── analysis/                   # Analysis utilities

scripts/                        # Reproduction pipeline
├── definitions.py              # Single source of truth for all paper definitions
├── reproduce_all.py            # Master orchestrator (4 stages)
├── algo_train.py               # Train algorithmic models
├── algo_train_freeze.py        # Train freeze-experiment models
├── algo_measure.py             # Compute geometric measures (Fisher, LLC)
├── algo_taskgeo_leace.py       # RankMe + per-layer RankMe + LEACE probing
├── compute_task_hessian_gradcov.py  # Task-specific Hessian and gradient covariance
├── download_checkpoints.py     # Download Pythia checkpoints from HuggingFace
├── prepare_validation_data.py  # Prepare Pile validation data for Pythia benchmarks
├── pythia_rankme.py            # Pythia task-specific RankMe
├── pythia_rankme_hard.py       # Pythia hard benchmark RankMe (logical deduction)
├── screen_hard_benchmarks.py   # Screen hard benchmarks on Pythia
├── paper_numbers.py            # Generate all paper numbers from computed results
├── generate_paper_figures.py   # Generate figure CSV data files
├── analyze_within_class.py     # Within-class concordance and swap test
├── analyze_freeze_experiment.py # Freeze experiment analysis
├── analyze_leace_probing.py    # LEACE probing analysis
├── verify_paper_claims.py      # Verify paper findings against regression results
├── dry_run.py                  # Verify all commands without executing
└── smoke_test.py               # Quick end-to-end validation

reference/                      # Pre-computed reference results for verification
```

## Reproduction Stages

| Stage | What | GPU-hrs | Output |
|-------|------|---------|--------|
| 1 | Algorithmic experiment: training (6 sizes × 3 seeds + 5 freeze), geometric measures, probing | ~40 | `algo_experiment/` |
| 2 | Pythia analysis: RankMe, hard benchmarks | ~17 | `results/` |
| 3 | Analysis: compute all paper numbers | <1 min (CPU) | stdout |
| 4 | Verification: check all findings | <1 min (CPU) | Pass/fail report |

## Key Definitions

All definitions are in `scripts/definitions.py`:

- **Capability acquisition**: accuracy >= 0.5 for >= 3 consecutive checkpoints
- **Precursor**: geometric transition step < acquisition step (simple temporal ordering)
- **Hard tasks**: ADD, MOD, MUL (based on acquisition timing at nano scale)
- **Easy tasks**: COPY, REV, CMP, PAR, SORT

## Verification

Stage 4 checks 11 pattern-level claims against the regression results:

- Top-down layer propagation (>= 30/32 task×model combinations)
- Hard-task RankMe precursor rate = 100% at all scales
- MOD collapse floor CV < 0.25 (scale-invariant)
- Cross-class concordance > 75%
- Probe extracts correct answer before model can produce it
- Pythia cross-scale ordering preserved (rho > 0.9)

Exact numeric values are expected to differ across training seeds. The verification checks that structural patterns replicate, not that specific numbers match.

## Hardware

Developed and tested on:
- 3x NVIDIA GPUs (RTX 4090, RTX 3090 Ti, RTX 3090), each 24GB VRAM
- 64-124 GB system RAM per machine

Minimum for reproduction: 1x GPU with 24GB VRAM, 64GB RAM.

## Citation

```bibtex
@article{billa2026geometric,
  title={The Geometric Anatomy of Capability Acquisition in Transformers},
  author={Billa, Jayadev},
  year={2026},
  url={https://arxiv.org/abs/2602.15997}
}
```
