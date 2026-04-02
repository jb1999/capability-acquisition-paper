"""Algorithmic emergence experiment — controlled-scale geometric precursor study."""

from pathlib import Path

# All paths relative to cwd. Run scripts from the project root directory.
ALGO_DIR = Path("algo_experiment")
ALGO_CHECKPOINTS_DIR = ALGO_DIR / "checkpoints"
ALGO_RESULTS_DIR = ALGO_DIR / "results"
ALGO_FIGURES_DIR = ALGO_DIR / "figures"

TASK_NAMES = ["COPY", "REV", "CMP", "PAR", "ADD", "MOD", "SORT", "MUL"]
TASK_LEVELS = [1, 2, 3]
MAX_SEQ_LEN = 48

MODEL_CONFIGS = {
    "nano":   {"n_layers": 2,  "d_model": 128, "n_heads": 4,  "d_ff": 512},
    "micro":  {"n_layers": 4,  "d_model": 192, "n_heads": 6,  "d_ff": 768},
    "small":  {"n_layers": 6,  "d_model": 320, "n_heads": 8,  "d_ff": 1280},
    "medium": {"n_layers": 8,  "d_model": 512, "n_heads": 8,  "d_ff": 2048},
    "large":  {"n_layers": 12, "d_model": 768, "n_heads": 12, "d_ff": 3072},
    "xlarge": {"n_layers": 12, "d_model": 1024, "n_heads": 16, "d_ff": 4096},
}

TRAINING_CONFIGS = {
    "nano":   {"lr": 3e-4, "max_steps": 100_000},
    "micro":  {"lr": 3e-4, "max_steps": 100_000},
    "small":  {"lr": 3e-4, "max_steps": 100_000},
    "medium": {"lr": 1e-4, "max_steps": 200_000},
    "large":  {"lr": 1e-4, "max_steps": 200_000},
    "xlarge": {"lr": 1e-4, "max_steps": 200_000},
}


def checkpoint_schedule(max_steps: int) -> list[int]:
    """Dense-where-it-matters checkpoint schedule."""
    steps = set()
    # Steps 0-10K: every 100 steps
    for s in range(0, min(10_001, max_steps + 1), 100):
        steps.add(s)
    # Steps 10K-50K: every 500 steps
    for s in range(10_000, min(50_001, max_steps + 1), 500):
        steps.add(s)
    # Steps 50K-max: every 2000 steps
    for s in range(50_000, max_steps + 1, 2000):
        steps.add(s)
    # Always include final step
    steps.add(max_steps)
    return sorted(steps)
