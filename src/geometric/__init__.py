"""Geometric precursors of capability emergence in LLMs."""

from pathlib import Path

# All paths are relative to cwd. Run scripts from the project root directory.

# Pythia checkpoint steps: 11 log-spaced early + 143 linearly-spaced
PYTHIA_STEPS = (
    [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    + list(range(1000, 144_000, 1000))
)
assert len(PYTHIA_STEPS) == 154

PYTHIA_MODELS = {
    "160m": "EleutherAI/pythia-160m-deduped",
    "410m": "EleutherAI/pythia-410m-deduped",
    "1b": "EleutherAI/pythia-1b-deduped",
    "2.8b": "EleutherAI/pythia-2.8b-deduped",
    "6.9b": "EleutherAI/pythia-6.9b-deduped",
}
