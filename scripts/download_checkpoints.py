#!/usr/bin/env python
"""Download Pythia checkpoints to shared storage.

Usage:
    python scripts/download_checkpoints.py --size 160m
    python scripts/download_checkpoints.py --size 410m --steps 0 1000 2000
"""

import argparse
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "src"))

from huggingface_hub import snapshot_download
from geometric import PYTHIA_MODELS, PYTHIA_STEPS
from pathlib import Path
CHECKPOINTS_DIR = Path("checkpoints")


def download(size: str, steps: list[int] | None = None):
    model_name = PYTHIA_MODELS[size]
    cache_dir = str(CHECKPOINTS_DIR / "hf_cache")
    steps = steps or PYTHIA_STEPS

    print(f"Downloading {model_name} ({len(steps)} checkpoints)")
    print(f"Cache dir: {cache_dir}")

    for i, step in enumerate(steps):
        revision = f"step{step}"
        print(f"  [{i+1}/{len(steps)}] {revision}...", end=" ", flush=True)
        try:
            snapshot_download(
                model_name,
                revision=revision,
                cache_dir=cache_dir,
            )
            print("done")
        except Exception as e:
            print(f"FAILED: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", required=True, choices=list(PYTHIA_MODELS.keys()))
    parser.add_argument("--steps", type=int, nargs="*", default=None,
                        help="Specific steps to download (default: all 154)")
    args = parser.parse_args()
    download(args.size, args.steps)
