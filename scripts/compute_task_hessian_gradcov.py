#!/usr/bin/env python3
"""Compute task-specific Hessian and gradient covariance at nano scale.

Saves results to step_XXXXXX_task_hessgrad.json with structure:
{
  "step": N,
  "hessian": {"ADD": {"lambda_max": ..., "top_eigenvalues": [...]}, ...},
  "grad_cov": {"ADD": {"effective_rank": ..., "spectral_decay_rate": ...}, ...}
}
"""

import json
import time
import sys
from pathlib import Path

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from geometric.algo import ALGO_CHECKPOINTS_DIR, ALGO_RESULTS_DIR
from geometric.algo.measure import (
    load_algo_checkpoint,
    _make_task_dataloaders,
    algo_lanczos,
    algo_grad_covariance,
)
from geometric.algo.tokenizer import AlgoTokenizer

TASKS = ["COPY", "REV", "CMP", "PAR", "ADD", "MOD", "SORT", "MUL"]


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Compute task-specific Hessian and gradient covariance")
    parser.add_argument("--model", default="nano", help="Model name / run name (default: nano)")
    parser.add_argument("--device", default="cuda", help="Device (default: cuda)")
    args = parser.parse_args()

    model_name = args.model
    device = args.device

    ckpt_dir = ALGO_CHECKPOINTS_DIR / model_name
    results_dir = ALGO_RESULTS_DIR / model_name
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"cwd: {Path.cwd().resolve()}")
    print(f"Checkpoint dir: {ckpt_dir.resolve()}")
    print(f"Results dir: {results_dir.resolve()}")

    tokenizer = AlgoTokenizer()

    # Get all checkpoint steps
    ckpt_files = sorted(ckpt_dir.glob("step_??????.pt"))
    print(f"Found {len(ckpt_files)} checkpoints for {model_name}")

    for ckpt_path in ckpt_files:
        step = int(ckpt_path.stem.split("_")[1])
        result_path = results_dir / f"step_{step:06d}_task_hessgrad.json"

        if result_path.exists():
            print(f"  Step {step:>6,}: already exists, skipping")
            continue

        print(f"\n  Step {step:>6,}: loading model...")
        model = load_algo_checkpoint(ckpt_path, device=device, dtype=torch.float32)

        # Create task-specific dataloaders
        task_loaders = _make_task_dataloaders(tokenizer, batch_size=16, n_per_task_level=200)

        results = {"step": step, "hessian": {}, "grad_cov": {}}

        for task in TASKS:
            # Find the task loader (task_loaders is keyed by task name)
            if task not in task_loaders:
                print(f"    {task}: no loader found, skipping")
                continue

            loader = task_loaders[task]

            # Task-specific Hessian
            t0 = time.time()
            try:
                hess = algo_lanczos(model, loader, k=5, device=device, max_hvp_batches=4)
                results["hessian"][task] = {
                    "lambda_max": float(hess["lambda_max"]),
                    "top_eigenvalues": [float(x) for x in hess["eigenvalues"][:5]],
                    "neg_frac": float(hess["neg_eigenvalue_frac"]),
                    "_elapsed_sec": round(time.time() - t0, 2),
                }
            except Exception as e:
                print(f"    {task} Hessian failed: {e}")
                results["hessian"][task] = {"error": str(e)}

            # Task-specific gradient covariance
            t0 = time.time()
            try:
                gcov = algo_grad_covariance(model, loader, n_batches=32, proj_dim=1000, device=device)
                results["grad_cov"][task] = {
                    "effective_rank": float(gcov["effective_rank"]),
                    "spectral_decay_rate": float(gcov["spectral_decay_rate"]),
                    "_elapsed_sec": round(time.time() - t0, 2),
                }
            except Exception as e:
                print(f"    {task} GradCov failed: {e}")
                results["grad_cov"][task] = {"error": str(e)}

        # Timing
        h_total = sum(v.get("_elapsed_sec", 0) for v in results["hessian"].values() if isinstance(v, dict))
        g_total = sum(v.get("_elapsed_sec", 0) for v in results["grad_cov"].values() if isinstance(v, dict))
        print(f"    Hessian: {h_total:.1f}s, GradCov: {g_total:.1f}s")

        with open(result_path, "w") as f:
            json.dump(results, f, indent=2)

        del model
        torch.cuda.empty_cache()

    print("\nDone.")


if __name__ == "__main__":
    main()
