#!/usr/bin/env python3
"""CLI: Run geometric measures (Tier 2) on saved algorithmic model checkpoints.

Usage:
    # Measure all checkpoints at default intervals
    uv run python scripts/algo_measure.py --size nano --device cuda:0

    # Measure specific steps
    uv run python scripts/algo_measure.py --size nano --steps 0 1000 5000

    # Measure every N-th checkpoint
    uv run python scripts/algo_measure.py --size small --every 1000
"""

import argparse
import time
from pathlib import Path

from geometric.algo import ALGO_CHECKPOINTS_DIR, ALGO_RESULTS_DIR, MODEL_CONFIGS, checkpoint_schedule, TRAINING_CONFIGS
from geometric.algo.measure import measure_checkpoint, measure_fisher_llc_checkpoint


def find_available_steps(model_name: str) -> list[int]:
    """Find all checkpoint steps available for a model."""
    ckpt_dir = ALGO_CHECKPOINTS_DIR / model_name
    if not ckpt_dir.exists():
        return []
    steps = []
    for f in sorted(ckpt_dir.glob("step_*.pt")):
        step = int(f.stem.split("_")[1])
        steps.append(step)
    return sorted(steps)


def main():
    parser = argparse.ArgumentParser(description="Run geometric measures on algo checkpoints")
    parser.add_argument("--size", required=True,
                        dest="model", help="Model size or run name (e.g., nano, small_freeze_L5)")
    parser.add_argument("--device", default="cuda", help="Device")
    parser.add_argument("--steps", type=int, nargs="+", default=None,
                        help="Specific steps to measure (default: auto-schedule)")
    parser.add_argument("--every", type=int, default=None,
                        help="Measure every N-th available checkpoint")
    parser.add_argument("--lanczos-k", type=int, default=20,
                        help="Lanczos iterations (eigenvalues to estimate)")
    parser.add_argument("--hvp-batches", type=int, default=4,
                        help="Micro-batches per HVP")
    parser.add_argument("--trace-samples", type=int, default=20,
                        help="Hutchinson trace samples")
    parser.add_argument("--fisher-llc", action="store_true",
                        help="Run Fisher eigenspectrum + LLC estimation instead of standard measures")
    parser.add_argument("--fisher-samples", type=int, default=200,
                        help="Per-task samples for Fisher eigenspectrum")
    parser.add_argument("--llc-steps", type=int, default=500,
                        help="SGLD steps for LLC estimation")
    parser.add_argument("--llc-lr", type=float, default=1e-5,
                        help="SGLD learning rate")
    parser.add_argument("--llc-gamma", type=float, default=10000.0,
                        help="SGLD prior precision (localization strength)")
    parser.add_argument("--layer-rankme", action="store_true",
                        help="Compute per-layer RankMe (not just final layer)")
    args = parser.parse_args()

    available = find_available_steps(args.model)
    if not available:
        print(f"No checkpoints found for model '{args.model}' in {ALGO_CHECKPOINTS_DIR / args.model}")
        return

    print(f"Found {len(available)} checkpoints for {args.model}")

    # Determine which steps to measure
    if args.steps:
        measure_steps = [s for s in args.steps if s in available]
    elif args.every:
        measure_steps = [s for s in available if s % args.every == 0 or s == 0]
    else:
        # Default: Tier 2 schedule (every 1K steps for small models, more sparse for larger)
        # Detect base model size from run name (e.g., "nano_freeze_L1" → "nano")
        base_size = args.model.split("_")[0]
        if base_size in ("nano", "micro"):
            # Cheap enough for every checkpoint
            measure_steps = available
        else:
            # Every 1K steps
            measure_steps = [s for s in available if s % 1000 == 0 or s == 0]

    print(f"Will measure {len(measure_steps)} checkpoints")

    t_start = time.time()
    for i, step in enumerate(measure_steps):
        print(f"\n[{i+1}/{len(measure_steps)}] Step {step}")

        if args.fisher_llc:
            measure_fisher_llc_checkpoint(
                model_name=args.model,
                step=step,
                device=args.device,
                n_fisher_samples=args.fisher_samples,
                llc_n_steps=args.llc_steps,
                llc_lr=args.llc_lr,
                llc_gamma=args.llc_gamma,
            )
        else:
            prev_step = None
            idx = available.index(step)
            if idx > 0:
                prev_step = available[idx - 1]

            measure_checkpoint(
                model_name=args.model,
                step=step,
                device=args.device,
                lanczos_k=args.lanczos_k,
                hvp_batches=args.hvp_batches,
                trace_samples=args.trace_samples,
                prev_step=prev_step,
                per_layer_rankme=args.layer_rankme,
            )

    total = time.time() - t_start
    print(f"\nAll measurements complete in {total/60:.1f} min")


if __name__ == "__main__":
    main()
