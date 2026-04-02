#!/usr/bin/env python3
"""CLI: Train with layer freezing for causal intervention experiment.

Tests whether top-down collapse is causal for emergence by freezing output
layers during the collapse window and measuring emergence delay.

Usage:
    # Nano: freeze output layer (block 1) for first 1000 steps
    uv run python scripts/algo_train_freeze.py \
        --size nano --freeze-layers 1 --freeze-until 1000 --device cuda:0

    # Small: freeze output layer (block 5) for first 1000 steps
    uv run python scripts/algo_train_freeze.py \
        --size small --freeze-layers 5 --freeze-until 1000 --device cuda:0

    # Small: freeze last 2 blocks
    uv run python scripts/algo_train_freeze.py \
        --size small --freeze-layers 4,5 --freeze-until 1000 --device cuda:0

    # Small: freeze input layer (control)
    uv run python scripts/algo_train_freeze.py \
        --size small --freeze-layers 0 --freeze-until 1000 --device cuda:0

Experiment design:
    Nano (2 layers):
        nano baseline     — already exists
        nano_freeze_L1    — blocks[1] frozen steps 0-1000
        nano_freeze_L0    — blocks[0] frozen steps 0-1000 (control)

    Small (6 layers):
        small baseline    — already exists
        small_freeze_L5   — blocks[5] frozen steps 0-1000
        small_freeze_L0   — blocks[0] frozen steps 0-1000 (control)
        small_freeze_L4L5 — blocks[4,5] frozen steps 0-1000
"""

import argparse
from geometric.algo import MODEL_CONFIGS
from geometric.algo.train import train


def main():
    parser = argparse.ArgumentParser(description="Train with layer freezing")
    parser.add_argument("--size", required=True,
                        choices=list(MODEL_CONFIGS.keys()),
                        help="Model size (determines architecture)")
    parser.add_argument("--freeze-layers", required=True, type=str,
                        help="Comma-separated block indices to freeze (e.g., '5' or '4,5')")
    parser.add_argument("--freeze-until", type=int, default=1000,
                        help="Step at which to unfreeze (default: 1000)")
    parser.add_argument("--device", default="cuda", help="Device")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (MUST match baseline seed for valid comparison)")
    args = parser.parse_args()

    # Parse freeze layers
    freeze_layers = [int(x.strip()) for x in args.freeze_layers.split(",")]

    # Generate run name
    layer_str = "L" + "L".join(str(x) for x in freeze_layers)
    run_name = f"{args.size}_freeze_{layer_str}"

    n_blocks = MODEL_CONFIGS[args.size]["n_layers"]
    print(f"Freeze experiment: {run_name}")
    print(f"  Model: {args.size} ({n_blocks} blocks)")
    print(f"  Freezing blocks: {freeze_layers}")
    print(f"  Freeze until step: {args.freeze_until}")
    print(f"  Seed: {args.seed}")
    print()

    # Validate
    for idx in freeze_layers:
        if idx >= n_blocks:
            raise ValueError(f"Block {idx} does not exist in {args.size} "
                             f"(has {n_blocks} blocks: 0-{n_blocks-1})")

    train(
        model_size=args.size,
        device=args.device,
        seed=args.seed,
        run_name=run_name,
        freeze_layers=freeze_layers,
        freeze_until=args.freeze_until,
    )


if __name__ == "__main__":
    main()
