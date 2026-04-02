#!/usr/bin/env python3
"""CLI: Train an algorithmic model.

Usage:
    uv run python scripts/algo_train.py --size nano --device cuda:0
    uv run python scripts/algo_train.py --size medium --device cuda:1
"""

import argparse
from geometric.algo.train import train


def main():
    parser = argparse.ArgumentParser(description="Train algorithmic emergence model")
    parser.add_argument("--size", required=True,
                        choices=list(__import__('geometric.algo', fromlist=['MODEL_CONFIGS']).MODEL_CONFIGS.keys()),
                        help="Model size")
    parser.add_argument("--device", default="cuda", help="Device (e.g., cuda:0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--run-name", default=None, help="Custom run name (default: size name)")
    args = parser.parse_args()

    train(
        model_size=args.size,
        device=args.device,
        seed=args.seed,
        run_name=args.run_name,
    )


if __name__ == "__main__":
    main()
