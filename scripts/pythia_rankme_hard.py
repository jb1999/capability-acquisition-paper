#!/usr/bin/env python3
"""Task-specific RankMe on hard benchmarks (logical deduction) for Pythia.

Separate from pythia_rankme.py to avoid overwriting existing results.
Saves to results/<model>/rankme_hard/.

Usage:
    uv run python scripts/pythia_rankme_hard.py --model 2.8b --device cuda:0
    uv run python scripts/pythia_rankme_hard.py --model 410m --device cuda:0 --steps 0 1000 10000 50000 100000 143000
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from geometric import PYTHIA_STEPS
RESULTS_DIR = Path("results")
from geometric.model_utils import load_model, load_tokenizer


# ---------------------------------------------------------------------------
# Logical deduction benchmark (same as screen_hard_benchmarks.py)
# ---------------------------------------------------------------------------

def _make_logical_deduction_prompts(seed: int = 42) -> list[str]:
    """50 logical deduction prompts: given ordering clues, identify item at position."""
    rng = random.Random(seed)
    names_pool = ["A", "B", "C", "D", "E"]
    prompts = []
    for _ in range(50):
        n = rng.randint(3, 5)
        order = rng.sample(names_pool[:n], n)
        clues = []
        for i in range(len(order) - 1):
            clues.append(f"{order[i]} is to the left of {order[i+1]}.")
        rng.shuffle(clues)
        query_pos = rng.randint(0, n - 1)
        prompt = " ".join(clues) + f"\nWhich item is in position {query_pos + 1} from the left?\nAnswer:"
        prompts.append(prompt)
    return prompts


HARD_BENCHMARKS = {
    "logical_deduction": _make_logical_deduction_prompts,
}


# ---------------------------------------------------------------------------
# RankMe computation (copied from pythia_rankme.py to avoid import issues)
# ---------------------------------------------------------------------------

def compute_rankme(H: np.ndarray) -> dict:
    """Compute RankMe from hidden state matrix."""
    if H.shape[0] < 3:
        return {"rankme": float("nan"), "n_vectors": H.shape[0]}

    H_centered = H - H.mean(axis=0, keepdims=True)
    n = H_centered.shape[0]
    d = H_centered.shape[1]

    if n < d:
        gram = H_centered @ H_centered.T / max(n - 1, 1)
        eigvals = np.linalg.eigvalsh(gram)[::-1]
    else:
        cov = H_centered.T @ H_centered / max(n - 1, 1)
        eigvals = np.linalg.eigvalsh(cov)[::-1]

    eigvals_pos = eigvals[eigvals > 1e-10]
    if len(eigvals_pos) > 0:
        p = eigvals_pos / eigvals_pos.sum()
        entropy = -(p * np.log(p)).sum()
        rankme = float(np.exp(entropy))
    else:
        rankme = 0.0

    alpha_req = float("nan")
    if len(eigvals_pos) >= 5:
        ranks = np.arange(1, len(eigvals_pos) + 1)
        k = min(50, len(ranks))
        coeffs = np.polyfit(np.log(ranks[:k]), np.log(eigvals_pos[:k]), 1)
        alpha_req = float(-coeffs[0])

    return {
        "rankme": rankme,
        "top_eigenvalues": eigvals[:20].tolist(),
        "alpha_req": alpha_req,
        "n_vectors": n,
    }


# ---------------------------------------------------------------------------
# Hidden state extraction (copied from pythia_rankme.py)
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_hidden_states(
    model, tokenizer, prompts, device: str,
    max_length: int = 512, batch_size: int = 16,
) -> np.ndarray:
    """Extract final-layer hidden states. Returns (N_tokens, d_model)."""
    model.eval()
    all_hidden = []

    for batch_start in range(0, len(prompts), batch_size):
        batch = prompts[batch_start:batch_start + batch_size]
        encoded = tokenizer(
            batch, return_tensors="pt", padding=True,
            truncation=True, max_length=max_length,
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        mask = attention_mask.bool()
        tokens = outputs.hidden_states[-1][mask].cpu().float().numpy()
        all_hidden.append(tokens)

        del outputs
        torch.cuda.empty_cache()

    return np.concatenate(all_hidden, axis=0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Compute task-specific RankMe on hard benchmarks for Pythia"
    )
    parser.add_argument("--model", required=True,
                        help="Pythia model size (e.g., 410m, 2.8b)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, nargs="+", default=None,
                        help="Specific steps (default: all 154)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args()

    steps = args.steps if args.steps else PYTHIA_STEPS
    print(f"Model: {args.model} | Steps: {len(steps)}")

    out_dir = RESULTS_DIR / args.model / "rankme_hard"
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(args.model)

    # Build prompts once
    all_prompts = {}
    for name, builder in HARD_BENCHMARKS.items():
        prompts = builder()
        all_prompts[name] = prompts
        print(f"  {name}: {len(prompts)} prompts")

    t_total = time.time()
    for step_idx, step in enumerate(steps):
        out_path = out_dir / f"step_{step:06d}_rankme_hard.json"
        if out_path.exists():
            print(f"[{step_idx+1}/{len(steps)}] Step {step} — skipping (exists)")
            continue

        print(f"\n[{step_idx+1}/{len(steps)}] Step {step}")
        t0 = time.time()

        model = load_model(args.model, step, device=args.device, dtype=torch.float16)

        result = {"step": step, "model": args.model, "benchmarks": {}}

        for bench_name, prompts in all_prompts.items():
            H = extract_hidden_states(
                model, tokenizer, prompts, args.device,
                max_length=args.max_length, batch_size=args.batch_size,
            )
            metrics = compute_rankme(H)
            result["benchmarks"][bench_name] = metrics

        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)

        del model
        torch.cuda.empty_cache()

        elapsed = time.time() - t0
        rm = {k: f"{v.get('rankme', 0):.1f}" for k, v in result["benchmarks"].items()}
        print(f"  Done in {elapsed:.1f}s — RankMe: {rm}")

    total = time.time() - t_total
    print(f"\nAll done in {total/60:.1f} min")
    print(f"Results saved to: {out_dir}")


if __name__ == "__main__":
    main()
