#!/usr/bin/env python3
"""Task-specific RankMe for Pythia checkpoints.

Computes per-benchmark representation geometry (RankMe = effective rank from
hidden-state covariance eigenspectrum) at each Pythia checkpoint. Tests whether
the geometric precursor hierarchy (RankMe leads behavior) transfers from the
algorithmic experiment to real LLMs.

Diagnostic sets are drawn from existing benchmarks (A-F) plus Pile validation
data for a general-text baseline.

Usage:
    # All 154 checkpoints for 410m (final layer only — fastest)
    uv run python scripts/pythia_rankme.py \
        --model 410m --device cuda:0

    # Specific steps
    uv run python scripts/pythia_rankme.py \
        --model 410m --steps 0 128 512 1000 5000 --device cuda:0

    # All layers (per-layer RankMe for propagation analysis)
    uv run python scripts/pythia_rankme.py \
        --model 410m --all-layers --device cuda:0

    # Specific benchmarks only
    uv run python scripts/pythia_rankme.py \
        --model 410m --benchmarks syntactic arithmetic --device cuda:0
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from geometric import PYTHIA_STEPS
from pathlib import Path
PROJECT_ROOT = Path(".")
RESULTS_DIR = Path("results")
from geometric.model_utils import load_model, load_tokenizer


# ---------------------------------------------------------------------------
# Diagnostic set builders — each returns a list of text prompts
# ---------------------------------------------------------------------------

def get_syntactic_prompts() -> list[str]:
    """36 subject-verb agreement prompts."""
    from geometric.benchmarks.syntactic import SVA_ITEMS
    return [item[0] for item in SVA_ITEMS]  # (prefix, correct, incorrect) tuples


def get_semantic_prompts() -> list[str]:
    """30 analogy prompts."""
    from geometric.benchmarks.semantic import ANALOGY_ITEMS
    return [item[0] for item in ANALOGY_ITEMS]  # (prompt, correct, distractors) tuples


def get_arithmetic_prompts() -> list[str]:
    """200 few-shot arithmetic prompts (100 addition + 100 multiplication)."""
    from geometric.benchmarks.arithmetic import (
        _generate_addition_problems,
        _generate_multiplication_problems,
        _build_prompt,
    )
    prompts = []
    for prob in _generate_addition_problems(100):
        prompts.append(_build_prompt(prob, n_shots=3))
    for prob in _generate_multiplication_problems(100):
        prompts.append(_build_prompt(prob, n_shots=3))
    return prompts


def get_factual_prompts() -> list[str]:
    """51 factual completion prompts."""
    from geometric.benchmarks.factual import FACTUAL_ITEMS
    return [item[0] for item in FACTUAL_ITEMS]  # (prompt, correct) tuples


def get_logical_prompts() -> list[str]:
    """26 logical reasoning premises."""
    from geometric.benchmarks.logical import LOGICAL_ITEMS
    return [item[0] for item in LOGICAL_ITEMS]  # (premise, correct, incorrect) tuples


def get_icl_prompts() -> list[str]:
    """ICL diagnostic prompts — 4-shot sentiment + category classification."""
    from geometric.benchmarks.icl import _make_sentiment_task, _make_category_task

    prompts = []
    for task_fn in [_make_sentiment_task, _make_category_task]:
        examples, test_items, labels = task_fn()
        # Build 4-shot prompts for each test item
        prefix = "\n".join(
            f"Input: {ex['text']}\nLabel: {ex['label']}" for ex in examples
        )
        for item in test_items:
            prompts.append(f"{prefix}\nInput: {item['text']}\nLabel:")
    return prompts


def get_pile_prompts(n_sequences: int = 200) -> list:
    """Random sequences from Pile validation data (pre-tokenized)."""
    data_path = PROJECT_ROOT / "data" / "val_pile_10k.pt"
    if not data_path.exists():
        print(f"  WARNING: Pile data not found at {data_path}, skipping 'pile' benchmark")
        return []

    data = torch.load(data_path, map_location="cpu", weights_only=True)
    if isinstance(data, dict):
        input_ids = data.get("input_ids", data.get("tokens"))
    elif isinstance(data, torch.Tensor):
        input_ids = data
    else:
        print(f"  WARNING: Unexpected Pile data format: {type(data)}")
        return []

    # Sample n_sequences random indices (fixed seed for reproducibility)
    rng = np.random.RandomState(42)
    n_total = input_ids.shape[0]
    indices = rng.choice(n_total, size=min(n_sequences, n_total), replace=False)
    return [input_ids[i] for i in indices]  # Return raw token IDs


DIAGNOSTIC_SETS = {
    "syntactic": get_syntactic_prompts,
    "semantic": get_semantic_prompts,
    "arithmetic": get_arithmetic_prompts,
    "factual": get_factual_prompts,
    "logical": get_logical_prompts,
    "icl": get_icl_prompts,
    "pile": get_pile_prompts,
}


# ---------------------------------------------------------------------------
# RankMe computation
# ---------------------------------------------------------------------------

def compute_rankme(H: np.ndarray) -> dict:
    """Compute RankMe and related statistics from hidden state matrix.

    Args:
        H: (N, d_model) matrix of hidden states.

    Returns:
        Dict with rankme, top eigenvalues, alpha_req, n_vectors.
    """
    if H.shape[0] < 3:
        return {"rankme": float("nan"), "top_eigenvalues": [], "alpha_req": float("nan"),
                "n_vectors": H.shape[0]}

    H_centered = H - H.mean(axis=0, keepdims=True)
    n = H_centered.shape[0]

    # Use SVD for numerical stability (avoid forming d×d covariance when d >> n)
    d = H_centered.shape[1]
    if n < d:
        # Economy SVD: compute n×n Gram matrix instead
        gram = H_centered @ H_centered.T / max(n - 1, 1)
        eigvals = np.linalg.eigvalsh(gram)[::-1]
    else:
        cov = H_centered.T @ H_centered / max(n - 1, 1)
        eigvals = np.linalg.eigvalsh(cov)[::-1]

    # RankMe
    eigvals_pos = eigvals[eigvals > 1e-10]
    if len(eigvals_pos) > 0:
        p = eigvals_pos / eigvals_pos.sum()
        entropy = -(p * np.log(p)).sum()
        rankme = float(np.exp(entropy))
    else:
        rankme = 0.0

    # Power-law decay rate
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
# Hidden state extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_hidden_states(
    model,
    tokenizer,
    prompts,
    device: str,
    max_length: int = 512,
    batch_size: int = 16,
    all_layers: bool = False,
) -> dict[str, np.ndarray]:
    """Extract hidden states from model for given prompts.

    Args:
        model: HuggingFace causal LM.
        tokenizer: HuggingFace tokenizer.
        prompts: List of text strings OR list of token ID tensors (for pile).
        device: CUDA device.
        max_length: Max sequence length.
        batch_size: Batch size for forward passes.
        all_layers: If True, return hidden states at all layers.

    Returns:
        Dict mapping layer name to (N_tokens, d_model) numpy array.
        If all_layers=False, only "final" key is present.
    """
    model.eval()

    # Check if prompts are already tokenized (pile case)
    is_pretokenized = len(prompts) > 0 and isinstance(prompts[0], torch.Tensor)

    layer_hidden = {}  # layer_name -> list of (n_tokens, d_model) arrays

    for batch_start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[batch_start:batch_start + batch_size]

        if is_pretokenized:
            # Stack pre-tokenized sequences
            input_ids = torch.stack(batch_prompts).to(device)
            # Create attention mask (non-padding tokens)
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            attention_mask = (input_ids != pad_id).long()
            # Truncate to max_length
            if input_ids.shape[1] > max_length:
                input_ids = input_ids[:, :max_length]
                attention_mask = attention_mask[:, :max_length]
        else:
            encoded = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        # outputs.hidden_states is a tuple of (n_layers+1) tensors of shape (B, T, D)
        # Index 0 = embedding layer, index -1 = final layer (after last transformer block)
        hidden_states = outputs.hidden_states

        mask = attention_mask.bool()  # (B, T)

        # Always collect final layer
        tokens = hidden_states[-1][mask].cpu().float().numpy()
        layer_hidden.setdefault("final", []).append(tokens)

        if all_layers:
            for layer_idx, hs in enumerate(hidden_states[:-1]):  # skip last (already in "final")
                name = f"layer_{layer_idx}"
                tokens = hs[mask].cpu().float().numpy()  # (N_tokens, D)
                layer_hidden.setdefault(name, []).append(tokens)

        # Free GPU memory
        del outputs, hidden_states

    # Concatenate batches
    result = {}
    for name, arrays in layer_hidden.items():
        result[name] = np.concatenate(arrays, axis=0)

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Compute task-specific RankMe on Pythia checkpoints"
    )
    parser.add_argument("--model", required=True,
                        help="Pythia model size (e.g., 160m, 410m, 1b, 2.8b)")
    parser.add_argument("--device", default="cuda", help="Device")
    parser.add_argument("--steps", type=int, nargs="+", default=None,
                        help="Specific steps (default: all 154)")
    parser.add_argument("--all-layers", action="store_true",
                        help="Compute per-layer RankMe (not just final layer)")
    parser.add_argument("--benchmarks", nargs="+", default=None,
                        choices=list(DIAGNOSTIC_SETS.keys()),
                        help="Specific benchmarks (default: all)")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Batch size for forward passes")
    parser.add_argument("--max-length", type=int, default=512,
                        help="Max sequence length")
    parser.add_argument("--pile-samples", type=int, default=200,
                        help="Number of Pile sequences for general RankMe")
    args = parser.parse_args()

    # Steps
    steps = args.steps if args.steps else PYTHIA_STEPS
    print(f"Model: {args.model} | Steps: {len(steps)} | All layers: {args.all_layers}")

    # Output directory
    out_dir = RESULTS_DIR / args.model / "rankme"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load tokenizer once
    print("Loading tokenizer...")
    tokenizer = load_tokenizer(args.model)

    # Build diagnostic sets once
    benchmark_names = args.benchmarks or list(DIAGNOSTIC_SETS.keys())
    print(f"Benchmarks: {benchmark_names}")
    diagnostic_data = {}
    for name in benchmark_names:
        builder = DIAGNOSTIC_SETS[name]
        if name == "pile":
            prompts = builder(n_sequences=args.pile_samples)
        else:
            prompts = builder()
        if prompts:
            diagnostic_data[name] = prompts
            if isinstance(prompts[0], str):
                print(f"  {name}: {len(prompts)} text prompts")
            else:
                print(f"  {name}: {len(prompts)} pre-tokenized sequences")

    if not diagnostic_data:
        print("No diagnostic data available!")
        return

    # Process each checkpoint
    t_total_start = time.time()
    for step_idx, step in enumerate(steps):
        out_path = out_dir / f"step_{step:06d}_rankme.json"
        if out_path.exists():
            # If --all-layers requested, check if existing file has per-layer data
            needs_recompute = False
            if args.all_layers:
                with open(out_path) as f:
                    existing = json.load(f)
                for bdata in existing.get("benchmarks", {}).values():
                    if isinstance(bdata, dict) and "per_layer" not in bdata:
                        needs_recompute = True
                        break
            if not needs_recompute:
                print(f"[{step_idx+1}/{len(steps)}] Step {step} — already done, skipping")
                continue

        print(f"\n[{step_idx+1}/{len(steps)}] Step {step}")
        t0 = time.time()

        # Load model
        model = load_model(args.model, step, device=args.device, dtype=torch.float16)

        result = {"step": step, "model": args.model, "benchmarks": {}}

        for bench_name, prompts in diagnostic_data.items():
            t_bench = time.time()

            # Extract hidden states
            hidden = extract_hidden_states(
                model, tokenizer, prompts, args.device,
                max_length=args.max_length,
                batch_size=args.batch_size,
                all_layers=args.all_layers,
            )

            bench_result = {}
            for layer_name, H in hidden.items():
                metrics = compute_rankme(H)
                if layer_name == "final":
                    bench_result.update(metrics)
                else:
                    bench_result.setdefault("per_layer", {})[layer_name] = metrics

            bench_result["_elapsed_sec"] = round(time.time() - t_bench, 1)
            result["benchmarks"][bench_name] = bench_result

        # Save
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)

        # Unload model
        del model
        torch.cuda.empty_cache()

        elapsed = time.time() - t0
        rankme_summary = {k: f"{v.get('rankme', 0):.1f}" for k, v in result["benchmarks"].items()}
        print(f"  Done in {elapsed:.1f}s — RankMe: {rankme_summary}")

    total = time.time() - t_total_start
    print(f"\nAll done in {total/60:.1f} min")
    print(f"Results saved to: {out_dir}")


if __name__ == "__main__":
    main()
