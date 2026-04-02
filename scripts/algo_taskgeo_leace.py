#!/usr/bin/env python3
"""Combined taskgeo recomputation + LEACE probing.

Regenerates all task-specific geometry (RankMe, per-layer RankMe) from scratch
and adds linear probing + LEACE concept erasure analysis.

Outputs per checkpoint:
  - Recomputed RankMe (sanity-checked against existing *_taskgeo.json)
  - Output token probing: can a linear probe predict the correct answer token
    from hidden states? Tests the mirage mechanism.
  - Task identity probing: 8-way logistic regression (baseline)
  - LEACE concept erasure: residual RankMe after erasing task identity

Usage:
    uv run python scripts/algo_taskgeo_leace.py \
        --size nano --device cuda:0

    # Multiple sizes in parallel:
    for s in nano micro small medium large; do
        uv run python scripts/algo_taskgeo_leace.py \
            --size $s --device cuda:0 --skip-existing &
    done
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from concept_erasure import LeaceFitter

from geometric.algo import (
    ALGO_CHECKPOINTS_DIR, ALGO_RESULTS_DIR, MODEL_CONFIGS,
    TASK_NAMES, TASK_LEVELS, MAX_SEQ_LEN,
)
from geometric.algo.tokenizer import AlgoTokenizer
from geometric.algo.model import AlgoTransformer, TransformerConfig
from geometric.algo.tasks import generate_test_set

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_checkpoint(ckpt_path: Path, device: str) -> AlgoTransformer:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = TransformerConfig(**ckpt["config"])
    model = AlgoTransformer(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device=device, dtype=torch.float32)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Task dataloaders — also returns per-position token labels for output probing
# ---------------------------------------------------------------------------

def make_task_dataloaders(
    tokenizer: AlgoTokenizer,
    batch_size: int = 64,
    n_per_task_level: int = 200,
    seed: int = 99,
):
    """Create per-task dataloaders.

    Returns:
        task_loaders: {task_name: DataLoader of (input_ids, loss_mask)}
    """
    from torch.utils.data import DataLoader, TensorDataset

    test_data = generate_test_set(n_per_task_level=n_per_task_level, seed=seed)
    eq_id = tokenizer.token_to_id["="]
    space_id = tokenizer.token_to_id[" "]

    task_loaders = {}

    for task in TASK_NAMES:
        all_ids = []
        all_masks = []
        for level in TASK_LEVELS:
            for full_text, _ in test_data.get((task, level), []):
                ids = tokenizer.encode(full_text)
                ids = tokenizer.pad(ids, MAX_SEQ_LEN)

                mask = [0] * MAX_SEQ_LEN
                for j in range(len(ids) - 1):
                    if ids[j] == eq_id and j + 1 < len(ids) and ids[j + 1] == space_id:
                        for k in range(j + 2, len(ids)):
                            if ids[k] == tokenizer.pad_id:
                                break
                            mask[k] = 1
                        break

                all_ids.append(ids)
                all_masks.append(mask)

        if all_ids:
            ds = TensorDataset(
                torch.tensor(all_ids),
                torch.tensor(all_masks, dtype=torch.float32),
            )
            task_loaders[task] = DataLoader(ds, batch_size=batch_size, shuffle=False)

    return task_loaders


# ---------------------------------------------------------------------------
# Forward pass: extract activations + correct token labels at answer positions
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_activations(
    model: AlgoTransformer,
    task_loaders: dict,
    device: str,
) -> dict:
    """Extract per-task, per-layer activations and correct token labels.

    For each answer position, we collect:
      - Hidden state at that position (used to predict the next token)
      - The correct next token (target label for output probing)

    Returns:
        {task_name: {
            "final": np.ndarray(N, d_model),
            "layers": {i: np.ndarray(N, d_model)},
            "token_labels": np.ndarray(N,)  — correct token ID at each position
        }}
    """
    model.eval()
    n_layers = len(model.blocks)
    results = {}

    for task_name, loader in task_loaders.items():
        all_final = []
        all_layers = {i: [] for i in range(n_layers)}
        all_token_labels = []

        for batch in loader:
            input_ids, loss_mask = batch
            input_ids = input_ids.to(device)
            loss_mask = loss_mask.to(device)

            B, T = input_ids.shape
            pos = torch.arange(T, device=device).unsqueeze(0)
            x = model.token_emb(input_ids) + model.pos_emb(pos)

            for layer_idx, block in enumerate(model.blocks):
                x = block(x)
                for b in range(B):
                    answer_pos = loss_mask[b, 1:].nonzero(as_tuple=True)[0]
                    if len(answer_pos) > 0:
                        all_layers[layer_idx].append(x[b, answer_pos].cpu())

            x = model.ln_f(x)
            for b in range(B):
                answer_pos = loss_mask[b, 1:].nonzero(as_tuple=True)[0]
                if len(answer_pos) > 0:
                    all_final.append(x[b, answer_pos].cpu())
                    # Correct token: h[pos] predicts input_ids[pos+1]
                    all_token_labels.append(input_ids[b, answer_pos + 1].cpu())

        results[task_name] = {
            "final": torch.cat(all_final, dim=0).numpy() if all_final else np.zeros((0, 1)),
            "layers": {
                i: torch.cat(all_layers[i], dim=0).numpy() if all_layers[i] else np.zeros((0, 1))
                for i in range(n_layers)
            },
            "token_labels": torch.cat(all_token_labels, dim=0).numpy() if all_token_labels else np.zeros(0, dtype=np.int64),
        }

    return results


@torch.no_grad()
def extract_activations_final_only(
    model: AlgoTransformer,
    task_loaders: dict,
    device: str,
) -> dict:
    """Fast path: extract only final-layer activations + token labels (no per-layer)."""
    model.eval()
    results = {}

    for task_name, loader in task_loaders.items():
        all_final = []
        all_token_labels = []

        for batch in loader:
            input_ids, loss_mask = batch
            input_ids = input_ids.to(device)
            loss_mask = loss_mask.to(device)

            B, T = input_ids.shape
            pos = torch.arange(T, device=device).unsqueeze(0)
            x = model.token_emb(input_ids) + model.pos_emb(pos)

            for block in model.blocks:
                x = block(x)

            x = model.ln_f(x)
            for b in range(B):
                answer_pos = loss_mask[b, 1:].nonzero(as_tuple=True)[0]
                if len(answer_pos) > 0:
                    all_final.append(x[b, answer_pos].cpu())
                    all_token_labels.append(input_ids[b, answer_pos + 1].cpu())

        results[task_name] = {
            "final": torch.cat(all_final, dim=0).numpy() if all_final else np.zeros((0, 1)),
            "layers": {},
            "token_labels": torch.cat(all_token_labels, dim=0).numpy() if all_token_labels else np.zeros(0, dtype=np.int64),
        }

    return results


# ---------------------------------------------------------------------------
# RankMe computation (same as measure.py)
# ---------------------------------------------------------------------------

def compute_rankme(H: np.ndarray) -> dict:
    if H.shape[0] < 3:
        return {"rankme": 0.0, "top_eigenvalues": [], "alpha_req": float("nan"),
                "n_vectors": H.shape[0]}

    H_centered = H - H.mean(axis=0, keepdims=True)
    n, d = H_centered.shape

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
        "top_eigenvalues": eigvals[:10].tolist(),
        "alpha_req": alpha_req,
        "n_vectors": n,
    }


# ---------------------------------------------------------------------------
# Output token probing: can a linear probe predict the correct answer?
# ---------------------------------------------------------------------------

def probe_output_tokens(activations: dict, layer_key: str = "final") -> dict:
    """Per-task linear probing for correct output token.

    For each task, trains a logistic regression to predict the correct next
    token from hidden states at answer positions. This tests whether the
    model's internal representation encodes the answer before the output
    head can decode it (the mirage mechanism).

    Returns:
        {task: {"accuracy": float, "chance": float, "n_classes": int, "n_test": int}}
    """
    results = {}

    for task_name in TASK_NAMES:
        if task_name not in activations:
            continue
        if layer_key == "final":
            H = activations[task_name]["final"]
        else:
            H = activations[task_name]["layers"][layer_key]
        labels = activations[task_name]["token_labels"]

        if H.shape[0] < 20 or len(labels) < 20:
            continue

        unique_labels = np.unique(labels)
        n_classes = len(unique_labels)
        chance = 1.0 / max(n_classes, 1)

        if n_classes < 2:
            results[task_name] = {"accuracy": 1.0, "chance": 1.0, "n_classes": 1, "n_test": 0}
            continue

        # Stratified 80/20 split
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        try:
            train_idx, test_idx = next(splitter.split(H, labels))
        except ValueError:
            # Too few samples in some class
            results[task_name] = {"accuracy": chance, "chance": chance,
                                  "n_classes": n_classes, "n_test": 0}
            continue

        X_train, X_test = H[train_idx], H[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]

        clf = LogisticRegression(max_iter=500, C=1.0, solver="lbfgs", random_state=42)
        try:
            clf.fit(X_train, y_train)
            acc = float(clf.score(X_test, y_test))
        except Exception:
            acc = chance

        results[task_name] = {
            "accuracy": round(acc, 4),
            "chance": round(chance, 4),
            "n_classes": n_classes,
            "n_test": len(X_test),
        }

    return results


# ---------------------------------------------------------------------------
# Task identity probing (8-way logistic regression)
# ---------------------------------------------------------------------------

def probe_task_identity(activations: dict, layer_key: str = "final") -> dict:
    """8-way logistic regression for task identity."""
    X_parts = []
    y_parts = []
    task_to_idx = {t: i for i, t in enumerate(TASK_NAMES)}

    for task_name in TASK_NAMES:
        if task_name not in activations:
            continue
        if layer_key == "final":
            H = activations[task_name]["final"]
        else:
            H = activations[task_name]["layers"][layer_key]
        if H.shape[0] == 0:
            continue
        X_parts.append(H)
        y_parts.append(np.full(H.shape[0], task_to_idx[task_name], dtype=np.int32))

    if not X_parts:
        return {"accuracy": 0.0, "n_train": 0, "n_test": 0}

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)

    n_classes = len(np.unique(y))
    if n_classes < 2 or len(y) < 20:
        return {"accuracy": 0.0, "n_train": 0, "n_test": 0}

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    clf = LogisticRegression(max_iter=500, C=1.0, solver="lbfgs", random_state=42)
    clf.fit(X_train, y_train)
    overall_acc = float(clf.score(X_test, y_test))

    return {
        "accuracy": round(overall_acc, 4),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }


# ---------------------------------------------------------------------------
# LEACE concept erasure (task identity)
# ---------------------------------------------------------------------------

def leace_erase_and_measure(activations: dict, layer_key: str = "final") -> dict:
    """Erase task identity via LEACE and measure residual RankMe."""
    X_parts = []
    y_parts = []
    task_boundaries = {}
    task_to_idx = {t: i for i, t in enumerate(TASK_NAMES)}

    offset = 0
    for task_name in TASK_NAMES:
        if task_name not in activations:
            continue
        if layer_key == "final":
            H = activations[task_name]["final"]
        else:
            H = activations[task_name]["layers"][layer_key]
        if H.shape[0] == 0:
            continue
        X_parts.append(H)
        y_parts.append(np.full(H.shape[0], task_to_idx[task_name], dtype=np.int64))
        task_boundaries[task_name] = (offset, offset + H.shape[0])
        offset += H.shape[0]

    if not X_parts or offset < 20:
        return {"n_directions_erased": 0}

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)

    per_task_orig = {}
    for task_name, (s, e) in task_boundaries.items():
        per_task_orig[task_name] = round(compute_rankme(X[s:e])["rankme"], 4)

    pooled_orig = round(compute_rankme(X)["rankme"], 4)

    X_t = torch.from_numpy(X).float()
    y_t = torch.from_numpy(y).long()
    fitter = LeaceFitter.fit(X_t, y_t)
    eraser = fitter.eraser

    P = eraser.P.numpy()
    rank_P = int(np.linalg.matrix_rank(P, tol=1e-5))

    X_erased = eraser(X_t).numpy()

    per_task_erased = {}
    for task_name, (s, e) in task_boundaries.items():
        per_task_erased[task_name] = round(compute_rankme(X_erased[s:e])["rankme"], 4)

    pooled_erased = round(compute_rankme(X_erased)["rankme"], 4)

    return {
        "n_directions_erased": rank_P,
        "per_task_rankme_original": per_task_orig,
        "per_task_rankme_erased": per_task_erased,
        "pooled_rankme_original": pooled_orig,
        "pooled_rankme_erased": pooled_erased,
    }


# ---------------------------------------------------------------------------
# Sanity check against existing taskgeo
# ---------------------------------------------------------------------------

def sanity_check_taskgeo(recomputed: dict, existing_path: Path) -> dict:
    if not existing_path.exists():
        return {"status": "no_existing_file"}

    existing = json.loads(existing_path.read_text())
    repr_geo = existing.get("repr_geometry", {})

    comparisons = {}
    for task_name in TASK_NAMES:
        old_rm = repr_geo.get(task_name, {}).get("rankme")
        new_rm = recomputed.get(task_name, {}).get("rankme")
        if old_rm is not None and new_rm is not None:
            diff = abs(old_rm - new_rm)
            rel_diff = diff / max(abs(old_rm), 1e-10)
            # Match if within 1% relative OR 0.2 absolute
            match = rel_diff < 0.01 or diff < 0.2
            comparisons[task_name] = {
                "old": round(old_rm, 4),
                "new": round(new_rm, 4),
                "diff": round(diff, 4),
                "match": match,
            }

    n_match = sum(1 for v in comparisons.values() if v.get("match", False))
    n_total = len(comparisons)

    return {
        "per_task": comparisons,
        "n_match": n_match,
        "n_total": n_total,
        "all_match": n_match == n_total,
    }


# ---------------------------------------------------------------------------
# Process one checkpoint
# ---------------------------------------------------------------------------

def process_checkpoint(
    model_name: str,
    step: int,
    device: str,
    tokenizer: AlgoTokenizer,
    task_loaders: dict,
    final_only: bool = False,
    skip_leace: bool = False,
) -> dict:
    t0 = time.time()

    ckpt_path = ALGO_CHECKPOINTS_DIR / model_name / f"step_{step:06d}.pt"
    model = load_checkpoint(ckpt_path, device)
    n_layers = len(model.blocks)
    t_load = time.time() - t0

    # Single forward pass extracts activations + token labels
    # When final_only, skip per-layer extraction for speed
    t1 = time.time()
    if final_only:
        activations = extract_activations_final_only(model, task_loaders, device)
    else:
        activations = extract_activations(model, task_loaders, device)
    t_forward = time.time() - t1

    del model
    torch.cuda.empty_cache()

    # 1. Recompute RankMe
    t2 = time.time()
    taskgeo_recomputed = {}
    for task_name in TASK_NAMES:
        H = activations[task_name]["final"]
        taskgeo_recomputed[task_name] = compute_rankme(H)

        if not final_only:
            per_layer = {}
            for li in range(n_layers):
                H_layer = activations[task_name]["layers"][li]
                if H_layer.shape[0] > 0:
                    layer_rm = compute_rankme(H_layer)
                    per_layer[f"layer_{li}"] = {
                        "rankme": layer_rm["rankme"],
                        "alpha_req": layer_rm["alpha_req"],
                    }
            taskgeo_recomputed[task_name]["per_layer"] = per_layer
    t_rankme = time.time() - t2

    # Sanity check
    existing_path = ALGO_RESULTS_DIR / model_name / f"step_{step:06d}_taskgeo.json"
    sanity = sanity_check_taskgeo(taskgeo_recomputed, existing_path)

    # 2. Output token probing (the key mirage test)
    if skip_leace:
        output_probe_final = {}
        output_probe_per_layer = {}
        task_probe_final = {}
        leace_final = {}
        t_output_probe = t_task_probe = t_leace = 0.0
    else:
        t3 = time.time()
        output_probe_final = probe_output_tokens(activations, "final")
        output_probe_per_layer = {}
        if not final_only:
            for li in range(n_layers):
                output_probe_per_layer[f"layer_{li}"] = probe_output_tokens(activations, li)
        t_output_probe = time.time() - t3

        # 3. Task identity probing (final layer only — always ~100%, just a baseline check)
        t4 = time.time()
        task_probe_final = probe_task_identity(activations, "final")
        t_task_probe = time.time() - t4

        # 4. LEACE erasure (final layer only)
        t5 = time.time()
        leace_final = leace_erase_and_measure(activations, "final")
        t_leace = time.time() - t5

    total_elapsed = time.time() - t0

    return {
        "step": step,
        "model": model_name,
        "n_layers": n_layers,
        "final_only": final_only,
        "taskgeo_recomputed": {
            t: {
                "rankme": r["rankme"],
                "top_eigenvalues": r["top_eigenvalues"],
                "alpha_req": r["alpha_req"],
                "n_vectors": r["n_vectors"],
                "per_layer": r.get("per_layer", {}),
            }
            for t, r in taskgeo_recomputed.items()
        },
        "sanity_check": sanity,
        "output_token_probing": {
            "final_layer": output_probe_final,
            "per_layer": output_probe_per_layer,
        },
        "task_identity_probing": {
            "final_layer": task_probe_final,
        },
        "leace_erasure": {
            "final_layer": leace_final,
        },
        "timing": {
            "load_sec": round(t_load, 2),
            "forward_sec": round(t_forward, 2),
            "rankme_sec": round(t_rankme, 2),
            "output_probe_sec": round(t_output_probe, 2),
            "task_probe_sec": round(t_task_probe, 2),
            "leace_sec": round(t_leace, 2),
            "total_sec": round(total_elapsed, 2),
        },
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def find_available_steps(model_name: str) -> list[int]:
    ckpt_dir = ALGO_CHECKPOINTS_DIR / model_name
    if not ckpt_dir.exists():
        return []
    steps = []
    for f in sorted(ckpt_dir.glob("step_*.pt")):
        step = int(f.stem.split("_")[1])
        steps.append(step)
    return sorted(steps)


def main():
    parser = argparse.ArgumentParser(
        description="Combined taskgeo recomputation + LEACE probing"
    )
    parser.add_argument("--size", required=True,
                        help="Model size or run name (e.g., nano, small_s42)")
    parser.add_argument("--device", default="cuda", help="Device (default: cuda)")
    parser.add_argument("--steps", type=int, nargs="+", default=None,
                        help="Specific steps (default: all available checkpoints)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip checkpoints that already have *_leace.json")
    parser.add_argument("--final-only", action="store_true",
                        help="Only probe at final layer (skip per-layer probing). "
                             "Much faster for large models.")
    parser.add_argument("--per-layer-steps", type=int, nargs="+", default=None,
                        help="Do per-layer probing only at these steps (final-only at all others). "
                             "Overrides --final-only. If not set and --final-only not set, "
                             "all steps get per-layer probing.")
    parser.add_argument("--skip-leace", action="store_true",
                        help="Skip LEACE probing and output token probing. "
                             "Only compute taskgeo (RankMe + per-layer RankMe).")
    args = parser.parse_args()

    model_name = args.size
    available = find_available_steps(model_name)
    if not available:
        print(f"No checkpoints found for {model_name}")
        return

    if args.steps:
        steps = sorted(s for s in args.steps if s in available)
    else:
        steps = available

    out_dir = ALGO_RESULTS_DIR / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_existing:
        steps = [s for s in steps if not (out_dir / f"step_{s:06d}_leace.json").exists()]

    ckpt_dir = ALGO_CHECKPOINTS_DIR / model_name
    print(f"Model: {model_name}")
    print(f"Checkpoints: {len(steps)} to process (of {len(available)} available)")
    print(f"Device: {args.device}")
    print(f"cwd: {Path.cwd().resolve()}")
    print(f"Checkpoint dir: {ckpt_dir.resolve()}")
    print(f"Output dir: {out_dir.resolve()}")
    print("=" * 60)

    tokenizer = AlgoTokenizer()
    task_loaders = make_task_dataloaders(tokenizer)

    # Determine per-layer strategy
    if args.per_layer_steps is not None:
        per_layer_set = set(args.per_layer_steps)
        print(f"Per-layer probing at {len(per_layer_set)} specific steps; final-only at all others")
    elif args.final_only:
        per_layer_set = set()  # never do per-layer
        print("Final-only mode: no per-layer probing")
    else:
        per_layer_set = None  # always do per-layer
        print("Full per-layer probing at every step")

    total_tasks_checked = 0
    total_tasks_matched = 0
    max_sanity_diff = 0.0

    t_start = time.time()
    for i, step in enumerate(steps):
        print(f"[{i+1}/{len(steps)}] Step {step:6d}", end=" ", flush=True)

        # Decide per-layer for this step
        if per_layer_set is None:
            step_final_only = False  # always per-layer
        else:
            step_final_only = step not in per_layer_set

        result = process_checkpoint(model_name, step, args.device, tokenizer, task_loaders,
                                    final_only=step_final_only, skip_leace=args.skip_leace)

        out_path = out_dir / f"step_{step:06d}_leace.json"
        out_path.write_text(json.dumps(result, indent=2, default=str))

        sc = result["sanity_check"]
        op = result["output_token_probing"]["final_layer"]
        timing = result["timing"]["total_sec"]

        # Summarize output probing: mean across tasks
        if op:
            mean_acc = np.mean([v["accuracy"] for v in op.values()])
            mean_chance = np.mean([v["chance"] for v in op.values()])
        else:
            mean_acc = mean_chance = 0.0

        if sc.get("all_match") is not None:
            total_tasks_checked += sc["n_total"]
            total_tasks_matched += sc["n_match"]
            for v in sc.get("per_task", {}).values():
                max_sanity_diff = max(max_sanity_diff, v.get("diff", 0))
            sanity_ok = "OK" if sc["all_match"] else f"{sc['n_match']}/{sc['n_total']}"
        else:
            sanity_ok = "N/A"

        print(f"| out_probe={mean_acc:.3f} (chance={mean_chance:.3f}) "
              f"| sanity={sanity_ok} | {timing:.1f}s")

    total_time = time.time() - t_start
    print("=" * 60)
    print(f"Done: {len(steps)} checkpoints in {total_time/60:.1f} min")
    print(f"Sanity: {total_tasks_matched}/{total_tasks_checked} match "
          f"({100*total_tasks_matched/max(total_tasks_checked,1):.1f}%), "
          f"max diff={max_sanity_diff:.4f}")


if __name__ == "__main__":
    main()
