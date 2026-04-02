"""Training loop for algorithmic emergence experiment.

Trains a model on mixed algorithmic tasks with dense checkpointing.
Runs Tier 1 evaluation (accuracy + log-probs) at every checkpoint.
"""

from __future__ import annotations
import json
import math
import random
import time
from pathlib import Path

import torch

from geometric.algo import (
    ALGO_CHECKPOINTS_DIR, ALGO_RESULTS_DIR,
    TRAINING_CONFIGS, MAX_SEQ_LEN, checkpoint_schedule,
)
from geometric.algo.tokenizer import AlgoTokenizer
from geometric.algo.model import AlgoTransformer, make_model
from geometric.algo.tasks import generate_training_batch, generate_test_set
from geometric.algo.evaluate import evaluate_all_tasks, PrecomputedTestSet


def _encode_batch(
    batch: list[tuple[str, str]],
    tokenizer: AlgoTokenizer,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode a batch of (full_text, answer_text) to (input_ids, loss_mask).

    Loss mask is 1 only for answer tokens (after "= ") and EOS.
    """
    all_ids = []
    all_masks = []
    eq_id = tokenizer.token_to_id["="]
    space_id = tokenizer.token_to_id[" "]

    for full_text, answer_text in batch:
        ids = tokenizer.encode(full_text)
        ids = tokenizer.pad(ids, MAX_SEQ_LEN)

        # Build loss mask: 1 for answer tokens + EOS, 0 for input/padding
        mask = [0] * MAX_SEQ_LEN
        # Find "= " — answer starts after it
        found_eq = False
        for j in range(len(ids) - 1):
            if ids[j] == eq_id and j + 1 < len(ids) and ids[j + 1] == space_id:
                # Mark everything from eq_pos+2 onward (until PAD) as 1
                for k in range(j + 2, len(ids)):
                    if ids[k] == tokenizer.pad_id:
                        break
                    mask[k] = 1
                found_eq = True
                break

        all_ids.append(ids)
        all_masks.append(mask)

    return torch.tensor(all_ids), torch.tensor(all_masks, dtype=torch.float32)


def train(
    model_size: str,
    device: str = "cuda",
    seed: int = 42,
    eval_batch_size: int = 128,
    run_name: str | None = None,
    freeze_layers: list[int] | None = None,
    freeze_until: int = 0,
):
    """Train an algorithmic model with dense checkpointing and Tier 1 eval.

    Args:
        model_size: One of 'nano', 'micro', 'small', 'medium', 'large'
        device: CUDA device
        seed: Random seed
        eval_batch_size: Batch size for evaluation
        run_name: Optional name suffix for output directory
        freeze_layers: Block indices to freeze (e.g. [5] freezes model.blocks[5]).
            Embeddings, ln_f, and lm_head are never frozen.
        freeze_until: Step at which to unfreeze the frozen layers (0 = never unfreeze).
    """
    cfg = TRAINING_CONFIGS[model_size]
    max_steps = cfg["max_steps"]
    lr = cfg["lr"]
    batch_size = 64
    warmup_steps = 1000
    weight_decay = 0.1
    grad_clip = 1.0

    # Output directories
    name = run_name or model_size
    ckpt_dir = ALGO_CHECKPOINTS_DIR / name
    results_dir = ALGO_RESULTS_DIR / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Tokenizer and model
    tokenizer = AlgoTokenizer()
    model = make_model(model_size, tokenizer.vocab_size, MAX_SEQ_LEN)
    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {model_size} | Params: {n_params:,} | Device: {device}")
    print(f"LR: {lr} | Steps: {max_steps:,} | Batch: {batch_size}")
    print(f"cwd: {Path.cwd().resolve()}")
    print(f"Checkpoint dir: {ckpt_dir.resolve()}")
    print(f"Results dir: {results_dir.resolve()}")

    # Apply layer freezing
    if freeze_layers:
        n_blocks = len(model.blocks)
        for idx in freeze_layers:
            if idx >= n_blocks:
                raise ValueError(f"Cannot freeze block {idx}: model has {n_blocks} blocks (0-{n_blocks-1})")
            model.blocks[idx].requires_grad_(False)
        frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        print(f"FREEZE: blocks {freeze_layers} frozen until step {freeze_until} "
              f"({frozen_params:,} params frozen, {n_params - frozen_params:,} trainable)")

    # Optimizer — include ALL params so frozen ones get zero grad naturally.
    # On unfreeze, AdamW momentum starts from zero for newly-unfrozen params.
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95)
    )

    # Test set (fixed, pre-encoded for fast eval)
    raw_test_data = generate_test_set(n_per_task_level=1000, seed=0)
    test_data = PrecomputedTestSet(raw_test_data, tokenizer)
    print(f"Test set: {test_data.n_samples} samples across {len(test_data.key_to_indices)} task×level combos")

    # Checkpoint schedule
    save_steps = set(checkpoint_schedule(max_steps))
    print(f"Checkpoint schedule: {len(save_steps)} checkpoints")

    # Training — deterministic seeding
    rng = random.Random(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass  # some ops lack deterministic impl; CUBLAS_WORKSPACE_CONFIG env var also needed

    model.train()
    step = 0
    log_interval = 100
    running_loss = 0.0
    t_start = time.time()

    # Save initial checkpoint + eval
    _save_and_eval(model, tokenizer, test_data, step, ckpt_dir, results_dir, device, eval_batch_size)

    while step < max_steps:
        step += 1

        # Unfreeze at the specified step
        if freeze_layers and step == freeze_until:
            for idx in freeze_layers:
                model.blocks[idx].requires_grad_(True)
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"  UNFREEZE: blocks {freeze_layers} unfrozen at step {step} "
                  f"({trainable:,} trainable params)")

        # Generate batch on-the-fly
        batch = generate_training_batch(batch_size, rng)
        input_ids, loss_mask = _encode_batch(batch, tokenizer)
        input_ids = input_ids.to(device)
        loss_mask = loss_mask.to(device)

        # Forward
        _, loss = model(input_ids, targets=input_ids, loss_mask=loss_mask)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        # LR schedule: linear warmup then cosine decay
        if step <= warmup_steps:
            lr_mult = step / warmup_steps
        else:
            progress = (step - warmup_steps) / (max_steps - warmup_steps)
            lr_mult = 0.5 * (1.0 + math.cos(math.pi * progress))

        for pg in optimizer.param_groups:
            pg["lr"] = lr * lr_mult

        optimizer.step()

        running_loss += loss.item()

        # Logging
        if step % log_interval == 0:
            avg_loss = running_loss / log_interval
            elapsed = time.time() - t_start
            steps_per_sec = step / elapsed
            eta = (max_steps - step) / steps_per_sec
            print(
                f"  step {step:>6d}/{max_steps} | loss {avg_loss:.4f} "
                f"| lr {lr * lr_mult:.2e} | {steps_per_sec:.1f} steps/s | ETA {eta/60:.0f}m"
            )
            running_loss = 0.0

        # Checkpoint + eval
        if step in save_steps:
            _save_and_eval(
                model, tokenizer, test_data, step,
                ckpt_dir, results_dir, device, eval_batch_size,
            )

    total_time = time.time() - t_start
    print(f"\nTraining complete in {total_time/3600:.1f}h")


def _save_and_eval(
    model: AlgoTransformer,
    tokenizer: AlgoTokenizer,
    test_data: dict,
    step: int,
    ckpt_dir: Path,
    results_dir: Path,
    device: str,
    eval_batch_size: int,
):
    """Save checkpoint and run Tier 1 evaluation."""
    # Save checkpoint
    ckpt_path = ckpt_dir / f"step_{step:06d}.pt"
    torch.save({
        "step": step,
        "model_state_dict": model.state_dict(),
        "config": {
            "vocab_size": model.config.vocab_size,
            "max_seq_len": model.config.max_seq_len,
            "n_layers": model.config.n_layers,
            "d_model": model.config.d_model,
            "n_heads": model.config.n_heads,
            "d_ff": model.config.d_ff,
        },
    }, ckpt_path)

    # Tier 1 evaluation
    model.eval()
    t0 = time.time()
    eval_results = evaluate_all_tasks(model, test_data, tokenizer, device, eval_batch_size)
    eval_time = time.time() - t0

    # Param stats (cheap — just norms)
    total_norm = sum(p.detach().float().norm().item() ** 2 for p in model.parameters()) ** 0.5
    per_layer_norms = {}
    for name, p in model.named_parameters():
        layer_key = _get_layer_key(name)
        if layer_key not in per_layer_norms:
            per_layer_norms[layer_key] = 0.0
        per_layer_norms[layer_key] += p.detach().float().norm().item() ** 2
    per_layer_norms = {k: v**0.5 for k, v in per_layer_norms.items()}

    # Summary
    accs = {k: v["accuracy"] for k, v in eval_results.items()}
    n_emerged = sum(1 for a in accs.values() if a > 0.1)  # rough emergence check

    # Drop per_item_correct before saving (too large for JSON per checkpoint)
    eval_compact = {}
    for k, v in eval_results.items():
        eval_compact[k] = {kk: vv for kk, vv in v.items() if kk != "per_item_correct"}

    result = {
        "step": step,
        "eval": eval_compact,
        "param_stats": {
            "total_norm": total_norm,
            "per_layer_norms": per_layer_norms,
        },
        "eval_time_sec": round(eval_time, 1),
        "n_tasks_above_10pct": n_emerged,
    }

    result_path = results_dir / f"step_{step:06d}.json"
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

    # Print summary
    top_accs = sorted(accs.items(), key=lambda x: -x[1])[:5]
    top_str = ", ".join(f"{k}={v:.2f}" for k, v in top_accs)
    print(f"  [step {step}] eval {eval_time:.1f}s | emerged: {n_emerged}/24 | top: {top_str}")

    model.train()


def _get_layer_key(name: str) -> str:
    """Extract layer key from parameter name."""
    if "token_emb" in name or "pos_emb" in name:
        return "embed"
    elif "blocks." in name:
        idx = name.split("blocks.")[1].split(".")[0]
        return f"block_{idx}"
    elif "ln_f" in name:
        return "ln_f"
    elif "lm_head" in name:
        return "head"
    return "other"
