"""Worker script — runs on each server, claims and processes tasks from shared queue.

Usage:
    python -m geometric.worker --device cuda:0
    python -m geometric.worker --device cuda:0 --skip-existing
"""

import argparse
import socket
import time
from pathlib import Path
import traceback

import numpy as np
import torch

from geometric.orchestrate import claim_next_task, mark_complete, mark_failed
from geometric.model_utils import load_model, load_tokenizer, get_previous_step
from geometric.results_store import save_json_results, result_exists
from geometric.measures.param_stats import compute_param_stats
from geometric.measures.loss_barriers import compute_loss_barrier, evaluate_loss
from geometric.measures.hessian import stochastic_lanczos, hutchinson_trace
from geometric.measures.grad_covariance import compute_gradient_covariance
from geometric.benchmarks.runner import run_all_benchmarks
from geometric.results_store import save_hdf5_arrays


def make_val_dataloader(tokenizer, batch_size=16, max_batches=50, seq_len=512):
    """Create a simple validation dataloader from cached data or on-the-fly."""
    DATA_DIR = Path("data")
    from torch.utils.data import DataLoader, TensorDataset
    import os

    cache_path = DATA_DIR / "val_pile_10k.pt"
    if cache_path.exists():
        data = torch.load(cache_path, weights_only=False)
        # data is expected to be a dict with 'input_ids' tensor
        dataset = TensorDataset(data["input_ids"][:max_batches * batch_size])
        return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                          collate_fn=lambda batch: {"input_ids": torch.stack([b[0] for b in batch])})

    # Fallback: generate random token sequences for testing
    print("  WARNING: No cached validation data found. Using random tokens for testing.")
    random_ids = torch.randint(0, tokenizer.vocab_size, (max_batches * batch_size, seq_len))
    dataset = TensorDataset(random_ids)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                      collate_fn=lambda batch: {"input_ids": torch.stack([b[0] for b in batch])})


def process_checkpoint(
    model_size: str,
    step: int,
    measures: list[str],
    phase: str,
    device: str = "cuda",
    skip_existing: bool = True,
):
    """Process a single checkpoint: load model, run measurements, save results."""
    if skip_existing and result_exists(model_size, step, phase):
        print(f"  Skipping step {step} — results already exist")
        return

    print(f"  Loading model pythia-{model_size}-deduped @ step{step}...")
    model = load_model(model_size, step, device=device, dtype=torch.float16)
    tokenizer = load_tokenizer(model_size)

    results = {}

    # G5: Parameter statistics
    if "param_stats" in measures:
        print(f"  [G5] Computing parameter statistics...")
        t0 = time.time()
        prev_step = get_previous_step(step)
        prev_model = None
        if prev_step is not None:
            try:
                prev_model = load_model(model_size, prev_step, device=device, dtype=torch.float16)
            except Exception:
                pass  # first checkpoint or download issue
        results["param_stats"] = compute_param_stats(model, prev_model)
        results["param_stats"]["_elapsed_sec"] = round(time.time() - t0, 1)
        if prev_model is not None:
            del prev_model
            torch.cuda.empty_cache()

    # Behavioral benchmarks
    if "behavioral" in measures:
        print(f"  [Behavioral] Running benchmarks...")
        t0 = time.time()
        results["behavioral"] = run_all_benchmarks(model, tokenizer, device)
        results["behavioral"]["_elapsed_sec"] = round(time.time() - t0, 1)

    # G4: Loss barriers
    if "loss_barrier" in measures:
        prev_step = get_previous_step(step)
        if prev_step is not None:
            print(f"  [G4] Computing loss barrier (step {prev_step} → {step})...")
            t0 = time.time()
            val_dl = make_val_dataloader(tokenizer)
            sd_current = {k: v.cpu() for k, v in model.state_dict().items()}
            prev_model = load_model(model_size, prev_step, device="cpu", dtype=torch.float16)
            sd_previous = {k: v.cpu() for k, v in prev_model.state_dict().items()}
            del prev_model

            # Use a fresh model instance for interpolation
            interp_model = load_model(model_size, step, device=device, dtype=torch.float16)
            results["loss_barrier"] = compute_loss_barrier(
                interp_model, sd_current, sd_previous, val_dl, device
            )
            results["loss_barrier"]["_elapsed_sec"] = round(time.time() - t0, 1)
            del interp_model, sd_current, sd_previous
            torch.cuda.empty_cache()
        else:
            results["loss_barrier"] = {"skipped": True, "reason": "no previous checkpoint"}

    # G1: Hessian top-k eigenvalues via stochastic Lanczos
    if "hessian_topk" in measures:
        print(f"  [G1] Computing top-k Hessian eigenvalues (Lanczos)...")
        t0 = time.time()
        # Reload in float32 for numerical stability
        del model
        torch.cuda.empty_cache()
        model = load_model(model_size, step, device=device, dtype=torch.float32)
        model.train()  # need gradients for HVP
        # Scale batch size by model: 410m needs smaller batches to fit 24GB
        # Match effective samples: 160M uses bs=8 * 10 batches = 80 samples per HVP
        hess_bs = {"160m": 8, "410m": 2, "1b": 1}.get(model_size, 2)
        hvp_batches = {"160m": 10, "410m": 40, "1b": 80}.get(model_size, 40)
        val_dl = make_val_dataloader(tokenizer, batch_size=hess_bs, max_batches=max(hvp_batches, 20))
        k = int(measures[measures.index("hessian_topk") + 1]) if "hessian_topk_k" in measures else 50
        lanczos_result = stochastic_lanczos(model, val_dl, k=k, device=device, max_hvp_batches=hvp_batches)
        eigenvalues = lanczos_result["eigenvalues"]
        # Effective rank from positive eigenvalues only
        pos_ev = eigenvalues[eigenvalues > 1e-10]
        if len(pos_ev) > 0:
            p = pos_ev / pos_ev.sum()
            eff_rank = float(np.exp(-(p * np.log(p)).sum()))
        else:
            eff_rank = 0.0
        results["hessian_topk"] = {
            "top_eigenvalue": float(eigenvalues[0]),
            "top_5_eigenvalues": eigenvalues[:5].tolist(),
            "spectral_gap": float(eigenvalues[0] - eigenvalues[1]) if len(eigenvalues) > 1 else 0.0,
            "sum_eigenvalues": float(eigenvalues.sum()),
            "effective_rank": eff_rank,
            "k": k,
            "_elapsed_sec": round(time.time() - t0, 1),
        }
        # Save full eigenvalue array to HDF5
        save_hdf5_arrays(model_size, step, "hessian_lanczos", {
            "eigenvalues": eigenvalues,
        })
        model.eval()

    # G2: Hessian trace via Hutchinson
    if "hessian_trace" in measures:
        print(f"  [G2] Computing Hessian trace (Hutchinson)...")
        t0 = time.time()
        if model.training is False and "hessian_topk" not in measures:
            # Need float32 model for HVP
            del model
            torch.cuda.empty_cache()
            model = load_model(model_size, step, device=device, dtype=torch.float32)
        model.train()
        hess_bs = {"160m": 8, "410m": 2, "1b": 1}.get(model_size, 2)
        hvp_batches = {"160m": 10, "410m": 40, "1b": 80}.get(model_size, 40)
        val_dl = make_val_dataloader(tokenizer, batch_size=hess_bs, max_batches=max(hvp_batches, 20))
        trace_result = hutchinson_trace(model, val_dl, n_samples=30, device=device, max_hvp_batches=hvp_batches)
        results["hessian_trace"] = {
            "trace": trace_result["trace"],
            "trace_std": trace_result["trace_std"],
            "trace_per_param": trace_result["trace_per_param"],
            "n_samples": trace_result["n_samples"],
            "_elapsed_sec": round(time.time() - t0, 1),
        }
        model.eval()

    # G3: Gradient covariance
    if "grad_covariance" in measures:
        print(f"  [G3] Computing gradient covariance...")
        t0 = time.time()
        if not any(m in measures for m in ["hessian_topk", "hessian_trace"]):
            del model
            torch.cuda.empty_cache()
            model = load_model(model_size, step, device=device, dtype=torch.float32)
        model.train()
        gc_bs = {"160m": 8, "410m": 2, "1b": 1}.get(model_size, 2)
        val_dl = make_val_dataloader(tokenizer, batch_size=gc_bs, max_batches=60)
        grad_cov_result = compute_gradient_covariance(model, val_dl, n_batches=30, device=device)
        results["grad_covariance"] = {
            "effective_rank": grad_cov_result["effective_rank"],
            "spectral_decay_rate": grad_cov_result["spectral_decay_rate"],
            "n_significant_components": grad_cov_result["n_significant_components"],
            "top_5_eigenvalues": list(grad_cov_result["top_eigenvalues"][:5]),
            "_elapsed_sec": round(time.time() - t0, 1),
        }
        model.eval()

    # Save
    save_json_results(model_size, step, phase, results)

    del model
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Worker: process checkpoints from queue")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model", default=None, help="Only process this model (e.g., 160m)")
    parser.add_argument("--phase", default=None, help="Only process this phase (e.g., coarse, medium)")
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    args = parser.parse_args()

    hostname = socket.gethostname()
    print(f"Worker started on {hostname}, device={args.device}")
    if args.model or args.phase:
        print(f"  Filtering: model={args.model}, phase={args.phase}")

    while True:
        task = claim_next_task(model_size=args.model, phase=args.phase)
        if task is None:
            print("No more tasks. Worker shutting down.")
            break

        step = task["step"]
        model_size = task["model_size"]
        phase = task["phase"]
        qf = task.get("_queue_file")
        print(f"\n[{hostname}] Processing pythia-{model_size} step {step} ({phase})")

        try:
            process_checkpoint(
                model_size=model_size,
                step=step,
                measures=task["measures"],
                phase=phase,
                device=args.device,
                skip_existing=args.skip_existing,
            )
            mark_complete(task["id"], queue_file=qf)
            print(f"  OK step {step}")
        except Exception as e:
            mark_failed(task["id"], traceback.format_exc(), queue_file=qf)
            print(f"  FAILED step {step}: {e}")

        time.sleep(0.5)


if __name__ == "__main__":
    main()
