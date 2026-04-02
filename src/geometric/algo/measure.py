"""Run geometric measures (Tier 2) on saved algorithmic model checkpoints.

Reuses existing Hessian, grad covariance, loss barrier, and param stats code
from geometric.measures, adapted for our custom transformer.
"""

from __future__ import annotations
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from geometric.algo import ALGO_CHECKPOINTS_DIR, ALGO_RESULTS_DIR, MAX_SEQ_LEN
from geometric.algo.tokenizer import AlgoTokenizer
from geometric.algo.model import AlgoTransformer, TransformerConfig
from geometric.algo.tasks import generate_test_set


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_algo_checkpoint(
    ckpt_path: str | Path,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> AlgoTransformer:
    """Load an algorithmic model checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    config = TransformerConfig(**cfg)
    model = AlgoTransformer(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device=device, dtype=dtype)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Dataloader for geometric measures
# ---------------------------------------------------------------------------

def _make_measure_dataloader(
    tokenizer: AlgoTokenizer,
    batch_size: int = 16,
    n_samples: int = 512,
    seed: int = 99,
) -> DataLoader:
    """Create a dataloader for geometric measures (Hessian, grad cov).

    Uses a fixed sample from test data, formatted as (input_ids, labels, loss_mask).
    Returns a DataLoader that yields dicts compatible with our HVP functions.
    """
    test_data = generate_test_set(n_per_task_level=100, seed=seed)

    # Flatten and take n_samples
    all_samples = []
    for samples in test_data.values():
        all_samples.extend(samples)
    all_samples = all_samples[:n_samples]

    eq_id = tokenizer.token_to_id["="]
    space_id = tokenizer.token_to_id[" "]

    all_ids = []
    all_masks = []
    for full_text, _ in all_samples:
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

    input_ids = torch.tensor(all_ids)
    loss_masks = torch.tensor(all_masks, dtype=torch.float32)

    dataset = TensorDataset(input_ids, loss_masks)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


# ---------------------------------------------------------------------------
# Custom HVP for our model (our model has a different forward signature)
# ---------------------------------------------------------------------------

def _algo_hvp(
    model: AlgoTransformer,
    batch: tuple[torch.Tensor, torch.Tensor],
    vector: list[torch.Tensor],
    device: str = "cuda",
) -> list[torch.Tensor]:
    """Hessian-vector product for AlgoTransformer."""
    params = [p for p in model.parameters() if p.requires_grad]
    input_ids, loss_mask = batch
    input_ids = input_ids.to(device)
    loss_mask = loss_mask.to(device)

    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        _, loss = model(input_ids, targets=input_ids, loss_mask=loss_mask)

    grads = torch.autograd.grad(loss, params, create_graph=True)
    grad_dot_v = sum(
        (g * v.to(g.device)).sum() for g, v in zip(grads, vector)
    )
    hvp = torch.autograd.grad(grad_dot_v, params)
    return [h.detach() for h in hvp]


def _algo_hvp_batched(
    model: AlgoTransformer,
    dataloader: DataLoader,
    vector: list[torch.Tensor],
    device: str = "cuda",
    max_batches: int = 4,
) -> list[torch.Tensor]:
    """HVP averaged over micro-batches."""
    total_hvp = None
    n = 0
    for batch in dataloader:
        if n >= max_batches:
            break
        hvp = _algo_hvp(model, batch, vector, device)
        if total_hvp is None:
            total_hvp = [h.clone() for h in hvp]
        else:
            for t, h in zip(total_hvp, hvp):
                t.add_(h)
        n += 1
        del hvp
        torch.cuda.empty_cache()
    return [t / n for t in total_hvp]


# ---------------------------------------------------------------------------
# Lanczos for our model
# ---------------------------------------------------------------------------

def algo_lanczos(
    model: AlgoTransformer,
    dataloader: DataLoader,
    k: int = 20,
    device: str = "cuda",
    max_hvp_batches: int = 4,
) -> dict:
    """Stochastic Lanczos for AlgoTransformer — same algorithm as hessian.py."""
    params = [p for p in model.parameters() if p.requires_grad]

    # Random starting vector
    v = [torch.randn_like(p, device=device) for p in params]
    norm = sum((vi**2).sum().item() for vi in v) ** 0.5
    v = [vi / norm for vi in v]

    alphas = []
    betas = [0.0]
    vectors = [v]  # small model — store all in GPU memory

    for j in range(k):
        w = _algo_hvp_batched(model, dataloader, v, device, max_hvp_batches)
        alpha = sum((vi * wi).sum().item() for vi, wi in zip(v, w))
        alphas.append(alpha)

        w = [wi - alpha * vi for vi, wi in zip(v, w)]
        if j > 0:
            v_prev = vectors[j - 1]
            w = [wi - betas[j] * vpi for wi, vpi in zip(w, v_prev)]

        # Reorthogonalize
        for i in range(j + 1):
            vi = vectors[i]
            coeff = sum((wi * vii).sum().item() for wi, vii in zip(w, vi))
            w = [wi - coeff * vii for wi, vii in zip(w, vi)]

        beta = sum((wi**2).sum().item() for wi in w) ** 0.5
        betas.append(beta)

        if beta < 1e-10:
            break

        v = [wi / beta for wi in w]
        vectors.append(v)
        del w
        torch.cuda.empty_cache()

    # Tridiagonal eigendecomposition
    m = len(alphas)
    T = np.zeros((m, m))
    for i in range(m):
        T[i, i] = alphas[i]
        if i > 0:
            T[i, i - 1] = betas[i]
            T[i - 1, i] = betas[i]

    eigenvalues = np.linalg.eigvalsh(T)[::-1]  # descending

    n_neg = int((eigenvalues < 0).sum())
    result = {
        "eigenvalues": eigenvalues.tolist(),
        "lambda_max": float(eigenvalues[0]) if len(eigenvalues) > 0 else 0.0,
        "neg_eigenvalue_frac": n_neg / max(len(eigenvalues), 1),
        "n_negative": n_neg,
        "n_iterations": m,
    }
    # Spectral concentration λ₁/λ₅
    if len(eigenvalues) >= 5 and abs(eigenvalues[4]) > 1e-10:
        result["spectral_concentration"] = float(eigenvalues[0] / eigenvalues[4])

    return result


# ---------------------------------------------------------------------------
# Hutchinson trace for our model
# ---------------------------------------------------------------------------

def algo_hutchinson_trace(
    model: AlgoTransformer,
    dataloader: DataLoader,
    n_samples: int = 20,
    device: str = "cuda",
    max_hvp_batches: int = 4,
) -> dict:
    """Hutchinson trace estimator for AlgoTransformer."""
    params = [p for p in model.parameters() if p.requires_grad]
    estimates = []

    for _ in range(n_samples):
        z = [torch.randint(0, 2, p.shape, device=device, dtype=p.dtype) * 2 - 1
             for p in params]
        hz = _algo_hvp_batched(model, dataloader, z, device, max_hvp_batches)
        zhz = sum((zi * hzi).sum().item() for zi, hzi in zip(z, hz))
        estimates.append(zhz)
        del z, hz
        torch.cuda.empty_cache()

    estimates = np.array(estimates)
    n_params = sum(p.numel() for p in params)

    return {
        "trace": float(estimates.mean()),
        "trace_std": float(estimates.std()),
        "trace_per_param": float(estimates.mean() / n_params),
        "n_samples": n_samples,
    }


# ---------------------------------------------------------------------------
# Gradient covariance for our model
# ---------------------------------------------------------------------------

def algo_grad_covariance(
    model: AlgoTransformer,
    dataloader: DataLoader,
    n_batches: int = 50,
    proj_dim: int = 1000,
    device: str = "cuda",
    seed: int = 42,
) -> dict:
    """Gradient covariance effective rank for AlgoTransformer."""
    params = [p for p in model.parameters() if p.requires_grad]
    d = sum(p.numel() for p in params)

    use_projection = proj_dim > 0 and d > proj_dim
    if use_projection:
        rng = np.random.RandomState(seed)
        proj_matrix = torch.tensor(
            (rng.randn(proj_dim, min(d, 50000)) / np.sqrt(proj_dim)).astype(np.float32),
            device=device,
        )

    projected_grads = []
    batch_count = 0

    for batch in dataloader:
        if batch_count >= n_batches:
            break

        input_ids, loss_mask = batch
        input_ids = input_ids.to(device)
        loss_mask = loss_mask.to(device)

        model.zero_grad()
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            _, loss = model(input_ids, targets=input_ids, loss_mask=loss_mask)
        loss.backward()

        grad = torch.cat([p.grad.detach().flatten() for p in params if p.grad is not None])

        if use_projection:
            grad_chunk = grad[:50000].float()
            projected = proj_matrix @ grad_chunk
        else:
            projected = grad.float()

        projected_grads.append(projected.cpu().numpy())
        batch_count += 1
        del grad
        torch.cuda.empty_cache()

    model.zero_grad()

    if len(projected_grads) < 3:
        return {"error": "insufficient batches"}

    G = np.array(projected_grads)
    G_centered = G - G.mean(axis=0, keepdims=True)
    _, S, _ = np.linalg.svd(G_centered, full_matrices=False)
    eigvals = (S**2) / (len(G) - 1)

    eigvals_pos = eigvals[eigvals > 1e-10]
    p = eigvals_pos / eigvals_pos.sum()
    entropy = -(p * np.log(p)).sum()
    effective_rank = float(np.exp(entropy))

    ranks = np.arange(1, len(eigvals_pos) + 1)
    if len(ranks) >= 3:
        coeffs = np.polyfit(np.log(ranks), np.log(eigvals_pos), 1)
        spectral_decay_rate = float(coeffs[0])
    else:
        spectral_decay_rate = float("nan")

    return {
        "effective_rank": effective_rank,
        "spectral_decay_rate": spectral_decay_rate,
        "top_eigenvalues": eigvals[:20].tolist(),
        "n_batches": len(G),
    }


# ---------------------------------------------------------------------------
# Loss barriers
# ---------------------------------------------------------------------------

@torch.no_grad()
def algo_loss_barrier(
    model: AlgoTransformer,
    sd_current: dict,
    sd_previous: dict,
    dataloader: DataLoader,
    device: str = "cuda",
    n_alphas: int = 11,
    max_batches: int = 50,
) -> dict:
    """Loss barrier between two checkpoints for AlgoTransformer."""
    alphas = np.linspace(0.0, 1.0, n_alphas)
    losses = []

    # Ensure both state dicts are on CPU for interpolation
    sd_current = {k: v.cpu() for k, v in sd_current.items()}
    sd_previous = {k: v.cpu() for k, v in sd_previous.items()}

    for alpha in alphas:
        # Interpolate on CPU
        interp_sd = {}
        for key in sd_current:
            if sd_current[key].dtype.is_floating_point:
                interp_sd[key] = alpha * sd_previous[key] + (1 - alpha) * sd_current[key]
            else:
                interp_sd[key] = sd_current[key]

        model.load_state_dict(interp_sd)
        model.to(device)
        model.eval()

        total_loss = 0.0
        n = 0
        for batch in dataloader:
            if n >= max_batches:
                break
            input_ids, loss_mask = batch
            input_ids = input_ids.to(device)
            loss_mask = loss_mask.to(device)
            _, loss = model(input_ids, targets=input_ids, loss_mask=loss_mask)
            total_loss += loss.item()
            n += 1

        losses.append(total_loss / max(n, 1))

    losses = np.array(losses)
    endpoint_max = max(losses[0], losses[-1])
    barrier_height = float(losses.max() - endpoint_max)

    return {
        "barrier_height": barrier_height,
        "barrier_alpha": float(alphas[losses.argmax()]),
        "losses": losses.tolist(),
    }


# ---------------------------------------------------------------------------
# Task-specific dataloaders
# ---------------------------------------------------------------------------

def _make_task_dataloaders(
    tokenizer: AlgoTokenizer,
    batch_size: int = 64,
    n_per_task_level: int = 200,
    seed: int = 99,
) -> dict[str, DataLoader]:
    """Create per-task dataloaders for task-specific measures.

    Returns dict mapping task name (e.g., 'ADD') -> DataLoader.
    Each DataLoader yields (input_ids, loss_mask) batches for that task only.
    """
    from geometric.algo import TASK_NAMES, TASK_LEVELS
    test_data = generate_test_set(n_per_task_level=n_per_task_level, seed=seed)

    eq_id = tokenizer.token_to_id["="]
    space_id = tokenizer.token_to_id[" "]

    task_loaders = {}
    for task in TASK_NAMES:
        all_ids = []
        all_masks = []
        for level in TASK_LEVELS:
            key = (task, level)
            for full_text, _ in test_data.get(key, []):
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
# Task-specific representation eigenspectrum (RankMe)
# ---------------------------------------------------------------------------

def _compute_rankme(H: np.ndarray) -> dict:
    """Compute RankMe metrics from a hidden-state matrix.

    Args:
        H: (N, d_model) matrix of hidden states.

    Returns:
        Dict with rankme, top_eigenvalues, alpha_req, n_vectors.
    """
    if H.shape[0] < 3:
        return {"rankme": 0.0, "top_eigenvalues": [], "alpha_req": float("nan"),
                "n_vectors": H.shape[0]}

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
        "top_eigenvalues": eigvals[:10].tolist(),
        "alpha_req": alpha_req,
        "n_vectors": n,
    }


@torch.no_grad()
def task_representation_geometry(
    model: AlgoTransformer,
    task_loaders: dict[str, DataLoader],
    device: str = "cuda",
    per_layer: bool = False,
) -> dict:
    """Compute per-task representation eigenspectrum.

    For each task, collects hidden states (after ln_f) at answer positions,
    computes covariance eigenspectrum, and derives RankMe (effective rank).

    Args:
        per_layer: If True, also compute RankMe at each intermediate layer.

    Returns dict mapping task_name -> {rankme, top_eigenvalues, alpha_req, ...}.
    If per_layer=True, adds "per_layer" sub-dict with per-layer RankMe.
    """
    model.eval()
    results = {}
    n_layers = len(model.blocks)

    for task_name, loader in task_loaders.items():
        # Final layer hidden states
        all_hidden_final = []
        # Per-layer hidden states (only if per_layer=True)
        all_hidden_layers = {i: [] for i in range(n_layers)} if per_layer else {}

        for batch in loader:
            input_ids, loss_mask = batch
            input_ids = input_ids.to(device)
            loss_mask = loss_mask.to(device)

            B, T = input_ids.shape
            pos = torch.arange(T, device=device).unsqueeze(0)
            x = model.token_emb(input_ids) + model.pos_emb(pos)

            for layer_idx, block in enumerate(model.blocks):
                x = block(x)
                # Collect per-layer hidden states at answer positions
                if per_layer:
                    for b in range(B):
                        answer_pos = loss_mask[b, 1:].nonzero(as_tuple=True)[0]
                        if len(answer_pos) > 0:
                            all_hidden_layers[layer_idx].append(x[b, answer_pos].cpu())

            x = model.ln_f(x)  # (B, T, d_model)

            # Collect final-layer hidden states at answer positions
            for b in range(B):
                answer_pos = loss_mask[b, 1:].nonzero(as_tuple=True)[0]
                if len(answer_pos) > 0:
                    all_hidden_final.append(x[b, answer_pos].cpu())

        if not all_hidden_final:
            results[task_name] = {"rankme": 0.0, "top_eigenvalues": [], "n_vectors": 0}
            continue

        # Final layer RankMe
        H = torch.cat(all_hidden_final, dim=0).numpy()
        task_result = _compute_rankme(H)

        # Per-layer RankMe
        if per_layer:
            layer_results = {}
            for layer_idx in range(n_layers):
                if all_hidden_layers[layer_idx]:
                    H_layer = torch.cat(all_hidden_layers[layer_idx], dim=0).numpy()
                    layer_metrics = _compute_rankme(H_layer)
                    layer_results[f"layer_{layer_idx}"] = {
                        "rankme": layer_metrics["rankme"],
                        "alpha_req": layer_metrics["alpha_req"],
                    }
            task_result["per_layer"] = layer_results

        results[task_name] = task_result

    return results


# ---------------------------------------------------------------------------
# Per-task gradient norm
# ---------------------------------------------------------------------------

def task_gradient_norms(
    model: AlgoTransformer,
    task_loaders: dict[str, DataLoader],
    device: str = "cuda",
    max_batches: int = 8,
) -> dict:
    """Compute per-task gradient L2 norm.

    For each task, computes the loss on that task's data, backprops,
    and records the gradient norm. Shows how much each task is "pulling"
    the parameters.

    Returns dict mapping task_name -> {grad_norm, loss}.
    """
    results = {}
    params = [p for p in model.parameters() if p.requires_grad]

    for task_name, loader in task_loaders.items():
        total_loss = 0.0
        n_batches = 0

        model.zero_grad()
        for batch in loader:
            if n_batches >= max_batches:
                break
            input_ids, loss_mask = batch
            input_ids = input_ids.to(device)
            loss_mask = loss_mask.to(device)

            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                _, loss = model(input_ids, targets=input_ids, loss_mask=loss_mask)

            # Accumulate gradients
            (loss / max_batches).backward()
            total_loss += loss.item()
            n_batches += 1

        # Compute gradient norm
        grad_norm = 0.0
        for p in params:
            if p.grad is not None:
                grad_norm += p.grad.data.norm(2).item() ** 2
        grad_norm = grad_norm ** 0.5

        results[task_name] = {
            "grad_norm": float(grad_norm),
            "loss": float(total_loss / max(n_batches, 1)),
        }

        model.zero_grad()

    return results


# ---------------------------------------------------------------------------
# Task-specific Hessian λ_max (cheap: few Lanczos iterations per task)
# ---------------------------------------------------------------------------

def task_hessian_max(
    model: AlgoTransformer,
    task_loaders: dict[str, DataLoader],
    device: str = "cuda",
    k: int = 5,
    max_hvp_batches: int = 4,
) -> dict:
    """Compute task-specific Hessian top eigenvalue via Lanczos.

    Uses fewer iterations (k=5) than global Lanczos since we only need λ_max.
    Runs Lanczos on each task's loss separately.

    Returns dict mapping task_name -> {lambda_max, top_eigenvalues, neg_frac}.
    """
    results = {}

    for task_name, loader in task_loaders.items():
        # Run Lanczos using task-specific dataloader
        hess = algo_lanczos(model, loader, k=k, device=device,
                            max_hvp_batches=max_hvp_batches)
        results[task_name] = {
            "lambda_max": hess["lambda_max"],
            "top_eigenvalues": hess["eigenvalues"][:5],
            "neg_frac": hess["neg_eigenvalue_frac"],
        }

    return results


# ---------------------------------------------------------------------------
# Per-task gradient alignment (pairwise cosine similarity)
# ---------------------------------------------------------------------------

def task_gradient_alignment(
    model: AlgoTransformer,
    task_loaders: dict[str, DataLoader],
    device: str = "cuda",
    max_batches: int = 8,
) -> dict:
    """Compute pairwise cosine similarity between per-task gradients.

    Shows whether tasks are cooperating (positive cosine) or competing
    (negative cosine) for parameter updates.

    Returns dict with pairwise_cosine matrix and per-task gradient directions.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    task_grads = {}

    for task_name, loader in task_loaders.items():
        model.zero_grad()
        n_batches = 0

        for batch in loader:
            if n_batches >= max_batches:
                break
            input_ids, loss_mask = batch
            input_ids = input_ids.to(device)
            loss_mask = loss_mask.to(device)

            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                _, loss = model(input_ids, targets=input_ids, loss_mask=loss_mask)

            (loss / max_batches).backward()
            n_batches += 1

        # Flatten gradient
        grad = torch.cat([p.grad.detach().flatten() for p in params if p.grad is not None])
        task_grads[task_name] = grad.cpu()
        model.zero_grad()

    # Pairwise cosine similarity
    task_names = sorted(task_grads.keys())
    n = len(task_names)
    cosine_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(i, n):
            gi = task_grads[task_names[i]].float()
            gj = task_grads[task_names[j]].float()
            cos = F.cosine_similarity(gi.unsqueeze(0), gj.unsqueeze(0)).item()
            cosine_matrix[i, j] = cos
            cosine_matrix[j, i] = cos

    return {
        "task_names": task_names,
        "pairwise_cosine": cosine_matrix.tolist(),
        "mean_alignment": float(cosine_matrix[np.triu_indices(n, k=1)].mean()),
    }


# ---------------------------------------------------------------------------
# Per-task Fisher eigenspectrum
# ---------------------------------------------------------------------------

def task_fisher_eigenspectrum(
    model: AlgoTransformer,
    task_loaders: dict[str, DataLoader],
    device: str = "cuda",
    n_samples_per_task: int = 200,
) -> dict:
    """Compute per-task empirical Fisher eigenspectrum.

    The empirical Fisher is F = (1/N) Summ_i g_i g_i^T where g_i = grad_theta L(x_i)
    is the per-sample gradient. This is the *uncentered* Fisher — the true
    empirical Fisher information (unlike gradient covariance which centers).

    For each task, collects N per-sample gradients, stacks into matrix G (N, d),
    computes SVD -> eigenvalues lambda_i = sigma_i^2 / N, then derives effective rank.

    Returns dict mapping task_name -> {
        fisher_effective_rank, top_eigenvalues, spectral_decay_rate, n_samples
    }
    """
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    results = {}

    for task_name, loader in task_loaders.items():
        # Rebuild a batch_size=1 loader from the underlying dataset
        dataset = loader.dataset
        bs1_loader = DataLoader(dataset, batch_size=1, shuffle=False)

        # Collect per-sample gradients into pre-allocated matrix (avoids list + stack doubling).
        d = sum(p.numel() for p in params)
        G = torch.zeros(n_samples_per_task, d)  # (N_max, d) float32
        n_collected = 0

        for sample in bs1_loader:
            if n_collected >= n_samples_per_task:
                break

            input_ids, loss_mask = sample
            input_ids = input_ids.to(device)
            loss_mask = loss_mask.to(device)

            if loss_mask.sum() < 1:
                continue

            model.zero_grad()
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                _, loss = model(input_ids, targets=input_ids, loss_mask=loss_mask)
            loss.backward()

            offset = 0
            for p in params:
                if p.grad is not None:
                    numel = p.grad.numel()
                    G[n_collected, offset:offset + numel] = p.grad.detach().flatten().cpu()
                    offset += numel
            n_collected += 1

        model.zero_grad()
        N = n_collected

        if N < 3:
            results[task_name] = {
                "fisher_effective_rank": 0.0,
                "top_eigenvalues": [],
                "spectral_decay_rate": float("nan"),
                "n_samples": N,
            }
            del G
            continue

        G = G[:N]  # trim to actual count

        # Gram trick: eigenvalues of G@G^T/N equal non-zero eigenvalues of G^T@G/N.
        # G@G^T is (N×N) — tiny vs (d×d) — so eigendecompose that.
        gram = (G @ G.T).double().numpy() / N
        del G

        eigvals = np.sort(np.linalg.eigvalsh(gram))[::-1]  # descending

        # Effective rank (exponential of entropy of normalized eigenvalues)
        eigvals_pos = eigvals[eigvals > 1e-10]
        if len(eigvals_pos) > 0:
            p = eigvals_pos / eigvals_pos.sum()
            entropy = -(p * np.log(p)).sum()
            fisher_eff_rank = float(np.exp(entropy))
        else:
            fisher_eff_rank = 0.0

        # Spectral decay rate (power-law fit)
        spectral_decay_rate = float("nan")
        if len(eigvals_pos) >= 5:
            ranks = np.arange(1, len(eigvals_pos) + 1)
            n_fit = min(50, len(ranks))
            coeffs = np.polyfit(np.log(ranks[:n_fit]), np.log(eigvals_pos[:n_fit]), 1)
            spectral_decay_rate = float(coeffs[0])

        results[task_name] = {
            "fisher_effective_rank": fisher_eff_rank,
            "top_eigenvalues": eigvals[:20].tolist(),
            "spectral_decay_rate": spectral_decay_rate,
            "n_samples": N,
        }

    return results


# ---------------------------------------------------------------------------
# SGLD-based Local Learning Coefficient (LLC) estimation
# ---------------------------------------------------------------------------

def estimate_task_llc(
    model: AlgoTransformer,
    task_loaders: dict[str, DataLoader],
    device: str = "cuda",
    n_steps: int = 500,
    lr: float = 1e-5,
    gamma: float = 10000.0,
    beta: float = 1.0,
    burn_in: int = 100,
    eval_every: int = 10,
) -> dict:
    """Estimate per-task Local Learning Coefficient via SGLD.

    LLC from Singular Learning Theory measures effective dimension of the
    singular set near current parameters. For regular models, LLC = rank(F)/2.

    SGLD update:
        theta_{t+1} = theta_t - eps*(grad_L_batch + gamma*(theta_t - theta*)) + N(0, 2*eps/beta)

    LLC estimator:
        LLC = (beta * n / log(n)) * (mean(L_SGLD) - L(theta*))

    where n = number of data points.

    Returns dict mapping task_name -> {
        llc, loss_at_theta_star, mean_sgld_loss, n_data, n_loss_evals
    }
    """
    params = [p for p in model.parameters() if p.requires_grad]
    results = {}

    for task_name, loader in task_loaders.items():
        dataset = loader.dataset
        n_data = len(dataset)

        if n_data < 10:
            results[task_name] = {"llc": float("nan"), "error": "insufficient data"}
            continue

        # --- Save theta* ---
        theta_star = [p.data.clone() for p in params]

        # --- Compute L(theta*) = average loss at checkpoint ---
        model.eval()
        total_loss_star = 0.0
        n_batches_star = 0
        eval_loader = DataLoader(dataset, batch_size=64, shuffle=False)
        with torch.no_grad():
            for batch in eval_loader:
                input_ids, loss_mask = batch
                input_ids = input_ids.to(device)
                loss_mask = loss_mask.to(device)
                _, loss = model(input_ids, targets=input_ids, loss_mask=loss_mask)
                total_loss_star += loss.item()
                n_batches_star += 1

        loss_star = total_loss_star / max(n_batches_star, 1)

        # --- SGLD chain ---
        model.train()
        sgld_loader = DataLoader(dataset, batch_size=min(32, n_data), shuffle=True)
        sgld_iter = iter(sgld_loader)
        noise_scale = (2.0 * lr / beta) ** 0.5

        sgld_losses = []

        for step_i in range(n_steps):
            # Get batch (cycle if needed)
            try:
                batch = next(sgld_iter)
            except StopIteration:
                sgld_iter = iter(sgld_loader)
                batch = next(sgld_iter)

            input_ids, loss_mask = batch
            input_ids = input_ids.to(device)
            loss_mask = loss_mask.to(device)

            # Gradient step
            model.zero_grad()
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                _, loss = model(input_ids, targets=input_ids, loss_mask=loss_mask)
            loss.backward()

            # SGLD update: theta -= eps*(grad + gamma*(theta - theta*)) + noise
            with torch.no_grad():
                for p, ts in zip(params, theta_star):
                    if p.grad is None:
                        continue
                    prior_pull = gamma * (p.data - ts.to(device))
                    noise = torch.randn_like(p.data) * noise_scale
                    p.data -= lr * (p.grad + prior_pull) + noise

            # Evaluate full loss periodically after burn-in
            if step_i >= burn_in and (step_i - burn_in) % eval_every == 0:
                model.eval()
                total_eval = 0.0
                n_eval = 0
                with torch.no_grad():
                    for eval_batch in eval_loader:
                        ei, em = eval_batch
                        ei = ei.to(device)
                        em = em.to(device)
                        _, eloss = model(ei, targets=ei, loss_mask=em)
                        total_eval += eloss.item()
                        n_eval += 1
                sgld_losses.append(total_eval / max(n_eval, 1))
                model.train()

        # --- Restore theta* ---
        with torch.no_grad():
            for p, ts in zip(params, theta_star):
                p.data.copy_(ts.to(device))

        # --- Compute LLC ---
        if len(sgld_losses) > 0:
            mean_sgld_loss = float(np.mean(sgld_losses))
            log_n = np.log(n_data) if n_data > 1 else 1.0
            llc = (beta * n_data / log_n) * (mean_sgld_loss - loss_star)
        else:
            mean_sgld_loss = float("nan")
            llc = float("nan")

        results[task_name] = {
            "llc": float(llc),
            "loss_at_theta_star": float(loss_star),
            "mean_sgld_loss": mean_sgld_loss,
            "n_data": n_data,
            "n_loss_evals": len(sgld_losses),
        }

        del theta_star
        torch.cuda.empty_cache()

    return results


# ---------------------------------------------------------------------------
# Fisher/LLC checkpoint orchestration
# ---------------------------------------------------------------------------

def measure_fisher_llc_checkpoint(
    model_name: str,
    step: int,
    device: str = "cuda",
    n_fisher_samples: int = 200,
    llc_n_steps: int = 500,
    llc_lr: float = 1e-5,
    llc_gamma: float = 10000.0,
) -> dict:
    """Run Fisher eigenspectrum + LLC estimation on a checkpoint.

    Saves results to step_XXXXXX_fisher.json.
    """
    ckpt_dir = ALGO_CHECKPOINTS_DIR / model_name
    results_dir = ALGO_RESULTS_DIR / model_name
    results_dir.mkdir(parents=True, exist_ok=True)

    result_path = results_dir / f"step_{step:06d}_fisher.json"
    if result_path.exists():
        print(f"  Skipping step {step} — Fisher/LLC results already exist")
        with open(result_path) as f:
            return json.load(f)

    ckpt_path = ckpt_dir / f"step_{step:06d}.pt"
    if not ckpt_path.exists():
        print(f"  Checkpoint not found: {ckpt_path}")
        return {}

    print(f"  Loading checkpoint step {step} (float32)...")
    model = load_algo_checkpoint(ckpt_path, device=device, dtype=torch.float32)

    tokenizer = AlgoTokenizer()
    task_loaders = _make_task_dataloaders(tokenizer, batch_size=64, n_per_task_level=200)

    results = {"step": step}

    # Fisher eigenspectrum
    print(f"  [Fisher] Per-task Fisher eigenspectrum (n={n_fisher_samples}/task)...")
    t0 = time.time()
    results["fisher"] = task_fisher_eigenspectrum(
        model, task_loaders, device, n_samples_per_task=n_fisher_samples,
    )
    results["fisher"]["_elapsed_sec"] = round(time.time() - t0, 1)

    # LLC estimation
    print(f"  [LLC] SGLD-based LLC estimation (steps={llc_n_steps})...")
    t0 = time.time()
    results["llc"] = estimate_task_llc(
        model, task_loaders, device,
        n_steps=llc_n_steps, lr=llc_lr, gamma=llc_gamma,
    )
    results["llc"]["_elapsed_sec"] = round(time.time() - t0, 1)

    with open(result_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Fisher/LLC results saved: {result_path}")

    del model
    torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
# Full Tier 2 measurement
# ---------------------------------------------------------------------------

def measure_checkpoint(
    model_name: str,
    step: int,
    device: str = "cuda",
    lanczos_k: int = 20,
    hvp_batches: int = 4,
    trace_samples: int = 20,
    grad_cov_batches: int = 50,
    prev_step: int | None = None,
    per_layer_rankme: bool = False,
) -> dict:
    """Run all Tier 2 geometric measures on a checkpoint.

    Args:
        model_name: Model directory name (e.g., 'nano', 'micro')
        step: Training step
        device: CUDA device
        lanczos_k: Number of Lanczos iterations
        hvp_batches: Micro-batches per HVP
        trace_samples: Hutchinson trace samples
        grad_cov_batches: Batches for gradient covariance
        prev_step: Previous checkpoint step (for loss barriers)
        per_layer_rankme: If True, compute RankMe at each layer (not just final)

    Returns:
        Dict with all Tier 2 measurements
    """
    ckpt_dir = ALGO_CHECKPOINTS_DIR / model_name
    results_dir = ALGO_RESULTS_DIR / model_name
    results_dir.mkdir(parents=True, exist_ok=True)

    # Check if already computed (both global and task-specific)
    result_path = results_dir / f"step_{step:06d}_geo.json"
    task_result_path = results_dir / f"step_{step:06d}_taskgeo.json"
    geo_done = result_path.exists()
    taskgeo_done = task_result_path.exists()

    # If per_layer_rankme requested, check if existing taskgeo has it
    if taskgeo_done and per_layer_rankme:
        with open(task_result_path) as f:
            existing = json.load(f)
        rg = existing.get("repr_geometry", {})
        # Check if any task has per_layer data
        has_layer = any("per_layer" in v for k, v in rg.items() if isinstance(v, dict))
        if not has_layer:
            taskgeo_done = False  # force recompute

    if geo_done and taskgeo_done:
        print(f"  Skipping step {step} — all geometric results already exist")
        with open(result_path) as f:
            return json.load(f)

    ckpt_path = ckpt_dir / f"step_{step:06d}.pt"
    if not ckpt_path.exists():
        print(f"  Checkpoint not found: {ckpt_path}")
        return {}

    print(f"  Loading checkpoint step {step}...")
    model = load_algo_checkpoint(ckpt_path, device=device, dtype=torch.float32)

    tokenizer = AlgoTokenizer()

    results = {"step": step}

    # --- Global measures (G1-G4) ---
    if not geo_done:
        model.train()  # need gradients for Hessian
        dataloader = _make_measure_dataloader(tokenizer, batch_size=16, n_samples=512)

        # G1: Hessian eigenvalues via Lanczos
        print(f"  [G1] Lanczos (k={lanczos_k})...")
        t0 = time.time()
        results["hessian"] = algo_lanczos(model, dataloader, k=lanczos_k, device=device,
                                           max_hvp_batches=hvp_batches)
        results["hessian"]["_elapsed_sec"] = round(time.time() - t0, 1)

        # G2: Hutchinson trace
        print(f"  [G2] Hutchinson trace (n={trace_samples})...")
        t0 = time.time()
        results["trace"] = algo_hutchinson_trace(model, dataloader, n_samples=trace_samples,
                                                  device=device, max_hvp_batches=hvp_batches)
        results["trace"]["_elapsed_sec"] = round(time.time() - t0, 1)

        # G3: Gradient covariance
        print(f"  [G3] Gradient covariance...")
        t0 = time.time()
        results["grad_cov"] = algo_grad_covariance(model, dataloader, n_batches=grad_cov_batches,
                                                    device=device)
        results["grad_cov"]["_elapsed_sec"] = round(time.time() - t0, 1)

        # G4: Loss barrier (if previous checkpoint available)
        if prev_step is not None:
            prev_ckpt = ckpt_dir / f"step_{prev_step:06d}.pt"
            if prev_ckpt.exists():
                print(f"  [G4] Loss barrier (step {prev_step} → {step})...")
                t0 = time.time()
                prev_model = load_algo_checkpoint(prev_ckpt, device="cpu", dtype=torch.float32)
                results["barrier"] = algo_loss_barrier(
                    model, model.state_dict(),
                    prev_model.state_dict(), dataloader, device=device,
                )
                results["barrier"]["_elapsed_sec"] = round(time.time() - t0, 1)
                del prev_model

        with open(result_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  Geometric measures saved: {result_path}")
    else:
        print(f"  Skipping G1-G4 — global measures already exist")
        with open(result_path) as f:
            results = json.load(f)

    # --- Task-specific measures (T1-T4) ---
    if not taskgeo_done:
        task_loaders = _make_task_dataloaders(tokenizer, batch_size=64, n_per_task_level=200)
        task_results = {"step": step}

        print(f"  [T1] Task-specific representation geometry...")
        t0 = time.time()
        model.eval()
        task_results["repr_geometry"] = task_representation_geometry(
            model, task_loaders, device, per_layer=per_layer_rankme)
        task_results["repr_geometry"]["_elapsed_sec"] = round(time.time() - t0, 1)

        print(f"  [T2] Per-task gradient norms...")
        t0 = time.time()
        model.train()
        task_results["grad_norms"] = task_gradient_norms(model, task_loaders, device)
        task_results["grad_norms"]["_elapsed_sec"] = round(time.time() - t0, 1)

        print(f"  [T3] Task gradient alignment...")
        t0 = time.time()
        task_results["grad_alignment"] = task_gradient_alignment(model, task_loaders, device)
        task_results["grad_alignment"]["_elapsed_sec"] = round(time.time() - t0, 1)

        print(f"  [T4] Task-specific Hessian λ_max...")
        t0 = time.time()
        task_results["task_hessian"] = task_hessian_max(model, task_loaders, device,
                                                        k=5, max_hvp_batches=hvp_batches)
        task_results["task_hessian"]["_elapsed_sec"] = round(time.time() - t0, 1)

        with open(task_result_path, "w") as f:
            json.dump(task_results, f, indent=2)
        print(f"  Task-specific measures saved: {task_result_path}")

    return results
