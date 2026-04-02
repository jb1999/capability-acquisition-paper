"""G3: Gradient covariance structure.

Analyze the covariance of per-mini-batch gradients to understand the diversity
of learning directions. A sudden increase in effective rank signals the model
is learning in more directions (new capability forming). A decrease signals
consolidation/compression.

For large models, gradients are projected to a random subspace (~1000 dims)
before covariance analysis. The random projection is fixed across checkpoints
for comparability.
"""

import torch
import numpy as np
from torch.utils.data import DataLoader


def compute_gradient_covariance(
    model: torch.nn.Module,
    dataloader: DataLoader,
    n_batches: int = 50,
    proj_dim: int = 1000,
    device: str = "cuda",
    seed: int = 42,
) -> dict:
    """Compute gradient covariance structure.

    Args:
        model: Language model.
        dataloader: Validation data.
        n_batches: Number of mini-batches to compute gradients on.
        proj_dim: Dimension of random projection (0 = no projection, use full gradient).
        device: GPU device.
        seed: Random seed for projection matrix (must be same across checkpoints).

    Returns:
        Dict with effective rank, spectral decay, eigenvalues of covariance.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    d = sum(p.numel() for p in params)

    # Create random projection matrix (fixed across checkpoints via seed)
    use_projection = proj_dim > 0 and d > proj_dim
    if use_projection:
        rng = np.random.RandomState(seed)
        # Sparse random projection for memory efficiency
        proj_matrix = torch.tensor(
            (rng.randn(proj_dim, min(d, 50000)) / np.sqrt(proj_dim)).astype(np.float32),
            device=device,
        )

    projected_grads = []
    batch_count = 0

    for batch in dataloader:
        if batch_count >= n_batches:
            break

        # Compute gradient
        model.zero_grad()
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch.get("attention_mask", torch.ones_like(input_ids)).to(device)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
        outputs.loss.backward()

        # Flatten gradient
        grad = torch.cat([p.grad.detach().flatten() for p in params if p.grad is not None])

        if use_projection:
            # Project to lower dimension (take first 50k params for projection)
            grad_chunk = grad[:50000].float()
            projected = proj_matrix @ grad_chunk  # (proj_dim,)
        else:
            projected = grad.float()

        projected_grads.append(projected.cpu().numpy())
        batch_count += 1

        del grad
        torch.cuda.empty_cache()

    model.zero_grad()

    if len(projected_grads) < 3:
        return {"error": "insufficient batches", "n_batches_collected": len(projected_grads)}

    # Stack: (n_batches, proj_dim)
    G = np.array(projected_grads)

    # Covariance eigenspectrum via SVD of centered gradient matrix
    G_centered = G - G.mean(axis=0, keepdims=True)
    _, S, _ = np.linalg.svd(G_centered, full_matrices=False)

    # Singular values → eigenvalues of covariance: λ_i = s_i² / (n-1)
    eigvals = (S ** 2) / (len(G) - 1)

    # Effective rank: exp(entropy of normalized eigenvalues)
    eigvals_pos = eigvals[eigvals > 1e-10]
    p = eigvals_pos / eigvals_pos.sum()
    entropy = -(p * np.log(p)).sum()
    effective_rank = float(np.exp(entropy))

    # Spectral decay rate: slope of log(eigenvalue) vs log(rank)
    ranks = np.arange(1, len(eigvals_pos) + 1)
    if len(ranks) >= 3:
        log_ranks = np.log(ranks)
        log_eigvals = np.log(eigvals_pos)
        # Linear fit in log-log space
        coeffs = np.polyfit(log_ranks, log_eigvals, 1)
        spectral_decay_rate = float(coeffs[0])
    else:
        spectral_decay_rate = float("nan")

    # Number of significant components (eigenvalues > 1% of max)
    threshold = 0.01 * eigvals.max()
    n_significant = int((eigvals > threshold).sum())

    # Gradient norm statistics
    grad_norms = np.linalg.norm(G, axis=1)

    return {
        "effective_rank": effective_rank,
        "spectral_decay_rate": spectral_decay_rate,
        "n_significant_components": n_significant,
        "top_eigenvalues": eigvals[:20].tolist(),
        "eigenvalue_sum": float(eigvals.sum()),
        "n_batches": len(G),
        "proj_dim": proj_dim if use_projection else d,
        "grad_norm_mean": float(grad_norms.mean()),
        "grad_norm_std": float(grad_norms.std()),
    }
