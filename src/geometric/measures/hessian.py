"""G1: Top-k Hessian eigenvalues via stochastic Lanczos iteration.
G2: Hessian trace via Hutchinson estimator.

The Hessian H = ∇²L(θ) captures the curvature of the loss landscape.
We never form H explicitly — instead we use Hessian-vector products (HVPs)
computed via autodiff, which cost ~2x a forward+backward pass.

Lanczos vectors are stored in CPU RAM to avoid GPU OOM.
"""

import torch
import numpy as np
from typing import Optional
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Core: Hessian-vector product via autodiff
# ---------------------------------------------------------------------------

def hessian_vector_product(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    vector: list[torch.Tensor],
    device: str = "cuda",
) -> list[torch.Tensor]:
    """Compute H @ v where H is the Hessian of the loss w.r.t. model parameters.

    Uses two backward passes through autodiff. Cost: ~2x forward+backward.
    Memory: ~same as a training step (no Hessian materialized).

    Args:
        model: Language model (must have requires_grad params).
        batch: Dict with 'input_ids' (and optionally 'attention_mask').
        vector: List of tensors with same shapes as model parameters.
        device: Compute device.

    Returns:
        List of tensors (same shapes as vector) representing H @ v.
    """
    params = [p for p in model.parameters() if p.requires_grad]

    # Forward pass — must use math attention backend for double backward
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch.get("attention_mask", torch.ones_like(input_ids)).to(device)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
    loss = outputs.loss

    # First backward: get gradients (retain graph for second backward)
    grads = torch.autograd.grad(loss, params, create_graph=True)

    # Dot product: grad · vector
    grad_dot_v = sum(
        (g * v.to(g.device)).sum()
        for g, v in zip(grads, vector)
    )

    # Second backward: H @ v = ∇(grad · v)
    hvp = torch.autograd.grad(grad_dot_v, params)

    return [h.detach() for h in hvp]


def hvp_micro_batched(
    model: torch.nn.Module,
    dataloader: DataLoader,
    vector: list[torch.Tensor],
    device: str = "cuda",
    max_batches: int = 4,
) -> list[torch.Tensor]:
    """Compute HVP averaged over multiple micro-batches for less noise."""
    total_hvp = None
    n = 0

    for batch in dataloader:
        if n >= max_batches:
            break

        hvp = hessian_vector_product(model, batch, vector, device)

        if total_hvp is None:
            total_hvp = [h.clone() for h in hvp]
        else:
            for t, h in zip(total_hvp, hvp):
                t.add_(h)
        n += 1

        # Free computation graph memory
        del hvp
        torch.cuda.empty_cache()

    return [t / n for t in total_hvp]


# ---------------------------------------------------------------------------
# CPU-backed Lanczos vector storage
# ---------------------------------------------------------------------------

class LanczosVectorStore:
    """Store Lanczos vectors in CPU RAM, move to GPU only when needed.

    For Pythia-410M with k=50: 50 * 302M * 4 bytes = ~60 GB in FP32,
    or ~30 GB in FP16. Fits in CPU RAM on all our servers.
    """

    def __init__(self, param_shapes: list[torch.Size], dtype=torch.float32):
        self.param_shapes = param_shapes
        self.dtype = dtype
        self.vectors: list[list[torch.Tensor]] = []  # list of param-shaped tensor lists

    def store(self, vector: list[torch.Tensor]):
        """Store a Lanczos vector to CPU."""
        cpu_vec = [v.detach().cpu().to(self.dtype) for v in vector]
        self.vectors.append(cpu_vec)

    def load(self, idx: int, device: str = "cuda") -> list[torch.Tensor]:
        """Load a Lanczos vector back to GPU."""
        return [v.to(device) for v in self.vectors[idx]]

    def __len__(self):
        return len(self.vectors)


# ---------------------------------------------------------------------------
# G1: Stochastic Lanczos iteration
# ---------------------------------------------------------------------------

def _param_dot(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    """Inner product of two parameter-shaped vector lists."""
    return sum((ai * bi.to(ai.device)).sum().item() for ai, bi in zip(a, b))


def _param_norm(v: list[torch.Tensor]) -> float:
    """L2 norm of a parameter-shaped vector list."""
    return np.sqrt(sum((vi ** 2).sum().item() for vi in v))


def _param_scale(v: list[torch.Tensor], s: float) -> list[torch.Tensor]:
    """Scale a parameter-shaped vector list."""
    return [vi * s for vi in v]


def _param_axpy(
    a: float, x: list[torch.Tensor], y: list[torch.Tensor]
) -> list[torch.Tensor]:
    """Compute y + a*x (AXPY) for parameter-shaped vector lists."""
    return [yi + a * xi.to(yi.device) for yi, xi in zip(y, x)]


def stochastic_lanczos(
    model: torch.nn.Module,
    dataloader: DataLoader,
    k: int = 50,
    device: str = "cuda",
    max_hvp_batches: int = 4,
    store_vectors: bool = False,
) -> dict:
    """Estimate top-k Hessian eigenvalues via Lanczos iteration.

    Args:
        model: Language model with requires_grad parameters.
        dataloader: Validation data for HVP computation.
        k: Number of Lanczos iterations (= number of eigenvalues to estimate).
        device: GPU device.
        max_hvp_batches: Micro-batches to average per HVP.
        store_vectors: If True, also return Lanczos vectors (for eigenvector analysis).

    Returns:
        Dict with 'eigenvalues' (descending), 'tridiag_alpha', 'tridiag_beta',
        and optionally 'vectors' (LanczosVectorStore).
    """
    params = [p for p in model.parameters() if p.requires_grad]
    param_shapes = [p.shape for p in params]

    vec_store = LanczosVectorStore(param_shapes)

    # Random starting vector (normalized)
    v = [torch.randn_like(p, device=device) for p in params]
    norm = _param_norm(v)
    v = _param_scale(v, 1.0 / norm)

    alphas = []  # Diagonal of tridiagonal matrix
    betas = [0.0]  # Off-diagonal (β_0 = 0)

    vec_store.store(v)

    for j in range(k):
        # w = H @ v_j
        w = hvp_micro_batched(model, dataloader, v, device, max_hvp_batches)

        # α_j = v_j^T @ w
        alpha = _param_dot(v, w)
        alphas.append(alpha)

        # w = w - α_j * v_j
        w = _param_axpy(-alpha, v, w)

        # w = w - β_j * v_{j-1}
        if j > 0:
            v_prev = vec_store.load(j - 1, device)
            w = _param_axpy(-betas[j], v_prev, w)
            del v_prev
            torch.cuda.empty_cache()

        # Full reorthogonalization (critical for numerical stability)
        for i in range(j + 1):
            v_i = vec_store.load(i, device)
            coeff = _param_dot(w, v_i)
            w = _param_axpy(-coeff, v_i, w)
            del v_i
            torch.cuda.empty_cache()

        # β_{j+1} = ||w||
        beta = _param_norm(w)
        betas.append(beta)

        if beta < 1e-10:
            print(f"  Lanczos converged at iteration {j+1} (β = {beta:.2e})")
            break

        # v_{j+1} = w / β
        v = _param_scale(w, 1.0 / beta)
        vec_store.store(v)

        del w
        torch.cuda.empty_cache()

    # Build and eigendecompose tridiagonal matrix
    m = len(alphas)
    T = np.zeros((m, m))
    for i in range(m):
        T[i, i] = alphas[i]
        if i > 0:
            T[i, i - 1] = betas[i]
            T[i - 1, i] = betas[i]

    eigenvalues, eigvecs_T = np.linalg.eigh(T)
    # Sort descending
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]

    result = {
        "eigenvalues": eigenvalues,
        "tridiag_alpha": np.array(alphas),
        "tridiag_beta": np.array(betas[1:]),  # drop leading 0
        "n_iterations": m,
    }

    # Derived metrics
    if len(eigenvalues) > 0:
        result["lambda_max"] = float(eigenvalues[0])
        if len(eigenvalues) >= 50:
            result["spectral_ratio_50"] = float(eigenvalues[0] / max(abs(eigenvalues[49]), 1e-10))
        # Spectral gaps
        result["spectral_gaps"] = np.diff(eigenvalues).tolist()

    if store_vectors:
        result["_vector_store"] = vec_store

    return result


# ---------------------------------------------------------------------------
# G2: Hutchinson trace estimator
# ---------------------------------------------------------------------------

def hutchinson_trace(
    model: torch.nn.Module,
    dataloader: DataLoader,
    n_samples: int = 100,
    device: str = "cuda",
    max_hvp_batches: int = 4,
) -> dict:
    """Estimate tr(H) = Σλ_i via Hutchinson's stochastic trace estimator.

    For random vectors z ~ Rademacher(±1): E[z^T H z] = tr(H).

    Args:
        model: Language model.
        dataloader: Validation data.
        n_samples: Number of random probe vectors.
        device: GPU device.
        max_hvp_batches: Micro-batches per HVP.

    Returns:
        Dict with trace estimate and confidence interval.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    estimates = []

    for i in range(n_samples):
        # Rademacher random vector: each entry ±1 with equal probability
        z = [torch.randint(0, 2, p.shape, device=device, dtype=p.dtype) * 2 - 1
             for p in params]

        # z^T H z
        hz = hvp_micro_batched(model, dataloader, z, device, max_hvp_batches)
        zhz = _param_dot(z, hz)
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
        "estimates": estimates.tolist(),
    }
