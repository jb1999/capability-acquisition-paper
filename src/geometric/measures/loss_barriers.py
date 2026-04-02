"""G4: Loss barriers between consecutive checkpoints.

For consecutive checkpoints θ_t and θ_{t+1}, evaluate loss along the linear
interpolation path: L(α·θ_t + (1-α)·θ_{t+1}) for α ∈ [0, 1].

A high barrier means the model crossed a loss landscape ridge between checkpoints,
indicating qualitative landscape reorganization.
"""

import torch
import numpy as np
from typing import Optional
from torch.utils.data import DataLoader


def interpolate_state_dicts(
    sd1: dict[str, torch.Tensor],
    sd2: dict[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    """Linearly interpolate between two state dicts: α·sd1 + (1-α)·sd2."""
    result = {}
    for key in sd1:
        if sd1[key].dtype.is_floating_point:
            result[key] = alpha * sd1[key] + (1 - alpha) * sd2[key]
        else:
            result[key] = sd1[key]  # non-float params (e.g., buffer indices)
    return result


@torch.no_grad()
def evaluate_loss(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: str = "cuda",
    max_batches: int = 50,
) -> float:
    """Evaluate average cross-entropy loss on a dataloader."""
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for batch in dataloader:
        if n_batches >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch.get("attention_mask", torch.ones_like(input_ids)).to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
        total_loss += outputs.loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def compute_loss_barrier(
    model: torch.nn.Module,
    sd_current: dict[str, torch.Tensor],
    sd_previous: dict[str, torch.Tensor],
    dataloader: DataLoader,
    device: str = "cuda",
    n_alphas: int = 11,
    max_batches: int = 50,
) -> dict:
    """Compute loss barrier between two consecutive checkpoints.

    Args:
        model: Model instance (will be modified in-place with interpolated weights).
        sd_current: State dict for checkpoint t.
        sd_previous: State dict for checkpoint t-1.
        dataloader: Validation dataloader.
        device: Device to evaluate on.
        n_alphas: Number of interpolation points (including endpoints).
        max_batches: Max batches for loss evaluation at each alpha.

    Returns:
        Dict with barrier metrics.
    """
    alphas = np.linspace(0.0, 1.0, n_alphas)
    losses = []

    for alpha in alphas:
        interp_sd = interpolate_state_dicts(sd_previous, sd_current, alpha)
        model.load_state_dict(interp_sd)
        model.to(device)
        loss = evaluate_loss(model, dataloader, device, max_batches)
        losses.append(loss)

    losses = np.array(losses)
    loss_prev = losses[0]  # α=0 → sd_previous
    loss_curr = losses[-1]  # α=1 → sd_current
    endpoint_max = max(loss_prev, loss_curr)

    # Barrier height: max loss along path minus the higher endpoint
    barrier_height = float(losses.max() - endpoint_max)

    # Barrier position: α where max loss occurs
    barrier_alpha = float(alphas[losses.argmax()])

    # Barrier width: fraction of interior α values where loss exceeds both endpoints
    interior = losses[1:-1]
    width = float((interior > endpoint_max).mean()) if len(interior) > 0 else 0.0

    # Monotonicity: is the path monotonically decreasing (no barrier)?
    diffs = np.diff(losses)
    is_monotonic = bool(np.all(diffs <= 0) or np.all(diffs >= 0))

    return {
        "alphas": alphas.tolist(),
        "losses": losses.tolist(),
        "loss_prev": float(loss_prev),
        "loss_curr": float(loss_curr),
        "barrier_height": barrier_height,
        "barrier_alpha": barrier_alpha,
        "barrier_width": width,
        "is_monotonic": is_monotonic,
    }
