"""G5: Per-layer parameter trajectory statistics.

Tracks summary statistics of each layer's parameters across training.
This is the cheapest geometric measure (~2-3 min per checkpoint, bottleneck is loading).

Metrics per layer:
- Frobenius norm ||W||_F
- Spectral norm σ_max(W)  (largest singular value)
- Effective rank (entropy-based)
- Relative change from previous checkpoint: ||W(t) - W(t-1)||_F / ||W(t-1)||_F
- Cosine similarity between current and previous checkpoint parameters
"""

import torch
import numpy as np
from typing import Optional

from geometric.model_utils import named_layer_params


def compute_param_stats(
    model: torch.nn.Module,
    prev_model: Optional[torch.nn.Module] = None,
) -> dict:
    """Compute per-layer parameter statistics.

    Args:
        model: Current checkpoint model.
        prev_model: Previous checkpoint model (for relative change / cosine sim).
                    If None, relative metrics are omitted.

    Returns:
        Dict with per-layer statistics.
    """
    layers = named_layer_params(model)
    prev_layers = named_layer_params(prev_model) if prev_model is not None else None

    results = {}

    for layer_key, params in layers.items():
        layer_stats = {}

        # Concatenate all parameter tensors in this layer into one flat vector
        flat = torch.cat([p.detach().float().flatten() for _, p in params])

        # Frobenius norm (= L2 norm of flattened params)
        layer_stats["frobenius_norm"] = flat.norm().item()

        # Per-matrix spectral norms (largest singular value)
        spectral_norms = []
        effective_ranks = []
        for name, p in params:
            if p.dim() >= 2:
                # Reshape to 2D for SVD
                mat = p.detach().float().reshape(p.shape[0], -1)
                # Use a few singular values for spectral norm + effective rank
                k = min(64, min(mat.shape))
                try:
                    S = torch.linalg.svdvals(mat)[:k]
                    spectral_norms.append(S[0].item())
                    # Effective rank via entropy of normalized singular values
                    S_norm = S / S.sum()
                    S_norm = S_norm[S_norm > 1e-10]  # avoid log(0)
                    entropy = -(S_norm * S_norm.log()).sum().item()
                    effective_ranks.append(np.exp(entropy))
                except Exception:
                    pass

        if spectral_norms:
            layer_stats["spectral_norm_max"] = max(spectral_norms)
            layer_stats["spectral_norm_mean"] = float(np.mean(spectral_norms))
        if effective_ranks:
            layer_stats["effective_rank_mean"] = float(np.mean(effective_ranks))

        # Relative change and cosine similarity vs previous checkpoint
        if prev_layers is not None and layer_key in prev_layers:
            prev_flat = torch.cat(
                [p.detach().float().flatten() for _, p in prev_layers[layer_key]]
            )
            diff_norm = (flat - prev_flat).norm().item()
            prev_norm = prev_flat.norm().item()

            if prev_norm > 1e-10:
                layer_stats["relative_change"] = diff_norm / prev_norm
            else:
                layer_stats["relative_change"] = float("inf")

            # Cosine similarity
            cos_sim = torch.nn.functional.cosine_similarity(
                flat.unsqueeze(0), prev_flat.unsqueeze(0)
            ).item()
            layer_stats["cosine_similarity"] = cos_sim

        results[layer_key] = layer_stats

    # Global summary stats
    all_params = torch.cat(
        [p.detach().float().flatten() for p in model.parameters()]
    )
    results["_global"] = {
        "total_norm": all_params.norm().item(),
        "param_count": all_params.numel(),
        "mean": all_params.mean().item(),
        "std": all_params.std().item(),
    }

    return results
