"""Plotting utilities for generating paper figures.

All figures save to FIGURES_DIR and return the matplotlib figure object.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for servers
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

from geometric import FIGURES_DIR


# --- Style setup ---
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
COLORS = sns.color_palette("Set2", 8)

CAPABILITY_COLORS = {
    "syntactic": COLORS[0],
    "semantic": COLORS[1],
    "arithmetic": COLORS[2],
    "icl": COLORS[3],
    "factual": COLORS[4],
    "logical": COLORS[5],
}

MEASURE_COLORS = {
    "lambda_max": COLORS[0],
    "trace": COLORS[1],
    "effective_rank": COLORS[2],
    "barrier_height": COLORS[3],
    "frobenius_norm": COLORS[4],
    "spectral_norm": COLORS[5],
}


def _save(fig, name: str, dpi: int = 300):
    """Save figure to FIGURES_DIR."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    path_pdf = FIGURES_DIR / f"{name}.pdf"
    fig.savefig(path_pdf, bbox_inches="tight")
    print(f"  Saved: {path}")
    return path


# --- Figure 1: Grand Timeline ---

def plot_grand_timeline(
    steps: np.ndarray,
    behavioral: dict[str, np.ndarray],
    geometric: dict[str, np.ndarray],
    transitions: list[dict] | None = None,
    model_label: str = "Pythia-410M",
    save_name: str = "fig1_grand_timeline",
) -> plt.Figure:
    """The hero figure: behavioral metrics + geometric measures aligned on training steps.

    Args:
        steps: Training step array.
        behavioral: Dict mapping capability name -> accuracy/logprob array.
        geometric: Dict mapping measure name -> values array.
        transitions: Optional list of detected geometric transitions.
        model_label: Label for figure title.
        save_name: Filename for saving.
    """
    n_behav = len(behavioral)
    n_geo = len(geometric)
    n_rows = n_behav + n_geo

    fig, axes = plt.subplots(n_rows, 1, figsize=(14, 2.5 * n_rows), sharex=True)

    # Behavioral panels (top)
    for i, (name, values) in enumerate(sorted(behavioral.items())):
        ax = axes[i]
        color = CAPABILITY_COLORS.get(name, "gray")
        ax.plot(steps, values, color=color, linewidth=1.5, label=name)
        ax.set_ylabel(name.capitalize(), fontsize=10)
        ax.tick_params(labelsize=8)

        # Add transition bands
        if transitions:
            for t in transitions:
                ax.axvline(t["x"], color="red", alpha=0.3, linestyle="--", linewidth=0.8)

    # Geometric panels (bottom)
    for i, (name, values) in enumerate(sorted(geometric.items())):
        ax = axes[n_behav + i]
        color = MEASURE_COLORS.get(name, "gray")
        ax.plot(steps, values, color=color, linewidth=1.5, label=name)
        ax.set_ylabel(name.replace("_", " ").title(), fontsize=10)
        ax.tick_params(labelsize=8)

        if transitions:
            for t in transitions:
                ax.axvline(t["x"], color="red", alpha=0.3, linestyle="--", linewidth=0.8)

    axes[-1].set_xlabel("Training Step", fontsize=11)
    fig.suptitle(f"Behavioral & Geometric Trajectories — {model_label}", fontsize=13, y=1.01)
    fig.tight_layout()

    _save(fig, save_name)
    return fig


# --- Figure 2: Hessian Eigenspectrum Evolution ---

def plot_eigenspectrum_evolution(
    steps: np.ndarray,
    eigenvalues: np.ndarray,
    model_label: str = "Pythia-410M",
    save_name: str = "fig2_eigenspectrum",
) -> plt.Figure:
    """Heatmap of Hessian eigenspectrum density vs. training step.

    Args:
        steps: Training steps (subset used for Hessian computation).
        eigenvalues: Array of shape (n_checkpoints, k) with eigenvalues per checkpoint.
        model_label: Title label.
    """
    fig, ax = plt.subplots(figsize=(14, 6))

    # Log-scale eigenvalues for better visualization
    log_eigs = np.log10(np.maximum(eigenvalues, 1e-10))

    im = ax.imshow(
        log_eigs.T,
        aspect="auto",
        origin="lower",
        cmap="viridis",
        extent=[steps[0], steps[-1], 0.5, eigenvalues.shape[1] + 0.5],
    )
    ax.set_xlabel("Training Step", fontsize=11)
    ax.set_ylabel("Eigenvalue Rank", fontsize=11)
    ax.set_title(f"Hessian Eigenspectrum Evolution — {model_label}", fontsize=13)

    cbar = fig.colorbar(im, ax=ax, label="log₁₀(eigenvalue)")
    fig.tight_layout()

    _save(fig, save_name)
    return fig


# --- Figure 3: Loss Barrier Landscape ---

def plot_loss_barriers(
    steps: np.ndarray,
    barrier_heights: np.ndarray,
    capability_emergence_steps: dict[str, float] | None = None,
    model_label: str = "Pythia-410M",
    save_name: str = "fig3_loss_barriers",
) -> plt.Figure:
    """Loss barrier heights between consecutive checkpoints over training.

    Args:
        steps: Training steps (for the "destination" checkpoint of each pair).
        barrier_heights: Barrier height at each step.
        capability_emergence_steps: Dict mapping capability name -> emergence step.
    """
    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(steps, barrier_heights, color=COLORS[3], linewidth=1.2, alpha=0.8)
    ax.fill_between(steps, 0, barrier_heights, color=COLORS[3], alpha=0.2)

    if capability_emergence_steps:
        for name, step in capability_emergence_steps.items():
            color = CAPABILITY_COLORS.get(name, "gray")
            ax.axvline(step, color=color, linestyle="--", linewidth=1.5,
                       label=f"{name} emergence", alpha=0.7)

    ax.set_xlabel("Training Step", fontsize=11)
    ax.set_ylabel("Loss Barrier Height", fontsize=11)
    ax.set_title(f"Loss Barriers Between Consecutive Checkpoints — {model_label}", fontsize=13)
    if capability_emergence_steps:
        ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()

    _save(fig, save_name)
    return fig


# --- Figure 4: Capability Fingerprints ---

def plot_fingerprint_radar(
    fingerprints: dict[str, np.ndarray],
    measure_names: list[str],
    save_name: str = "fig4_fingerprints_radar",
) -> plt.Figure:
    """Radar chart of geometric fingerprints per capability.

    Args:
        fingerprints: Dict mapping capability name -> feature vector.
        measure_names: Names of each dimension in the feature vector.
    """
    n_measures = len(measure_names)
    angles = np.linspace(0, 2 * np.pi, n_measures, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for name, values in fingerprints.items():
        vals = values.tolist() + [values[0]]  # close polygon
        color = CAPABILITY_COLORS.get(name, "gray")
        ax.plot(angles, vals, linewidth=2, label=name, color=color)
        ax.fill(angles, vals, alpha=0.1, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(measure_names, fontsize=9)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=10)
    ax.set_title("Capability-Specific Geometric Fingerprints", fontsize=13, pad=20)

    _save(fig, save_name)
    return fig


# --- Figure 5: Scale Comparison ---

def plot_scale_comparison(
    model_data: dict[str, dict],
    measure_name: str = "lambda_max",
    save_name: str = "fig5_scale_comparison",
) -> plt.Figure:
    """Side-by-side timelines for different model sizes.

    Args:
        model_data: Dict mapping model size label -> {'steps': array, 'values': array}.
        measure_name: Which geometric measure to plot.
    """
    n_models = len(model_data)
    fig, axes = plt.subplots(n_models, 1, figsize=(14, 3 * n_models), sharex=False)
    if n_models == 1:
        axes = [axes]

    for i, (model_label, data) in enumerate(sorted(model_data.items())):
        ax = axes[i]
        # Normalize x-axis to [0, 1] training progress for alignment
        steps = data["steps"]
        progress = (steps - steps.min()) / (steps.max() - steps.min())
        ax.plot(progress, data["values"], linewidth=1.5, color=COLORS[i % len(COLORS)])
        ax.set_ylabel(f"{model_label}\n{measure_name}", fontsize=10)
        ax.tick_params(labelsize=8)

    axes[-1].set_xlabel("Training Progress (normalized)", fontsize=11)
    fig.suptitle(f"Scale Comparison: {measure_name}", fontsize=13, y=1.01)
    fig.tight_layout()

    _save(fig, save_name)
    return fig


# --- Quick diagnostic plots ---

def plot_behavioral_timelines(
    steps: np.ndarray,
    results_by_step: dict[int, dict],
    model_label: str = "Pythia-160M",
    save_name: str = "behavioral_timelines",
) -> plt.Figure:
    """Quick plot of all behavioral metrics across training.

    Args:
        steps: Training steps.
        results_by_step: Dict mapping step -> behavioral results dict.
    """
    # Collect all benchmark names from first result
    first = next(iter(results_by_step.values()))
    benchmark_names = [k for k in first if not k.startswith("_")]

    fig, axes = plt.subplots(len(benchmark_names), 1,
                             figsize=(14, 2.5 * len(benchmark_names)), sharex=True)
    if len(benchmark_names) == 1:
        axes = [axes]

    for ax, name in zip(axes, sorted(benchmark_names)):
        accuracies = []
        valid_steps = []
        for step in steps:
            if step in results_by_step and name in results_by_step[step]:
                acc = results_by_step[step][name].get("accuracy")
                if acc is not None:
                    accuracies.append(acc)
                    valid_steps.append(step)

        if valid_steps:
            color = CAPABILITY_COLORS.get(name, "gray")
            ax.plot(valid_steps, accuracies, marker=".", markersize=3,
                    linewidth=1, color=color, label=name)
            ax.set_ylabel(f"{name}\naccuracy", fontsize=9)
            ax.tick_params(labelsize=8)

    axes[-1].set_xlabel("Training Step", fontsize=11)
    fig.suptitle(f"Behavioral Metrics — {model_label}", fontsize=13, y=1.01)
    fig.tight_layout()

    _save(fig, save_name)
    return fig


def plot_param_stats_timelines(
    steps: np.ndarray,
    stats_by_step: dict[int, dict],
    model_label: str = "Pythia-160M",
    save_name: str = "param_stats_timelines",
) -> plt.Figure:
    """Quick plot of G5 parameter statistics across training."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)

    # Collect global norm trajectory
    norms = []
    valid_steps = []
    for step in steps:
        if step in stats_by_step:
            g = stats_by_step[step].get("_global", {})
            if "total_norm" in g:
                norms.append(g["total_norm"])
                valid_steps.append(step)

    if valid_steps:
        axes[0].plot(valid_steps, norms, linewidth=1.2, color=COLORS[0])
        axes[0].set_ylabel("Total Param Norm", fontsize=10)

    # Per-layer norms (heatmap-style)
    layer_keys = sorted(
        [k for k in next(iter(stats_by_step.values())) if k.startswith("layer_")],
        key=lambda x: int(x.split("_")[1]),
    ) if stats_by_step else []

    if layer_keys:
        norm_matrix = []
        for step in valid_steps:
            row = []
            for lk in layer_keys:
                row.append(stats_by_step[step].get(lk, {}).get("frobenius_norm", 0))
            norm_matrix.append(row)

        norm_matrix = np.array(norm_matrix)
        if norm_matrix.size > 0:
            im = axes[1].imshow(
                norm_matrix.T, aspect="auto", cmap="viridis",
                extent=[valid_steps[0], valid_steps[-1], 0.5, len(layer_keys) + 0.5],
            )
            axes[1].set_ylabel("Layer", fontsize=10)
            fig.colorbar(im, ax=axes[1], label="Frobenius Norm")

    # Relative change trajectory
    rel_changes = []
    rc_steps = []
    for step in valid_steps:
        g = stats_by_step[step].get("_global", {})
        # Use average layer relative change
        layer_rcs = []
        for lk in layer_keys:
            rc = stats_by_step[step].get(lk, {}).get("relative_change")
            if rc is not None and rc != float("inf"):
                layer_rcs.append(rc)
        if layer_rcs:
            rel_changes.append(np.mean(layer_rcs))
            rc_steps.append(step)

    if rc_steps:
        axes[2].plot(rc_steps, rel_changes, linewidth=1.2, color=COLORS[2])
        axes[2].set_ylabel("Mean Relative Change", fontsize=10)

    axes[-1].set_xlabel("Training Step", fontsize=11)
    fig.suptitle(f"Parameter Statistics (G5) — {model_label}", fontsize=13, y=1.01)
    fig.tight_layout()

    _save(fig, save_name)
    return fig
