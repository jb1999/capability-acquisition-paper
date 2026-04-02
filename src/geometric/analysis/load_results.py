"""Load and aggregate results across checkpoints for analysis."""

import json
import numpy as np
from pathlib import Path
from geometric import PYTHIA_STEPS
from pathlib import Path
RESULTS_DIR = Path("results")


def load_all_results(model_size: str, phase: str) -> dict[int, dict]:
    """Load all results for a model size and phase.

    Returns:
        Dict mapping step -> results dict.
    """
    result_dir = RESULTS_DIR / f"pythia-{model_size}-deduped"
    results = {}

    for step in PYTHIA_STEPS:
        path = result_dir / f"step{step:06d}_{phase}.json"
        if path.exists():
            with open(path) as f:
                results[step] = json.load(f)

    return results


def extract_behavioral_timelines(
    results: dict[int, dict],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Extract behavioral accuracy time series from coarse-pass results.

    Returns:
        Tuple of (steps_array, dict of capability_name -> accuracy_array).
    """
    steps = sorted(results.keys())
    benchmarks = {}

    for step in steps:
        behavioral = results[step].get("behavioral", {})
        for bench_name, bench_result in behavioral.items():
            if bench_name.startswith("_"):
                continue
            if isinstance(bench_result, dict) and "accuracy" in bench_result:
                if bench_name not in benchmarks:
                    benchmarks[bench_name] = {}
                benchmarks[bench_name][step] = bench_result["accuracy"]

    # Convert to aligned arrays
    steps_arr = np.array(steps)
    timelines = {}
    for name, step_vals in benchmarks.items():
        values = np.array([step_vals.get(s, np.nan) for s in steps])
        timelines[name] = values

    return steps_arr, timelines


def extract_param_stats_timelines(
    results: dict[int, dict],
) -> tuple[np.ndarray, dict[int, dict]]:
    """Extract G5 parameter statistics from coarse-pass results.

    Returns:
        Tuple of (steps_array, dict of step -> param_stats).
    """
    steps = sorted(results.keys())
    stats = {}

    for step in steps:
        ps = results[step].get("param_stats")
        if ps is not None:
            stats[step] = ps

    return np.array(steps), stats


def extract_loss_barrier_timeline(
    results: dict[int, dict],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract G4 loss barrier heights from coarse-pass results.

    Returns:
        Tuple of (steps_array, barrier_heights_array).
    """
    steps = sorted(results.keys())
    valid_steps = []
    heights = []

    for step in steps:
        lb = results[step].get("loss_barrier", {})
        bh = lb.get("barrier_height")
        if bh is not None:
            valid_steps.append(step)
            heights.append(bh)

    return np.array(valid_steps), np.array(heights)


def extract_behavioral_logprobs(
    results: dict[int, dict],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Extract continuous behavioral metrics (mean logprobs) for mirage-resistant analysis.

    Returns:
        Tuple of (steps_array, dict of capability_name -> mean_logprob_array).
    """
    steps = sorted(results.keys())
    benchmarks = {}

    for step in steps:
        behavioral = results[step].get("behavioral", {})
        for bench_name, bench_result in behavioral.items():
            if bench_name.startswith("_"):
                continue
            if not isinstance(bench_result, dict):
                continue

            # Different benchmarks store logprob in different fields
            lp = (
                bench_result.get("mean_logprob")
                or bench_result.get("mean_logprob_diff")
                or bench_result.get("mean_margin")
            )
            if lp is not None:
                if bench_name not in benchmarks:
                    benchmarks[bench_name] = {}
                benchmarks[bench_name][step] = lp

    steps_arr = np.array(steps)
    timelines = {}
    for name, step_vals in benchmarks.items():
        values = np.array([step_vals.get(s, np.nan) for s in steps])
        timelines[name] = values

    return steps_arr, timelines


def extract_hessian_timelines(
    results: dict[int, dict],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Extract Hessian-related time series from medium-pass results.

    Returns:
        Tuple of (steps_array, dict of metric_name -> values_array).
    """
    steps = sorted(results.keys())
    metrics: dict[str, dict[int, float]] = {}

    for step in steps:
        # G1: Top-k eigenvalues from Lanczos
        htk = results[step].get("hessian_topk", {})
        if htk:
            for key in ["top_eigenvalue", "spectral_gap", "effective_rank", "sum_eigenvalues"]:
                if key in htk:
                    metrics.setdefault(key, {})[step] = htk[key]
            top5 = htk.get("top_5_eigenvalues", [])
            for i, v in enumerate(top5):
                metrics.setdefault(f"eigenvalue_{i+1}", {})[step] = v

        # G2: Hutchinson trace
        ht = results[step].get("hessian_trace", {})
        if ht:
            for key in ["trace", "trace_std", "trace_per_param"]:
                if key in ht:
                    metrics.setdefault(key, {})[step] = ht[key]

        # G3: Gradient covariance
        gc = results[step].get("grad_covariance", {})
        if gc:
            for key in ["effective_rank", "spectral_decay_rate", "n_significant_components"]:
                if key in gc:
                    metrics.setdefault(f"grad_cov_{key}", {})[step] = gc[key]
            top5 = gc.get("top_5_eigenvalues", [])
            if top5:
                metrics.setdefault("grad_cov_top_eigenvalue", {})[step] = top5[0]

    steps_arr = np.array(steps)
    timelines = {}
    for name, step_vals in metrics.items():
        values = np.array([step_vals.get(s, np.nan) for s in steps])
        timelines[name] = values

    return steps_arr, timelines


def load_hessian_eigenvalue_arrays(
    model_size: str, steps: list[int],
) -> tuple[list[int], list]:
    """Load full eigenvalue arrays from HDF5 for eigenspectrum heatmap.

    Returns:
        Tuple of (valid_steps, list of eigenvalue arrays).
    """
    from geometric.results_store import load_hdf5_arrays, hdf5_path
    valid_steps = []
    eigenvalue_arrays = []
    for step in steps:
        path = hdf5_path(model_size, step, "hessian_lanczos")
        if path.exists():
            arrays = load_hdf5_arrays(model_size, step, "hessian_lanczos")
            if "eigenvalues" in arrays:
                valid_steps.append(step)
                eigenvalue_arrays.append(arrays["eigenvalues"])
    return valid_steps, eigenvalue_arrays


def summarize_run(model_size: str, phase: str) -> dict:
    """Print a summary of completed results."""
    results = load_all_results(model_size, phase)
    n_total = len(PYTHIA_STEPS)
    n_completed = len(results)

    summary = {
        "model_size": model_size,
        "phase": phase,
        "n_completed": n_completed,
        "n_total": n_total,
        "completion_pct": round(100 * n_completed / n_total, 1),
        "steps_completed": sorted(results.keys()),
    }

    if n_completed > 0:
        # Check what measures are available
        first = next(iter(results.values()))
        summary["available_measures"] = [k for k in first.keys() if not k.startswith("_")]

    return summary
