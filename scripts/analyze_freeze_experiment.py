#!/usr/bin/env python3
"""Analyze freeze experiment results: compare emergence timing between
baseline and freeze conditions.

Tests whether top-down collapse is causal for emergence by comparing:
  - Baseline (no freeze) vs freeze-output (blocks[L-1] frozen 0-1000)
  - Baseline vs freeze-input (blocks[0] frozen 0-1000) — control

Usage:
    uv run python scripts/analyze_freeze_experiment.py
"""

import json
import numpy as np
from pathlib import Path

RESULTS_DIR = Path("algo_experiment/results")
TASKS = ["COPY", "REV", "CMP", "PAR", "ADD", "MOD", "SORT", "MUL"]
LEVELS = ["L1", "L2", "L3"]
HARD_TASKS = ["ADD", "MOD", "MUL"]
EMERGENCE_THRESHOLD = 0.5


def load_eval_data(run_name: str) -> dict[int, dict]:
    """Load eval results for a run."""
    data = {}
    run_dir = RESULTS_DIR / run_name
    if not run_dir.exists():
        return data
    for f in sorted(run_dir.glob("step_??????.json")):
        step = int(f.stem.split("_")[1])
        with open(f) as fh:
            d = json.load(fh)
        evals = {}
        for task_key, task_data in d.get("eval", {}).items():
            if isinstance(task_data, dict) and "accuracy" in task_data:
                evals[task_key] = task_data["accuracy"]
        data[step] = evals
    return data


def load_taskgeo_data(run_name: str) -> dict[int, dict]:
    """Load taskgeo results for a run. Falls back to _leace.json if needed."""
    data = {}
    run_dir = RESULTS_DIR / run_name
    if not run_dir.exists():
        return data
    for f in sorted(run_dir.glob("step_*_taskgeo.json")):
        step = int(f.stem.split("_")[1])
        with open(f) as fh:
            data[step] = json.load(fh)
    if not data:
        for f in sorted(run_dir.glob("step_*_leace.json")):
            with open(f) as fh:
                raw = json.load(fh)
            tg = raw.get("taskgeo_recomputed", {})
            if tg:
                data[raw["step"]] = {"step": raw["step"], "repr_geometry": tg}
    return data


def find_emergence_step(eval_data, task_level, threshold=EMERGENCE_THRESHOLD, sustained=3):
    """Find first step where accuracy >= threshold for >= sustained consecutive checkpoints."""
    steps = sorted(eval_data.keys())
    count = 0
    first_step = None
    for step in steps:
        acc = eval_data[step].get(task_level, 0.0)
        if acc >= threshold:
            if count == 0:
                first_step = step
            count += 1
            if count >= sustained:
                return first_step
        else:
            count = 0
            first_step = None
    return None


def compare_runs(baseline_name: str, freeze_name: str, model_label: str):
    """Compare emergence timing between baseline and freeze condition."""
    baseline_eval = load_eval_data(baseline_name)
    freeze_eval = load_eval_data(freeze_name)

    if not baseline_eval:
        print(f"  WARNING: No eval data for baseline '{baseline_name}'")
        return
    if not freeze_eval:
        print(f"  WARNING: No eval data for freeze '{freeze_name}'")
        return

    print(f"\n{'Task':<10} {'Baseline':>10} {'Freeze':>10} {'Delay':>10} {'Ratio':>10}")
    print("-" * 52)

    delays = []
    for task in TASKS:
        for level in LEVELS:
            key = f"{task}_{level}"
            base_step = find_emergence_step(baseline_eval, key)
            freeze_step = find_emergence_step(freeze_eval, key)

            if base_step is not None and freeze_step is not None:
                delay = freeze_step - base_step
                ratio = freeze_step / base_step if base_step > 0 else float('inf')
                delays.append((task, level, delay, ratio))
                if level == "L3":  # Only print L3 for brevity
                    print(f"{key:<10} {base_step:>10} {freeze_step:>10} "
                          f"{delay:>+10} {ratio:>10.2f}x")
            elif level == "L3":
                base_str = str(base_step) if base_step else "never"
                freeze_str = str(freeze_step) if freeze_step else "never"
                print(f"{key:<10} {base_str:>10} {freeze_str:>10} {'N/A':>10} {'N/A':>10}")

    # Summary stats
    if delays:
        hard_delays = [(t, l, d, r) for t, l, d, r in delays if t in HARD_TASKS]
        easy_delays = [(t, l, d, r) for t, l, d, r in delays if t not in HARD_TASKS]

        print(f"\n  All tasks: mean delay = {np.mean([d for _, _, d, _ in delays]):+.0f} steps, "
              f"mean ratio = {np.mean([r for _, _, _, r in delays]):.2f}x")
        if hard_delays:
            print(f"  Hard tasks: mean delay = {np.mean([d for _, _, d, _ in hard_delays]):+.0f} steps, "
                  f"mean ratio = {np.mean([r for _, _, _, r in hard_delays]):.2f}x")
        if easy_delays:
            print(f"  Easy tasks: mean delay = {np.mean([d for _, _, d, _ in easy_delays]):+.0f} steps, "
                  f"mean ratio = {np.mean([r for _, _, _, r in easy_delays]):.2f}x")

    return delays


def compare_rankme(baseline_name: str, freeze_name: str, task: str = "MOD"):
    """Compare RankMe trajectories between baseline and freeze."""
    baseline_geo = load_taskgeo_data(baseline_name)
    freeze_geo = load_taskgeo_data(freeze_name)

    if not baseline_geo or not freeze_geo:
        print(f"  (No taskgeo data for RankMe comparison)")
        return

    print(f"\n  RankMe trajectory for {task}:")
    print(f"  {'Step':>8} {'Baseline':>10} {'Freeze':>10} {'Diff':>10}")
    print("  " + "-" * 40)

    common_steps = sorted(set(baseline_geo.keys()) & set(freeze_geo.keys()))
    # Show first 15 steps in the collapse/recovery window
    display_steps = [s for s in common_steps if s <= 5000][:15]

    for step in display_steps:
        b_val = baseline_geo[step].get("repr_geometry", {}).get(task, {}).get("rankme", np.nan)
        f_val = freeze_geo[step].get("repr_geometry", {}).get(task, {}).get("rankme", np.nan)
        diff = f_val - b_val if np.isfinite(b_val) and np.isfinite(f_val) else np.nan
        diff_str = f"{diff:+.2f}" if np.isfinite(diff) else "N/A"
        print(f"  {step:>8} {b_val:>10.2f} {f_val:>10.2f} {diff_str:>10}")


def main():
    print("=" * 70)
    print("FREEZE EXPERIMENT ANALYSIS")
    print("=" * 70)
    print("\nHypothesis: If top-down collapse is causal for emergence,")
    print("freezing the output layer during collapse should delay emergence.")
    print("Freezing the input layer (control) should have minimal effect.\n")

    # Discover available runs
    available = []
    for d in sorted(RESULTS_DIR.iterdir()):
        if d.is_dir() and "freeze" in d.name:
            n_evals = len(list(d.glob("step_??????.json")))
            n_geo = len(list(d.glob("step_*_taskgeo.json")))
            print(f"  Found: {d.name} ({n_evals} evals, {n_geo} taskgeo)")
            available.append(d.name)

    if not available:
        print("\n  No freeze experiment results found yet.")
        print("  Run training first with scripts/algo_train_freeze.py")
        return

    # Compare each freeze condition against its baseline
    experiments = {
        "nano": {
            "baseline": "nano",
            "conditions": [
                ("nano_freeze_L1", "Freeze output (block 1)"),
                ("nano_freeze_L0", "Freeze input (block 0) — control"),
            ],
        },
        "small": {
            "baseline": "small",
            "conditions": [
                ("small_freeze_L5", "Freeze output (block 5)"),
                ("small_freeze_L0", "Freeze input (block 0) — control"),
                ("small_freeze_L4L5", "Freeze last 2 (blocks 4,5)"),
            ],
        },
    }

    for size, config in experiments.items():
        baseline = config["baseline"]
        for run_name, description in config["conditions"]:
            if run_name not in available:
                continue

            print(f"\n{'=' * 70}")
            print(f"{description}: {run_name} vs {baseline}")
            print(f"{'=' * 70}")

            delays = compare_runs(baseline, run_name, size)

            # RankMe comparison for hard tasks
            for task in ["MOD", "ADD", "MUL"]:
                compare_rankme(baseline, run_name, task)

    # Grand summary
    print(f"\n{'=' * 70}")
    print("INTERPRETATION")
    print(f"{'=' * 70}")
    print("\nIf output-commitment-first hypothesis is correct:")
    print("  - freeze-output: HARD task emergence delayed (output can't collapse)")
    print("  - freeze-input: minimal effect (input collapse not bottleneck)")
    print("\nIf hypothesis is wrong:")
    print("  - freeze-output: no delay → collapse is correlated, not causal")


if __name__ == "__main__":
    main()
