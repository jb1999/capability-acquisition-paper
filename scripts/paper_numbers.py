#!/usr/bin/env python3
"""Canonical source for every inline statistic in the paper.

Run this script. Update the paper to match. No other source of truth.

Usage:
    uv run python scripts/paper_numbers.py
    uv run python scripts/paper_numbers.py --section collapse
    uv run python scripts/paper_numbers.py --section all
"""

from __future__ import annotations
import argparse
import json
import glob
import os
from pathlib import Path
from collections import defaultdict

import numpy as np

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Default to fresh (regression rerun) — the canonical source for all paper numbers.
# Use --reference to compare against the original pre-regression data.
ALGO_RESULTS_REF = PROJECT_ROOT / "reference" / "algo"
ALGO_RESULTS_FRESH = PROJECT_ROOT / "algo_experiment" / "results"
ALGO_RESULTS = ALGO_RESULTS_FRESH  # overridden by --reference flag
PYTHIA_RESULTS = PROJECT_ROOT / "results"

SIZES = ["nano", "micro", "small", "medium", "large", "xlarge"]
SIZE_PARAMS = {
    "nano": "405K", "micro": "1.8M", "small": "7.4M",
    "medium": "25.2M", "large": "85M", "xlarge": "151M",
}
TASKS = ["COPY", "REV", "CMP", "PAR", "ADD", "MOD", "SORT", "MUL"]
LEVELS = [1, 2, 3]
EASY_TASKS = ["COPY", "REV", "CMP", "PAR", "SORT"]
HARD_TASKS = ["ADD", "MOD", "MUL"]

FREEZE_VARIANTS = [
    "nano_freeze_L0", "nano_freeze_L1",
    "small_freeze_L0", "small_freeze_L5", "small_freeze_L4L5",
]


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def _results_dir(size: str) -> Path:
    """Get results directory, falling back to fresh for sizes not in reference."""
    d = ALGO_RESULTS / size
    if not d.exists() and ALGO_RESULTS == ALGO_RESULTS_REF:
        d = ALGO_RESULTS_FRESH / size
    return d


def load_eval_data(size: str) -> dict:
    """Load eval results for a model size. Returns {steps: [], eval: {task_level: [acc]}}."""
    result_dir = _results_dir(size)
    files = sorted(result_dir.glob("step_*.json"))
    files = [f for f in files if not any(s in f.name for s in ("_geo", "_taskgeo", "_fisher", "_leace", "_hessgrad"))]

    steps = []
    eval_series = {}

    for f in files:
        with open(f) as fh:
            data = json.load(fh)
        steps.append(data["step"])
        for task in TASKS:
            for level in LEVELS:
                key = f"{task}_L{level}"
                if key not in eval_series:
                    eval_series[key] = []
                eval_series[key].append(data.get("eval", {}).get(key, {}).get("accuracy", 0))

    return {"steps": steps, "eval": eval_series}


def load_taskgeo_data(size: str) -> dict:
    """Load task-specific RankMe data. Returns {steps: [], rankme: {task: [values]}}."""
    result_dir = _results_dir(size)

    # Try _taskgeo.json first, fall back to _leace.json
    files = sorted(result_dir.glob("step_*_taskgeo.json"))
    use_leace = False
    if not files:
        files = sorted(result_dir.glob("step_*_leace.json"))
        use_leace = True
    if not files:
        return {}

    steps = []
    rankme = {t: [] for t in TASKS}

    for f in files:
        with open(f) as fh:
            data = json.load(fh)
        steps.append(data["step"])

        if use_leace:
            tg = data.get("taskgeo_recomputed", {})
        else:
            tg = data.get("repr_geometry", {})

        for task in TASKS:
            rankme[task].append(tg.get(task, {}).get("rankme", float("nan")))

    return {"steps": steps, "rankme": rankme}


def load_layer_rankme(size: str) -> dict:
    """Load per-layer RankMe data. Returns {steps: [], layers: {task: {layer_idx: [values]}}}."""
    result_dir = _results_dir(size)
    files = sorted(result_dir.glob("step_*_taskgeo.json"))
    use_leace = False
    if not files:
        files = sorted(result_dir.glob("step_*_leace.json"))
        use_leace = True
    if not files:
        return {}

    steps = []
    layers = {t: defaultdict(list) for t in TASKS}

    for f in files:
        with open(f) as fh:
            data = json.load(fh)
        steps.append(data["step"])

        if use_leace:
            tg = data.get("taskgeo_recomputed", {})
        else:
            tg = data.get("repr_geometry", {})

        for task in TASKS:
            per_layer = tg.get(task, {}).get("per_layer", {})
            if isinstance(per_layer, dict):
                for layer_key, layer_data in per_layer.items():
                    idx = int(layer_key.replace("layer_", ""))
                    rm = layer_data.get("rankme", float("nan")) if isinstance(layer_data, dict) else float("nan")
                    layers[task][idx].append(rm)

    return {"steps": steps, "layers": dict(layers)}


def detect_acquisition(steps, accuracies, threshold=0.5, sustained=3):
    """Detect acquisition step: first step where accuracy >= threshold for sustained consecutive checkpoints."""
    count = 0
    for i, acc in enumerate(accuracies):
        if acc >= threshold:
            count += 1
            if count >= sustained:
                return steps[i - sustained + 1]
        else:
            count = 0
    return None


# ---------------------------------------------------------------------------
# Section computers
# ---------------------------------------------------------------------------

def compute_emergence(sizes=None):
    """Section 4.1: Emergence timeline — acquisition steps for all task×level×model combinations."""
    if sizes is None:
        sizes = SIZES

    print("=" * 70)
    print("SECTION 4.1: EMERGENCE TABLE")
    print("=" * 70)

    all_acq = {}
    total_acquired = 0
    total_combos = 0

    for size in sizes:
        data = load_eval_data(size)
        if not data:
            print(f"  {size}: NO DATA")
            continue

        acq = {}
        for task in TASKS:
            for level in LEVELS:
                key = f"{task}_L{level}"
                step = detect_acquisition(data["steps"], data["eval"].get(key, []))
                acq[key] = step
                total_combos += 1
                if step is not None:
                    total_acquired += 1
        all_acq[size] = acq

    # Print table header
    header = f"{'Task':<10}" + "".join(f"{s:>10}" for s in sizes)
    print(header)
    print("-" * len(header))

    for task in TASKS:
        for level in LEVELS:
            key = f"{task}_L{level}"
            row = f"{key:<10}"
            for size in sizes:
                val = all_acq.get(size, {}).get(key)
                row += f"{str(val) if val is not None else '-':>10}"
            print(row)

    print(f"\nAcquired: {total_acquired}/{total_combos}")

    # Latest acquisition per size
    for size in sizes:
        acqs = [v for v in all_acq.get(size, {}).values() if v is not None]
        if acqs:
            print(f"  {size}: latest acquisition at step {max(acqs)}, {len(acqs)}/24 acquired")

    return all_acq


def compute_collapse_floors(sizes=None):
    """Section 4.2: Collapse floor statistics."""
    if sizes is None:
        sizes = [s for s in SIZES if s != "xlarge"]  # CV computed on nano-large

    print("\n" + "=" * 70)
    print("SECTION 4.2: COLLAPSE FLOORS")
    print("=" * 70)

    task_floors = {t: {} for t in HARD_TASKS}

    for size in sizes:
        tg = load_taskgeo_data(size)
        if not tg:
            continue
        for task in HARD_TASKS:
            vals = [v for v in tg["rankme"][task] if not np.isnan(v)]
            if vals:
                task_floors[task][size] = min(vals)

    for task in HARD_TASKS:
        floors = task_floors[task]
        if not floors:
            continue
        vals = np.array(list(floors.values()))
        mean = vals.mean()
        std_sample = vals.std(ddof=1)
        cv = std_sample / mean

        floor_str = ", ".join(f"{s}={floors[s]:.2f}" for s in sizes if s in floors)
        print(f"\n  {task}:")
        print(f"    Floors: {floor_str}")
        print(f"    Mean ± std (ddof=1): {mean:.2f} ± {std_sample:.2f}")
        print(f"    CV (sample): {cv:.2f}")
        print(f"    >>> Paper: {task}: ${mean:.2f} \\pm {std_sample:.2f}$ (CV = {cv:.2f})")


def compute_layer_propagation(sizes=None):
    """Section 4.3: Top-down layer propagation — count of task×model cases with top-down gradient."""
    if sizes is None:
        sizes = [s for s in SIZES if s not in ("nano", "xlarge")]  # need ≥4 layers

    print("\n" + "=" * 70)
    print("SECTION 4.3: LAYER PROPAGATION")
    print("=" * 70)

    topdown_count = 0
    total_count = 0

    for size in sizes:
        layer_data = load_layer_rankme(size)
        if not layer_data or "layers" not in layer_data:
            continue

        tg = load_taskgeo_data(size)
        if not tg:
            continue

        steps = tg["steps"]

        for task in TASKS:
            task_layers = layer_data["layers"].get(task, {})
            if not task_layers:
                continue

            # Find collapse minimum step
            rm_vals = tg["rankme"][task]
            valid = [(s, v) for s, v in zip(steps, rm_vals) if not np.isnan(v) and s <= 5000]
            if not valid:
                continue
            min_idx = np.argmin([v for _, v in valid])
            min_step = valid[min_idx][0]

            # Get step index in layer data
            layer_steps = layer_data["steps"]
            if min_step not in layer_steps:
                continue
            step_idx = layer_steps.index(min_step)

            # Check top-down: deeper layers should have lower RankMe at collapse
            layer_indices = sorted(task_layers.keys())
            if len(layer_indices) < 2:
                continue

            layer_vals_at_collapse = []
            for li in layer_indices:
                if step_idx < len(task_layers[li]):
                    layer_vals_at_collapse.append(task_layers[li][step_idx])

            if len(layer_vals_at_collapse) >= 2:
                total_count += 1
                if layer_vals_at_collapse[0] > layer_vals_at_collapse[-1]:
                    topdown_count += 1

    print(f"  Top-down consistency: {topdown_count}/{total_count}")
    print(f"  >>> Paper: {topdown_count}/{total_count} task×model combinations")


def compute_precursor_rates(sizes=None):
    """Section 4.4/4.5: Precursor rates — collapse minimum before acquisition."""
    if sizes is None:
        sizes = SIZES

    print("\n" + "=" * 70)
    print("SECTION 4.4/4.5: PRECURSOR RATES")
    print("=" * 70)

    for size in sizes:
        eval_data = load_eval_data(size)
        tg = load_taskgeo_data(size)
        if not eval_data or not tg:
            print(f"  {size}: NO DATA")
            continue

        tg_steps = tg["steps"]
        precursor_easy = 0
        total_easy = 0
        precursor_hard = 0
        total_hard = 0
        details = []

        for task in TASKS:
            # Find collapse minimum for this task
            rm_vals = tg["rankme"][task]
            valid = [(s, v) for s, v in zip(tg_steps, rm_vals) if not np.isnan(v) and s <= 10000]
            if not valid:
                continue
            min_idx = np.argmin([v for _, v in valid])
            collapse_step = valid[min_idx][0]
            collapse_val = valid[min_idx][1]
            init_val = rm_vals[0] if rm_vals and not np.isnan(rm_vals[0]) else None

            # Check L2 acquisition
            key = f"{task}_L2"
            acq_step = detect_acquisition(eval_data["steps"], eval_data["eval"].get(key, []))

            if acq_step is None:
                status = "not_acquired"
            elif collapse_step < acq_step:
                status = "PRECURSOR"
            else:
                status = "no"

            is_easy = task in EASY_TASKS

            if acq_step is not None:
                if is_easy:
                    total_easy += 1
                    if status == "PRECURSOR":
                        precursor_easy += 1
                else:
                    total_hard += 1
                    if status == "PRECURSOR":
                        precursor_hard += 1

            details.append(f"    {task:6s} L2: collapse@{collapse_step:>5d}, acq@{str(acq_step):>5s} -> {status}")

        total = total_easy + total_hard
        precursor_total = precursor_easy + precursor_hard

        print(f"\n  {size} ({SIZE_PARAMS[size]}):")
        for d in details:
            print(d)
        if total_easy > 0:
            print(f"    Easy: {precursor_easy}/{total_easy} = {precursor_easy/total_easy*100:.0f}%")
        if total_hard > 0:
            print(f"    Hard: {precursor_hard}/{total_hard} = {precursor_hard/total_hard*100:.0f}%")
        if total > 0:
            print(f"    Overall: {precursor_total}/{total} = {precursor_total/total*100:.0f}%")

    # All-levels precursor rate
    print("\n  --- All-levels precursor rates ---")
    for size in sizes:
        eval_data = load_eval_data(size)
        tg = load_taskgeo_data(size)
        if not eval_data or not tg:
            continue

        tg_steps = tg["steps"]
        precursor = 0
        total = 0

        for task in TASKS:
            rm_vals = tg["rankme"][task]
            valid = [(s, v) for s, v in zip(tg_steps, rm_vals) if not np.isnan(v) and s <= 10000]
            if not valid:
                continue
            min_idx = np.argmin([v for _, v in valid])
            collapse_step = valid[min_idx][0]

            for level in LEVELS:
                key = f"{task}_L{level}"
                acq_step = detect_acquisition(eval_data["steps"], eval_data["eval"].get(key, []))
                if acq_step is not None:
                    total += 1
                    if collapse_step < acq_step:
                        precursor += 1

        if total > 0:
            print(f"    {size}: {precursor}/{total} = {precursor/total*100:.0f}%")


def compute_hidden_learning(sizes=None):
    """Section 4.4 (Table 5): Hidden learning probe accuracy."""
    if sizes is None:
        sizes = [s for s in SIZES if s != "xlarge"]

    print("\n" + "=" * 70)
    print("SECTION 4.4: HIDDEN LEARNING (LEACE PROBE)")
    print("=" * 70)

    for size in sizes:
        result_dir = _results_dir(size)
        leace_files = sorted(result_dir.glob("step_*_leace.json"))
        if not leace_files:
            print(f"  {size}: NO LEACE DATA")
            continue

        eval_data = load_eval_data(size)
        if not eval_data:
            continue

        # Load probe accuracy at init (step 0) and track through training
        init_file = result_dir / "step_000000_leace.json"
        if not init_file.exists():
            continue

        with open(init_file) as fh:
            init_data = json.load(fh)

        probing = init_data.get("output_token_probing", {})
        if not probing:
            continue

        print(f"\n  {size} ({SIZE_PARAMS[size]}):")
        # Handle both formats: {task: {accuracy: ...}} and {final_layer: {task: {accuracy: ...}}}
        final_layer = probing.get("final_layer", probing)
        for task in TASKS:
            task_probe = final_layer.get(task, {})
            if isinstance(task_probe, dict):
                init_acc = task_probe.get("accuracy", None)
            elif isinstance(task_probe, (int, float)):
                init_acc = float(task_probe)
            else:
                init_acc = None

            if init_acc is None:
                continue

            # Find last checkpoint before L2 acquisition
            key = f"{task}_L2"
            acq_step = detect_acquisition(eval_data["steps"], eval_data["eval"].get(key, []))

            if acq_step is None:
                continue

            # Load probe at last step before acquisition
            pre_acq_probe = init_acc
            for f in leace_files:
                with open(f) as fh:
                    d = json.load(fh)
                if d["step"] >= acq_step:
                    break
                otp = d.get("output_token_probing", {})
                fl = otp.get("final_layer", otp)
                tp = fl.get(task, {})
                if isinstance(tp, dict) and "accuracy" in tp:
                    pre_acq_probe = tp["accuracy"]

            delta = pre_acq_probe - init_acc
            print(f"    {task:6s}: init={init_acc:.2f}, delta={delta:+.2f}")


def compute_pythia_stats():
    """Section 4.6: Pythia validation statistics."""
    print("\n" + "=" * 70)
    print("SECTION 4.6: PYTHIA VALIDATION")
    print("=" * 70)

    for model in ["160m", "410m", "2.8b"]:
        rankme_dir = PYTHIA_RESULTS / model / "rankme"
        if not rankme_dir.exists():
            print(f"  {model}: NO DATA at {rankme_dir}")
            continue

        files = sorted(rankme_dir.glob("step_*_rankme.json"))
        print(f"\n  Pythia-{model}: {len(files)} checkpoints")

        if not files:
            continue

        # Load first and last for collapse %
        with open(files[0]) as fh:
            first = json.load(fh)
        with open(files[-1]) as fh:
            last = json.load(fh)

        benchmarks = []
        if "benchmarks" in first:
            benchmarks = list(first["benchmarks"].keys())

        if benchmarks:
            print(f"    Benchmarks: {benchmarks}")

            # Find collapse percentage for each benchmark
            for bm in benchmarks:
                init_rm = first["benchmarks"].get(bm, {}).get("rankme", None)
                # Find minimum
                min_rm = float("inf")
                for f in files:
                    with open(f) as fh:
                        d = json.load(fh)
                    rm = d.get("benchmarks", {}).get(bm, {}).get("rankme", None)
                    if rm is not None and rm < min_rm:
                        min_rm = rm
                if init_rm and min_rm < float("inf"):
                    collapse_pct = (1 - min_rm / init_rm) * 100
                    print(f"    {bm}: init={init_rm:.1f}, min={min_rm:.1f}, collapse={collapse_pct:.0f}%")


def compute_concordance():
    """Section 4.5: Concordance statistics (cross-class, within-easy, within-hard, swap test)."""
    print("\n" + "=" * 70)
    print("SECTION 4.5: CONCORDANCE (RankMe@floor vs emergence ordering)")
    print("=" * 70)
    print("  NOTE: Concordance uses SORT=easy classification (5 easy, 3 hard)")
    print("  Full computation in analyze_within_class.py; this verifies the inputs")

    sizes_for_concordance = ["nano", "micro", "small", "medium", "large"]

    # Collect (rankme_floor, acquisition_step) pairs for each task across sizes
    pairs = []  # list of (task, size, rankme_floor, acq_step)

    for size in sizes_for_concordance:
        tg = load_taskgeo_data(size)
        eval_data = load_eval_data(size)
        if not tg or not eval_data:
            continue

        for task in TASKS:
            rm_vals = [v for v in tg["rankme"][task] if not np.isnan(v)]
            if not rm_vals:
                continue
            floor = min(rm_vals)

            key = f"{task}_L2"
            acq = detect_acquisition(eval_data["steps"], eval_data["eval"].get(key, []))
            if acq is not None:
                pairs.append((task, size, floor, acq))

    print(f"  Total pairs: {len(pairs)}")

    # Cross-class concordance: for each pair of (task_i, task_j) from same size
    # where one is easy and one is hard, does lower RankMe floor predict later acquisition?
    cross_agree = 0
    cross_total = 0
    within_easy_agree = 0
    within_easy_total = 0
    within_hard_agree = 0
    within_hard_total = 0

    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            if pairs[i][1] != pairs[j][1]:  # same size only
                continue
            t_i, t_j = pairs[i][0], pairs[j][0]
            rm_i, rm_j = pairs[i][2], pairs[j][2]
            acq_i, acq_j = pairs[i][3], pairs[j][3]

            if rm_i == rm_j or acq_i == acq_j:
                continue

            # Does lower RankMe predict later acquisition?
            concordant = (rm_i < rm_j) == (acq_i > acq_j)

            i_easy = t_i in EASY_TASKS
            j_easy = t_j in EASY_TASKS

            if i_easy != j_easy:  # cross-class
                cross_total += 1
                if concordant:
                    cross_agree += 1
            elif i_easy and j_easy:
                within_easy_total += 1
                if concordant:
                    within_easy_agree += 1
            else:
                within_hard_total += 1
                if concordant:
                    within_hard_agree += 1

    if cross_total:
        print(f"  Cross-class: {cross_agree}/{cross_total} = {cross_agree/cross_total*100:.0f}%")
    if within_hard_total:
        print(f"  Within-hard: {within_hard_agree}/{within_hard_total} = {within_hard_agree/within_hard_total*100:.0f}%")
    if within_easy_total:
        print(f"  Within-easy: {within_easy_agree}/{within_easy_total} = {within_easy_agree/within_easy_total*100:.0f}%")


def compute_compute_budget():
    """Appendix I: Compute budget from timing log."""
    print("\n" + "=" * 70)
    print("APPENDIX I: COMPUTE BUDGET")
    print("=" * 70)

    timing_file = PROJECT_ROOT / "timing_log.json"
    if not timing_file.exists():
        print("  timing_log.json NOT FOUND")
        return

    with open(timing_file) as fh:
        timing = json.load(fh)

    # Aggregate by category
    categories = defaultdict(float)
    for entry in timing:
        desc = entry.get("description", "")
        duration = entry.get("duration_sec", 0)

        if "Train " in desc and "freeze" not in desc.lower():
            categories["training"] += duration
        elif "freeze" in desc.lower() and "Train" in desc:
            categories["freeze_training"] += duration
        elif "freeze" in desc.lower():
            categories["freeze_measures"] += duration
        elif "Fisher" in desc or "LLC" in desc:
            categories["fisher_llc"] += duration
        elif "LEACE" in desc:
            categories["leace"] += duration
        elif "Geometric" in desc or "TaskGeo" in desc or "RankMe" in desc.split("Pythia")[0] if "Pythia" not in desc else False:
            categories["taskgeo"] += duration
        elif "Pythia RankMe" in desc:
            categories["pythia_rankme"] += duration
        elif "coarse" in desc.lower():
            categories["pythia_coarse"] += duration
        elif "medium" in desc.lower() or "hessian" in desc.lower():
            categories["pythia_medium"] += duration

    for cat, secs in sorted(categories.items()):
        print(f"  {cat}: {secs/3600:.1f} GPU-hrs")
    print(f"  TOTAL: {sum(categories.values())/3600:.0f} GPU-hrs")

    # Checkpoint counts
    print("\n  Checkpoint counts:")
    for size in SIZES:
        result_dir = _results_dir(size)
        if not result_dir.exists():
            continue
        eval_files = [f for f in result_dir.glob("step_*.json")
                      if not any(s in f.name for s in ("_geo", "_taskgeo", "_fisher", "_leace"))]
        taskgeo_files = list(result_dir.glob("step_*_taskgeo.json"))
        if not taskgeo_files:
            taskgeo_files = list(result_dir.glob("step_*_leace.json"))
        fisher_files = list(result_dir.glob("step_*_fisher.json"))
        leace_files = list(result_dir.glob("step_*_leace.json"))
        print(f"    {size}: eval={len(eval_files)}, taskgeo={len(taskgeo_files)}, "
              f"fisher={len(fisher_files)}, leace={len(leace_files)}")


def compute_all():
    """Run all sections."""
    all_acq = compute_emergence()
    compute_collapse_floors()
    compute_layer_propagation()
    compute_precursor_rates()
    compute_concordance()
    compute_hidden_learning()
    compute_pythia_stats()
    compute_compute_budget()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

SECTIONS = {
    "emergence": compute_emergence,
    "collapse": compute_collapse_floors,
    "layers": compute_layer_propagation,
    "precursor": compute_precursor_rates,
    "concordance": compute_concordance,
    "hidden": compute_hidden_learning,
    "pythia": compute_pythia_stats,
    "budget": compute_compute_budget,
    "all": compute_all,
}


def main():
    global ALGO_RESULTS
    parser = argparse.ArgumentParser(description="Compute all inline paper statistics from raw data")
    parser.add_argument("--section", default="all", choices=list(SECTIONS.keys()),
                        help="Which section to compute (default: all)")
    parser.add_argument("--reference", action="store_true",
                        help="Use reference data instead of fresh regression results")
    args = parser.parse_args()

    if args.reference:
        ALGO_RESULTS = ALGO_RESULTS_REF
        source = "REFERENCE (pre-regression data)"
    else:
        source = "FRESH (regression rerun — canonical)"

    print("PAPER NUMBERS — canonical source of truth")
    print(f"Source: {source}")
    print(f"Path: {ALGO_RESULTS}")
    print()

    SECTIONS[args.section]()


if __name__ == "__main__":
    main()
