#!/usr/bin/env python3
"""Verify that regression results are CONSISTENT with the paper's findings.

Three verification levels:
  PATTERN  - structural findings that must replicate (failure = findings don't hold)
  TOLERANCE - numeric values expected to shift across seeds (pass if within range)
  INFO     - report only, never fail (exact values expected to differ)

Usage:
    uv run python scripts/verify_paper_claims.py              # fresh results
    uv run python scripts/verify_paper_claims.py --reference   # reference results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from itertools import combinations
from collections import defaultdict

import numpy as np
from scipy import stats

# ── Import canonical definitions ─────────────────────────────────────────────

sys.path.insert(0, str(Path(__file__).resolve().parent))
from definitions import (
    TASKS, LEVELS, EASY_TASKS, HARD_TASKS,
    BASE_SIZES, PROBING_SIZES,
    PYTHIA_MODELS, PYTHIA_BENCHMARKS,
    ACQUISITION_THRESHOLD, ACQUISITION_SUSTAINED,
    detect_acquisition, is_precursor,
)

# ── Paths ────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser(description="Verify paper claims against data")
parser.add_argument("--reference", action="store_true",
                    help="Verify against reference results instead of fresh")
args = parser.parse_args()

if args.reference:
    ALGO_RESULTS = PROJECT_ROOT / "reference" / "algo"
    PYTHIA_RESULTS = PROJECT_ROOT / "reference" / "pythia"
else:
    ALGO_RESULTS = PROJECT_ROOT / "algo_experiment" / "results"
    PYTHIA_RESULTS = PROJECT_ROOT / "results"

BENCHMARK_ORDER = ["pile", "logical", "semantic", "factual", "syntactic", "icl", "arithmetic"]


# ── Data loading ─────────────────────────────────────────────────────────────

def load_eval_data(size: str) -> dict:
    """Load eval JSON files. Returns {step: full_data_dict}.

    Excludes files matching _leace, _taskgeo, _fisher, _hessgrad patterns.
    """
    d = ALGO_RESULTS / size
    if not d.exists():
        return {}
    out = {}
    for f in sorted(d.glob("step_??????.json")):
        # Only bare step files (no suffix before .json)
        name = f.stem  # e.g. step_000100
        if any(name.endswith(s) for s in ["_leace", "_taskgeo", "_fisher", "_hessgrad"]):
            continue
        data = json.loads(f.read_text())
        out[data["step"]] = data
    return out


def load_taskgeo_data(size: str) -> dict:
    """Load taskgeo JSON files. Returns {step: {task: {rankme, per_layer, ...}}}.

    Tries _taskgeo.json first; falls back to _leace.json (taskgeo_recomputed key).
    Normalizes both formats so the caller always accesses data[step][task].
    """
    d = ALGO_RESULTS / size
    if not d.exists():
        return {}
    out = {}

    taskgeo_files = sorted(d.glob("step_*_taskgeo.json"))
    if taskgeo_files:
        for f in taskgeo_files:
            data = json.loads(f.read_text())
            step = data["step"]
            # _taskgeo.json has repr_geometry -> {task: {...}}
            rg = data.get("repr_geometry", {})
            if rg:
                out[step] = rg
            else:
                # Some taskgeo files may store tasks at top level
                out[step] = {t: data[t] for t in TASKS if t in data}
    else:
        # Fallback: extract from _leace.json files
        for f in sorted(d.glob("step_*_leace.json")):
            data = json.loads(f.read_text())
            tg = data.get("taskgeo_recomputed")
            if tg:
                # taskgeo_recomputed has tasks directly at top level
                out[data["step"]] = tg

    return out


def load_leace_data(size: str) -> dict:
    """Load LEACE probing JSON files. Returns {step: full_leace_dict}."""
    d = ALGO_RESULTS / size
    if not d.exists():
        return {}
    out = {}
    for f in sorted(d.glob("step_*_leace.json")):
        data = json.loads(f.read_text())
        out[data["step"]] = data
    return out


def load_pythia_rankme(model: str) -> dict:
    """Load Pythia RankMe data. Returns {step: {benchmark: rankme_value}}."""
    d = PYTHIA_RESULTS / model / "rankme"
    if not d.exists():
        return {}
    out = {}
    for f in sorted(d.glob("step_*_rankme.json")):
        data = json.loads(f.read_text())
        step = data["step"]
        benchmarks = {}
        for bname, bdata in data.get("benchmarks", {}).items():
            if isinstance(bdata, dict) and "rankme" in bdata:
                benchmarks[bname] = bdata["rankme"]
        out[step] = benchmarks
    return out


# ── Emergence detection ──────────────────────────────────────────────────────

def detect_emergence(eval_data: dict, task: str, level: int,
                     threshold: float = ACQUISITION_THRESHOLD,
                     sustained: int = ACQUISITION_SUSTAINED) -> int | None:
    """Detect capability acquisition: accuracy >= threshold for >= sustained consecutive ckpts."""
    key = f"{task}_L{level}"
    steps = sorted(eval_data.keys())
    accs = []
    for s in steps:
        acc = eval_data[s].get("eval", {}).get(key, {}).get("accuracy", 0.0)
        accs.append(acc)
    return detect_acquisition(steps, accs)


def get_collapse_minimum(tg_data: dict, task: str) -> tuple[int | None, float]:
    """Find the step and value of the global RankMe minimum for a task."""
    min_rm = float("inf")
    min_step = None
    for s in sorted(tg_data.keys()):
        rm = tg_data[s].get(task, {}).get("rankme")
        if rm is not None and rm < min_rm:
            min_rm = rm
            min_step = s
    return min_step, min_rm


# ── Result tracking ──────────────────────────────────────────────────────────

class CheckResult:
    def __init__(self, name: str, status: str, detail: str):
        self.name = name
        self.status = status  # PASS, FAIL
        self.detail = detail

pattern_results: list[CheckResult] = []
tolerance_results: list[CheckResult] = []
info_lines: list[str] = []


def pattern_check(name: str, passed: bool, detail: str):
    status = "PASS" if passed else "FAIL"
    pattern_results.append(CheckResult(name, status, detail))


def tolerance_check(name: str, passed: bool, detail: str):
    status = "PASS" if passed else "FAIL"
    tolerance_results.append(CheckResult(name, status, detail))


def info(msg: str):
    info_lines.append(msg)


# ═══════════════════════════════════════════════════════════════════════════════
# VERIFICATION CHECKS
# ═══════════════════════════════════════════════════════════════════════════════

def check_top_down_propagation():
    """PATTERN: 32/32 (or >= 30/32) top-down propagation.

    For each task x multi-layer model, the deepest layer has lower RankMe
    than the shallowest at the collapse minimum.
    """
    topdown_ok = 0
    topdown_total = 0
    failures = []

    for size in ["micro", "small", "medium", "large"]:
        tg = load_taskgeo_data(size)
        if not tg:
            continue

        for task in TASKS:
            min_step, _ = get_collapse_minimum(tg, task)
            if min_step is None:
                continue

            per_layer = tg[min_step].get(task, {}).get("per_layer", {})
            if not per_layer or len(per_layer) < 2:
                continue

            topdown_total += 1
            layer_keys = sorted(per_layer.keys())
            first_rm = per_layer[layer_keys[0]].get("rankme")
            last_rm = per_layer[layer_keys[-1]].get("rankme")

            if first_rm is not None and last_rm is not None and last_rm <= first_rm:
                topdown_ok += 1
            else:
                failures.append(f"{size}/{task}")

    detail = f"{topdown_ok}/{topdown_total}"
    if failures:
        detail += f" (failures: {', '.join(failures)})"
    pattern_check("Top-down propagation", topdown_ok >= 30 and topdown_total == 32, detail)


def check_hard_task_precursor_rate():
    """PATTERN: Hard-task RankMe precursor rate = 100% at all scales.

    For ADD, MOD, MUL at L2: collapse minimum step < acquisition step.
    """
    all_pass = True
    details = []

    for size in BASE_SIZES:
        eval_data = load_eval_data(size)
        tg_data = load_taskgeo_data(size)
        if not eval_data or not tg_data:
            continue

        for task in sorted(HARD_TASKS):
            em_step = detect_emergence(eval_data, task, 2)
            if em_step is None:
                # If task not acquired, skip (MUL_L2 should always be acquired)
                details.append(f"{task}@{size}: not acquired (L2)")
                continue

            min_step, _ = get_collapse_minimum(tg_data, task)
            if min_step is None:
                details.append(f"{task}@{size}: no RankMe data")
                all_pass = False
                continue

            is_prec = is_precursor(min_step, em_step)
            if not is_prec:
                all_pass = False
            details.append(f"{task}@{size}: collapse={min_step}, acq={em_step}, "
                           f"precursor={is_prec}")

    pattern_check("Hard-task precursor rate 100% (L2)",
                  all_pass, "; ".join(details))


def check_collapse_before_acquisition():
    """PATTERN: For every hard task at every size at L2, collapse min < acquisition step."""
    all_pass = True
    details = []

    for size in BASE_SIZES:
        eval_data = load_eval_data(size)
        tg_data = load_taskgeo_data(size)
        if not eval_data or not tg_data:
            continue

        for task in sorted(HARD_TASKS):
            # Check L2 only (what the paper claims)
            em_step = detect_emergence(eval_data, task, 2)
            if em_step is None:
                continue  # not acquired, skip

            min_step, _ = get_collapse_minimum(tg_data, task)
            if min_step is not None and min_step >= em_step:
                all_pass = False
                details.append(f"{task}_L2@{size}: collapse={min_step} >= acq={em_step}")

    if not details:
        details = ["all hard task collapse minima precede acquisition"]
    pattern_check("Collapse minimum < acquisition for all hard tasks",
                  all_pass, "; ".join(details))


def check_mod_floor_cv():
    """PATTERN: MOD collapse floor CV < 0.25 (scale-invariant)."""
    floors = []
    for size in BASE_SIZES:
        tg = load_taskgeo_data(size)
        if not tg:
            continue
        _, min_rm = get_collapse_minimum(tg, "MOD")
        if min_rm < float("inf"):
            floors.append(min_rm)

    if len(floors) < 3:
        pattern_check("MOD collapse floor CV < 0.25", False,
                      f"insufficient data: {len(floors)} sizes")
        return

    arr = np.array(floors)
    mean_val = float(np.mean(arr))
    cv = float(np.std(arr, ddof=0) / mean_val) if mean_val > 0 else 999
    pattern_check("MOD collapse floor CV < 0.25",
                  cv < 0.25,
                  f"CV={cv:.3f}, mean={mean_val:.2f}, floors={[f'{x:.2f}' for x in floors]}")

    # Also tolerance check on the mean
    tolerance_check("MOD floor mean",
                    abs(mean_val - 2.12) / 2.12 < 0.30,
                    f"{mean_val:.2f} (paper 2.12, within 30%)")


def check_mul_floor_increases():
    """PATTERN: MUL collapse floor increases with model capacity (positive rank correlation)."""
    floors = []
    for size in BASE_SIZES:
        tg = load_taskgeo_data(size)
        if not tg:
            continue
        _, min_rm = get_collapse_minimum(tg, "MUL")
        if min_rm < float("inf"):
            floors.append(min_rm)

    if len(floors) < 3:
        pattern_check("MUL floor increases with capacity", False,
                      f"insufficient data: {len(floors)} sizes")
        return

    # Spearman correlation between size index and floor value
    rho, _ = stats.spearmanr(range(len(floors)), floors)
    pattern_check("MUL floor increases with capacity",
                  rho > 0,
                  f"rho={rho:.3f}, floors={[f'{x:.2f}' for x in floors]}")


def check_concordance():
    """PATTERN: Cross-class concordance > 75%, within-class < 75%."""
    all_emergence = {}
    all_taskgeo = {}

    for size in BASE_SIZES:
        eval_data = load_eval_data(size)
        tg_data = load_taskgeo_data(size)
        if not eval_data or not tg_data:
            continue

        all_taskgeo[size] = tg_data
        emergence = {}
        for task in TASKS:
            e = detect_emergence(eval_data, task, 3)
            if e is not None:
                emergence[task] = e
        all_emergence[size] = emergence

    def get_rankme_at_10pct(taskgeo, task):
        steps = sorted(taskgeo.keys())
        if not steps:
            return np.nan
        max_step = steps[-1]
        target = int(0.10 * max_step)
        idx = int(np.argmin(np.abs(np.array(steps) - target)))
        step = steps[idx]
        return taskgeo[step].get(task, {}).get("rankme", np.nan)

    cross_conc, cross_total = 0, 0
    easy_conc, easy_total = 0, 0
    hard_conc, hard_total = 0, 0

    for size in BASE_SIZES:
        if size not in all_emergence or size not in all_taskgeo:
            continue
        emergence = all_emergence[size]
        taskgeo = all_taskgeo[size]

        easy_emerged = [t for t in sorted(EASY_TASKS) if t in emergence]
        hard_emerged = [t for t in sorted(HARD_TASKS) if t in emergence]

        # Cross-class pairs
        for t1 in easy_emerged:
            for t2 in hard_emerged:
                r1 = get_rankme_at_10pct(taskgeo, t1)
                r2 = get_rankme_at_10pct(taskgeo, t2)
                e1, e2 = emergence[t1], emergence[t2]
                if np.isfinite(r1) and np.isfinite(r2):
                    cross_total += 1
                    if np.sign(r1 - r2) == np.sign(e1 - e2):
                        cross_conc += 1

        # Within-easy pairs
        for t1, t2 in combinations(easy_emerged, 2):
            r1 = get_rankme_at_10pct(taskgeo, t1)
            r2 = get_rankme_at_10pct(taskgeo, t2)
            e1, e2 = emergence[t1], emergence[t2]
            if np.isfinite(r1) and np.isfinite(r2) and e1 != e2:
                easy_total += 1
                if np.sign(r1 - r2) == np.sign(e1 - e2):
                    easy_conc += 1

        # Within-hard pairs
        for t1, t2 in combinations(sorted(hard_emerged), 2):
            r1 = get_rankme_at_10pct(taskgeo, t1)
            r2 = get_rankme_at_10pct(taskgeo, t2)
            e1, e2 = emergence[t1], emergence[t2]
            if np.isfinite(r1) and np.isfinite(r2) and e1 != e2:
                hard_total += 1
                if np.sign(r1 - r2) == np.sign(e1 - e2):
                    hard_conc += 1

    cross_pct = cross_conc / cross_total * 100 if cross_total > 0 else 0
    easy_pct = easy_conc / easy_total * 100 if easy_total > 0 else 0
    hard_pct = hard_conc / hard_total * 100 if hard_total > 0 else 0

    pattern_check("Cross-class concordance > 75%",
                  cross_pct > 75,
                  f"{cross_pct:.0f}% ({cross_conc}/{cross_total})")

    # Within-class should be < 75% (not trivially predictive)
    # Use the higher of easy/hard within-class rates
    within_max = max(easy_pct, hard_pct) if max(easy_total, hard_total) > 0 else 0
    pattern_check("Within-class concordance < 75%",
                  within_max < 75,
                  f"easy={easy_pct:.0f}% ({easy_conc}/{easy_total}), "
                  f"hard={hard_pct:.0f}% ({hard_conc}/{hard_total})")

    # Tolerance checks on concordance values
    tolerance_check("Cross-class concordance",
                    abs(cross_pct - 93) <= 15,
                    f"{cross_pct:.0f}% (paper 93%, within +/-15pp)")
    tolerance_check("Within-easy concordance",
                    abs(easy_pct - 52) <= 15,
                    f"{easy_pct:.0f}% (paper 52%, within +/-15pp)")
    tolerance_check("Within-hard concordance",
                    abs(hard_pct - 69) <= 15,
                    f"{hard_pct:.0f}% (paper 69%, within +/-15pp)")

    info(f"Concordance: cross={cross_pct:.0f}%, easy={easy_pct:.0f}%, hard={hard_pct:.0f}%")


def check_probe_exceeds_behavioral():
    """PATTERN: Probe > behavioral at pre-acquisition checkpoint for all hard tasks at all sizes."""
    all_pass = True
    details = []

    for size in PROBING_SIZES:
        eval_data = load_eval_data(size)
        leace = load_leace_data(size)
        if not eval_data or not leace:
            continue

        leace_steps = sorted(leace.keys())

        for task in sorted(HARD_TASKS):
            # Detect emergence at L2 (the level used in the paper's hidden learning table)
            em_step = detect_emergence(eval_data, task, 2)
            if em_step is None:
                continue

            # Find last leace step before acquisition that has probe data
            pre_steps = [s for s in leace_steps if s < em_step
                         and leace[s].get("output_token_probing", {}).get("final_layer", {})]
            if not pre_steps:
                details.append(f"{task}@{size}: no pre-acq leace step with probe data")
                all_pass = False
                continue

            pre_step = max(pre_steps)
            pre_data = leace[pre_step]

            # Get probe accuracy (final layer)
            probe_acc = pre_data.get("output_token_probing", {}).get(
                "final_layer", {}).get(task, {}).get("accuracy", 0)

            # Get behavioral accuracy from eval data
            key = f"{task}_L2"
            behav_acc = 0
            # Find the eval step closest to pre_step
            eval_steps = sorted(eval_data.keys())
            closest_eval = min(eval_steps, key=lambda s: abs(s - pre_step))
            behav_acc = eval_data[closest_eval].get("eval", {}).get(key, {}).get("accuracy", 0)

            if probe_acc > behav_acc:
                details.append(f"{task}@{size}: probe={probe_acc:.2f} > behav={behav_acc:.2f} "
                               f"at step {pre_step}")
            else:
                all_pass = False
                details.append(f"{task}@{size}: probe={probe_acc:.2f} <= behav={behav_acc:.2f} "
                               f"at step {pre_step}")

    pattern_check("Probe > behavioral pre-acquisition (hard tasks)",
                  all_pass, "; ".join(details[:10]) + ("..." if len(details) > 10 else ""))


def check_pythia_cross_model_rho():
    """PATTERN: Pythia 160M vs 410M ordering rho > 0.9."""
    rm_160 = load_pythia_rankme("160m")
    rm_410 = load_pythia_rankme("410m")

    if not rm_160 or not rm_410:
        pattern_check("Pythia cross-model rho > 0.9", False, "missing data")
        return

    steps_160 = sorted(rm_160.keys())
    steps_410 = sorted(rm_410.keys())
    final_160 = rm_160[steps_160[-1]]
    final_410 = rm_410[steps_410[-1]]

    vals_160 = [final_160.get(b, 0) for b in BENCHMARK_ORDER]
    vals_410 = [final_410.get(b, 0) for b in BENCHMARK_ORDER]
    rho, _ = stats.spearmanr(vals_160, vals_410)

    pattern_check("Pythia cross-model rho > 0.9",
                  rho > 0.9,
                  f"rho={rho:.3f}")
    info(f"Pythia 160M vs 410M rho: {rho:.3f} (paper: 1.0)")


def check_pythia_proxy_prediction():
    """PATTERN: Pythia 160M->2.8B rho > 0.85 at majority of checkpoints."""
    rm_160 = load_pythia_rankme("160m")
    rm_28 = load_pythia_rankme("2.8b")

    if not rm_160 or not rm_28:
        pattern_check("Pythia 160M->2.8B proxy rho > 0.85 majority", False, "missing data")
        return

    common = sorted(set(rm_160.keys()) & set(rm_28.keys()))
    if not common:
        pattern_check("Pythia 160M->2.8B proxy rho > 0.85 majority", False, "no common steps")
        return

    rhos = []
    for s in common:
        v160 = [rm_160[s].get(b, 0) for b in BENCHMARK_ORDER]
        v28 = [rm_28[s].get(b, 0) for b in BENCHMARK_ORDER]
        rho, _ = stats.spearmanr(v160, v28)
        rhos.append(rho)

    n_above = sum(1 for r in rhos if r > 0.85)
    majority = n_above > len(rhos) / 2
    median_rho = float(np.median(rhos))

    pattern_check("Pythia 160M->2.8B proxy rho > 0.85 majority",
                  majority,
                  f"rho>0.85 at {n_above}/{len(rhos)} steps, median={median_rho:.3f}")
    info(f"Pythia 160M->2.8B: median rho={median_rho:.3f}, >0.85 at {n_above}/{len(rhos)}")


def check_acquisition_count():
    """PATTERN: 143 or 144 out of 144 task x level x model combinations acquired."""
    total = 0
    acquired = 0
    not_acquired = []

    for size in BASE_SIZES:
        eval_data = load_eval_data(size)
        if not eval_data:
            continue

        for task in TASKS:
            for level in LEVELS:
                total += 1
                em = detect_emergence(eval_data, task, level)
                if em is not None:
                    acquired += 1
                else:
                    not_acquired.append(f"{task}_L{level}@{size}")

    detail = f"{acquired}/{total}"
    if not_acquired:
        detail += f" (not acquired: {', '.join(not_acquired)})"

    # Paper says 142/144, with MUL_L3 nano and MUL_L3 xlarge as exceptions
    # Allow 141-144
    pattern_check("Acquisition count >= 141/144",
                  acquired >= 141 and total == len(BASE_SIZES) * len(TASKS) * len(LEVELS),
                  detail)

    info(f"Acquisitions: {acquired}/{total}")
    if not_acquired:
        for na in not_acquired:
            info(f"  Not acquired: {na}")


# ── TOLERANCE CHECKS ─────────────────────────────────────────────────────────

def check_acquisition_step_tolerance():
    """TOLERANCE: Acquisition steps within +/-50% of paper values."""
    # Paper Table 5 values (L2 difficulty)
    paper_acq = {
        ("COPY", "nano"): 700, ("COPY", "micro"): 700, ("COPY", "small"): 400,
        ("COPY", "medium"): 600, ("COPY", "large"): 500, ("COPY", "xlarge"): 400,
        ("REV", "nano"): 700, ("REV", "micro"): 600, ("REV", "small"): 400,
        ("REV", "medium"): 600, ("REV", "large"): 400, ("REV", "xlarge"): 400,
        ("CMP", "nano"): 400, ("CMP", "micro"): 400, ("CMP", "small"): 300,
        ("CMP", "medium"): 100, ("CMP", "large"): 200, ("CMP", "xlarge"): 100,
        ("PAR", "nano"): 900, ("PAR", "micro"): 900, ("PAR", "small"): 3700,
        ("PAR", "medium"): 2500, ("PAR", "large"): 600, ("PAR", "xlarge"): 900,
        ("SORT", "nano"): 1100, ("SORT", "micro"): 900, ("SORT", "small"): 900,
        ("SORT", "medium"): 700, ("SORT", "large"): 900, ("SORT", "xlarge"): 500,
        ("ADD", "nano"): 5700, ("ADD", "micro"): 3100, ("ADD", "small"): 3900,
        ("ADD", "medium"): 3200, ("ADD", "large"): 3500, ("ADD", "xlarge"): 2600,
        ("MOD", "nano"): 6500, ("MOD", "micro"): 5100, ("MOD", "small"): 5000,
        ("MOD", "medium"): 3600, ("MOD", "large"): 3600, ("MOD", "xlarge"): 3500,
        ("MUL", "nano"): 6900, ("MUL", "micro"): 5400, ("MUL", "small"): 4700,
        ("MUL", "medium"): 4100, ("MUL", "large"): 3500, ("MUL", "xlarge"): 3400,
    }

    n_pass = 0
    n_total = 0
    for size in BASE_SIZES:
        eval_data = load_eval_data(size)
        if not eval_data:
            continue
        for task in TASKS:
            paper_val = paper_acq.get((task, size))
            if paper_val is None:
                continue
            em = detect_emergence(eval_data, task, 2)
            if em is None:
                info(f"Acquisition {task}_L2@{size}: paper={paper_val}, regression=not acquired")
                continue

            n_total += 1
            # Within +/-50%
            ratio = em / paper_val if paper_val > 0 else float("inf")
            within = 0.5 <= ratio <= 1.5
            if within:
                n_pass += 1
            else:
                tolerance_check(f"Acquisition {task}_L2@{size}",
                                False,
                                f"{em} (paper {paper_val}, ratio={ratio:.2f}, outside 50%)")

            info(f"Acquisition {task}_L2@{size}: paper={paper_val}, regression={em}")

    if n_total > 0:
        all_ok = n_pass == n_total
        tolerance_check("Acquisition steps within 50%",
                        all_ok,
                        f"{n_pass}/{n_total} within tolerance")


def check_collapse_floor_means():
    """TOLERANCE: Collapse floor means within +/-30%."""
    paper_floors = {
        "MOD": 2.12,
        "ADD": 3.60,
        "MUL": 5.25,
    }

    for task, paper_mean in paper_floors.items():
        floors = []
        for size in BASE_SIZES:
            tg = load_taskgeo_data(size)
            if not tg:
                continue
            _, min_rm = get_collapse_minimum(tg, task)
            if min_rm < float("inf"):
                floors.append(min_rm)

        if not floors:
            continue

        computed_mean = float(np.mean(floors))
        ratio = abs(computed_mean - paper_mean) / paper_mean
        tolerance_check(f"{task} floor mean",
                        ratio < 0.30,
                        f"{computed_mean:.2f} (paper {paper_mean:.2f}, "
                        f"deviation {ratio*100:.0f}%)")

        info(f"{task} floor: mean={computed_mean:.2f}, per-size={[f'{x:.2f}' for x in floors]}")


def check_layer_propagation_range():
    """TOLERANCE: Layer propagation reduction range spans >= 30 percentage points."""
    reductions = []

    for size in ["micro", "small", "medium", "large"]:
        tg = load_taskgeo_data(size)
        if not tg:
            continue

        for task in TASKS:
            min_step, _ = get_collapse_minimum(tg, task)
            if min_step is None:
                continue

            per_layer = tg[min_step].get(task, {}).get("per_layer", {})
            if not per_layer or len(per_layer) < 2:
                continue

            layer_keys = sorted(per_layer.keys())
            first_rm = per_layer[layer_keys[0]].get("rankme")
            last_rm = per_layer[layer_keys[-1]].get("rankme")

            if first_rm and last_rm and first_rm > 0:
                reduction = (1 - last_rm / first_rm) * 100
                reductions.append(reduction)

    if len(reductions) < 5:
        tolerance_check("Layer propagation range", False,
                        f"insufficient data: {len(reductions)} values")
        return

    rng = max(reductions) - min(reductions)
    tolerance_check("Layer propagation reduction range >= 30pp",
                    rng >= 30,
                    f"range={rng:.0f}pp (min={min(reductions):.0f}%, max={max(reductions):.0f}%)")


def check_deep_to_shallow_probe_ratio():
    """TOLERANCE: Deep-to-shallow probe ratio >= 2x for hard tasks at nano."""
    leace = load_leace_data("nano")
    eval_data = load_eval_data("nano")
    if not leace or not eval_data:
        tolerance_check("Deep/shallow probe ratio >= 2x (nano)", False, "no data")
        return

    leace_steps = sorted(leace.keys())
    all_ok = True
    details = []

    for task in sorted(HARD_TASKS):
        em_step = detect_emergence(eval_data, task, 2)
        if em_step is None:
            continue

        # Get per-layer probe at step 0 and at last pre-acquisition step
        step0 = leace.get(0)
        pre_steps = [s for s in leace_steps if s < em_step]
        if not pre_steps or not step0:
            continue

        pre_step = max(pre_steps)
        pre_data = leace[pre_step]

        # Per-layer probing
        per_layer_0 = step0.get("output_token_probing", {}).get("per_layer", {})
        per_layer_pre = pre_data.get("output_token_probing", {}).get("per_layer", {})

        if not per_layer_0 or not per_layer_pre:
            continue

        layer_keys = sorted(per_layer_0.keys())
        if len(layer_keys) < 2:
            continue

        shallow_key = layer_keys[0]
        deep_key = layer_keys[-1]

        # Delta = pre_acq accuracy - init accuracy
        shallow_delta = (per_layer_pre.get(shallow_key, {}).get(task, {}).get("accuracy", 0) -
                         per_layer_0.get(shallow_key, {}).get(task, {}).get("accuracy", 0))
        deep_delta = (per_layer_pre.get(deep_key, {}).get(task, {}).get("accuracy", 0) -
                      per_layer_0.get(deep_key, {}).get(task, {}).get("accuracy", 0))

        if shallow_delta > 0:
            ratio = deep_delta / shallow_delta
        elif deep_delta > 0:
            ratio = float("inf")
        else:
            ratio = 1.0  # both zero or negative

        if ratio < 2.0:
            all_ok = False
        details.append(f"{task}: deep_delta={deep_delta:.3f}, shallow_delta={shallow_delta:.3f}, "
                       f"ratio={ratio:.1f}x")

    tolerance_check("Deep/shallow probe ratio >= 2x (nano hard tasks)",
                    all_ok,
                    "; ".join(details))


# ── INFO OUTPUTS ─────────────────────────────────────────────────────────────

def collect_info():
    """Collect INFO-level details that are expected to differ across seeds."""

    # Exact probe/behavioral at specific checkpoints
    for size in PROBING_SIZES:
        leace = load_leace_data(size)
        if not leace:
            continue

        step0 = leace.get(0)
        if not step0:
            continue

        otp0 = step0.get("output_token_probing", {}).get("final_layer", {})
        for task in TASKS:
            init_acc = otp0.get(task, {}).get("accuracy", 0)
            info(f"Probe init {task}@{size}: {init_acc:.2f}")

    # Freeze experiment info (if available)
    for freeze_name in ["nano_freeze_L0", "nano_freeze_L1",
                        "small_freeze_L0", "small_freeze_L5", "small_freeze_L4L5"]:
        freeze_dir = ALGO_RESULTS / freeze_name
        if freeze_dir.exists():
            info(f"Freeze data present: {freeze_name}")

    # Exact concordance CI bounds would go here if bootstrap is run
    info("Concordance CI bounds: not computed (requires bootstrap)")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 80)
    print("PAPER CLAIMS VERIFICATION")
    print(f"Task classification: EASY={sorted(EASY_TASKS)}, HARD={sorted(HARD_TASKS)}")
    print(f"Acquisition definition: >= {ACQUISITION_THRESHOLD} for {ACQUISITION_SUSTAINED} "
          f"consecutive checkpoints")
    print(f"Data source: {'reference' if args.reference else 'fresh'}")
    print("=" * 80)

    # ── Run all checks ──

    check_top_down_propagation()
    check_hard_task_precursor_rate()
    check_collapse_before_acquisition()
    check_mod_floor_cv()
    check_mul_floor_increases()
    check_concordance()
    check_probe_exceeds_behavioral()
    check_pythia_cross_model_rho()
    check_pythia_proxy_prediction()
    check_acquisition_count()

    check_acquisition_step_tolerance()
    check_collapse_floor_means()
    check_layer_propagation_range()
    check_deep_to_shallow_probe_ratio()

    collect_info()

    # ── Output ──

    print("\nPATTERN CHECKS (must all pass):")
    for r in pattern_results:
        print(f"  [{r.status}] {r.name}: {r.detail}")

    print("\nTOLERANCE CHECKS:")
    for r in tolerance_results:
        print(f"  [{r.status}] {r.name}: {r.detail}")

    print("\nINFO (expected to differ):")
    for line in info_lines:
        print(f"  {line}")

    # ── Summary ──

    pat_pass = sum(1 for r in pattern_results if r.status == "PASS")
    pat_total = len(pattern_results)
    tol_pass = sum(1 for r in tolerance_results if r.status == "PASS")
    tol_total = len(tolerance_results)

    print(f"\nSUMMARY: {pat_pass}/{pat_total} pattern checks PASS, "
          f"{tol_pass}/{tol_total} tolerance checks PASS")

    if pat_pass < pat_total:
        print("\nFAILED PATTERN CHECKS:")
        for r in pattern_results:
            if r.status == "FAIL":
                print(f"  {r.name}: {r.detail}")
        sys.exit(1)
    else:
        print("\nAll pattern checks passed.")
        sys.exit(0)


if __name__ == "__main__":
    main()
