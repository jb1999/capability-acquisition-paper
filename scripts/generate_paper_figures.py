#!/usr/bin/env python3
"""Export data as CSVs for TikZ/pgfplots paper figures.

Usage:
    uv run python scripts/generate_paper_figures.py

Produces CSVs in paper/data/ that the TikZ figures reference.
"""

import argparse
import json
import csv
import sys
from pathlib import Path
import numpy as np

# Project paths (resolved relative to this script)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--reference", action="store_true",
                     help="Read from reference results instead of fresh")
_args, _ = _parser.parse_known_args()

if _args.reference:
    ALGO_RESULTS = PROJECT_ROOT / "reference" / "algo"
    PYTHIA_RESULTS = PROJECT_ROOT / "reference" / "pythia"
else:
    ALGO_RESULTS = PROJECT_ROOT / "algo_experiment" / "results"
    PYTHIA_RESULTS = PROJECT_ROOT / "results"
DATA_DIR = PROJECT_ROOT / "paper" / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

SIZES = ["nano", "micro", "small", "medium", "large", "xlarge"]
SIZE_PARAMS = {"nano": "405K", "micro": "1.8M", "small": "7.4M", "medium": "25.2M", "large": "85M", "xlarge": "151M"}
TASKS = ["COPY", "REV", "CMP", "PAR", "ADD", "MOD", "SORT", "MUL"]
EASY_TASKS = {"COPY", "REV", "CMP", "PAR", "SORT"}
HARD_TASKS = {"ADD", "MOD", "MUL"}
BENCHMARK_ORDER = ["pile", "logical", "semantic", "factual", "syntactic", "icl", "arithmetic"]


def load_eval_data(size: str) -> dict:
    d = ALGO_RESULTS / size
    out = {}
    for f in sorted(d.glob("step_*.json")):
        if any(s in f.name for s in ("_taskgeo", "_fisher", "_geo", "_leace", "_hessgrad")):
            continue
        data = json.loads(f.read_text())
        out[data["step"]] = data
    return out


def load_taskgeo_data(size: str) -> dict:
    """Load taskgeo data. Falls back to _leace.json if no _taskgeo.json files."""
    d = ALGO_RESULTS / size
    out = {}
    for f in sorted(d.glob("step_*_taskgeo.json")):
        data = json.loads(f.read_text())
        out[data["step"]] = data
    if not out:
        for f in sorted(d.glob("step_*_leace.json")):
            data = json.loads(f.read_text())
            tg = data.get("taskgeo_recomputed", {})
            if tg:
                out[data["step"]] = {"step": data["step"], "repr_geometry": tg}
    return out


def load_fisher_data(size: str) -> dict:
    d = ALGO_RESULTS / size
    out = {}
    for f in sorted(d.glob("step_*_fisher.json")):
        data = json.loads(f.read_text())
        out[data["step"]] = data
    return out


def load_pythia_rankme(model: str) -> dict:
    d = PYTHIA_RESULTS / model / "rankme"
    out = {}
    for f in sorted(d.glob("step_*_rankme.json")):
        data = json.loads(f.read_text())
        step = data["step"]
        benchmarks = {}
        for bname, bdata in data["benchmarks"].items():
            benchmarks[bname] = bdata["rankme"]
            benchmarks[f"{bname}_per_layer"] = {
                k: v["rankme"] for k, v in bdata.get("per_layer", {}).items()
            }
        out[step] = benchmarks
    return out


def detect_emergence(eval_data: dict, task: str, level: int, threshold: float = 0.5, sustain: int = 3) -> int | None:
    key = f"{task}_L{level}"
    steps = sorted(eval_data.keys())
    consecutive = 0
    first_step = None
    for s in steps:
        acc = eval_data[s]["eval"].get(key, {}).get("accuracy", 0.0)
        if acc >= threshold:
            if consecutive == 0:
                first_step = s
            consecutive += 1
            if consecutive >= sustain:
                return first_step
        else:
            consecutive = 0
            first_step = None
    return None


# ─── Fig 1: Collapse floors ─────────────────────────────────────────────────

def export_fig1():
    """Export RankMe trajectories for hard tasks across scales (one CSV per task×size)."""
    print("Exporting Fig 1 data: collapse floors...")
    for task in ["MOD", "ADD", "SORT", "MUL"]:
        for size in SIZES:
            tg = load_taskgeo_data(size)
            if not tg:
                continue
            rows = []
            for step in sorted(tg.keys()):
                if step > 25000:
                    continue
                rm = tg[step].get("repr_geometry", {}).get(task, {}).get("rankme", "")
                if rm != "":
                    rows.append({"step": step, "rankme": f"{rm:.4f}"})
            _write_csv(DATA_DIR / f"fig1_{task.lower()}_{size}.csv", rows, ["step", "rankme"])

    # Also export emergence steps
    rows = []
    for size in SIZES:
        ev = load_eval_data(size)
        if not ev:
            continue
        for task in ["MOD", "ADD", "SORT", "MUL"]:
            em = detect_emergence(ev, task, 2)
            if em is not None:
                rows.append({"task": task, "size": size, "emergence_step": em})
    _write_csv(DATA_DIR / "fig1_emergence.csv", rows, ["task", "size", "emergence_step"])
    print("  -> fig1_*.csv")


# ─── Fig 2: Emergence map ───────────────────────────────────────────────────

def export_fig2():
    """Export emergence steps for all tasks × sizes."""
    print("Exporting Fig 2 data: emergence map...")
    rows = []
    for size in SIZES:
        ev = load_eval_data(size)
        if not ev:
            continue
        for task in TASKS:
            for level in [1, 2, 3]:
                em = detect_emergence(ev, task, level)
                rows.append({
                    "task": task,
                    "level": level,
                    "size": size,
                    "emergence_step": em if em is not None else "",
                    "difficulty": "easy" if task in EASY_TASKS else "hard",
                })
    _write_csv(DATA_DIR / "fig2_emergence_map.csv", rows,
               ["task", "level", "size", "emergence_step", "difficulty"])
    print("  -> fig2_emergence_map.csv")


# ─── Fig 3: Layer propagation ───────────────────────────────────────────────

def export_fig3():
    """Export per-layer RankMe at collapse and post-emergence."""
    print("Exporting Fig 3 data: layer propagation...")
    task = "MOD"
    n_layers = {"micro": 4, "small": 6, "medium": 8}
    rows = []

    for size in ["micro", "small", "medium"]:
        tg = load_taskgeo_data(size)
        if not tg:
            continue
        nl = n_layers[size]

        # Find collapse minimum (within first 1000 steps)
        best_step, best_val = None, float("inf")
        for step in sorted(tg.keys()):
            if step > 1000:
                break
            rm = tg[step].get("repr_geometry", {}).get(task, {}).get("rankme", float("inf"))
            if rm < best_val:
                best_val = rm
                best_step = step

        # Find post-emergence step (~10K after collapse)
        target = (best_step or 0) + 10000
        post_step = min(sorted(tg.keys()), key=lambda s: abs(s - target))

        for phase, step in [("collapse", best_step), ("post_emergence", post_step)]:
            if step is None or step not in tg:
                continue
            per_layer = tg[step].get("repr_geometry", {}).get(task, {}).get("per_layer", {})
            for li in range(nl):
                lkey = f"layer_{li}"
                rm = per_layer.get(lkey, {}).get("rankme", "")
                rows.append({
                    "size": size,
                    "phase": phase,
                    "step": step,
                    "layer": li,
                    "rankme": f"{rm:.4f}" if rm != "" else "",
                })

    _write_csv(DATA_DIR / "fig3_layer_propagation.csv", rows,
               ["size", "phase", "step", "layer", "rankme"])

    # Also write per-size-phase CSVs for pgfplots
    from collections import defaultdict
    grouped = defaultdict(list)
    for r in rows:
        key = f"{r['size']}_{r['phase']}"
        grouped[key].append({"layer": r["layer"], "rankme": r["rankme"]})
    for key, sub_rows in grouped.items():
        _write_csv(DATA_DIR / f"fig3_{key}.csv", sub_rows, ["layer", "rankme"])
    print("  -> fig3_layer_propagation.csv")


# ─── Fig 4: Geometric hierarchy ─────────────────────────────────────────────

def export_fig4():
    """Export timelines for MOD on nano (accuracy + RankMe + LLC)."""
    print("Exporting Fig 4 data: geometric hierarchy...")
    task = "MOD"
    size = "nano"

    # Behavioral
    ev = load_eval_data(size)
    rows_acc = []
    if ev:
        for step in sorted(ev.keys()):
            if step > 25000:
                continue
            acc = ev[step]["eval"].get(f"{task}_L2", {}).get("accuracy", "")
            rows_acc.append({"step": step, "accuracy": f"{acc:.4f}" if acc != "" else ""})
    _write_csv(DATA_DIR / "fig4_accuracy.csv", rows_acc, ["step", "accuracy"])

    # RankMe
    tg = load_taskgeo_data(size)
    rows_rm = []
    if tg:
        for step in sorted(tg.keys()):
            if step > 25000:
                continue
            rm = tg[step].get("repr_geometry", {}).get(task, {}).get("rankme", "")
            rows_rm.append({"step": step, "rankme": f"{rm:.4f}" if rm != "" else ""})
    _write_csv(DATA_DIR / "fig4_rankme.csv", rows_rm, ["step", "rankme"])

    # LLC
    fi = load_fisher_data(size)
    rows_llc = []
    if fi:
        for step in sorted(fi.keys()):
            if step > 25000:
                continue
            llc_val = fi[step].get("llc", {}).get(task, {}).get("llc", "")
            rows_llc.append({"step": step, "llc": f"{llc_val:.4f}" if llc_val != "" else ""})
    _write_csv(DATA_DIR / "fig4_llc.csv", rows_llc, ["step", "llc"])

    print("  -> fig4_*.csv")


# ─── Fig 5: Prediction limits ───────────────────────────────────────────────

def export_fig5():
    """Export scatter data (collapse floor vs emergence) and concordance values."""
    print("Exporting Fig 5 data: prediction limits...")
    rows = []
    for size in SIZES:
        tg = load_taskgeo_data(size)
        ev = load_eval_data(size)
        if not tg or not ev:
            continue
        for task in TASKS:
            floor_rm = float("inf")
            for step in sorted(tg.keys()):
                rm = tg[step].get("repr_geometry", {}).get(task, {}).get("rankme", float("inf"))
                if rm < floor_rm:
                    floor_rm = rm
            em_step = detect_emergence(ev, task, 2)
            if em_step is not None and floor_rm < float("inf"):
                rows.append({
                    "task": task,
                    "size": size,
                    "collapse_floor": f"{floor_rm:.4f}",
                    "emergence_step": em_step,
                    "difficulty": "easy" if task in EASY_TASKS else "hard",
                })
    _write_csv(DATA_DIR / "fig5_scatter.csv", rows,
               ["task", "size", "collapse_floor", "emergence_step", "difficulty"])

    # Concordance values (verified by verify_paper_claims.py, 0.5/3 definition, SORT=easy)
    conc = [
        {"category": "Cross-class", "concordance": 93},
        {"category": "Within-hard", "concordance": 69},
        {"category": "Within-easy", "concordance": 52},
        {"category": "Swap test", "concordance": 26},
    ]
    _write_csv(DATA_DIR / "fig5_concordance.csv", conc, ["category", "concordance"])
    print("  -> fig5_*.csv")


# ─── Fig 6: Pythia validation ───────────────────────────────────────────────

def export_fig6():
    """Export Pythia RankMe trajectories and final ordering."""
    print("Exporting Fig 6 data: Pythia validation...")

    for model in ["160m", "410m"]:
        rm_data = load_pythia_rankme(model)
        if not rm_data:
            continue
        rows = []
        for step in sorted(rm_data.keys()):
            row = {"step": step}
            for bname in BENCHMARK_ORDER:
                val = rm_data[step].get(bname, "")
                row[bname] = f"{val:.4f}" if val != "" else ""
            rows.append(row)
        _write_csv(DATA_DIR / f"fig6_pythia_{model}.csv", rows, ["step"] + BENCHMARK_ORDER)

    # Final ordering comparison
    rows = []
    for model in ["160m", "410m"]:
        rm_data = load_pythia_rankme(model)
        if not rm_data:
            continue
        last_step = max(rm_data.keys())
        for bname in BENCHMARK_ORDER:
            val = rm_data[last_step].get(bname, "")
            rows.append({
                "model": model,
                "benchmark": bname,
                "rankme": f"{val:.4f}" if val != "" else "",
            })
    _write_csv(DATA_DIR / "fig6_final_ordering.csv", rows, ["model", "benchmark", "rankme"])

    # Per-model final values for bar chart
    for model in ["160m", "410m"]:
        rm_data = load_pythia_rankme(model)
        if not rm_data:
            continue
        last_step = max(rm_data.keys())
        bar_rows = []
        for idx, bname in enumerate(BENCHMARK_ORDER):
            val = rm_data[last_step].get(bname, "")
            bar_rows.append({
                "idx": idx,
                "benchmark": bname,
                "rankme": f"{val:.4f}" if val != "" else "",
            })
        _write_csv(DATA_DIR / f"fig6_final_{model}.csv", bar_rows, ["idx", "benchmark", "rankme"])
    print("  -> fig6_*.csv")


# ─── Utils ───────────────────────────────────────────────────────────────────

def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    print(f"Exporting figure data to {DATA_DIR}/")
    print("=" * 60)
    export_fig1()
    export_fig2()
    export_fig3()
    export_fig4()
    export_fig5()
    export_fig6()
    print("=" * 60)
    print(f"All data exported. Now compile LaTeX to generate figures.")


if __name__ == "__main__":
    main()
