#!/usr/bin/env python3
"""Master reproduction script: regenerate all paper results from scratch.

Fresh results are written to algo_experiment/results/ and results/.
Pre-computed reference results live in reference/ for comparison in Stage 4.

Stages:
  1  Algorithmic experiment  (~140 GPU-hours with 3 seeds)
     1a  Train 6 base models × 3 seeds (42=paper, 123, 7=validation)
     1b  Train 5 freeze variants (seed=42 only)
     1c  Taskgeo (RankMe + per-layer RankMe) for all sizes × all seeds
     1d  Taskgeo for freeze variants
     1e  Fisher + LLC for nano × 3 seeds
     1f  Task-specific Hessian + grad cov for nano × 3 seeds
     1g  LEACE probing for nano through large (seed=42 only)
  2  Pythia analysis         (~45 GPU-hours)
     2a  Download Pythia checkpoints
     2b  Task-specific RankMe for 160M, 410M, 2.8B
     2c  Hard benchmark screening + RankMe
     2d  (Optional) Coarse/medium pipeline for 160M, 410M
  3  Analysis & figures      (CPU, ~5 min)
  4  Verification            (CPU, ~2 min)

Usage:
    # Quick smoke test (~30 min, nano seed=42 only)
    uv run python scripts/reproduce_all.py --stage 1 --size nano --device cuda:0

    # Full reproduction — one stage at a time
    uv run python scripts/reproduce_all.py --stage 1 --device cuda:0
    uv run python scripts/reproduce_all.py --stage 2 --device cuda:0
    uv run python scripts/reproduce_all.py --stage 3
    uv run python scripts/reproduce_all.py --stage 4

    # Split across GPUs
    uv run python scripts/reproduce_all.py --stage 1 --size nano micro small --device cuda:0
    uv run python scripts/reproduce_all.py --stage 1 --size medium large --device cuda:0
    uv run python scripts/reproduce_all.py --stage 1 --size xlarge --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Guard against MKL multi-threading bugs on some CPUs (affects Fisher matmul)
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

# Import all constants from definitions.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from definitions import (
    BASE_SIZES,
    FISHER_LLC_SIZES,
    FREEZE_RUNS,
    MULTI_SEED_SEEDS,
    PROBING_SIZES,
    PYTHIA_MODELS,
    TASK_HESSGRAD_SIZES,
)

# All paths relative to PROJECT_ROOT. Scripts are run with cwd=PROJECT_ROOT.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = PROJECT_ROOT / "scripts"
TIMING_LOG = PROJECT_ROOT / "timing_log.json"

# Algo experiment paths (cwd-relative, used for done_markers and status checks)
ALGO_CKPT = Path("algo_experiment/checkpoints")
ALGO_RESULTS = Path("algo_experiment/results")

# Freeze configs: (base_size, freeze_layers_str, run_name)
FREEZE_CONFIGS = [
    ("nano",  "0",   "nano_freeze_L0"),
    ("nano",  "1",   "nano_freeze_L1"),
    ("small", "0",   "small_freeze_L0"),
    ("small", "5",   "small_freeze_L5"),
    ("small", "4,5", "small_freeze_L4L5"),
]


# ── Timing log ────────────────────────────────────────────────────────────────

_timing_entries: list[dict] = []
_current_stage = "1"


def _load_timing_log() -> list[dict]:
    global _timing_entries
    if TIMING_LOG.exists():
        try:
            _timing_entries = json.loads(TIMING_LOG.read_text())
        except (json.JSONDecodeError, OSError):
            _timing_entries = []
    return _timing_entries


def _save_timing_log():
    TIMING_LOG.write_text(json.dumps(_timing_entries, indent=2) + "\n")


def _log_timing(stage: str, step: str, elapsed_sec: float, ok: bool):
    _timing_entries.append({
        "stage": stage,
        "step": step,
        "elapsed_sec": round(elapsed_sec, 1),
        "elapsed_min": round(elapsed_sec / 60, 2),
        "status": "OK" if ok else "FAILED",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    _save_timing_log()


# ── Helpers ───────────────────────────────────────────────────────────────────


def run(cmd: list[str], desc: str, cwd: str | None = None,
        done_marker: Path | None = None) -> bool:
    """Run a command, streaming output. Returns True on success.

    If done_marker is provided and exists, the step is skipped (safe restart).
    On success, the done_marker is written so future restarts skip this step.
    """
    if done_marker and done_marker.exists():
        print(f"\n  [SKIP] {desc} (already done: {done_marker})")
        _log_timing(_current_stage, desc, 0.0, True)
        return True

    run_cwd = cwd or str(PROJECT_ROOT)
    print(f"\n{'='*70}")
    print(f"  {desc}")
    print(f"  cwd: {run_cwd}")
    print(f"  $ {' '.join(cmd)}")
    print(f"{'='*70}\n")
    t0 = time.time()
    result = subprocess.run(cmd, cwd=run_cwd)
    elapsed = time.time() - t0
    ok = result.returncode == 0
    status = "OK" if ok else "FAILED"
    print(f"\n  [{status}] {desc} ({elapsed/60:.1f} min)")
    _log_timing(_current_stage, desc, elapsed, ok)

    # Write done marker on success
    if ok and done_marker:
        done_marker.parent.mkdir(parents=True, exist_ok=True)
        done_marker.write_text(f"completed at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    return ok


def py(*args: str) -> list[str]:
    """Build a python command list using the current interpreter."""
    return [sys.executable, *args]


def _run_name(size: str, seed: int) -> str:
    """Canonical run name: 'nano' for seed=42, 'nano_s123' for seed=123."""
    return size if seed == 42 else f"{size}_s{seed}"


# ── Stage 1: Algorithmic Experiment ───────────────────────────────────────────


def stage1(device: str, sizes: list[str]) -> list[tuple[str, bool]]:
    """Train models, run geometric measures, freeze experiment, LEACE."""
    results = []
    algo_results = ALGO_RESULTS

    # 1a. Train base models (3 seeds each)
    print(f"\n{'#'*70}")
    print("  Stage 1a: Train base models (3 seeds per size)")
    print(f"{'#'*70}")
    for size in sizes:
        for seed in MULTI_SEED_SEEDS:
            rn = _run_name(size, seed)
            marker = algo_results / rn / "training_done.flag"
            ok = run(
                py(str(SCRIPTS / "algo_train.py"),
                   "--size", size, "--seed", str(seed),
                   "--run-name", rn, "--device", device),
                f"1a: Train {rn} (seed={seed})",
                done_marker=marker,
            )
            results.append((f"train_{rn}", ok))

    # 1b. Train freeze variants (seed=42 only)
    print(f"\n{'#'*70}")
    print("  Stage 1b: Train freeze variants")
    print(f"{'#'*70}")
    freeze_configs = [c for c in FREEZE_CONFIGS if c[0] in sizes]
    for base_size, freeze_layers, rn in freeze_configs:
        marker = algo_results / rn / "training_done.flag"
        ok = run(
            py(str(SCRIPTS / "algo_train_freeze.py"),
               "--size", base_size,
               "--freeze-layers", freeze_layers,
               "--device", device),
            f"1b: Train freeze variant {rn}",
            done_marker=marker,
        )
        results.append((f"train_{rn}", ok))

    # 1c. Taskgeo (RankMe + per-layer RankMe) for all sizes × all seeds
    #     Uses algo_taskgeo_leace.py --skip-leace (NOT algo_measure.py)
    print(f"\n{'#'*70}")
    print("  Stage 1c: Taskgeo for base models + seeds")
    print(f"{'#'*70}")
    for size in sizes:
        for seed in MULTI_SEED_SEEDS:
            rn = _run_name(size, seed)
            marker = algo_results / rn / "taskgeo_done.flag"
            ok = run(
                py(str(SCRIPTS / "algo_taskgeo_leace.py"),
                   "--size", rn, "--skip-leace", "--device", device),
                f"1c: Taskgeo for {rn}",
                done_marker=marker,
            )
            results.append((f"taskgeo_{rn}", ok))

    # 1d. Taskgeo for freeze variants
    #     Uses algo_taskgeo_leace.py --skip-leace (NOT algo_measure.py)
    print(f"\n{'#'*70}")
    print("  Stage 1d: Taskgeo for freeze variants")
    print(f"{'#'*70}")
    for base_size, freeze_layers, rn in freeze_configs:
        marker = algo_results / rn / "taskgeo_done.flag"
        ok = run(
            py(str(SCRIPTS / "algo_taskgeo_leace.py"),
               "--size", rn, "--skip-leace", "--device", device),
            f"1d: Taskgeo for freeze variant {rn}",
            done_marker=marker,
        )
        results.append((f"taskgeo_{rn}", ok))

    # 1e. Fisher + LLC for nano × 3 seeds
    #     Uses algo_measure.py --fisher-llc (this flag exists)
    print(f"\n{'#'*70}")
    print("  Stage 1e: Fisher + LLC (all seeds)")
    print(f"{'#'*70}")
    fisher_sizes = [s for s in sizes if s in FISHER_LLC_SIZES]
    for size in fisher_sizes:
        for seed in MULTI_SEED_SEEDS:
            rn = _run_name(size, seed)
            marker = algo_results / rn / "fisher_llc_done.flag"
            ok = run(
                py(str(SCRIPTS / "algo_measure.py"),
                   "--size", rn, "--fisher-llc", "--device", device),
                f"1e: Fisher + LLC for {rn}",
                done_marker=marker,
            )
            results.append((f"fisher_llc_{rn}", ok))

    # 1f. Task-specific Hessian + grad cov for nano × 3 seeds
    #     compute_task_hessian_gradcov.py needs --model and --device args
    print(f"\n{'#'*70}")
    print("  Stage 1f: Task-specific Hessian + grad covariance (all seeds)")
    print(f"{'#'*70}")
    hessgrad_sizes = [s for s in sizes if s in TASK_HESSGRAD_SIZES]
    for size in hessgrad_sizes:
        for seed in MULTI_SEED_SEEDS:
            rn = _run_name(size, seed)
            marker = algo_results / rn / "hessgrad_done.flag"
            ok = run(
                py(str(SCRIPTS / "compute_task_hessian_gradcov.py"),
                   "--model", rn, "--device", device),
                f"1f: Task Hessian + grad cov for {rn}",
                done_marker=marker,
            )
            results.append((f"hessgrad_{rn}", ok))

    # 1g. LEACE probing for nano through large (seed=42 only)
    #     Sparse schedule: dense in emergence window, thin tail.
    #     nano/micro/small (100K steps): 24 checkpoints
    #     medium/large (200K steps): 25 checkpoints
    LEACE_STEPS_100K = [
        0, 100, 200, 300, 400, 500, 600, 700, 800, 900,
        1000, 1100, 1200, 1300, 1400, 1500, 1800, 2000,
        2500, 3000, 5000, 10000, 50000, 100000,
    ]
    LEACE_STEPS_200K = LEACE_STEPS_100K[:-1] + [50000, 200000]
    print(f"\n{'#'*70}")
    print("  Stage 1g: LEACE probing (seed=42 only, sparse schedule)")
    print(f"{'#'*70}")
    leace_sizes = [s for s in sizes if s in PROBING_SIZES]
    for size in leace_sizes:
        marker = algo_results / size / "leace_done.flag"
        steps = LEACE_STEPS_200K if size in ("medium", "large") else LEACE_STEPS_100K
        steps_str = [str(s) for s in steps]
        ok = run(
            py(str(SCRIPTS / "algo_taskgeo_leace.py"),
               "--size", size, "--steps", *steps_str, "--device", device),
            f"1g: LEACE probing for {size} ({len(steps)} checkpoints)",
            done_marker=marker,
        )
        results.append((f"leace_{size}", ok))

    return results


# ── Stage 2: Pythia Analysis ─────────────────────────────────────────────────


def stage2(device: str, skip_download: bool, skip_optional: bool) -> list[tuple[str, bool]]:
    """Download Pythia checkpoints, run RankMe + screening."""
    results = []
    pythia_results = PROJECT_ROOT / "results"

    # 2.8B: only the 72 checkpoints used in the paper
    PYTHIA_2_8B_STEPS = [
        0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512,
        1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000,
        15000, 20000, 25000, 30000, 35000, 40000, 45000, 50000,
        51000, 52000, 53000, 54000, 55000, 56000, 57000, 58000, 59000,
        60000, 61000, 62000, 63000, 64000, 65000, 66000, 67000, 68000,
        69000, 70000, 71000, 72000, 73000, 74000, 75000, 76000, 77000,
        78000, 79000, 80000, 85000, 90000, 95000, 100000, 105000,
        110000, 115000, 120000, 125000, 130000, 135000, 140000, 143000,
    ]

    # 2a. Download checkpoints
    print(f"\n{'#'*70}")
    print("  Stage 2a: Download Pythia checkpoints")
    print(f"{'#'*70}")
    if not skip_download:
        for model in ["160m", "410m"]:
            marker = pythia_results / model / "download_done.flag"
            ok = run(
                py(str(SCRIPTS / "download_checkpoints.py"), "--size", model),
                f"2a: Download Pythia {model} checkpoints",
                done_marker=marker,
            )
            results.append((f"download_{model}", ok))

        marker = pythia_results / "2.8b" / "download_done.flag"
        ok = run(
            py(str(SCRIPTS / "download_checkpoints.py"), "--size", "2.8b",
               "--steps", *[str(s) for s in PYTHIA_2_8B_STEPS]),
            f"2a: Download Pythia 2.8B checkpoints ({len(PYTHIA_2_8B_STEPS)} steps)",
            done_marker=marker,
        )
        results.append(("download_2.8b", ok))

        ok = run(
            py(str(SCRIPTS / "prepare_validation_data.py")),
            "2a: Prepare validation data",
        )
        results.append(("prepare_val_data", ok))
    else:
        print("  [SKIP] Downloads skipped (--skip-download)")

    # 2b. Task-specific RankMe on Pythia
    #     160M/410M: all 154 standard Pythia steps
    #     2.8B: 72 steps only (subset used in paper)
    print(f"\n{'#'*70}")
    print("  Stage 2b: Task-specific RankMe for Pythia")
    print(f"{'#'*70}")
    for model in ["160m", "410m"]:
        marker = pythia_results / model / "rankme_done.flag"
        ok = run(
            py(str(SCRIPTS / "pythia_rankme.py"),
               "--model", model, "--device", device),
            f"2b: Pythia RankMe {model} (154 steps)",
            done_marker=marker,
        )
        results.append((f"rankme_{model}", ok))

    marker = pythia_results / "2.8b" / "rankme_done.flag"
    ok = run(
        py(str(SCRIPTS / "pythia_rankme.py"),
           "--model", "2.8b",
           "--steps", *[str(s) for s in PYTHIA_2_8B_STEPS],
           "--device", device),
        f"2b: Pythia RankMe 2.8B ({len(PYTHIA_2_8B_STEPS)} steps)",
        done_marker=marker,
    )
    results.append(("rankme_2.8b", ok))

    # 2c. Hard benchmark screening (410M + 2.8B) + hard RankMe
    print(f"\n{'#'*70}")
    print("  Stage 2c: Hard benchmark screening + hard RankMe")
    print(f"{'#'*70}")
    for model in ["410m", "2.8b"]:
        marker = pythia_results / model / "screening_done.flag"
        ok = run(
            py(str(SCRIPTS / "screen_hard_benchmarks.py"),
               "--model", model, "--device", device),
            f"2c: Hard benchmark screening {model}",
            done_marker=marker,
        )
        results.append((f"screen_{model}", ok))

        marker = pythia_results / model / "rankme_hard_done.flag"
        steps_args = []
        if model == "2.8b":
            steps_args = ["--steps", *[str(s) for s in PYTHIA_2_8B_STEPS]]
        ok = run(
            py(str(SCRIPTS / "pythia_rankme_hard.py"),
               "--model", model, *steps_args, "--device", device),
            f"2c: Hard RankMe {model}",
            done_marker=marker,
        )
        results.append((f"rankme_hard_{model}", ok))

    # 2d. (Optional) Coarse pipeline — loss barriers, param stats
    #     This produces negative results (Hessian/loss barriers don't precede acquisition).
    #     Skip with --skip-optional.
    if not skip_optional:
        print(f"\n{'#'*70}")
        print("  Stage 2d: Coarse + medium pipeline (optional)")
        print(f"{'#'*70}")
        for model in ["160m", "410m"]:
            # Create task queue
            marker = pythia_results / model / f"coarse_queue_done.flag"
            ok = run(
                py("-m", "geometric.orchestrate", "create",
                   "--model", model, "--phase", "coarse"),
                f"2d: Create coarse queue for {model}",
                done_marker=marker,
            )
            results.append((f"coarse_queue_{model}", ok))

            # Run worker (worker gets tasks from queue, no --model/--phase needed)
            marker = pythia_results / model / f"coarse_worker_done.flag"
            ok = run(
                py("-m", "geometric.worker", "--device", device),
                f"2d: Run coarse worker for {model}",
                done_marker=marker,
            )
            results.append((f"coarse_worker_{model}", ok))

            # Medium (Hessian) queue + worker
            marker = pythia_results / model / f"medium_queue_done.flag"
            ok = run(
                py("-m", "geometric.orchestrate", "create",
                   "--model", model, "--phase", "medium"),
                f"2d: Create medium queue for {model}",
                done_marker=marker,
            )
            results.append((f"medium_queue_{model}", ok))

            marker = pythia_results / model / f"medium_worker_done.flag"
            ok = run(
                py("-m", "geometric.worker", "--device", device),
                f"2d: Run medium worker for {model}",
                done_marker=marker,
            )
            results.append((f"medium_worker_{model}", ok))
    else:
        print("  [SKIP] Stage 2d (coarse/medium pipeline) skipped (--skip-optional)")

    return results


# ── Stage 3: Analysis & Figures ──────────────────────────────────────────────

def stage3() -> list[tuple[str, bool]]:
    """Run all CPU analysis scripts and generate paper figures."""
    results = []

    # 3a. Generate all paper numbers
    print(f"\n{'#'*70}")
    print("  Stage 3a: Generate all paper numbers")
    print(f"{'#'*70}")
    ok = run(
        py(str(SCRIPTS / "paper_numbers.py"), "--section", "all"),
        "3a: Generate all paper numbers (paper_numbers.py)",
    )
    results.append(("paper_numbers", ok))

    # 3b. Freeze experiment analysis
    print(f"\n{'#'*70}")
    print("  Stage 3b: Freeze experiment analysis")
    print(f"{'#'*70}")
    ok = run(
        py(str(SCRIPTS / "analyze_freeze_experiment.py")),
        "3b: Freeze experiment analysis",
    )
    results.append(("freeze_analysis", ok))

    # 3c. Within-class concordance
    print(f"\n{'#'*70}")
    print("  Stage 3c: Within-class concordance")
    print(f"{'#'*70}")
    ok = run(
        py(str(SCRIPTS / "analyze_within_class.py")),
        "3c: Within-class concordance analysis",
    )
    results.append(("within_class", ok))

    # 3d. Generate paper figure CSVs
    print(f"\n{'#'*70}")
    print("  Stage 3d: Generate paper figures")
    print(f"{'#'*70}")
    ok = run(
        py(str(SCRIPTS / "generate_paper_figures.py")),
        "3d: Generate paper figure data",
    )
    results.append(("paper_figures", ok))

    return results


# ── Stage 4: Verification ────────────────────────────────────────────────────

def stage4() -> list[tuple[str, bool]]:
    """Verify fresh results against paper claims."""
    results = []

    # 4a. Verify paper claims
    print(f"\n{'#'*70}")
    print("  Stage 4a: Verify paper claims")
    print(f"{'#'*70}")
    ok = run(
        py(str(SCRIPTS / "verify_paper_claims.py")),
        "4a: Verify paper claims (verify_paper_claims.py)",
    )
    results.append(("verify_claims", ok))

    return results


# ── Main ─────────────────────────────────────────────────────────────────────

def print_summary(stage_name: str, results: list[tuple[str, bool]]) -> bool:
    passed = sum(1 for _, ok in results if ok)
    total = len(results)
    print(f"\n{'='*70}")
    print(f"  {stage_name} Summary: {passed}/{total} passed")
    print(f"{'='*70}")
    for name, ok in results:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}")
    print()
    return passed == total


def print_timing_summary():
    print(f"\n{'='*70}")
    print(f"  Timing Summary (from {TIMING_LOG.name})")
    print(f"{'='*70}")
    print(f"  {'Stage':<10} {'Step':<50} {'Time':>10} {'Status':>8}")
    print(f"  {'-'*10} {'-'*50} {'-'*10} {'-'*8}")
    for entry in _timing_entries:
        t = entry['elapsed_min']
        unit = "min" if t < 60 else "hrs"
        val = t if t < 60 else t / 60
        print(f"  {str(entry['stage']):<10} {entry['step']:<50} {val:>8.1f} {unit}  {entry['status']:>6}")
    print(f"\n  Log saved to: {TIMING_LOG}")


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce all paper results from scratch",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick smoke test (~30 min)
  %(prog)s --stage 1 --size nano --device cuda:0

  # Full Stage 1 (~140 GPU-hours with 3 seeds)
  %(prog)s --stage 1 --device cuda:0

  # Pythia analysis
  %(prog)s --stage 2 --skip-download --device cuda:0

  # Analysis + verification (CPU only)
  %(prog)s --stage 3
  %(prog)s --stage 4

  # Split across GPUs
  %(prog)s --stage 1 --size nano micro small --device cuda:0
  %(prog)s --stage 1 --size medium large --device cuda:0
  %(prog)s --stage 1 --size xlarge --device cuda:0
""",
    )
    parser.add_argument("--stage", type=int, choices=[1, 2, 3, 4], required=True,
                        help="Stage to run (1=algo, 2=Pythia, 3=analysis, 4=verify)")
    parser.add_argument("--device", default="cuda:0",
                        help="GPU device (default: cuda:0)")
    parser.add_argument("--size", nargs="+", default=None,
                        choices=BASE_SIZES,
                        help="Restrict Stage 1 to specific sizes (default: all)")
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip Pythia checkpoint download in Stage 2")
    parser.add_argument("--skip-optional", action="store_true",
                        help="Skip optional sub-stages (e.g., 2d coarse/medium pipeline)")
    args = parser.parse_args()

    global _current_stage
    os.chdir(PROJECT_ROOT)
    _load_timing_log()

    # Log paths so there's no ambiguity about what's being used
    print(f"{'='*70}")
    print(f"  REPRODUCE ALL — Path Configuration")
    print(f"{'='*70}")
    print(f"  PROJECT_ROOT:  {PROJECT_ROOT.resolve()}")
    print(f"  cwd:           {Path.cwd().resolve()}")
    print(f"  SCRIPTS:       {SCRIPTS.resolve()}")
    print(f"  ALGO_CKPT:     {(Path.cwd() / ALGO_CKPT).resolve()}")
    print(f"  ALGO_RESULTS:  {(Path.cwd() / ALGO_RESULTS).resolve()}")
    print(f"  python:        {sys.executable}")
    print(f"{'='*70}\n")

    # Sanity check: cwd must be the project root
    if not (Path.cwd() / "src" / "geometric").is_dir():
        print("ERROR: cwd does not look like the project root.")
        print(f"  Expected src/geometric/ to exist in {Path.cwd()}")
        print(f"  Run this script from the project root directory.")
        sys.exit(1)

    t0 = time.time()
    all_ok = True

    if args.stage == 1:
        _current_stage = "1"
        sizes = args.size if args.size else BASE_SIZES
        results = stage1(args.device, sizes)
        all_ok = print_summary("Stage 1: Algorithmic Experiment", results)

    elif args.stage == 2:
        _current_stage = "2"
        results = stage2(args.device, args.skip_download, args.skip_optional)
        all_ok = print_summary("Stage 2: Pythia Analysis", results)

    elif args.stage == 3:
        _current_stage = "3"
        results = stage3()
        all_ok = print_summary("Stage 3: Analysis & Figures", results)

    elif args.stage == 4:
        _current_stage = "4"
        results = stage4()
        all_ok = print_summary("Stage 4: Verification", results)

    total_sec = time.time() - t0
    _log_timing(_current_stage, f"STAGE {args.stage} TOTAL", total_sec, all_ok)
    print_timing_summary()

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
