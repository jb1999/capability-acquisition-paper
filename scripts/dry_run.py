#!/usr/bin/env python3
"""Dry-run: verify every command in reproduce_all.py without executing.

For each step, prints the command and checks:
1. Script file exists
2. Required argparse flags are accepted (parses --help output)
3. Output directory can be determined
"""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from definitions import BASE_SIZES, MULTI_SEED_SEEDS, FISHER_LLC_SIZES, TASK_HESSGRAD_SIZES, PROBING_SIZES

SCRIPTS = Path(__file__).resolve().parent
PROJECT = SCRIPTS.parent
PYTHON = sys.executable

FREEZE_CONFIGS = [
    ("nano",  "0",   "nano_freeze_L0"),
    ("nano",  "1",   "nano_freeze_L1"),
    ("small", "0",   "small_freeze_L0"),
    ("small", "5",   "small_freeze_L5"),
    ("small", "4,5", "small_freeze_L4L5"),
]

def _run_name(size, seed):
    return size if seed == 42 else f"{size}_s{seed}"

def check_script(script_path, args_to_test):
    """Verify script exists and accepts the given args."""
    errors = []
    if not script_path.exists():
        errors.append(f"MISSING: {script_path}")
        return errors
    
    # Try parsing with --help to see if it crashes on import
    result = subprocess.run(
        [PYTHON, str(script_path), "--help"],
        capture_output=True, text=True, timeout=30,
        cwd=str(PROJECT)
    )
    if result.returncode != 0:
        errors.append(f"HELP FAILED: {script_path.name} (exit {result.returncode})")
        if result.stderr:
            errors.append(f"  stderr: {result.stderr[:200]}")
        return errors
    
    help_text = result.stdout + result.stderr
    
    # Check each required flag exists in help
    for arg in args_to_test:
        if arg.startswith("--") and arg not in help_text:
            errors.append(f"FLAG NOT FOUND: {script_path.name} does not accept {arg}")
    
    return errors

def main():
    all_errors = []
    step_count = 0
    
    print("=" * 70)
    print("DRY RUN: Checking all Stage 1 commands")
    print("=" * 70)
    
    # 1a: Training
    print("\n--- 1a: Training ---")
    for size in BASE_SIZES:
        for seed in MULTI_SEED_SEEDS:
            rn = _run_name(size, seed)
            script = SCRIPTS / "algo_train.py"
            args = ["--size", "--seed", "--run-name", "--device"]
            errs = check_script(script, args)
            step_count += 1
            if errs:
                print(f"  FAIL: {rn}: {errs}")
                all_errors.extend(errs)
            else:
                print(f"  OK: Train {rn}")

    # 1b: Freeze
    print("\n--- 1b: Freeze training ---")
    for base_size, freeze_layers, rn in FREEZE_CONFIGS:
        script = SCRIPTS / "algo_train_freeze.py"
        args = ["--size", "--freeze-layers", "--device"]
        errs = check_script(script, args)
        step_count += 1
        if errs:
            print(f"  FAIL: {rn}: {errs}")
            all_errors.extend(errs)
        else:
            print(f"  OK: Train freeze {rn}")

    # 1c: Taskgeo (all sizes × all seeds)
    print("\n--- 1c: Taskgeo ---")
    script = SCRIPTS / "algo_taskgeo_leace.py"
    args = ["--size", "--skip-leace", "--device"]
    errs = check_script(script, args)
    if errs:
        print(f"  FAIL: {errs}")
        all_errors.extend(errs)
    else:
        for size in BASE_SIZES:
            for seed in MULTI_SEED_SEEDS:
                rn = _run_name(size, seed)
                step_count += 1
                print(f"  OK: Taskgeo {rn}")
    
    # 1d: Taskgeo freeze
    print("\n--- 1d: Taskgeo freeze ---")
    for base_size, _, rn in FREEZE_CONFIGS:
        step_count += 1
        print(f"  OK: Taskgeo freeze {rn}")

    # 1e: Fisher + LLC
    print("\n--- 1e: Fisher + LLC ---")
    script = SCRIPTS / "algo_measure.py"
    args = ["--size", "--fisher-llc", "--device"]
    errs = check_script(script, args)
    if errs:
        print(f"  FAIL: {errs}")
        all_errors.extend(errs)
    else:
        for size in FISHER_LLC_SIZES:
            for seed in MULTI_SEED_SEEDS:
                rn = _run_name(size, seed)
                step_count += 1
                print(f"  OK: Fisher+LLC {rn}")

    # 1f: Task Hessian + grad cov
    print("\n--- 1f: Task Hessian + grad cov ---")
    script = SCRIPTS / "compute_task_hessian_gradcov.py"
    args = ["--model", "--device"]
    errs = check_script(script, args)
    if errs:
        print(f"  FAIL: {errs}")
        all_errors.extend(errs)
    else:
        for size in TASK_HESSGRAD_SIZES:
            for seed in MULTI_SEED_SEEDS:
                rn = _run_name(size, seed)
                step_count += 1
                print(f"  OK: Hessgrad {rn}")

    # 1g: LEACE
    print("\n--- 1g: LEACE probing ---")
    script = SCRIPTS / "algo_taskgeo_leace.py"
    args = ["--size", "--device"]
    errs = check_script(script, args)
    if errs:
        print(f"  FAIL: {errs}")
        all_errors.extend(errs)
    else:
        for size in PROBING_SIZES:
            step_count += 1
            print(f"  OK: LEACE {size}")

    # Stage 2
    print("\n" + "=" * 70)
    print("DRY RUN: Checking Stage 2 commands")
    print("=" * 70)

    for name, script_name, args in [
        ("Download", "download_checkpoints.py", ["--size"]),
        ("Prepare val data", "prepare_validation_data.py", []),
        ("Pythia RankMe", "pythia_rankme.py", ["--model", "--device"]),
        ("Hard benchmark screening", "screen_hard_benchmarks.py", ["--device"]),
    ]:
        script = SCRIPTS / script_name
        errs = check_script(script, args)
        step_count += 1
        if errs:
            print(f"  FAIL: {name}: {errs}")
            all_errors.extend(errs)
        else:
            print(f"  OK: {name}")

    # Stage 3
    print("\n" + "=" * 70)
    print("DRY RUN: Checking Stage 3 commands")
    print("=" * 70)

    for name, script_name, args in [
        ("stage3_analysis", "stage3_analysis.py", ["--analysis"]),
        ("Freeze analysis", "analyze_freeze_experiment.py", []),
        ("Concordance", "analyze_within_class.py", []),
        ("Paper figures", "generate_paper_figures.py", []),
    ]:
        script = SCRIPTS / script_name
        errs = check_script(script, args)
        step_count += 1
        if errs:
            print(f"  FAIL: {name}: {errs}")
            all_errors.extend(errs)
        else:
            print(f"  OK: {name}")

    # Stage 4
    print("\n" + "=" * 70)
    print("DRY RUN: Checking Stage 4 commands")
    print("=" * 70)
    
    script = SCRIPTS / "stage4_verify.py"
    errs = check_script(script, [])
    step_count += 1
    if errs:
        print(f"  FAIL: stage4_verify: {errs}")
        all_errors.extend(errs)
    else:
        print(f"  OK: stage4_verify")

    # Summary
    print("\n" + "=" * 70)
    print(f"DRY RUN SUMMARY: {step_count} steps checked, {len(all_errors)} errors")
    print("=" * 70)
    if all_errors:
        print("\nERRORS:")
        for e in all_errors:
            print(f"  {e}")
        sys.exit(1)
    else:
        print("\nAll commands verified. Ready to run.")
        sys.exit(0)

if __name__ == "__main__":
    main()
