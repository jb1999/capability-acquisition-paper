#!/usr/bin/env python3
"""Analyze LEACE probing results across all model sizes.

Produces tables and summary statistics for:
1. Output token probing trajectories (hidden learning before emergence)
2. Per-layer probe accuracy (top-down propagation evidence)
3. LEACE erasure effect on RankMe
4. RankMe sanity check summary

Usage:
    uv run python scripts/analyze_leace_probing.py
    uv run python scripts/analyze_leace_probing.py --size nano
    uv run python scripts/analyze_leace_probing.py --csv  # export CSVs
"""
import argparse
import json
import glob
import re
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "algo_experiment" / "results"

TASKS = ['COPY', 'REV', 'CMP', 'PAR', 'SORT', 'ADD', 'MOD', 'MUL']
EASY_TASKS = {'COPY', 'REV', 'CMP', 'PAR', 'SORT'}
HARD_TASKS = {'ADD', 'MOD', 'MUL'}
SIZES = ['nano', 'micro', 'small', 'medium', 'large', 'xlarge']

MODEL_LAYERS = {'nano': 2, 'micro': 4, 'small': 6, 'medium': 8, 'large': 12, 'xlarge': 12}


def load_eval_data(size):
    """Load eval accuracy trajectories for a model size."""
    pattern = str(RESULTS_DIR / size / "step_*.json")
    files = sorted([f for f in glob.glob(pattern)
                    if re.match(r'.*/step_\d+\.json$', f)])

    eval_traj = {t: {} for t in TASKS}
    for f in files:
        d = json.load(open(f))
        step = d['step']
        ev = d.get('eval', {})
        for t in TASKS:
            best_acc = 0
            for level in range(1, 5):
                key = f'{t}_L{level}'
                if key in ev:
                    best_acc = max(best_acc, ev[key].get('accuracy', 0))
            eval_traj[t][step] = best_acc
    return eval_traj


def find_emergence(eval_traj, threshold=0.5, sustained=3):
    """Find emergence step for each task."""
    emergence = {}
    for t in TASKS:
        steps_sorted = sorted(eval_traj[t].keys())
        count = 0
        for i, s in enumerate(steps_sorted):
            if eval_traj[t][s] >= threshold:
                count += 1
                if count >= sustained:
                    emergence[t] = steps_sorted[i - sustained + 1]
                    break
            else:
                count = 0
        if t not in emergence:
            emergence[t] = None
    return emergence


def load_leace_data(size):
    """Load LEACE probing results for a model size."""
    pattern = str(RESULTS_DIR / size / "step_*_leace.json")
    files = sorted(glob.glob(pattern))

    results = []
    for f in files:
        d = json.load(open(f))
        results.append(d)
    return results


def analyze_hidden_learning(size, eval_traj, emergence, leace_data):
    """Analyze hidden learning: probe accuracy before behavioral emergence."""
    print(f"\n{'='*70}")
    print(f"  {size.upper()}: HIDDEN LEARNING ANALYSIS")
    print(f"{'='*70}")

    n_layers = MODEL_LAYERS[size]

    # Build probe trajectories
    probe_final = {t: {} for t in TASKS}
    probe_layers = {t: {f'layer_{i}': {} for i in range(n_layers)} for t in TASKS}

    for d in leace_data:
        step = d['step']
        otp = d.get('output_token_probing', {})
        final = otp.get('final_layer', {})
        per_layer = otp.get('per_layer', {})

        for t in TASKS:
            if t in final:
                probe_final[t][step] = final[t]['accuracy']
            for lname in per_layer:
                if t in per_layer[lname]:
                    probe_layers[t][lname][step] = per_layer[lname][t]['accuracy']

    # Get chance levels from first checkpoint
    chance = {}
    if leace_data:
        otp = leace_data[0].get('output_token_probing', {}).get('final_layer', {})
        for t in TASKS:
            chance[t] = otp.get(t, {}).get('chance', 0)

    # Table 1: Hidden learning summary
    print(f"\n--- Training-Driven Hidden Learning (final layer) ---")
    print(f"{'Task':>6s}  {'Chance':>7s}  {'Init':>7s}  {'PreEm':>7s}  {'Delta':>7s}  {'EmStep':>7s}  {'EvalPre':>7s}  {'Class':>5s}")

    hidden_learning = {}
    for t in TASKS:
        es = emergence.get(t)
        init_probe = probe_final[t].get(0, float('nan'))
        ch = chance.get(t, 0)
        cls = 'easy' if t in EASY_TASKS else 'hard'

        if es is None:
            print(f"{t:>6s}  {ch:7.3f}  {init_probe:7.3f}  {'N/A':>7s}  {'N/A':>7s}  {'N/A':>7s}  {'N/A':>7s}  {cls:>5s}")
            continue

        pre_steps = sorted([s for s in probe_final[t] if s < es])
        pre_step = pre_steps[-1] if pre_steps else 0
        pre_probe = probe_final[t].get(pre_step, float('nan'))
        delta = pre_probe - init_probe
        eval_pre = eval_traj[t].get(pre_step, float('nan'))

        hidden_learning[t] = {
            'chance': ch, 'init': init_probe, 'pre_emerge': pre_probe,
            'delta': delta, 'emerge_step': es, 'eval_pre': eval_pre,
        }

        print(f"{t:>6s}  {ch:7.3f}  {init_probe:7.3f}  {pre_probe:7.3f}  {delta:+7.3f}  {es:7d}  {eval_pre:7.3f}  {cls:>5s}")

    # Summary stats
    hard_deltas = [hidden_learning[t]['delta'] for t in HARD_TASKS if t in hidden_learning]
    easy_deltas = [hidden_learning[t]['delta'] for t in EASY_TASKS if t in hidden_learning]
    if hard_deltas:
        print(f"\n  Hard task mean delta: {np.mean(hard_deltas):+.3f} (tasks: {', '.join(t for t in HARD_TASKS if t in hidden_learning)})")
    if easy_deltas:
        print(f"  Easy task mean delta: {np.mean(easy_deltas):+.3f} (tasks: {', '.join(t for t in EASY_TASKS if t in hidden_learning)})")

    return hidden_learning


def analyze_per_layer_probing(size, emergence, leace_data):
    """Analyze per-layer probe trajectories — top-down propagation evidence."""
    print(f"\n--- Per-Layer Hidden Learning (delta from init to pre-emergence) ---")

    n_layers = MODEL_LAYERS[size]

    # Get init data
    if not leace_data:
        print("  No LEACE data available")
        return

    d0 = leace_data[0]
    per_layer_init = d0.get('output_token_probing', {}).get('per_layer', {})

    # Check which steps have per-layer data
    per_layer_steps = []
    for d in leace_data:
        otp = d.get('output_token_probing', {})
        if 'per_layer' in otp and otp['per_layer']:
            per_layer_steps.append(d['step'])

    if not per_layer_steps:
        print("  No per-layer probing data available")
        return

    print(f"  Per-layer data available at {len(per_layer_steps)} steps")

    # Header
    header = f"{'Task':>6s}"
    for i in range(n_layers):
        header += f"  {'L'+str(i)+'_del':>8s}"
    header += f"  {'Fin_del':>8s}  {'DeepRatio':>9s}"
    print(header)

    for t in TASKS:
        es = emergence.get(t)
        if es is None:
            continue

        # Find closest per-layer step before emergence
        pre_pl_steps = sorted([s for s in per_layer_steps if s < es])
        if not pre_pl_steps:
            continue
        pre_step = pre_pl_steps[-1]

        # Find the LEACE data for pre_step
        pre_data = None
        for d in leace_data:
            if d['step'] == pre_step:
                pre_data = d
                break
        if pre_data is None:
            continue

        pre_pl = pre_data.get('output_token_probing', {}).get('per_layer', {})
        final_init = d0.get('output_token_probing', {}).get('final_layer', {}).get(t, {}).get('accuracy', 0)
        final_pre = pre_data.get('output_token_probing', {}).get('final_layer', {}).get(t, {}).get('accuracy', 0)

        line = f"{t:>6s}"
        deltas = []
        for i in range(n_layers):
            lname = f'layer_{i}'
            l_init = per_layer_init.get(lname, {}).get(t, {}).get('accuracy', 0)
            l_pre = pre_pl.get(lname, {}).get(t, {}).get('accuracy', 0)
            delta = l_pre - l_init
            deltas.append(delta)
            line += f"  {delta:+8.3f}"

        fin_delta = final_pre - final_init

        # Deep ratio: deepest layer delta / shallowest layer delta
        if deltas[0] != 0:
            deep_ratio = deltas[-1] / deltas[0]
        else:
            deep_ratio = float('inf') if deltas[-1] > 0 else float('nan')

        line += f"  {fin_delta:+8.3f}"
        if np.isfinite(deep_ratio):
            line += f"  {deep_ratio:9.1f}x"
        else:
            line += f"  {'inf':>9s}"
        print(line)


def analyze_leace_erasure(size, leace_data):
    """Analyze LEACE erasure effect on RankMe."""
    print(f"\n--- LEACE Erasure Effect ---")

    # Get erasure data from a few checkpoints
    steps_to_show = [0, 1000, 5000, 10000, 50000]

    print(f"{'Step':>6s}  {'DimsErased':>10s}  {'PooledPre':>10s}  {'PooledPost':>10s}  {'Change':>8s}")

    for d in leace_data:
        step = d['step']
        if step not in steps_to_show:
            continue
        erasure = d.get('leace_erasure', {})
        if not erasure:
            continue
        fl = erasure.get('final_layer', erasure)
        dims = fl.get('n_directions_erased', 0)
        pre = fl.get('pooled_rankme_original', 0)
        post = fl.get('pooled_rankme_erased', 0)
        change = post - pre
        print(f"{step:6d}  {dims:10d}  {pre:10.2f}  {post:10.2f}  {change:+8.2f}")


def analyze_sanity_check(size, leace_data):
    """Summarize RankMe sanity check results."""
    print(f"\n--- RankMe Sanity Check ---")

    total_checks = 0
    total_match = 0
    max_diff = 0

    for d in leace_data:
        sc = d.get('sanity_check', {})
        # Handle nested structure: sanity_check.per_task.{TASK}
        per_task = sc.get('per_task', sc)
        if isinstance(per_task, dict):
            for t in TASKS:
                if t in per_task:
                    total_checks += 1
                    entry = per_task[t]
                    if isinstance(entry, dict):
                        if entry.get('match', False):
                            total_match += 1
                        max_diff = max(max_diff, abs(entry.get('diff', 0)))

    if total_checks > 0:
        print(f"  {total_match}/{total_checks} match ({100*total_match/total_checks:.1f}%)")
        print(f"  Max difference: {max_diff:.4f}")
    else:
        print("  No sanity check data available")


def analyze_probe_vs_eval_trajectory(size, eval_traj, leace_data):
    """Show probe vs eval accuracy at key steps for hard tasks."""
    print(f"\n--- Probe vs Accuracy Trajectory (hard tasks) ---")

    for task in ['ADD', 'MOD', 'MUL']:
        print(f"\n  {task}:")
        print(f"  {'Step':>6s}  {'Probe':>7s}  {'Eval':>7s}  {'Gap':>7s}")

        for d in leace_data:
            step = d['step']
            # Show key steps
            max_step = max(eval_traj[task].keys()) if eval_traj[task] else 100000
            if step > 500 and step % 1000 != 0:
                continue
            if step > max_step * 0.2:
                break

            probe = d.get('output_token_probing', {}).get('final_layer', {}).get(task, {})
            p_acc = probe.get('accuracy', float('nan'))
            e_acc = eval_traj[task].get(step, float('nan'))
            gap = p_acc - e_acc if np.isfinite(p_acc) and np.isfinite(e_acc) else float('nan')
            print(f"  {step:6d}  {p_acc:7.3f}  {e_acc:7.3f}  {gap:+7.3f}")


def export_csvs(size, eval_traj, emergence, leace_data, output_dir):
    """Export data as CSVs for figure generation."""
    os.makedirs(output_dir, exist_ok=True)

    n_layers = MODEL_LAYERS[size]

    # CSV 1: Final layer probe trajectory
    with open(os.path.join(output_dir, f'{size}_probe_trajectory.csv'), 'w') as f:
        f.write('step,' + ','.join(f'{t}_probe' for t in TASKS) + ',' +
                ','.join(f'{t}_eval' for t in TASKS) + '\n')
        for d in leace_data:
            step = d['step']
            probe = d.get('output_token_probing', {}).get('final_layer', {})
            vals = []
            for t in TASKS:
                vals.append(str(probe.get(t, {}).get('accuracy', '')))
            for t in TASKS:
                vals.append(str(eval_traj[t].get(step, '')))
            f.write(f'{step},' + ','.join(vals) + '\n')

    # CSV 2: Per-layer probe at key steps
    with open(os.path.join(output_dir, f'{size}_perlayer_probe.csv'), 'w') as f:
        header = 'step,task,' + ','.join(f'layer_{i}' for i in range(n_layers)) + ',final\n'
        f.write(header)
        for d in leace_data:
            step = d['step']
            otp = d.get('output_token_probing', {})
            per_layer = otp.get('per_layer', {})
            final = otp.get('final_layer', {})
            if not per_layer:
                continue
            for t in TASKS:
                vals = [str(step), t]
                for i in range(n_layers):
                    lname = f'layer_{i}'
                    vals.append(str(per_layer.get(lname, {}).get(t, {}).get('accuracy', '')))
                vals.append(str(final.get(t, {}).get('accuracy', '')))
                f.write(','.join(vals) + '\n')

    # CSV 3: Hidden learning summary
    with open(os.path.join(output_dir, f'{size}_hidden_learning.csv'), 'w') as f:
        f.write('task,chance,init_probe,pre_emerge_probe,delta,emerge_step,eval_pre_emerge,class\n')
        d0 = leace_data[0] if leace_data else None
        if d0:
            for t in TASKS:
                otp = d0.get('output_token_probing', {}).get('final_layer', {})
                ch = otp.get(t, {}).get('chance', 0)
                init = otp.get(t, {}).get('accuracy', 0)
                es = emergence.get(t)
                cls = 'easy' if t in EASY_TASKS else 'hard'
                if es is None:
                    f.write(f'{t},{ch},{init},,,,,{cls}\n')
                    continue
                pre_steps = []
                for dd in leace_data:
                    s = dd['step']
                    if s < es:
                        pre_steps.append((s, dd))
                if pre_steps:
                    ps, pd = pre_steps[-1]
                    pre = pd.get('output_token_probing', {}).get('final_layer', {}).get(t, {}).get('accuracy', 0)
                    delta = pre - init
                    eval_pre = eval_traj[t].get(ps, 0)
                    f.write(f'{t},{ch},{init},{pre},{delta},{es},{eval_pre},{cls}\n')

    print(f"  CSVs exported to {output_dir}")


def cross_model_summary(all_results):
    """Print cross-model summary comparing hidden learning across sizes."""
    print(f"\n{'='*70}")
    print(f"  CROSS-MODEL HIDDEN LEARNING SUMMARY")
    print(f"{'='*70}")

    # Table: task x size, showing delta
    header = f"{'Task':>6s}  {'Class':>5s}"
    for size in SIZES:
        if size in all_results:
            header += f"  {size:>8s}"
    print(header)

    for t in TASKS:
        cls = 'easy' if t in EASY_TASKS else 'hard'
        line = f"{t:>6s}  {cls:>5s}"
        for size in SIZES:
            if size not in all_results:
                continue
            hl = all_results[size].get(t)
            if hl is None:
                line += f"  {'N/A':>8s}"
            else:
                line += f"  {hl['delta']:+8.3f}"
        print(line)

    # Summary by class
    print(f"\n  Mean delta by class:")
    for cls_name, cls_set in [('easy', EASY_TASKS), ('hard', HARD_TASKS)]:
        line = f"  {cls_name:>6s}       "
        for size in SIZES:
            if size not in all_results:
                continue
            deltas = [all_results[size][t]['delta'] for t in cls_set
                      if t in all_results[size]]
            if deltas:
                line += f"  {np.mean(deltas):+8.3f}"
            else:
                line += f"  {'N/A':>8s}"
        print(line)

    # Emergence step comparison
    print(f"\n  Emergence steps:")
    header = f"{'Task':>6s}  {'Class':>5s}"
    for size in SIZES:
        if size in all_results:
            header += f"  {size:>8s}"
    print(header)

    for t in TASKS:
        cls = 'easy' if t in EASY_TASKS else 'hard'
        line = f"{t:>6s}  {cls:>5s}"
        for size in SIZES:
            if size not in all_results:
                continue
            hl = all_results[size].get(t)
            if hl is None:
                line += f"  {'N/A':>8s}"
            else:
                line += f"  {hl['emerge_step']:>8d}"
        print(line)


def main():
    parser = argparse.ArgumentParser(description="Analyze LEACE probing results")
    parser.add_argument('--size', choices=SIZES, help='Analyze single size')
    parser.add_argument('--csv', action='store_true', help='Export CSVs')
    parser.add_argument('--brief', action='store_true', help='Brief output (summary only)')
    parser.add_argument('--reference', action='store_true',
                        help='Read from reference results instead of fresh')
    args = parser.parse_args()

    global RESULTS_DIR
    if args.reference:
        RESULTS_DIR = PROJECT_ROOT / "reference" / "algo"

    sizes = [args.size] if args.size else SIZES
    csv_dir = str(PROJECT_ROOT / "paper" / "data" / "leace")

    all_hidden_learning = {}

    for size in sizes:
        leace_data = load_leace_data(size)
        if not leace_data:
            print(f"\n  {size}: No LEACE data found, skipping")
            continue

        print(f"\n{'#'*70}")
        print(f"  {size.upper()}: {len(leace_data)} LEACE checkpoints")
        print(f"{'#'*70}")

        eval_traj = load_eval_data(size)
        emergence = find_emergence(eval_traj)

        # Core analysis
        hidden_learning = analyze_hidden_learning(size, eval_traj, emergence, leace_data)
        all_hidden_learning[size] = hidden_learning

        if not args.brief:
            analyze_per_layer_probing(size, emergence, leace_data)
            analyze_probe_vs_eval_trajectory(size, eval_traj, leace_data)
            analyze_leace_erasure(size, leace_data)
            analyze_sanity_check(size, leace_data)

        if args.csv:
            export_csvs(size, eval_traj, emergence, leace_data, csv_dir)

    # Cross-model summary if multiple sizes
    if len(all_hidden_learning) > 1:
        cross_model_summary(all_hidden_learning)


if __name__ == '__main__':
    main()
