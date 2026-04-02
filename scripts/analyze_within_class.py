#!/usr/bin/env python3
"""Analysis A: Within-difficulty-class prediction test.

The critical question: does early RankMe predict emergence ordering WITHIN
difficulty classes (easy vs easy, hard vs hard), or does it only separate
easy from hard — which would be tautological?

Also checks: does the within-class ordering VARY across model sizes? If
MOD vs ADD ordering swaps between scales, does RankMe catch the swap?

Usage:
    uv run python scripts/analyze_within_class.py
"""

import json
import numpy as np
from pathlib import Path
from scipy import stats
from itertools import combinations

RESULTS_DIR = Path("algo_experiment/results")
MODELS = ["nano", "micro", "small", "medium", "large"]
TASKS = ["COPY", "REV", "CMP", "PAR", "ADD", "MOD", "SORT", "MUL"]
EASY_TASKS = ["CMP", "COPY", "REV", "PAR"]  # ordered for display
HARD_TASKS = ["ADD", "MOD", "SORT", "MUL"]  # SORT is hard (emerges late)
EMERGENCE_THRESHOLD = 0.5


def load_eval_data(model: str) -> dict[int, dict]:
    data = {}
    for f in sorted((RESULTS_DIR / model).glob("step_??????.json")):
        step = int(f.stem.split("_")[1])
        with open(f) as fh:
            d = json.load(fh)
        evals = {}
        for task_key, task_data in d.get("eval", {}).items():
            if isinstance(task_data, dict) and "accuracy" in task_data:
                evals[task_key] = task_data["accuracy"]
        data[step] = evals
    return data


def load_taskgeo_data(model: str) -> dict[int, dict]:
    data = {}
    d = RESULTS_DIR / model
    for f in sorted(d.glob("step_*_taskgeo.json")):
        step = int(f.stem.split("_")[1])
        with open(f) as fh:
            data[step] = json.load(fh)
    if not data:
        for f in sorted(d.glob("step_*_leace.json")):
            with open(f) as fh:
                raw = json.load(fh)
            tg = raw.get("taskgeo_recomputed", {})
            if tg:
                data[raw["step"]] = {"step": raw["step"], "repr_geometry": tg}
    return data


def find_emergence_step(eval_data, task_level, threshold=EMERGENCE_THRESHOLD, sustained=3):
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


def get_rankme_at_fraction(taskgeo_data, task, fraction):
    """Get RankMe at approximately `fraction` of training."""
    steps = sorted(taskgeo_data.keys())
    max_step = steps[-1]
    target = int(fraction * max_step)
    idx = np.argmin(np.abs(np.array(steps) - target))
    step = steps[idx]
    return taskgeo_data[step].get("repr_geometry", {}).get(task, {}).get("rankme", np.nan), step


def get_metric_at_fraction(taskgeo_data, task, fraction, metric_path):
    """Get arbitrary metric at approximately `fraction` of training.

    metric_path: tuple of keys, e.g. ("grad_norms", "grad_norm") or
                 ("repr_geometry", "alpha_req") or ("task_hessian", "lambda_max")
    """
    steps = sorted(taskgeo_data.keys())
    max_step = steps[-1]
    target = int(fraction * max_step)
    idx = np.argmin(np.abs(np.array(steps) - target))
    step = steps[idx]
    d = taskgeo_data[step]
    # Navigate to task-level data
    section = d.get(metric_path[0], {})
    task_data = section.get(task, {})
    if isinstance(task_data, dict):
        return task_data.get(metric_path[1], np.nan), step
    return np.nan, step


def pairwise_concordance(metric_values, emerge_steps, task_names):
    """For all pairs of tasks, check if metric ordering matches emergence ordering.

    Returns: n_concordant, n_discordant, n_tied, details.
    """
    concordant = 0
    discordant = 0
    tied = 0
    details = []
    for i, j in combinations(range(len(task_names)), 2):
        metric_order = np.sign(metric_values[i] - metric_values[j])
        emerge_order = np.sign(emerge_steps[i] - emerge_steps[j])

        if emerge_order == 0:
            tied += 1
            details.append((task_names[i], task_names[j], "tied", metric_values[i], metric_values[j], emerge_steps[i], emerge_steps[j]))
        elif metric_order == emerge_order:
            concordant += 1
            details.append((task_names[i], task_names[j], "concordant", metric_values[i], metric_values[j], emerge_steps[i], emerge_steps[j]))
        else:
            discordant += 1
            details.append((task_names[i], task_names[j], "DISCORDANT", metric_values[i], metric_values[j], emerge_steps[i], emerge_steps[j]))

    return concordant, discordant, tied, details


def bootstrap_concordance_ci(concordant, discordant, n_boot=10000, seed=42):
    """Bootstrap 95% CI on concordance rate (excluding ties).

    Args:
        concordant: number of concordant pairs
        discordant: number of discordant pairs
        n_boot: number of bootstrap resamples

    Returns:
        (rate, ci_lo, ci_hi) as percentages
    """
    total = concordant + discordant
    if total == 0:
        return np.nan, np.nan, np.nan
    binary = np.array([1] * concordant + [0] * discordant)
    rng = np.random.RandomState(seed)
    boot_means = rng.choice(binary, size=(n_boot, total), replace=True).mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    rate = concordant / total
    return rate * 100, ci_lo * 100, ci_hi * 100


def main():
    print("=" * 90)
    print("ANALYSIS A: WITHIN-DIFFICULTY-CLASS PREDICTION TEST")
    print("=" * 90)
    print("\nDoes early RankMe predict emergence ordering WITHIN difficulty classes?")
    print("Or does it only separate easy from hard (which would be tautological)?\n")

    # ──────── Part 1: Emergence ordering across scales ────────
    print("=" * 90)
    print("PART 1: EMERGENCE ORDERING ACROSS SCALES")
    print("=" * 90)

    all_emergence = {}
    all_taskgeo = {}

    for model in MODELS:
        eval_data = load_eval_data(model)
        taskgeo_data = load_taskgeo_data(model)
        if not taskgeo_data:
            continue
        all_taskgeo[model] = taskgeo_data

        emergence = {}
        for task in TASKS:
            e = find_emergence_step(eval_data, f"{task}_L3")
            if e is not None:
                emergence[task] = e
        all_emergence[model] = emergence

        print(f"\n{model}:")
        # Print sorted by emergence step
        for task, step in sorted(emergence.items(), key=lambda x: x[1]):
            diff = "easy" if task in EASY_TASKS else "hard"
            print(f"  {task:<6} emerge={step:>7}  ({diff})")

    # ──────── Part 2: Within-class ordering stability ────────
    print(f"\n{'=' * 90}")
    print("PART 2: WITHIN-CLASS ORDERING STABILITY ACROSS SCALES")
    print(f"{'=' * 90}")
    print("\nDoes the ordering within easy/hard classes change across model sizes?")

    for label, task_set in [("EASY", EASY_TASKS), ("HARD", HARD_TASKS)]:
        print(f"\n--- {label} TASKS ---")
        print(f"{'Model':<8}", end="")
        for task in task_set:
            print(f"  {task:>7}", end="")
        print(f"  {'Ordering':>30}")

        for model in MODELS:
            if model not in all_emergence:
                continue
            print(f"{model:<8}", end="")
            for task in task_set:
                e = all_emergence[model].get(task, None)
                print(f"  {str(e) if e else 'never':>7}", end="")

            # Get ordering
            emerged = [(t, all_emergence[model].get(t))
                       for t in task_set if t in all_emergence[model]]
            ordering = [t for t, _ in sorted(emerged, key=lambda x: x[1])]
            print(f"  {'→'.join(ordering):>30}")

    # ──────── Part 3: RankMe at 10% vs emergence — all tasks, easy, hard ────────
    print(f"\n{'=' * 90}")
    print("PART 3: RANKME AT 10% — FULL vs WITHIN-CLASS CORRELATIONS")
    print(f"{'=' * 90}")

    # Test at multiple fractions
    fractions = [0.05, 0.10, 0.15, 0.20]

    for frac in fractions:
        print(f"\n--- At {frac*100:.0f}% of training ---")
        print(f"{'Model':<8} {'All (ρ,p,N)':>22} {'Easy (ρ,p,N)':>22} {'Hard (ρ,p,N)':>22}")
        print("-" * 76)

        for model in MODELS:
            if model not in all_taskgeo:
                continue
            emergence = all_emergence[model]
            taskgeo = all_taskgeo[model]

            # All tasks
            all_tasks_emerged = [t for t in TASKS if t in emergence]
            all_rankme = [get_rankme_at_fraction(taskgeo, t, frac)[0] for t in all_tasks_emerged]
            all_emerge = [emergence[t] for t in all_tasks_emerged]

            all_str = "N/A"
            if len(all_tasks_emerged) >= 4:
                mask = np.isfinite(all_rankme)
                if sum(mask) >= 4:
                    rho, p = stats.spearmanr(
                        np.array(all_rankme)[mask], np.array(all_emerge)[mask])
                    sig = "*" if p < 0.10 else " "
                    all_str = f"ρ={rho:>6.3f} p={p:.3f}{sig} N={sum(mask)}"

            # Easy tasks only
            easy_emerged = [t for t in EASY_TASKS if t in emergence]
            easy_rankme = [get_rankme_at_fraction(taskgeo, t, frac)[0] for t in easy_emerged]
            easy_emerge = [emergence[t] for t in easy_emerged]

            easy_str = "N/A"
            if len(easy_emerged) >= 3:
                mask = np.isfinite(easy_rankme)
                if sum(mask) >= 3:
                    rho, p = stats.spearmanr(
                        np.array(easy_rankme)[mask], np.array(easy_emerge)[mask])
                    sig = "*" if p < 0.10 else " "
                    easy_str = f"ρ={rho:>6.3f} p={p:.3f}{sig} N={sum(mask)}"

            # Hard tasks only
            hard_emerged = [t for t in HARD_TASKS if t in emergence]
            hard_rankme = [get_rankme_at_fraction(taskgeo, t, frac)[0] for t in hard_emerged]
            hard_emerge = [emergence[t] for t in hard_emerged]

            hard_str = "N/A"
            if len(hard_emerged) >= 3:
                mask = np.isfinite(hard_rankme)
                if sum(mask) >= 3:
                    rho, p = stats.spearmanr(
                        np.array(hard_rankme)[mask], np.array(hard_emerge)[mask])
                    sig = "*" if p < 0.10 else " "
                    hard_str = f"ρ={rho:>6.3f} p={p:.3f}{sig} N={sum(mask)}"

            print(f"{model:<8} {all_str:>22} {easy_str:>22} {hard_str:>22}")

    # ──────── Part 4: All metrics within-class ────────
    print(f"\n{'=' * 90}")
    print("PART 4: ALL METRICS WITHIN-CLASS AT 10% OF TRAINING")
    print(f"{'=' * 90}")

    metrics = [
        ("RankMe", ("repr_geometry", "rankme")),
        ("Grad norm", ("grad_norms", "grad_norm")),
        ("Alpha_req", ("repr_geometry", "alpha_req")),
        ("Hessian λ_max", ("task_hessian", "lambda_max")),
    ]

    for metric_name, metric_path in metrics:
        print(f"\n--- {metric_name} ---")
        print(f"{'Model':<8} {'All (ρ,p)':>18} {'Easy (ρ,p)':>18} {'Hard (ρ,p)':>18}")
        print("-" * 64)

        for model in MODELS:
            if model not in all_taskgeo:
                continue
            emergence = all_emergence[model]
            taskgeo = all_taskgeo[model]

            results = {}
            for label, task_set in [("all", TASKS), ("easy", EASY_TASKS), ("hard", HARD_TASKS)]:
                emerged = [t for t in task_set if t in emergence]
                if metric_path[0] == "repr_geometry":
                    values = [get_rankme_at_fraction(taskgeo, t, 0.10)[0]
                              if metric_path[1] == "rankme"
                              else get_metric_at_fraction(taskgeo, t, 0.10, metric_path)[0]
                              for t in emerged]
                else:
                    values = [get_metric_at_fraction(taskgeo, t, 0.10, metric_path)[0]
                              for t in emerged]
                emerge_steps = [emergence[t] for t in emerged]

                min_n = 3 if label != "all" else 4
                if len(emerged) >= min_n:
                    mask = np.isfinite(values)
                    if sum(mask) >= min_n:
                        rho, p = stats.spearmanr(
                            np.array(values)[mask], np.array(emerge_steps)[mask])
                        sig = "*" if p < 0.10 else " "
                        results[label] = f"ρ={rho:>6.3f} p={p:.3f}{sig}"
                    else:
                        results[label] = "N/A"
                else:
                    results[label] = "N/A"

            print(f"{model:<8} {results.get('all', 'N/A'):>18} "
                  f"{results.get('easy', 'N/A'):>18} {results.get('hard', 'N/A'):>18}")

    # ──────── Part 5: Pairwise concordance analysis ────────
    print(f"\n{'=' * 90}")
    print("PART 5: PAIRWISE CONCORDANCE — DOES RANKME GET EACH PAIR RIGHT?")
    print(f"{'=' * 90}")
    print("\nFor each pair of tasks, does higher RankMe at 10% → later emergence?")
    print("Focus on WITHIN-CLASS pairs (easy vs easy, hard vs hard).\n")

    for model in MODELS:
        if model not in all_taskgeo:
            continue
        emergence = all_emergence[model]
        taskgeo = all_taskgeo[model]

        emerged_tasks = [t for t in TASKS if t in emergence]
        rankme_vals = np.array([get_rankme_at_fraction(taskgeo, t, 0.10)[0]
                                for t in emerged_tasks])
        emerge_vals = np.array([emergence[t] for t in emerged_tasks])

        # All pairs
        conc, disc, tied, details = pairwise_concordance(
            rankme_vals, emerge_vals, emerged_tasks)
        total = conc + disc + tied

        # Within-class pairs
        easy_emerged = [t for t in EASY_TASKS if t in emergence]
        hard_emerged = [t for t in HARD_TASKS if t in emergence]

        print(f"\n--- {model} ---")
        print(f"All pairs: {conc}/{total} concordant ({conc/total*100:.0f}%), "
              f"{disc} discordant, {tied} tied")

        # Easy within-class
        if len(easy_emerged) >= 2:
            e_rankme = np.array([get_rankme_at_fraction(taskgeo, t, 0.10)[0]
                                 for t in easy_emerged])
            e_emerge = np.array([emergence[t] for t in easy_emerged])
            ec, ed, et, edetails = pairwise_concordance(e_rankme, e_emerge, easy_emerged)
            print(f"Easy pairs: {ec}/{ec+ed+et} concordant ({ec/(ec+ed+et)*100:.0f}%)")
            for t1, t2, status, v1, v2, e1, e2 in edetails:
                marker = "✓" if status == "concordant" else "✗" if status == "DISCORDANT" else "="
                print(f"  {marker} {t1} (R={v1:.1f}, E={e1}) vs {t2} (R={v2:.1f}, E={e2}) — {status}")

        # Hard within-class
        if len(hard_emerged) >= 2:
            h_rankme = np.array([get_rankme_at_fraction(taskgeo, t, 0.10)[0]
                                 for t in hard_emerged])
            h_emerge = np.array([emergence[t] for t in hard_emerged])
            hc, hd, ht, hdetails = pairwise_concordance(h_rankme, h_emerge, hard_emerged)
            print(f"Hard pairs: {hc}/{hc+hd+ht} concordant ({hc/(hc+hd+ht)*100:.0f}%)")
            for t1, t2, status, v1, v2, e1, e2 in hdetails:
                marker = "✓" if status == "concordant" else "✗" if status == "DISCORDANT" else "="
                print(f"  {marker} {t1} (R={v1:.1f}, E={e1}) vs {t2} (R={v2:.1f}, E={e2}) — {status}")

        # Cross-class (easy vs hard) — how much does this inflate the overall ρ?
        cross_pairs = 0
        cross_concordant = 0
        for t1 in easy_emerged:
            for t2 in hard_emerged:
                cross_pairs += 1
                r1 = get_rankme_at_fraction(taskgeo, t1, 0.10)[0]
                r2 = get_rankme_at_fraction(taskgeo, t2, 0.10)[0]
                e1, e2 = emergence[t1], emergence[t2]
                if np.sign(r1 - r2) == np.sign(e1 - e2):
                    cross_concordant += 1
        if cross_pairs > 0:
            print(f"Cross-class pairs: {cross_concordant}/{cross_pairs} concordant "
                  f"({cross_concordant/cross_pairs*100:.0f}%)")

    # ──────── Part 5b: Pooled concordance with bootstrap CIs ────────
    print(f"\n{'=' * 90}")
    print("PART 5b: POOLED CONCORDANCE WITH BOOTSTRAP 95% CIs")
    print(f"{'=' * 90}")

    # Two classifications: script (SORT=hard) and paper (SORT=easy)
    paper_easy = ["CMP", "COPY", "REV", "PAR", "SORT"]
    paper_hard = ["ADD", "MOD", "MUL"]

    for class_label, easy_set, hard_set in [
        ("Script classification (SORT=hard)", EASY_TASKS, HARD_TASKS),
        ("Paper classification (SORT=easy)", paper_easy, paper_hard),
    ]:
        print(f"\n--- {class_label} ---")
        pool_cross_conc, pool_cross_disc = 0, 0
        pool_hard_conc, pool_hard_disc = 0, 0
        pool_easy_conc, pool_easy_disc = 0, 0

        for model in MODELS:
            if model not in all_taskgeo:
                continue
            emergence = all_emergence[model]
            taskgeo = all_taskgeo[model]

            easy_emerged = [t for t in easy_set if t in emergence]
            if len(easy_emerged) >= 2:
                e_rankme = np.array([get_rankme_at_fraction(taskgeo, t, 0.10)[0]
                                     for t in easy_emerged])
                e_emerge = np.array([emergence[t] for t in easy_emerged])
                ec, ed, et, _ = pairwise_concordance(e_rankme, e_emerge, easy_emerged)
                pool_easy_conc += ec
                pool_easy_disc += ed

            hard_emerged = [t for t in hard_set if t in emergence]
            if len(hard_emerged) >= 2:
                h_rankme = np.array([get_rankme_at_fraction(taskgeo, t, 0.10)[0]
                                     for t in hard_emerged])
                h_emerge = np.array([emergence[t] for t in hard_emerged])
                hc, hd, ht, _ = pairwise_concordance(h_rankme, h_emerge, hard_emerged)
                pool_hard_conc += hc
                pool_hard_disc += hd

            for t1 in easy_emerged:
                for t2 in hard_emerged:
                    r1 = get_rankme_at_fraction(taskgeo, t1, 0.10)[0]
                    r2 = get_rankme_at_fraction(taskgeo, t2, 0.10)[0]
                    e1, e2 = emergence[t1], emergence[t2]
                    if e1 == e2:
                        continue
                    if np.sign(r1 - r2) == np.sign(e1 - e2):
                        pool_cross_conc += 1
                    else:
                        pool_cross_disc += 1

        for label, conc, disc in [
            ("Cross-class", pool_cross_conc, pool_cross_disc),
            ("Within-hard", pool_hard_conc, pool_hard_disc),
            ("Within-easy", pool_easy_conc, pool_easy_disc),
        ]:
            rate, ci_lo, ci_hi = bootstrap_concordance_ci(conc, disc)
            total = conc + disc
            print(f"  {label:<14}: {rate:.0f}% [{ci_lo:.0f}%, {ci_hi:.0f}%]  "
                  f"({conc}/{total} pairs, excl. ties)")

    # Save paper classification for later use
    pool_paper = {}
    pool_paper["cross_conc"] = pool_cross_conc
    pool_paper["cross_disc"] = pool_cross_disc
    pool_paper["hard_conc"] = pool_hard_conc
    pool_paper["hard_disc"] = pool_hard_disc
    pool_paper["easy_conc"] = pool_easy_conc
    pool_paper["easy_disc"] = pool_easy_disc

    # Swap test CIs computed below in Part 6

    # ──────── Part 6: The swap test ────────
    print(f"\n{'=' * 90}")
    print("PART 6: THE SWAP TEST — DOES RANKME CATCH ORDERING CHANGES ACROSS SCALES?")
    print(f"{'=' * 90}")
    print("\nFor task pairs whose emergence ordering SWAPS between model sizes,")
    print("does early RankMe correctly predict the swap?")

    # Find all pairs where ordering swaps
    swaps = []
    for t1, t2 in combinations(TASKS, 2):
        orderings = {}
        for model in MODELS:
            if model not in all_emergence:
                continue
            e = all_emergence[model]
            if t1 in e and t2 in e:
                orderings[model] = np.sign(e[t1] - e[t2])

        if len(set(orderings.values())) > 1:  # ordering varies
            swaps.append((t1, t2, orderings))

    if not swaps:
        print("\nNo ordering swaps found across model sizes!")
    else:
        print(f"\nFound {len(swaps)} task pairs with ordering swaps:\n")
        total_correct = 0
        total_swaps = 0

        for t1, t2, orderings in swaps:
            print(f"  {t1} vs {t2}:")
            for model in MODELS:
                if model not in all_emergence or model not in all_taskgeo:
                    continue
                e = all_emergence[model]
                if t1 not in e or t2 not in e:
                    continue

                r1 = get_rankme_at_fraction(all_taskgeo[model], t1, 0.10)[0]
                r2 = get_rankme_at_fraction(all_taskgeo[model], t2, 0.10)[0]
                e1, e2 = e[t1], e[t2]

                rankme_pred = ">" if r1 > r2 else "<" if r1 < r2 else "="
                emerge_order = ">" if e1 > e2 else "<" if e1 < e2 else "="
                correct = rankme_pred == emerge_order

                marker = "✓" if correct else "✗"
                print(f"    {model:<8} R({t1})={r1:.1f} {rankme_pred} R({t2})={r2:.1f}, "
                      f"E({t1})={e1} {emerge_order} E({t2})={e2}  {marker}")

                total_swaps += 1
                if correct:
                    total_correct += 1

        print(f"\n  Swap prediction accuracy: {total_correct}/{total_swaps} "
              f"({total_correct/total_swaps*100:.0f}%)")

        # Bootstrap CI on swap test
        swap_disc = total_swaps - total_correct
        rate, ci_lo, ci_hi = bootstrap_concordance_ci(total_correct, swap_disc)
        print(f"  Swap test 95% CI: {rate:.0f}% [{ci_lo:.0f}%, {ci_hi:.0f}%]")

    # ──────── Part 6b: Summary of all CIs for paper (SORT=easy classification) ────────
    print(f"\n{'=' * 90}")
    print("CONCORDANCE SUMMARY WITH 95% BOOTSTRAP CIs (paper classification, SORT=easy)")
    print(f"{'=' * 90}")
    ci_results = {}
    for label, conc, disc in [
        ("Cross-class", pool_paper["cross_conc"], pool_paper["cross_disc"]),
        ("Within-hard", pool_paper["hard_conc"], pool_paper["hard_disc"]),
        ("Within-easy", pool_paper["easy_conc"], pool_paper["easy_disc"]),
    ]:
        rate, ci_lo, ci_hi = bootstrap_concordance_ci(conc, disc)
        ci_results[label] = (rate, ci_lo, ci_hi, conc + disc)
        print(f"  {label:<14}: {rate:.0f}% [{ci_lo:.0f}%, {ci_hi:.0f}%]  (N={conc+disc})")

    if swaps:
        swap_disc = total_swaps - total_correct
        rate, ci_lo, ci_hi = bootstrap_concordance_ci(total_correct, swap_disc)
        ci_results["Swap"] = (rate, ci_lo, ci_hi, total_swaps)
        print(f"  {'Swap':<14}: {rate:.0f}% [{ci_lo:.0f}%, {ci_hi:.0f}%]  (N={total_swaps})")

    # Write CSV for paper figure
    csv_path = Path("paper/data/fig5_concordance.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w") as f:
        f.write("category,concordance,ci_lo,ci_hi\n")
        for cat in ["Cross-class", "Within-hard", "Within-easy", "Swap"]:
            if cat in ci_results:
                rate, lo, hi, _ = ci_results[cat]
                f.write(f"{cat},{rate:.0f},{lo:.0f},{hi:.0f}\n")
    print(f"\n  Written: {csv_path}")

    # ──────── Grand summary ────────
    print(f"\n{'=' * 90}")
    print("GRAND SUMMARY")
    print(f"{'=' * 90}")

    print("\nQ1: Does early RankMe predict within-class ordering?")
    print("Q2: Or does it only separate easy from hard (tautological)?")
    print("Q3: Does it catch ordering swaps across model sizes?")
    print("\nSee tables above for definitive answers.")


if __name__ == "__main__":
    main()
