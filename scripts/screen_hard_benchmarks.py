#!/usr/bin/env python3
"""Screen candidate hard benchmarks on Pythia-410M.

Evaluates multiple candidate benchmarks at a few checkpoints to identify
tasks that are genuinely hard (near-chance until late training or never).
Tasks that show late emergence are candidates for the full 154-checkpoint
geometric analysis.

Usage:
    uv run python scripts/screen_hard_benchmarks.py --device cuda:0
    uv run python scripts/screen_hard_benchmarks.py --device cuda:0 --model 410m
    uv run python scripts/screen_hard_benchmarks.py --device cuda:0 --model 2.8b --steps 0 50000 100000 143000
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pathlib import Path
CHECKPOINTS_DIR = Path("checkpoints")
from geometric.model_utils import load_model, load_tokenizer
from geometric.benchmarks.eval_utils import (
    get_logprobs_for_completion,
    next_token_probs,
)


# ── Candidate Hard Benchmarks ─────────────────────────────────────────────────

def _make_hard_arithmetic(seed: int = 42) -> list[dict]:
    """3-digit addition and 2-digit multiplication — much harder than our standard benchmark."""
    rng = random.Random(seed)
    problems = []
    # 3-digit + 3-digit
    for _ in range(50):
        a, b = rng.randint(100, 999), rng.randint(100, 999)
        problems.append({
            "prompt": f"{a} + {b} =",
            "answer": f" {a + b}",
            "task": "hard_arith",
            "subtask": "add_3digit",
        })
    # 2-digit × 2-digit
    for _ in range(50):
        a, b = rng.randint(10, 99), rng.randint(10, 99)
        problems.append({
            "prompt": f"{a} * {b} =",
            "answer": f" {a * b}",
            "task": "hard_arith",
            "subtask": "mul_2digit",
        })
    return problems


def _make_3digit_subtraction(seed: int = 42) -> list[dict]:
    """3-digit subtraction — requires borrowing, harder than addition."""
    rng = random.Random(seed)
    problems = []
    for _ in range(50):
        a = rng.randint(100, 999)
        b = rng.randint(100, a)  # b <= a to keep result non-negative
        problems.append({
            "prompt": f"{a} - {b} =",
            "answer": f" {a - b}",
            "task": "subtraction",
            "subtask": "sub_3digit",
        })
    return problems


def _make_modular_arithmetic_hard(seed: int = 42) -> list[dict]:
    """Modular arithmetic with larger moduli (23, 29, 31)."""
    rng = random.Random(seed)
    problems = []
    for p in [23, 29, 31]:
        for _ in range(20):
            x = rng.randint(0, 10 * p)
            problems.append({
                "prompt": f"{x} mod {p} =",
                "answer": f" {x % p}",
                "task": "hard_mod",
                "subtask": f"mod_{p}",
            })
    return problems


def _make_word_sorting(seed: int = 42) -> list[dict]:
    """Sort a list of words alphabetically — tests systematic reasoning."""
    rng = random.Random(seed)
    word_pool = [
        "apple", "banana", "cherry", "date", "elderberry", "fig", "grape",
        "honeydew", "kiwi", "lemon", "mango", "nectarine", "orange", "papaya",
        "quince", "raspberry", "strawberry", "tangerine", "watermelon", "plum",
        "apricot", "blueberry", "coconut", "dragonfruit", "guava", "lime",
        "peach", "pear", "pineapple", "pomegranate",
    ]
    problems = []
    for _ in range(50):
        n = rng.randint(3, 5)
        words = rng.sample(word_pool, n)
        sorted_words = sorted(words)
        problems.append({
            "prompt": f"Sort alphabetically: {', '.join(words)}\nAnswer: ",
            "answer": ", ".join(sorted_words),
            "task": "word_sort",
            "subtask": f"sort_{n}",
        })
    return problems


def _make_tracking_shuffled(seed: int = 42) -> list[dict]:
    """Track which item is where after a series of swaps — from BIG-Bench."""
    rng = random.Random(seed)
    names = ["Alice", "Bob", "Claire", "Dave", "Eve", "Frank"]
    objects = ["ball", "book", "cup", "hat", "key", "pen"]
    problems = []
    for _ in range(50):
        n_people = rng.randint(3, 4)
        selected_names = rng.sample(names, n_people)
        selected_objects = rng.sample(objects, n_people)
        # Initial assignment
        assignment = dict(zip(selected_names, selected_objects))
        lines = [f"At the start, {n} has a {o}." for n, o in assignment.items()]
        # Do 2-3 swaps
        n_swaps = rng.randint(2, 3)
        for _ in range(n_swaps):
            a, b = rng.sample(selected_names, 2)
            lines.append(f"{a} and {b} swap their items.")
            assignment[a], assignment[b] = assignment[b], assignment[a]
        # Ask about a random person
        target = rng.choice(selected_names)
        lines.append(f"What does {target} have?")
        prompt = " ".join(lines) + "\nAnswer:"
        problems.append({
            "prompt": prompt,
            "answer": f" {assignment[target]}",
            "task": "tracking",
            "subtask": f"track_{n_people}p_{n_swaps}s",
        })
    return problems


def _make_logical_deduction(seed: int = 42) -> list[dict]:
    """Multi-step logical deduction — from BIG-Bench Hard."""
    rng = random.Random(seed)
    problems = []
    # Ordering problems: A is to the left of B, B is to the left of C, etc.
    names_pool = ["A", "B", "C", "D", "E"]
    for _ in range(50):
        n = rng.randint(3, 5)
        order = rng.sample(names_pool[:n], n)
        # Build clues (adjacent pairs, shuffled)
        clues = []
        for i in range(len(order) - 1):
            clues.append(f"{order[i]} is to the left of {order[i+1]}.")
        rng.shuffle(clues)
        query_pos = rng.randint(0, n - 1)
        prompt = " ".join(clues) + f"\nWhich item is in position {query_pos + 1} from the left?\nAnswer:"
        problems.append({
            "prompt": prompt,
            "answer": f" {order[query_pos]}",
            "task": "logical_deduction",
            "subtask": f"order_{n}",
        })
    return problems


def _make_gsm8k_style(seed: int = 42) -> list[dict]:
    """Simple word problems requiring multi-step arithmetic."""
    rng = random.Random(seed)
    templates = [
        (
            "{name} has {a} apples. {name2} gives {name} {b} more apples. "
            "Then {name} eats {c} apples. How many apples does {name} have?",
            lambda a, b, c: a + b - c,
        ),
        (
            "A store has {a} shirts. They sell {b} shirts in the morning and {c} shirts in the afternoon. "
            "How many shirts are left?",
            lambda a, b, c: a - b - c,
        ),
        (
            "{name} reads {a} pages per day. How many pages does {name} read in {b} days?",
            lambda a, b, c: a * b,
        ),
        (
            "There are {a} students in each classroom. There are {b} classrooms. "
            "How many students are there in total?",
            lambda a, b, c: a * b,
        ),
    ]
    names_pool = ["Alice", "Bob", "Tom", "Sarah", "Mike", "Emma"]
    problems = []
    for _ in range(50):
        template, fn = rng.choice(templates)
        a = rng.randint(5, 50)
        b = rng.randint(2, 20)
        c = rng.randint(1, min(a, 15))
        name = rng.choice(names_pool)
        name2 = rng.choice([n for n in names_pool if n != name])
        prompt = template.format(name=name, name2=name2, a=a, b=b, c=c)
        answer = fn(a, b, c)
        problems.append({
            "prompt": prompt + "\nAnswer:",
            "answer": f" {answer}",
            "task": "word_problems",
            "subtask": "gsm8k_style",
        })
    return problems


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_benchmark(
    model, tokenizer, problems: list[dict], device: str
) -> dict:
    """Evaluate a set of problems, returning accuracy and mean log-prob."""
    correct = 0
    logprobs = []

    for prob in problems:
        prompt = prob["prompt"]
        answer = prob["answer"]

        # Log-prob of correct answer
        lp = get_logprobs_for_completion(model, tokenizer, prompt, answer, device)
        logprobs.append(lp["mean_logprob"])

        # Check first token match
        ntp = next_token_probs(model, tokenizer, prompt, device, top_k=5)
        predicted = ntp["top_tokens"][0].strip()
        expected = answer.strip().split()[0]

        if predicted == expected:
            correct += 1

    n = len(problems)
    return {
        "accuracy": correct / n if n > 0 else 0,
        "n_correct": correct,
        "n_total": n,
        "mean_logprob": float(np.mean(logprobs)) if logprobs else float("-inf"),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

BENCHMARKS = {
    "hard_arith": ("Hard arithmetic (3-digit add, 2-digit mul)", _make_hard_arithmetic),
    "subtraction": ("3-digit subtraction", _make_3digit_subtraction),
    "hard_mod": ("Modular arithmetic (mod 23/29/31)", _make_modular_arithmetic_hard),
    "word_sort": ("Alphabetical word sorting", _make_word_sorting),
    "tracking": ("Tracking shuffled objects", _make_tracking_shuffled),
    "logical_deduction": ("Logical deduction (ordering)", _make_logical_deduction),
    "word_problems": ("Word problems (GSM8K-style)", _make_gsm8k_style),
}


def main():
    parser = argparse.ArgumentParser(description="Screen hard benchmarks on Pythia")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model", default="410m", help="Pythia model size")
    parser.add_argument("--steps", type=int, nargs="*",
                        default=[0, 1000, 10000, 50000, 100000, 143000],
                        help="Checkpoints to evaluate")
    parser.add_argument("--output", default=None,
                        help="Output JSON path (default: results/<model>/hard_screening.json)")
    args = parser.parse_args()

    # Generate all benchmark problems
    print("Generating benchmark problems...")
    all_problems = {}
    for name, (desc, gen_fn) in BENCHMARKS.items():
        problems = gen_fn()
        all_problems[name] = problems
        print(f"  {name}: {len(problems)} problems — {desc}")

    # Set up output
    project_root = Path(__file__).resolve().parent.parent
    if args.output:
        out_path = Path(args.output)
    else:
        out_path = project_root / "results" / args.model / "hard_screening.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = {
        "model": args.model,
        "steps": {},
        "benchmarks": list(BENCHMARKS.keys()),
    }

    for step_idx, step in enumerate(args.steps):
        print(f"\n{'='*70}")
        print(f"  Step {step} ({step_idx+1}/{len(args.steps)})")
        print(f"{'='*70}")

        t0 = time.time()
        model = load_model(args.model, step, args.device)
        tokenizer = load_tokenizer(args.model)
        load_time = time.time() - t0
        print(f"  Model loaded in {load_time:.1f}s")

        step_results = {}
        for name, (desc, _) in BENCHMARKS.items():
            t0 = time.time()
            r = evaluate_benchmark(model, tokenizer, all_problems[name], args.device)
            elapsed = time.time() - t0
            step_results[name] = r
            print(f"  {name:<20s} acc={r['accuracy']:.3f}  logprob={r['mean_logprob']:.2f}  ({elapsed:.1f}s)")

        results["steps"][str(step)] = step_results

        # Free GPU memory
        del model
        torch.cuda.empty_cache()

    # Save results
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nResults saved to: {out_path}")

    # Summary table
    print(f"\n{'='*70}")
    print(f"  SUMMARY: {args.model}")
    print(f"{'='*70}")
    header = f"  {'Benchmark':<20s}" + "".join(f"  step {s:>6d}" for s in args.steps)
    print(header)
    print("  " + "-" * len(header))
    for name in BENCHMARKS:
        line = f"  {name:<20s}"
        for step in args.steps:
            r = results["steps"][str(step)].get(name, {})
            acc = r.get("accuracy", 0)
            line += f"  {acc:>10.1%}"
        print(line)

    # Flag tasks with late emergence
    print(f"\n  Candidates for full analysis (late emergence or never-emerge):")
    for name in BENCHMARKS:
        accs = [results["steps"][str(s)].get(name, {}).get("accuracy", 0) for s in args.steps]
        early_max = max(accs[:len(accs)//2]) if accs else 0
        late_max = max(accs[len(accs)//2:]) if accs else 0
        if early_max < 0.15 and late_max > 0.05:
            print(f"    {name}: late emergence (early={early_max:.1%}, late={late_max:.1%})")
        elif max(accs) < 0.10:
            print(f"    {name}: never emerges (max={max(accs):.1%})")


if __name__ == "__main__":
    main()
