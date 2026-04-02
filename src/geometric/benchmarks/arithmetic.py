"""Benchmark C: Few-shot arithmetic.

Tests addition and multiplication with 0-5 shot examples, following the
Pythia paper methodology. The Pythia paper documents a phase change at step
~65K for 2.8B+ models on this task — a key target for geometric analysis.

We use exact-match accuracy and also log-probability of the correct answer
as a continuous metric.
"""

import random
import numpy as np

# Fixed seed for reproducible benchmark
_RNG = random.Random(42)


def _generate_addition_problems(n: int = 100, max_val: int = 99) -> list[dict]:
    """Generate addition problems: a + b = c."""
    problems = []
    rng = random.Random(42)
    for _ in range(n):
        a = rng.randint(0, max_val)
        b = rng.randint(0, max_val)
        c = a + b
        problems.append({
            "question": f"{a} + {b} =",
            "answer": f" {c}",
            "a": a, "b": b, "c": c,
            "operation": "addition",
        })
    return problems


def _generate_multiplication_problems(n: int = 100, max_val: int = 12) -> list[dict]:
    """Generate multiplication problems: a * b = c."""
    problems = []
    rng = random.Random(43)
    for _ in range(n):
        a = rng.randint(0, max_val)
        b = rng.randint(0, max_val)
        c = a * b
        problems.append({
            "question": f"{a} * {b} =",
            "answer": f" {c}",
            "a": a, "b": b, "c": c,
            "operation": "multiplication",
        })
    return problems


# Fixed examples for few-shot prompting (not in the test set)
_FEW_SHOT_ADD = [
    "3 + 7 = 10",
    "15 + 23 = 38",
    "42 + 8 = 50",
    "61 + 19 = 80",
    "5 + 34 = 39",
]

_FEW_SHOT_MUL = [
    "3 * 7 = 21",
    "5 * 6 = 30",
    "8 * 4 = 32",
    "9 * 2 = 18",
    "6 * 11 = 66",
]


def _build_prompt(problem: dict, n_shots: int) -> str:
    """Build a few-shot prompt for an arithmetic problem."""
    if problem["operation"] == "addition":
        examples = _FEW_SHOT_ADD[:n_shots]
    else:
        examples = _FEW_SHOT_MUL[:n_shots]

    if n_shots == 0:
        return problem["question"]

    prompt = "\n".join(examples) + "\n" + problem["question"]
    return prompt


ADDITION_PROBLEMS = _generate_addition_problems(100)
MULTIPLICATION_PROBLEMS = _generate_multiplication_problems(100)


def evaluate_arithmetic(
    model,
    tokenizer,
    device="cuda",
    n_shots: int = 3,
) -> dict:
    """Evaluate few-shot arithmetic capability.

    Args:
        model: Language model.
        tokenizer: Tokenizer.
        device: Compute device.
        n_shots: Number of few-shot examples (0 for zero-shot).

    Returns:
        Dict with accuracy, logprob stats, and per-problem details.
    """
    from geometric.benchmarks.eval_utils import (
        get_logprobs_for_completion,
        next_token_probs,
    )

    all_results = []

    for problems, op_name in [
        (ADDITION_PROBLEMS, "addition"),
        (MULTIPLICATION_PROBLEMS, "multiplication"),
    ]:
        correct = 0
        logprobs = []
        items = []

        for prob in problems:
            prompt = _build_prompt(prob, n_shots)
            answer = prob["answer"]

            # Log-prob of correct answer
            lp = get_logprobs_for_completion(model, tokenizer, prompt, answer, device)

            # Check exact match: does the model's top token match the first digit(s)?
            ntp = next_token_probs(model, tokenizer, prompt, device, top_k=10)
            predicted_token = ntp["top_tokens"][0].strip()
            expected_first = answer.strip().split()[0] if answer.strip() else ""

            is_correct = predicted_token == expected_first

            if is_correct:
                correct += 1
            logprobs.append(lp["mean_logprob"])

            items.append({
                "question": prob["question"],
                "answer": answer.strip(),
                "predicted_first_token": predicted_token,
                "is_correct": is_correct,
                "mean_logprob": lp["mean_logprob"],
                "logprob": lp["logprob"],
            })

        n = len(problems)
        all_results.append({
            "operation": op_name,
            "accuracy": correct / n,
            "n_correct": correct,
            "n_total": n,
            "mean_logprob": float(np.mean(logprobs)),
            "items": items,
        })

    # Combined stats
    total_correct = sum(r["n_correct"] for r in all_results)
    total_n = sum(r["n_total"] for r in all_results)

    return {
        "accuracy": total_correct / total_n,
        "n_correct": total_correct,
        "n_total": total_n,
        "n_shots": n_shots,
        "by_operation": {r["operation"]: r for r in all_results},
    }
