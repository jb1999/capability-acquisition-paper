"""Benchmark D: In-context learning (ICL).

Tests whether the model can learn novel input-output mappings from a few
examples provided in context. The key signal is the gap between 0-shot and
k-shot performance — large gaps indicate strong ICL capability.

We use simple classification tasks with arbitrary label mappings that the
model cannot have memorized from pre-training.
"""

import random
import numpy as np


def _make_sentiment_task(seed=44):
    """Sentiment classification with arbitrary labels (foo/bar instead of pos/neg)."""
    rng = random.Random(seed)

    positives = [
        "This movie was absolutely wonderful",
        "I loved every minute of this film",
        "A brilliant masterpiece of cinema",
        "The acting was superb and moving",
        "An incredible and touching story",
        "Best film I have seen this year",
        "The performances were outstanding",
        "A delightful and heartwarming movie",
        "Truly excellent in every way",
        "I was deeply impressed by this",
    ]
    negatives = [
        "This movie was terrible and boring",
        "I hated this film completely",
        "A total waste of time and money",
        "The acting was wooden and lifeless",
        "An awful and pointless story",
        "Worst film I have seen this year",
        "The performances were embarrassing",
        "A dreadful and tedious movie",
        "Truly awful in every way",
        "I was deeply disappointed by this",
    ]

    # Arbitrary labels (not "positive"/"negative" to prevent shortcutting)
    label_pos = "foo"
    label_neg = "bar"

    # 4 examples for few-shot, rest for testing
    examples = []
    for text in positives[:2]:
        examples.append({"text": text, "label": label_pos})
    for text in negatives[:2]:
        examples.append({"text": text, "label": label_neg})
    rng.shuffle(examples)

    test_items = []
    for text in positives[2:]:
        test_items.append({"text": text, "label": label_pos})
    for text in negatives[2:]:
        test_items.append({"text": text, "label": label_neg})
    rng.shuffle(test_items)

    return examples, test_items, [label_pos, label_neg]


def _make_category_task(seed=45):
    """Categorize words as 'alpha' (animal) or 'beta' (color)."""
    rng = random.Random(seed)

    animals = ["cat", "dog", "horse", "eagle", "shark", "rabbit", "lion", "bear", "whale", "snake"]
    colors = ["red", "blue", "green", "yellow", "purple", "orange", "pink", "brown", "gray", "white"]

    label_a = "alpha"
    label_b = "beta"

    examples = []
    for w in animals[:2]:
        examples.append({"text": w, "label": label_a})
    for w in colors[:2]:
        examples.append({"text": w, "label": label_b})
    rng.shuffle(examples)

    test_items = []
    for w in animals[2:]:
        test_items.append({"text": w, "label": label_a})
    for w in colors[2:]:
        test_items.append({"text": w, "label": label_b})
    rng.shuffle(test_items)

    return examples, test_items, [label_a, label_b]


def _make_parity_task(seed=46):
    """Classify numbers as 'X' (even) or 'Y' (odd)."""
    rng = random.Random(seed)
    label_even = "X"
    label_odd = "Y"

    examples = [
        {"text": "4", "label": label_even},
        {"text": "7", "label": label_odd},
        {"text": "12", "label": label_even},
        {"text": "3", "label": label_odd},
    ]

    test_items = []
    for n in [6, 8, 10, 14, 16, 18, 20, 22]:
        test_items.append({"text": str(n), "label": label_even})
    for n in [5, 9, 11, 13, 15, 17, 19, 21]:
        test_items.append({"text": str(n), "label": label_odd})
    rng.shuffle(test_items)

    return examples, test_items, [label_even, label_odd]


ICL_TASKS = {
    "sentiment": _make_sentiment_task,
    "category": _make_category_task,
    "parity": _make_parity_task,
}


def _build_icl_prompt(examples: list[dict], test_input: str, n_shots: int) -> str:
    """Build a few-shot prompt."""
    lines = []
    for ex in examples[:n_shots]:
        lines.append(f"Input: {ex['text']}\nOutput: {ex['label']}")
    lines.append(f"Input: {test_input}\nOutput:")
    return "\n".join(lines)


def evaluate_icl(
    model,
    tokenizer,
    device="cuda",
    n_shots: int = 4,
) -> dict:
    """Evaluate in-context learning capability.

    Runs each ICL task in both 0-shot and n-shot settings. The ICL score
    is the accuracy improvement from 0-shot to n-shot.

    Returns:
        Dict with per-task results, aggregate accuracy, and ICL gain.
    """
    from geometric.benchmarks.eval_utils import get_choice_probs

    task_results = {}

    for task_name, task_fn in ICL_TASKS.items():
        examples, test_items, labels = task_fn()

        for shots in [0, n_shots]:
            correct = 0
            items = []

            for item in test_items:
                prompt = _build_icl_prompt(examples, item["text"], shots)
                # Format labels with leading space for tokenization
                choices = [f" {l}" for l in labels]
                result = get_choice_probs(model, tokenizer, prompt, choices, device)

                predicted_label = labels[result["predicted"]]
                is_correct = predicted_label == item["label"]

                if is_correct:
                    correct += 1

                items.append({
                    "text": item["text"],
                    "label": item["label"],
                    "predicted": predicted_label,
                    "is_correct": is_correct,
                    "probs": dict(zip(labels, result["choice_probs"])),
                })

            n = len(test_items)
            key = f"{task_name}_{shots}shot"
            task_results[key] = {
                "accuracy": correct / n,
                "n_correct": correct,
                "n_total": n,
                "items": items,
            }

    # Compute ICL gain per task
    gains = []
    for task_name in ICL_TASKS:
        acc_0 = task_results[f"{task_name}_0shot"]["accuracy"]
        acc_k = task_results[f"{task_name}_{n_shots}shot"]["accuracy"]
        gains.append(acc_k - acc_0)

    # Aggregate
    all_kshot = [task_results[f"{t}_{n_shots}shot"] for t in ICL_TASKS]
    total_correct = sum(r["n_correct"] for r in all_kshot)
    total_n = sum(r["n_total"] for r in all_kshot)

    return {
        "accuracy": total_correct / total_n,
        "n_shots": n_shots,
        "mean_icl_gain": float(np.mean(gains)),
        "per_task_icl_gains": dict(zip(ICL_TASKS.keys(), gains)),
        "tasks": task_results,
    }
