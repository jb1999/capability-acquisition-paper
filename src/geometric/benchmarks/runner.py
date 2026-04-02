"""Run all Tier 1 behavioral benchmarks on a model checkpoint."""

import time
from typing import Optional


def run_all_benchmarks(
    model,
    tokenizer,
    device: str = "cuda",
    benchmarks: Optional[list[str]] = None,
) -> dict:
    """Run all (or selected) Tier 1 behavioral benchmarks.

    Args:
        model: Loaded language model.
        tokenizer: Tokenizer.
        device: Compute device.
        benchmarks: List of benchmark IDs to run. None = all.
                    Options: 'syntactic', 'semantic', 'arithmetic', 'icl', 'factual', 'logical'

    Returns:
        Dict keyed by benchmark name with results.
    """
    from geometric.benchmarks.syntactic import evaluate_syntactic
    from geometric.benchmarks.semantic import evaluate_semantic
    from geometric.benchmarks.arithmetic import evaluate_arithmetic
    from geometric.benchmarks.icl import evaluate_icl
    from geometric.benchmarks.factual import evaluate_factual
    from geometric.benchmarks.logical import evaluate_logical

    all_benchmarks = {
        "syntactic": evaluate_syntactic,
        "semantic": evaluate_semantic,
        "arithmetic": evaluate_arithmetic,
        "icl": evaluate_icl,
        "factual": evaluate_factual,
        "logical": evaluate_logical,
    }

    if benchmarks is not None:
        to_run = {k: v for k, v in all_benchmarks.items() if k in benchmarks}
    else:
        to_run = all_benchmarks

    results = {}
    for name, eval_fn in to_run.items():
        t0 = time.time()
        try:
            results[name] = eval_fn(model, tokenizer, device)
            results[name]["_elapsed_sec"] = round(time.time() - t0, 1)
        except Exception as e:
            results[name] = {"error": str(e), "_elapsed_sec": round(time.time() - t0, 1)}

    return results
