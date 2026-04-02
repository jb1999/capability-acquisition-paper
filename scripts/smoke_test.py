#!/usr/bin/env python
"""Quick smoke test: load one checkpoint, run G5 + one benchmark.

Usage:
    python scripts/smoke_test.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import time
import torch

print("=== Smoke Test ===")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# Test 1: Load a checkpoint
print("\n--- Test 1: Load Pythia-160M-deduped step 0 ---")
t0 = time.time()
from geometric.model_utils import load_model, load_tokenizer
model = load_model("160m", 0, device="cuda", dtype=torch.float16)
tokenizer = load_tokenizer("160m")
print(f"  Loaded in {time.time()-t0:.1f}s")
print(f"  Params: {sum(p.numel() for p in model.parameters()):,}")

# Test 2: G5 parameter stats
print("\n--- Test 2: G5 Parameter Statistics ---")
t0 = time.time()
from geometric.measures.param_stats import compute_param_stats
stats = compute_param_stats(model)
print(f"  Computed in {time.time()-t0:.1f}s")
print(f"  Layers: {[k for k in stats if k != '_global']}")
print(f"  Global norm: {stats['_global']['total_norm']:.4f}")

# Test 3: One behavioral benchmark (syntactic — fast)
print("\n--- Test 3: Syntactic Benchmark ---")
t0 = time.time()
from geometric.benchmarks.syntactic import evaluate_syntactic
result = evaluate_syntactic(model, tokenizer, device="cuda")
print(f"  Computed in {time.time()-t0:.1f}s")
print(f"  Accuracy: {result['accuracy']:.3f} ({result['n_correct']}/{result['n_total']})")
print(f"  Mean logprob diff: {result['mean_logprob_diff']:.4f}")

# Test 4: Arithmetic benchmark
print("\n--- Test 4: Arithmetic Benchmark ---")
t0 = time.time()
from geometric.benchmarks.arithmetic import evaluate_arithmetic
result = evaluate_arithmetic(model, tokenizer, device="cuda", n_shots=3)
print(f"  Computed in {time.time()-t0:.1f}s")
print(f"  Accuracy: {result['accuracy']:.3f}")
for op, r in result["by_operation"].items():
    print(f"    {op}: {r['accuracy']:.3f}")

# Test 5: Save results
print("\n--- Test 5: Save Results ---")
from geometric.results_store import save_json_results
path = save_json_results("160m", 0, "smoke_test", {
    "param_stats": stats,
    "syntactic": result,
})
print(f"  Saved to {path}")

# Clean up
del model
torch.cuda.empty_cache()

print("\n=== All smoke tests passed! ===")
