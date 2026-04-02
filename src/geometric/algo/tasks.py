"""Data generation for 8 algorithmic tasks × 3 difficulty levels.

Each task generates (input_text, output_text) pairs.
Format: "<TASK> <input> = <output>"

Tasks:
  COPY  — copy N tokens
  REV   — reverse N tokens
  CMP   — compare two numbers (LESS/EQUAL/GREATER)
  PAR   — parity of N bits (ODD/EVEN)
  ADD   — addition of two numbers
  MOD   — modular arithmetic (x mod p)
  SORT  — sort N numbers
  MUL   — multiplication of two numbers
"""

from __future__ import annotations
import random
from typing import Optional

from geometric.algo.tokenizer import AlgoTokenizer


# ---------------------------------------------------------------------------
# Task generators — each returns (full_text, answer_text)
# ---------------------------------------------------------------------------

def _gen_copy(level: int, rng: random.Random) -> tuple[str, str]:
    n = {1: 3, 2: 5, 3: 8}[level]
    tokens = [str(rng.randint(0, 9)) for _ in range(n)]
    inp = " ".join(tokens)
    out = " ".join(tokens)
    return f"COPY {inp} = {out}", out


def _gen_rev(level: int, rng: random.Random) -> tuple[str, str]:
    n = {1: 3, 2: 5, 3: 8}[level]
    tokens = [str(rng.randint(0, 9)) for _ in range(n)]
    inp = " ".join(tokens)
    out = " ".join(reversed(tokens))
    return f"REV {inp} = {out}", out


def _gen_cmp(level: int, rng: random.Random) -> tuple[str, str]:
    n_digits = {1: 1, 2: 2, 3: 3}[level]
    lo, hi = 10 ** (n_digits - 1) if n_digits > 1 else 0, 10**n_digits - 1
    a = rng.randint(lo, hi)
    b = rng.randint(lo, hi)
    if a < b:
        label = "LESS"
    elif a > b:
        label = "GREATER"
    else:
        label = "EQUAL"
    return f"CMP {a} {b} = {label}", label


def _gen_par(level: int, rng: random.Random) -> tuple[str, str]:
    n = {1: 4, 2: 6, 3: 8}[level]
    bits = [rng.randint(0, 1) for _ in range(n)]
    inp = " ".join(str(b) for b in bits)
    label = "EVEN" if sum(bits) % 2 == 0 else "ODD"
    return f"PAR {inp} = {label}", label


def _gen_add(level: int, rng: random.Random) -> tuple[str, str]:
    n_digits = {1: 1, 2: 2, 3: 3}[level]
    lo, hi = 10 ** (n_digits - 1) if n_digits > 1 else 0, 10**n_digits - 1
    a = rng.randint(lo, hi)
    b = rng.randint(lo, hi)
    result = a + b
    return f"ADD {a} {b} = {result}", str(result)


def _gen_mod(level: int, rng: random.Random) -> tuple[str, str]:
    primes = {1: [2, 3, 5, 7], 2: [7, 11, 13], 3: [13, 17, 19, 23]}[level]
    p = rng.choice(primes)
    # x range scales with prime to give reasonable distribution
    x = rng.randint(0, p * 10)
    result = x % p
    return f"MOD {x} {p} = {result}", str(result)


def _gen_sort(level: int, rng: random.Random) -> tuple[str, str]:
    n = {1: 3, 2: 5, 3: 8}[level]
    nums = [rng.randint(0, 9) for _ in range(n)]
    inp = " ".join(str(x) for x in nums)
    out = " ".join(str(x) for x in sorted(nums))
    return f"SORT {inp} = {out}", out


def _gen_mul(level: int, rng: random.Random) -> tuple[str, str]:
    configs = {1: (1, 1), 2: (1, 2), 3: (2, 2)}[level]
    d1, d2 = configs
    lo1 = 10 ** (d1 - 1) if d1 > 1 else 0
    lo2 = 10 ** (d2 - 1) if d2 > 1 else 0
    a = rng.randint(lo1, 10**d1 - 1)
    b = rng.randint(lo2, 10**d2 - 1)
    result = a * b
    return f"MUL {a} {b} = {result}", str(result)


TASK_GENERATORS = {
    "COPY": _gen_copy,
    "REV": _gen_rev,
    "CMP": _gen_cmp,
    "PAR": _gen_par,
    "ADD": _gen_add,
    "MOD": _gen_mod,
    "SORT": _gen_sort,
    "MUL": _gen_mul,
}


def generate_sample(
    task: str, level: int, rng: Optional[random.Random] = None
) -> tuple[str, str]:
    """Generate one (full_text, answer_text) sample for a task×level."""
    if rng is None:
        rng = random.Random()
    return TASK_GENERATORS[task](level, rng)


def generate_test_set(
    n_per_task_level: int = 1000, seed: int = 0
) -> dict[tuple[str, int], list[tuple[str, str]]]:
    """Generate fixed test set: n samples per task×level.

    Returns dict mapping (task, level) → list of (full_text, answer_text).
    """
    test_data = {}
    for task in TASK_GENERATORS:
        for level in [1, 2, 3]:
            rng = random.Random(seed + hash((task, level)))
            samples = [generate_sample(task, level, rng) for _ in range(n_per_task_level)]
            test_data[(task, level)] = samples
    return test_data


def generate_training_batch(
    batch_size: int, rng: random.Random
) -> list[tuple[str, str]]:
    """Generate a training batch sampling uniformly across all 8 task types.

    Each sample picks a random task (uniform) and random level (uniform).
    Returns list of (full_text, answer_text).
    """
    tasks = list(TASK_GENERATORS.keys())
    levels = [1, 2, 3]
    batch = []
    for _ in range(batch_size):
        task = rng.choice(tasks)
        level = rng.choice(levels)
        batch.append(generate_sample(task, level, rng))
    return batch
