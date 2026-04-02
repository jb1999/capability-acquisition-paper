#!/usr/bin/env python
"""Prepare and cache validation data for Hessian and loss computations.

Downloads the Pile test split, tokenizes it, and saves to shared storage.
Also prepares per-capability benchmark datasets.

Usage:
    python scripts/prepare_validation_data.py
    python scripts/prepare_validation_data.py --n-examples 5000 --seq-len 512
"""

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
from pathlib import Path
DATA_DIR = Path("data")
from geometric.model_utils import load_tokenizer


def prepare_pile_validation(n_examples: int = 10000, seq_len: int = 512):
    """Download and tokenize Pile test split for Hessian computations."""
    from datasets import load_dataset

    cache_path = DATA_DIR / "val_pile_10k.pt"
    if cache_path.exists():
        print(f"Validation data already exists at {cache_path}")
        data = torch.load(cache_path, weights_only=False)
        print(f"  Shape: {data['input_ids'].shape}")
        return

    print(f"Loading validation text data...")
    # Try multiple sources in order of preference
    ds = None
    for source_name, source_args in [
        ("EleutherAI/the_pile_deduplicated", {"split": "test", "streaming": True}),
        ("EleutherAI/the_pile_deduplicated", {"split": "train", "streaming": True}),
        ("monology/pile-uncopyrighted", {"split": "train", "streaming": True}),
        ("wikitext", {"name": "wikitext-103-raw-v1", "split": "train", "streaming": True}),
    ]:
        try:
            print(f"  Trying {source_name} ({source_args.get('split', '')})...")
            ds = load_dataset(source_name, **source_args)
            # Verify we can iterate
            next(iter(ds))
            print(f"  Using {source_name}")
            break
        except Exception as e:
            print(f"  Failed: {e}")
            ds = None
    if ds is None:
        raise RuntimeError("Could not load any validation dataset")

    tokenizer = load_tokenizer("160m")

    print(f"Tokenizing {n_examples} examples (seq_len={seq_len})...")
    all_input_ids = []
    all_attention_masks = []

    for i, example in enumerate(ds):
        if i >= n_examples:
            break

        text = example.get("text", "")
        if len(text.strip()) < 50:  # skip very short examples
            continue

        tokens = tokenizer(
            text,
            max_length=seq_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        all_input_ids.append(tokens["input_ids"][0])
        all_attention_masks.append(tokens["attention_mask"][0])

        if (i + 1) % 1000 == 0:
            print(f"  Tokenized {i + 1} examples...")

    input_ids = torch.stack(all_input_ids)
    attention_mask = torch.stack(all_attention_masks)

    data = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "seq_len": seq_len,
        "n_examples": len(all_input_ids),
        "source": "pile_test",
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(data, cache_path)
    print(f"Saved {len(all_input_ids)} examples to {cache_path}")
    print(f"  Shape: {input_ids.shape}")
    print(f"  Size: {cache_path.stat().st_size / 1e6:.1f} MB")


def prepare_wikitext_validation(n_examples: int = 2000, seq_len: int = 512):
    """Prepare WikiText-103 test set as an alternative validation source."""
    from datasets import load_dataset

    cache_path = DATA_DIR / "val_wikitext_2k.pt"
    if cache_path.exists():
        print(f"WikiText validation data already exists at {cache_path}")
        return

    print("Loading WikiText-103 test split...")
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="test")
    tokenizer = load_tokenizer("160m")

    all_input_ids = []
    all_attention_masks = []

    for example in ds:
        if len(all_input_ids) >= n_examples:
            break

        text = example.get("text", "")
        if len(text.strip()) < 50:
            continue

        tokens = tokenizer(
            text,
            max_length=seq_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        all_input_ids.append(tokens["input_ids"][0])
        all_attention_masks.append(tokens["attention_mask"][0])

    input_ids = torch.stack(all_input_ids)
    attention_mask = torch.stack(all_attention_masks)

    data = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "seq_len": seq_len,
        "n_examples": len(all_input_ids),
        "source": "wikitext-103-test",
    }

    torch.save(data, cache_path)
    print(f"Saved {len(all_input_ids)} examples to {cache_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-examples", type=int, default=10000)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--skip-wikitext", action="store_true")
    args = parser.parse_args()

    prepare_pile_validation(args.n_examples, args.seq_len)
    if not args.skip_wikitext:
        prepare_wikitext_validation(2000, args.seq_len)
