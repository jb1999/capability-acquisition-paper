"""Shared evaluation utilities for behavioral benchmarks.

Key design principle: store full log-probabilities, not just accuracy.
This avoids the "emergence mirage" (Schaeffer et al., 2023) and enables
continuous metrics that reveal gradual improvement vs. true phase transitions.
"""

import torch
import numpy as np
from typing import Optional


@torch.no_grad()
def get_logprobs_for_completion(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    completion: str,
    device: str = "cuda",
) -> dict:
    """Get per-token log-probabilities for a specific completion given a prompt.

    Args:
        model: Language model.
        tokenizer: Tokenizer.
        prompt: The context/prompt text.
        completion: The expected completion text.
        device: Compute device.

    Returns:
        Dict with 'logprob' (total), 'mean_logprob', 'token_logprobs' (per-token).
    """
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    completion_ids = tokenizer.encode(completion, add_special_tokens=False)
    full_ids = prompt_ids + completion_ids

    input_ids = torch.tensor([full_ids], device=device)
    outputs = model(input_ids=input_ids)
    logits = outputs.logits[0]  # (seq_len, vocab_size)

    # Log-softmax over vocabulary
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)

    # Extract log-probs for each completion token
    # Token at position i predicts token at position i+1
    completion_start = len(prompt_ids)
    token_logprobs = []
    for i, token_id in enumerate(completion_ids):
        pos = completion_start + i - 1  # logits at pos predict token at pos+1
        if pos >= 0 and pos < log_probs.shape[0]:
            token_logprobs.append(log_probs[pos, token_id].item())

    total_logprob = sum(token_logprobs) if token_logprobs else float("-inf")
    mean_logprob = np.mean(token_logprobs) if token_logprobs else float("-inf")

    return {
        "logprob": total_logprob,
        "mean_logprob": mean_logprob,
        "token_logprobs": token_logprobs,
        "n_tokens": len(token_logprobs),
    }


@torch.no_grad()
def get_choice_probs(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    choices: list[str],
    device: str = "cuda",
) -> dict:
    """Get probabilities for multiple choice completions.

    Args:
        model: Language model.
        tokenizer: Tokenizer.
        prompt: The context/prompt text.
        choices: List of possible completions.
        device: Compute device.

    Returns:
        Dict with per-choice logprobs, normalized probs, and predicted choice.
    """
    results = []
    for choice in choices:
        r = get_logprobs_for_completion(model, tokenizer, prompt, choice, device)
        results.append(r)

    logprobs = [r["mean_logprob"] for r in results]
    # Normalize to probabilities
    max_lp = max(logprobs)
    probs = np.exp(np.array(logprobs) - max_lp)
    probs = probs / probs.sum()

    predicted = int(np.argmax(probs))

    return {
        "choice_logprobs": logprobs,
        "choice_probs": probs.tolist(),
        "predicted": predicted,
        "predicted_choice": choices[predicted],
    }


@torch.no_grad()
def next_token_probs(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    device: str = "cuda",
    top_k: int = 50,
) -> dict:
    """Get top-k next token probabilities after a prompt.

    Returns:
        Dict with top-k tokens, their probabilities, and entropy.
    """
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    outputs = model(input_ids=input_ids)
    logits = outputs.logits[0, -1]  # last position

    probs = torch.softmax(logits, dim=-1)
    top_probs, top_ids = probs.topk(top_k)

    # Entropy of full distribution
    log_probs = torch.log_softmax(logits, dim=-1)
    entropy = -(probs * log_probs).sum().item()

    tokens = [tokenizer.decode([tid]) for tid in top_ids.tolist()]

    return {
        "top_tokens": tokens,
        "top_probs": top_probs.tolist(),
        "top_ids": top_ids.tolist(),
        "entropy": entropy,
    }
