"""Utilities for loading Pythia checkpoints and managing model lifecycle."""

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GPTNeoXForCausalLM
from typing import Optional
from geometric import PYTHIA_MODELS, PYTHIA_STEPS

CHECKPOINTS_DIR = Path("checkpoints")


def get_model_name(size: str) -> str:
    """Get full HuggingFace model name from short size string."""
    if size not in PYTHIA_MODELS:
        raise ValueError(f"Unknown model size '{size}'. Choose from: {list(PYTHIA_MODELS.keys())}")
    return PYTHIA_MODELS[size]


def get_previous_step(step: int) -> Optional[int]:
    """Get the checkpoint step immediately before this one."""
    idx = PYTHIA_STEPS.index(step)
    return PYTHIA_STEPS[idx - 1] if idx > 0 else None


def load_model(
    size: str,
    step: int,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    gradient_checkpointing: bool = False,
) -> GPTNeoXForCausalLM:
    """Load a Pythia checkpoint.

    Args:
        size: Model size key (e.g., '160m', '410m', '1b')
        step: Training step number
        device: Target device
        dtype: Model dtype (float16 for eval, float32 for Hessian)
        gradient_checkpointing: Enable for 2.8B+ to fit in 24GB
    """
    model_name = get_model_name(size)
    revision = f"step{step}"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        revision=revision,
        dtype=dtype,
        cache_dir=str(CHECKPOINTS_DIR / "hf_cache"),
    )

    if gradient_checkpointing:
        model.gradient_checkpointing_enable()

    model = model.to(device)
    model.eval()
    return model


def load_tokenizer(size: str = "160m") -> AutoTokenizer:
    """Load Pythia tokenizer (shared across all sizes)."""
    model_name = get_model_name(size)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=str(CHECKPOINTS_DIR / "hf_cache"),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def get_trainable_params(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Get list of parameters that require gradients."""
    return [p for p in model.parameters() if p.requires_grad]


def param_count(model: torch.nn.Module) -> int:
    """Total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def named_layer_params(model: GPTNeoXForCausalLM) -> dict[str, torch.Tensor]:
    """Get named parameter tensors organized by layer.

    Returns dict with keys like 'embed', 'layer_0', ..., 'layer_N', 'ln_f', 'head'.
    Each value is a list of (name, param) tuples for that layer.
    """
    layers = {}
    for name, param in model.named_parameters():
        if "embed" in name:
            key = "embed"
        elif "layers." in name:
            # e.g., 'gpt_neox.layers.5.attention.query_key_value.weight'
            layer_num = int(name.split("layers.")[1].split(".")[0])
            key = f"layer_{layer_num}"
        elif "final_layer_norm" in name or "ln_f" in name:
            key = "ln_f"
        elif "embed_out" in name or "lm_head" in name:
            key = "head"
        else:
            key = "other"

        if key not in layers:
            layers[key] = []
        layers[key].append((name, param))

    return layers
