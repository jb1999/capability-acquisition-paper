"""GPT-2 style decoder-only transformer for algorithmic tasks.

Pre-norm architecture (LayerNorm before attention/FFN), GELU activation,
learned positional embeddings, tied input/output embeddings, no dropout.
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class TransformerConfig:
    vocab_size: int = 41  # set by tokenizer
    max_seq_len: int = 48
    n_layers: int = 4
    d_model: int = 192
    n_heads: int = 6
    d_ff: int = 768


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.d_head = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, T, D)
        q, k, v = qkv.unbind(0)

        # Causal attention via scaled_dot_product_attention
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(B, T, C)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.fc2 = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = MultiHeadSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.ff = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class AlgoTransformer(nn.Module):
    """Decoder-only transformer for algorithmic sequence prediction."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.ln_f = nn.LayerNorm(config.d_model)
        # Tied output embeddings — share weight with token_emb
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

        self._init_weights()

    def _init_weights(self):
        """GPT-2 style initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        # Scale residual projections by 1/sqrt(2*n_layers) per GPT-2
        for block in self.blocks:
            nn.init.normal_(
                block.attn.out_proj.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2 * self.config.n_layers),
            )
            nn.init.normal_(
                block.ff.fc2.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2 * self.config.n_layers),
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass.

        Args:
            input_ids: (B, T) token IDs
            targets: (B, T) target IDs for loss computation (shifted internally)
            loss_mask: (B, T) binary mask — 1 for positions to include in loss

        Returns:
            (logits, loss) where loss is None if targets not provided
        """
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)

        x = self.token_emb(input_ids) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, V)

        loss = None
        if targets is not None:
            # Shift: predict next token
            shift_logits = logits[:, :-1].contiguous()
            shift_targets = targets[:, 1:].contiguous()

            if loss_mask is not None:
                shift_mask = loss_mask[:, 1:].contiguous()
                # Compute per-token loss, then mask
                per_token_loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_targets.view(-1),
                    reduction="none",
                )
                per_token_loss = per_token_loss.view(B, T - 1)
                masked_loss = per_token_loss * shift_mask
                n_tokens = shift_mask.sum()
                loss = masked_loss.sum() / n_tokens.clamp(min=1)
            else:
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_targets.view(-1),
                )

        return logits, loss

    def param_count(self) -> int:
        """Trainable parameter count (accounting for tied embeddings)."""
        # Subtract lm_head since it shares weight with token_emb
        return sum(p.numel() for p in self.parameters()) - self.lm_head.weight.numel()


def make_model(size: str, vocab_size: int, max_seq_len: int = 48) -> AlgoTransformer:
    """Create a model from a size name."""
    from geometric.algo import MODEL_CONFIGS
    cfg = MODEL_CONFIGS[size]
    config = TransformerConfig(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        **cfg,
    )
    return AlgoTransformer(config)
