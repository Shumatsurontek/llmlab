"""Autoregressive sampling: every knob is an argument, and the number of new tokens is bounded."""

from __future__ import annotations

import torch
from torch import nn

NEW_TOKENS_MAX = 100_000


def next_token_probabilities(logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
    """Softmax of `logits / temperature` restricted to the `top_k` largest logits of each row."""
    assert temperature > 0.0, "temperature must be > 0; use top_k = 1 for greedy decoding"
    assert 1 <= top_k <= logits.size(-1), f"top_k {top_k} outside [1, {logits.size(-1)}]"
    scaled = logits / temperature
    kth_largest = torch.topk(scaled, top_k, dim=-1).values[..., -1:]
    return torch.softmax(scaled.masked_fill(scaled < kth_largest, float("-inf")), dim=-1)


def generate(
    model: nn.Module,
    prompt: torch.Tensor,
    max_new_tokens: int,
    context_length: int,
    temperature: float,
    top_k: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Extend each row of `prompt` by `max_new_tokens` sampled tokens.

    The model sees at most the last `context_length` tokens. Sampling draws on the CPU from `generator`,
    so the continuation depends on the seed and not on the device's random stream.
    """
    assert prompt.dim() == 2 and prompt.size(1) >= 1, "prompt must be (batch, steps) with at least one token"
    assert 1 <= max_new_tokens <= NEW_TOKENS_MAX, f"max_new_tokens outside [1, {NEW_TOKENS_MAX}]"
    assert context_length >= 1, "context_length must be >= 1"
    was_training = model.training
    model.eval()
    tokens = prompt
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits, _ = model(tokens[:, -context_length:], None)
            probabilities = next_token_probabilities(logits[:, -1, :], temperature, top_k)
            drawn = torch.multinomial(probabilities.cpu(), 1, generator=generator)
            tokens = torch.cat([tokens, drawn.to(tokens.device)], dim=1)
    model.train(was_training)
    return tokens
