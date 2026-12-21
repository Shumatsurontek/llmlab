"""Evaluation: deterministic validation loss and a unigram baseline to beat."""

from __future__ import annotations

import math

import torch
from torch import nn

from llmlab.data.text import region_batches

NATS_TO_BITS = 1.0 / math.log(2.0)


def unigram_cross_entropy(train_tokens: torch.Tensor, val_tokens: torch.Tensor, vocab_size: int) -> float:
    counts = torch.bincount(train_tokens, minlength=vocab_size).double() + 1.0
    log_probabilities = torch.log(counts / counts.sum())
    return float(-log_probabilities[val_tokens].mean())


def evaluate(
    model: nn.Module,
    tokens: torch.Tensor,
    regions: int,
    region_tokens: int,
    context_length: int,
    batch_size: int,
    device: torch.device,
) -> float:
    """Mean loss per token over the fixed evaluation regions; `batch_size` only sets the memory used."""
    was_training = model.training
    model.eval()
    total = 0.0
    windows = 0
    with torch.no_grad():
        for inputs, targets in region_batches(tokens, regions, region_tokens, context_length, batch_size):
            _, loss = model(inputs.to(device), targets.to(device))
            total += loss.item() * inputs.size(0)
            windows += inputs.size(0)
    model.train(was_training)
    return total / windows
