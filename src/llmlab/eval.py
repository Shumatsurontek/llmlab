"""Evaluation: deterministic validation loss and a unigram baseline to beat."""

from __future__ import annotations

import math

import torch
from torch import nn

from llmlab.data.text import fixed_batches

NATS_TO_BITS = 1.0 / math.log(2.0)


def unigram_cross_entropy(train_tokens: torch.Tensor, val_tokens: torch.Tensor, vocab_size: int) -> float:
    counts = torch.bincount(train_tokens, minlength=vocab_size).double() + 1.0
    log_probabilities = torch.log(counts / counts.sum())
    return float(-log_probabilities[val_tokens].mean())


def evaluate(
    model: nn.Module,
    tokens: torch.Tensor,
    batches: int,
    batch_size: int,
    context_length: int,
    device: torch.device,
) -> float:
    was_training = model.training
    model.eval()
    losses = []
    with torch.no_grad():
        for inputs, targets in fixed_batches(tokens, batches, batch_size, context_length):
            _, loss = model(inputs.to(device), targets.to(device))
            losses.append(loss.item())
    model.train(was_training)
    return sum(losses) / len(losses)
