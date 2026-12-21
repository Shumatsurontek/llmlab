"""Bounded training loop for fixed-format batches with loss on the answer only.

The core loop samples windows from one token stream and takes loss on every position; this task needs one
example per row and loss on the sum alone. The schedule and the optimizer are the core's
(`learning_rate_at`, `build_optimizer`); `LoopConfig` carries the fields they read.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from addition import IGNORE
from torch import nn

from llmlab.runtime import synchronize
from llmlab.train import EnvelopeExceeded, TrainingDiverged, build_optimizer, learning_rate_at

THROUGHPUT_WARMUP_STEPS = 20


@dataclass(frozen=True, kw_only=True)
class LoopConfig:
    batch_size: int
    learning_rate: float
    min_lr_ratio: float
    warmup_steps: int
    weight_decay: float
    beta1: float
    beta2: float
    eps: float
    grad_clip_norm: float
    max_steps: int
    max_sequences: int
    max_wall_seconds: float
    eval_every_steps: int


def _check_envelope(elapsed: float, step: int, cfg: LoopConfig) -> None:
    if elapsed > cfg.max_wall_seconds:
        raise EnvelopeExceeded(
            f"wall-clock envelope exceeded at step {step}/{cfg.max_steps}: "
            f"{elapsed:.1f}s > {cfg.max_wall_seconds:.1f}s; no results written"
        )


def answer_losses(model: nn.Module, sequences: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cross-entropy in nats at every position of `targets`, zero where the target is `IGNORE`."""
    logits, _ = model(sequences[:, :-1], None)
    losses = F.cross_entropy(logits.transpose(1, 2), targets.clamp(min=0), reduction="none")
    return losses * (targets != IGNORE)


def answer_loss(model: nn.Module, sequences: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy in nats over the positions of `targets` that are not `IGNORE`."""
    return answer_losses(model, sequences, targets).sum() / (targets != IGNORE).sum()


def train_answer_only(
    model: nn.Module,
    next_batch: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    cfg: LoopConfig,
    device: torch.device,
    clock: Callable[[], float],
    probe: Callable[[], dict],
) -> dict:
    """Run `cfg.max_steps` steps; raise on a non-finite loss or past `cfg.max_wall_seconds`.

    `probe` is called every `cfg.eval_every_steps` steps and after the last one; what it returns is
    recorded next to the training loss of that step.
    """
    assert 0 <= cfg.warmup_steps < cfg.max_steps, "warmup_steps must be in [0, max_steps)"
    assert cfg.max_steps > THROUGHPUT_WARMUP_STEPS, "too few steps to measure steady throughput"
    assert cfg.max_steps * cfg.batch_size <= cfg.max_sequences, "planned sequences exceed max_sequences"
    optimizer = build_optimizer(model, cfg)
    history = []
    steady_seconds = 0.0
    model.train()
    started = clock()
    for step in range(cfg.max_steps):
        step_started = clock()
        _check_envelope(step_started - started, step, cfg)
        rate = learning_rate_at(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = rate
        sequences, targets = next_batch()
        loss = answer_loss(model, sequences.to(device), targets.to(device))
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise TrainingDiverged(f"non-finite training loss {loss_value} at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
        optimizer.step()
        synchronize(device)
        if step >= THROUGHPUT_WARMUP_STEPS:
            steady_seconds += clock() - step_started
        if (step + 1) % cfg.eval_every_steps == 0 or step + 1 == cfg.max_steps:
            history.append({"step": step + 1, "train_loss_nats": loss_value} | probe())
            model.train()
    wall_seconds = clock() - started
    _check_envelope(wall_seconds, cfg.max_steps, cfg)
    steady_steps = cfg.max_steps - THROUGHPUT_WARMUP_STEPS
    return {
        "steps": cfg.max_steps,
        "wall_seconds": wall_seconds,
        "steady_sequences_per_second": steady_steps * cfg.batch_size / steady_seconds,
        "last_train_loss_nats": loss_value,
        "history": history,
    }
