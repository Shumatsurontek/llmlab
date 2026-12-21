"""Bounded training loop: stops at max_steps, raises when the wall-clock envelope or the loss breaks."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

from llmlab.config import ModelConfig, TrainConfig
from llmlab.data.text import sample_batch
from llmlab.eval import evaluate
from llmlab.runtime import synchronize

THROUGHPUT_WARMUP_STEPS = 20


class EnvelopeExceeded(RuntimeError):
    pass


class TrainingDiverged(RuntimeError):
    pass


@dataclass(frozen=True, kw_only=True)
class EvalPoint:
    step: int
    train_loss: float
    val_loss: float


@dataclass(frozen=True, kw_only=True)
class TrainResult:
    steps: int
    tokens_seen: int
    wall_seconds: float
    train_seconds: float
    steady_seconds: float
    steady_steps: int
    last_train_loss: float
    final_val_loss: float
    history: tuple[EvalPoint, ...]


def learning_rate_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / (cfg.max_steps - cfg.warmup_steps)
    floor = cfg.learning_rate * cfg.min_lr_ratio
    return floor + 0.5 * (cfg.learning_rate - floor) * (1.0 + math.cos(math.pi * progress))


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    groups = [
        {"params": [p for p in parameters if p.dim() >= 2], "weight_decay": cfg.weight_decay},
        {"params": [p for p in parameters if p.dim() < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2), eps=cfg.eps)


def _check_envelope(elapsed: float, step: int, cfg: TrainConfig) -> None:
    if elapsed > cfg.max_wall_seconds:
        raise EnvelopeExceeded(
            f"wall-clock envelope exceeded at step {step}/{cfg.max_steps}: "
            f"{elapsed:.1f}s > {cfg.max_wall_seconds:.1f}s; no results written"
        )


def train(
    model: nn.Module,
    train_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    model_cfg: ModelConfig,
    cfg: TrainConfig,
    device: torch.device,
    clock: Callable[[], float],
    make_optimizer: Callable[[nn.Module, TrainConfig], torch.optim.Optimizer],
) -> TrainResult:
    """Train inside the step, token and wall-clock envelope of `cfg`.

    The loop sets the learning rate of every parameter group at each step from the warmup and cosine
    schedule of `cfg`; `make_optimizer` decides everything else. `build_optimizer` is the lab's AdamW.
    """
    generator = torch.Generator().manual_seed(cfg.seed)
    optimizer = make_optimizer(model, cfg)
    history: list[EvalPoint] = []
    loss_value = math.nan
    train_seconds = 0.0
    steady_seconds = 0.0
    steady_steps = 0
    model.train()
    started = clock()
    for step in range(cfg.max_steps):
        step_started = clock()
        _check_envelope(step_started - started, step, cfg)
        rate = learning_rate_at(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = rate
        inputs, targets = sample_batch(
            train_tokens, cfg.batch_size, model_cfg.context_length, generator, device
        )
        _, loss = model(inputs, targets)
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise TrainingDiverged(f"non-finite training loss {loss_value} at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
        optimizer.step()
        synchronize(device)
        step_seconds = clock() - step_started
        train_seconds += step_seconds
        if step >= THROUGHPUT_WARMUP_STEPS:
            steady_seconds += step_seconds
            steady_steps += 1
        if (step + 1) % cfg.eval_every_steps == 0 or step + 1 == cfg.max_steps:
            val_loss = evaluate(
                model,
                val_tokens,
                cfg.eval_regions,
                cfg.eval_region_tokens,
                model_cfg.context_length,
                cfg.batch_size,
                device,
            )
            history.append(EvalPoint(step=step + 1, train_loss=loss_value, val_loss=val_loss))
    wall_seconds = clock() - started
    _check_envelope(wall_seconds, cfg.max_steps, cfg)
    return TrainResult(
        steps=cfg.max_steps,
        tokens_seen=cfg.max_steps * cfg.batch_size * model_cfg.context_length,
        wall_seconds=wall_seconds,
        train_seconds=train_seconds,
        steady_seconds=steady_seconds,
        steady_steps=steady_steps,
        last_train_loss=loss_value,
        final_val_loss=history[-1].val_loss,
        history=tuple(history),
    )
