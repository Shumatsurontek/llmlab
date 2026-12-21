from __future__ import annotations

import dataclasses
import itertools
import time

import pytest
import torch
from torch import nn

from llmlab.config import TrainConfig, parse_config
from llmlab.models.gpt import GPT
from llmlab.train import EnvelopeExceeded, TrainingDiverged, build_optimizer, learning_rate_at, train

CPU = torch.device("cpu")


@pytest.fixture
def cfg(tiny_table):
    return parse_config(tiny_table)


@pytest.fixture
def tokens() -> tuple[torch.Tensor, torch.Tensor]:
    stream = torch.tensor(list(b"abcdefgh" * 200))
    return stream[:1200], stream[1200:]


def run(cfg, tokens, clock=time.monotonic):
    torch.manual_seed(cfg.train.seed)
    return train(GPT(cfg.model), tokens[0], tokens[1], cfg.model, cfg.train, CPU, clock, build_optimizer)


def test_learning_rate_warms_up_linearly_then_decays_to_the_floor(cfg):
    train_cfg = cfg.train
    assert learning_rate_at(0, train_cfg) == pytest.approx(train_cfg.learning_rate / train_cfg.warmup_steps)
    assert learning_rate_at(train_cfg.warmup_steps, train_cfg) == pytest.approx(train_cfg.learning_rate)
    rates = [learning_rate_at(step, train_cfg) for step in range(train_cfg.warmup_steps, train_cfg.max_steps)]
    assert all(a > b for a, b in itertools.pairwise(rates))
    assert rates[-1] > train_cfg.learning_rate * train_cfg.min_lr_ratio
    assert learning_rate_at(train_cfg.max_steps, train_cfg) == pytest.approx(
        train_cfg.learning_rate * train_cfg.min_lr_ratio
    )


def test_weight_decay_applies_to_matrices_only(cfg):
    optimizer = build_optimizer(GPT(cfg.model), cfg.train)
    decayed, exempt = optimizer.param_groups
    assert decayed["weight_decay"] == cfg.train.weight_decay and all(p.dim() >= 2 for p in decayed["params"])
    assert exempt["weight_decay"] == 0.0 and all(p.dim() < 2 for p in exempt["params"])


def test_training_reduces_validation_loss_and_reports_exact_token_count(cfg, tokens):
    result = run(cfg, tokens)
    assert result.steps == cfg.train.max_steps
    assert result.tokens_seen == cfg.train.max_steps * cfg.train.batch_size * cfg.model.context_length
    assert [point.step for point in result.history] == [10, 20]
    assert result.history[-1].val_loss < result.history[0].val_loss
    assert result.final_val_loss == result.history[-1].val_loss


def test_same_seed_gives_identical_losses_on_cpu(cfg, tokens):
    assert run(cfg, tokens).history == run(cfg, tokens).history


def test_exceeding_the_wall_clock_envelope_raises_instead_of_truncating(cfg, tokens):
    ticks = itertools.count(start=0.0, step=cfg.train.max_wall_seconds)
    with pytest.raises(
        EnvelopeExceeded, match=r"wall-clock envelope exceeded at step 1/20: 180\.0s > 60\.0s"
    ):
        run(cfg, tokens, clock=lambda: next(ticks))


def test_non_finite_loss_raises_instead_of_continuing(cfg, tokens):
    class Broken(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(2, 2))

        def forward(self, inputs, targets):
            return None, self.weight.sum() * float("nan")

    with pytest.raises(TrainingDiverged, match="non-finite"):
        train(Broken(), tokens[0], tokens[1], cfg.model, cfg.train, CPU, time.monotonic, build_optimizer)


def test_train_config_is_frozen(cfg):
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.train.max_steps = 1


def test_every_step_synchronizes_the_device_before_its_timer_closes(cfg, tokens, monkeypatch):
    calls = []
    monkeypatch.setattr("llmlab.train.synchronize", lambda device: calls.append(device.type))
    result = run(cfg, tokens)
    assert calls == ["cpu"] * result.steps, "an unsynchronised step would push its work into the next timer"


def test_the_optimizer_passed_in_is_the_one_stepped_and_the_loop_sets_its_learning_rate(cfg, tokens):
    made = []

    def plain_sgd(model: nn.Module, train_cfg: TrainConfig) -> torch.optim.Optimizer:
        made.append(torch.optim.SGD(model.parameters(), lr=123.0, momentum=0.0))
        return made[0]

    train(GPT(cfg.model), tokens[0], tokens[1], cfg.model, cfg.train, CPU, time.monotonic, plain_sgd)
    assert len(made) == 1
    last_step = cfg.train.max_steps - 1
    assert made[0].param_groups[0]["lr"] == pytest.approx(learning_rate_at(last_step, cfg.train))
