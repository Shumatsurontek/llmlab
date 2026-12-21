from __future__ import annotations

import math

import pytest
import torch

from llmlab.config import parse_config
from llmlab.data.text import region_batches
from llmlab.eval import NATS_TO_BITS, evaluate, unigram_cross_entropy
from llmlab.models.gpt import GPT


def test_unigram_cross_entropy_of_a_uniform_stream_is_log_vocab():
    stream = torch.arange(8).repeat(1000)
    assert unigram_cross_entropy(stream, stream, 8) == pytest.approx(math.log(8), abs=1e-6)


def test_unigram_cross_entropy_matches_hand_computed_skewed_case():
    train = torch.tensor([0] * 6 + [1] * 2)
    val = torch.tensor([0, 1])
    p0, p1 = 7 / 10, 3 / 10
    assert unigram_cross_entropy(train, val, 2) == pytest.approx(-(math.log(p0) + math.log(p1)) / 2)


def test_unseen_validation_token_has_finite_cost():
    assert math.isfinite(unigram_cross_entropy(torch.tensor([0, 0, 0]), torch.tensor([1]), 2))


def test_nats_to_bits_constant():
    assert math.log(256) * NATS_TO_BITS == pytest.approx(8.0)


def test_evaluate_is_deterministic_and_restores_training_mode(tiny_table):
    cfg = parse_config(tiny_table).model
    torch.manual_seed(0)
    model = GPT(cfg).train()
    tokens = torch.randint(0, cfg.vocab_size, (500,))
    first = evaluate(model, tokens, 8, 16, cfg.context_length, 4, torch.device("cpu"))
    second = evaluate(model, tokens, 8, 16, cfg.context_length, 4, torch.device("cpu"))
    assert first == second
    assert model.training


def test_evaluation_does_not_depend_on_the_batch_size_used_to_compute_it(tiny_table):
    cfg = parse_config(tiny_table).model
    torch.manual_seed(0)
    model = GPT(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (500,))
    losses = [
        evaluate(model, tokens, 9, 32, cfg.context_length, size, torch.device("cpu"))
        for size in (1, 4, 7, 64)
    ]
    assert max(losses) - min(losses) < 1e-5


def test_evaluation_closed_form_is_the_mean_token_loss_over_the_region_windows(tiny_table):
    cfg = parse_config(tiny_table).model
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (500,))
    windows = region_batches(tokens, 5, 32, cfg.context_length, 1000)
    assert len(windows) == 1
    inputs, targets = windows[0]
    with torch.no_grad():
        logits, _ = model(inputs, None)
    by_hand = torch.nn.functional.cross_entropy(
        logits.reshape(-1, cfg.vocab_size), targets.reshape(-1)
    ).item()
    assert evaluate(model, tokens, 5, 32, cfg.context_length, 3, torch.device("cpu")) == pytest.approx(
        by_hand, abs=1e-5
    )
