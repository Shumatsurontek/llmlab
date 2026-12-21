from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from llmlab.config import ModelConfig, parse_config
from llmlab.models.gpt import GPT, causal_attention, count_parameters


def closed_form_parameters(cfg: ModelConfig) -> int:
    d, ratio = cfg.d_model, cfg.mlp_ratio
    bias = 1 if cfg.linear_bias else 0
    layer_norm = 2 * d
    attention = (3 * d * d + bias * 3 * d) + (d * d + bias * d)
    mlp = (ratio * d * d + bias * ratio * d) + (ratio * d * d + bias * d)
    block = layer_norm + attention + layer_norm + mlp
    embeddings = cfg.vocab_size * d + cfg.context_length * d
    head = 0 if cfg.tie_embeddings else cfg.vocab_size * d
    return embeddings + cfg.n_layers * block + layer_norm + head


@pytest.fixture
def cfg(tiny_table) -> ModelConfig:
    return parse_config(tiny_table).model


@pytest.mark.parametrize(("bias", "tied"), [(False, True), (True, True), (False, False), (True, False)])
def test_parameter_count_matches_closed_form(tiny_table, bias, tied):
    tiny_table["model"] |= {"linear_bias": bias, "tie_embeddings": tied}
    cfg = parse_config(tiny_table).model
    assert count_parameters(GPT(cfg)) == closed_form_parameters(cfg)


def test_smoke_experiment_parameter_count_closed_form(tiny_table):
    tiny_table["model"] |= {"context_length": 256, "d_model": 128, "n_layers": 4, "n_heads": 4}
    tiny_table["train"] |= {"max_tokens": 20 * 8 * 256, "eval_region_tokens": 256}
    cfg = parse_config(tiny_table).model
    assert closed_form_parameters(cfg) == 854_272
    assert count_parameters(GPT(cfg)) == 854_272


def test_attention_parity_with_torch_scaled_dot_product_attention():
    torch.manual_seed(0)
    q, k, v = (torch.randn(3, 4, 16, 8, dtype=torch.float64) for _ in range(3))
    ours = causal_attention(q, k, v, nn.Identity())
    reference = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(ours, reference, atol=1e-12)


def test_changing_future_tokens_does_not_change_past_logits(cfg):
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, cfg.context_length))
    altered = tokens.clone()
    cut = cfg.context_length // 2
    altered[:, cut:] = (altered[:, cut:] + 1) % cfg.vocab_size
    with torch.no_grad():
        logits, _ = model(tokens, None)
        altered_logits, _ = model(altered, None)
    assert torch.allclose(logits[:, :cut], altered_logits[:, :cut], atol=1e-6)
    assert not torch.allclose(logits[:, cut:], altered_logits[:, cut:], atol=1e-6)


def test_loss_at_initialisation_is_close_to_uniform_entropy(cfg):
    torch.manual_seed(0)
    model = GPT(cfg)
    tokens = torch.randint(0, cfg.vocab_size, (16, cfg.context_length))
    targets = torch.randint(0, cfg.vocab_size, (16, cfg.context_length))
    _, loss = model(tokens, targets)
    assert abs(loss.item() - math.log(cfg.vocab_size)) < 0.1


def test_model_can_memorise_a_single_batch(cfg):
    torch.manual_seed(0)
    model = GPT(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    tokens = torch.randint(0, cfg.vocab_size, (4, cfg.context_length))
    targets = torch.roll(tokens, shifts=-1, dims=1)
    loss = torch.tensor(float("inf"))
    for _ in range(300):
        _, loss = model(tokens, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05, "a correct model drives the loss of one memorised batch to ~0"


def test_sequence_longer_than_context_is_a_programmer_error(cfg):
    model = GPT(cfg)
    with pytest.raises(AssertionError, match="exceeds context"):
        model(torch.zeros(1, cfg.context_length + 1, dtype=torch.long), None)
