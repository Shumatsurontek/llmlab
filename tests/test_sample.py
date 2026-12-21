from __future__ import annotations

import pytest
import torch
from torch import nn

from llmlab.config import parse_config
from llmlab.models.gpt import GPT
from llmlab.sample import generate, next_token_probabilities


class FixedLogits(nn.Module):
    """Returns the same next-token logits at every position and records the lengths it was given."""

    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self.logits = torch.tensor(logits)
        self.seen_lengths: list[int] = []

    def forward(self, tokens: torch.Tensor, targets: None) -> tuple[torch.Tensor, None]:
        self.seen_lengths.append(tokens.size(1))
        return self.logits.expand(tokens.size(0), tokens.size(1), -1), None


def seeded(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_probabilities_closed_form_is_the_softmax_of_logits_over_temperature():
    logits = torch.tensor([[1.0, 2.0, 4.0]])
    expected = torch.softmax(logits / 2.0, dim=-1)
    assert torch.allclose(next_token_probabilities(logits, 2.0, 3), expected)


def test_top_k_keeps_the_k_largest_logits_and_renormalises():
    logits = torch.tensor([[1.0, 4.0, 2.0, 3.0]])
    probabilities = next_token_probabilities(logits, 1.0, 2)
    expected = torch.softmax(torch.tensor([4.0, 3.0]), dim=-1)
    assert probabilities[0, 0] == 0.0 and probabilities[0, 2] == 0.0
    assert torch.allclose(probabilities[0, [1, 3]], expected)


def test_sampled_frequencies_match_the_distribution():
    model = FixedLogits([0.0, 1.0, 2.0])
    prompt = torch.zeros((20_000, 1), dtype=torch.long)
    drawn = generate(model, prompt, 1, 8, 1.0, 3, seeded(0))[:, -1]
    frequencies = torch.bincount(drawn, minlength=3).double() / drawn.numel()
    expected = torch.softmax(torch.tensor([0.0, 1.0, 2.0]), dim=-1).double()
    assert torch.allclose(frequencies, expected, atol=0.015)


def test_top_k_one_parity_with_a_greedy_rollout_written_by_hand(tiny_table):
    cfg = parse_config(tiny_table).model
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    prompt = torch.randint(0, cfg.vocab_size, (2, 5))
    by_hand = prompt
    with torch.no_grad():
        for _ in range(20):
            logits, _ = model(by_hand[:, -cfg.context_length :], None)
            by_hand = torch.cat([by_hand, logits[:, -1, :].argmax(dim=-1, keepdim=True)], dim=1)
    sampled = generate(model, prompt, 20, cfg.context_length, 0.7, 1, seeded(0))
    assert torch.equal(sampled, by_hand)


def test_same_seed_gives_the_same_continuation_and_another_seed_does_not(tiny_table):
    cfg = parse_config(tiny_table).model
    torch.manual_seed(0)
    model = GPT(cfg)
    prompt = torch.randint(0, cfg.vocab_size, (1, 4))
    first = generate(model, prompt, 24, cfg.context_length, 1.0, cfg.vocab_size, seeded(3))
    again = generate(model, prompt, 24, cfg.context_length, 1.0, cfg.vocab_size, seeded(3))
    other = generate(model, prompt, 24, cfg.context_length, 1.0, cfg.vocab_size, seeded(4))
    assert torch.equal(first, again)
    assert not torch.equal(first, other)


def test_prompt_is_kept_and_the_model_never_sees_more_than_the_context_length():
    model = FixedLogits([0.0, 0.0])
    prompt = torch.tensor([[1, 0, 1, 1, 0, 1]])
    out = generate(model, prompt, 5, 4, 1.0, 2, seeded(0))
    assert out.shape == (1, 11)
    assert torch.equal(out[:, :6], prompt)
    assert model.seen_lengths == [4, 4, 4, 4, 4]


def test_training_mode_is_restored(tiny_table):
    cfg = parse_config(tiny_table).model
    model = GPT(cfg).train()
    generate(model, torch.zeros((1, 1), dtype=torch.long), 2, cfg.context_length, 1.0, 5, seeded(0))
    assert model.training


@pytest.mark.parametrize(
    ("max_new_tokens", "temperature", "top_k", "message"),
    [
        (0, 1.0, 2, "max_new_tokens outside"),
        (100_001, 1.0, 2, "max_new_tokens outside"),
        (1, 0.0, 2, "temperature must be > 0"),
        (1, 1.0, 0, "top_k 0 outside"),
        (1, 1.0, 3, "top_k 3 outside"),
    ],
)
def test_a_knob_outside_its_bound_is_a_programmer_error(max_new_tokens, temperature, top_k, message):
    model = FixedLogits([0.0, 0.0])
    with pytest.raises(AssertionError, match=message):
        generate(
            model, torch.zeros((1, 1), dtype=torch.long), max_new_tokens, 4, temperature, top_k, seeded(0)
        )
