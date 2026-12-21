"""CPU checks of every local component against a hand case, a closed form or the string definition."""

import math
import time

import torch
from addition import (
    IGNORE,
    OPERAND_DIGITS_MAX,
    answer_targets,
    held_out_buckets,
    lay_out,
    pair_keys,
    sample_operands,
    training_pairs,
)
from loop import LoopConfig, answer_loss, train_answer_only
from numtok import SCHEMES, Scheme, decode_number, encode_batch, encode_number, split_digits
from scoring import answer_nats, conditions, digit_share, greedy_sums
from torch import nn

from llmlab.config import ModelConfig
from llmlab.models.gpt import GPT, count_parameters

HAND_CASES = {
    1000007: {"digit": list("1000007"), "l2r3": ["100", "000", "7"], "r2l3": ["1", "000", "007"]},
    12345678: {"digit": list("12345678"), "l2r3": ["123", "456", "78"], "r2l3": ["12", "345", "678"]},
    123456789: {"digit": list("123456789"), "l2r3": ["123", "456", "789"], "r2l3": ["123", "456", "789"]},
    1000000000: {
        "digit": list("1000000000"),
        "l2r3": ["100", "000", "000", "0"],
        "r2l3": ["1", "000", "000", "000"],
    },
}
HAND_TOKEN_IDS = {"7": 7, "07": 17, "007": 117, "000": 110, "999": 1109}
RANDOM_VALUES = 4096
INIT_LOSS_TOLERANCE_NATS = 0.1
OVERFIT_EXAMPLES = 16
OVERFIT_STEPS = 300
OVERFIT_LOSS_NATS = 0.05
SMALL_SPACE_BATCHES = 4
SMALL_SPACE_BATCH = 512


def other_parameters(cfg: ModelConfig) -> int:
    """Parameters of a bias-free GPT outside its token embedding: positions, blocks, final norm."""
    block = (4 + 2 * cfg.mlp_ratio) * cfg.d_model**2 + 4 * cfg.d_model
    return cfg.context_length * cfg.d_model + cfg.n_layers * block + 2 * cfg.d_model


def model_config(table: dict, scheme: Scheme) -> ModelConfig:
    cfg = ModelConfig(**table, vocab_size=scheme.vocab_size)
    assert not cfg.linear_bias and cfg.tie_embeddings, "the parameter closed form assumes no bias, tied head"
    return cfg


def _random_values(generator: torch.Generator) -> torch.Tensor:
    """Integers of 1 to 10 digits, half of them with a run of zeros above their last two digits."""
    lengths = torch.randint(1, OPERAND_DIGITS_MAX + 1, (RANDOM_VALUES,), generator=generator)
    plain = sample_operands(lengths, generator)
    zero_run = plain // 10**6 * 10**6 + plain % 100
    hand = torch.tensor([0, 7, 1000007, 9999999999, *HAND_CASES])
    return torch.cat([plain[::2], zero_run[1::2], plain[::2] * 10 + 9, hand])


def _check_chunk_boundaries_match_hand_cases() -> None:
    for value, expected in HAND_CASES.items():
        for name, pieces in expected.items():
            assert split_digits(str(value), SCHEMES[name]) == pieces, f"{name} splits {value} wrongly"
    for text, token in HAND_TOKEN_IDS.items():
        assert encode_number(int("100000" + text), SCHEMES["l2r3"])[-1] == token, f"id of {text!r}"
    assert encode_number(1000007, SCHEMES["r2l3"]) == [1, 110, 117], "r2l3 ids of 1,000,007"
    assert encode_number(1000007, SCHEMES["l2r3"]) == [210, 110, 7], "l2r3 ids of 1000007"
    assert [SCHEMES[name].vocab_size for name in ("digit", "l2r3", "r2l3")] == [14, 1114, 1114], "vocabulary"


def _check_round_trip_recovers_integers_with_zero_runs(values: list[int]) -> None:
    for scheme in SCHEMES.values():
        for value in values:
            tokens = encode_number(value, scheme)
            assert decode_number(tokens, scheme) == value, f"{scheme.name} does not round-trip {value}"
            assert "".join(split_digits(str(value), scheme)) == str(value), "pieces must spell the number"
            assert all(len(piece) <= scheme.chunk for piece in split_digits(str(value), scheme)), "piece size"


def _check_malformed_output_decodes_to_none() -> None:
    for scheme in SCHEMES.values():
        assert decode_number([], scheme) is None, "an empty sum is malformed"
        for symbol in (scheme.plus, scheme.equals, scheme.end, scheme.pad):
            assert decode_number([1, symbol, 2], scheme) is None, "a symbol inside a sum is malformed"


def _check_batch_encoder_equals_string_definition(values: torch.Tensor) -> None:
    for scheme in SCHEMES.values():
        rows = encode_batch(values, scheme, OPERAND_DIGITS_MAX + 1).tolist()
        for value, row in zip(values.tolist(), rows, strict=True):
            expected = encode_number(value, scheme)
            assert row == expected + [scheme.pad] * (len(row) - len(expected)), (
                f"{scheme.name}: batch encoding of {value} differs from the string definition"
            )


def _check_layout_and_answer_mask_equal_string_definition(generator: torch.Generator) -> None:
    lengths = torch.randint(1, OPERAND_DIGITS_MAX + 1, (2, 512), generator=generator)
    a, b = sample_operands(lengths[0], generator), sample_operands(lengths[1], generator)
    for scheme in SCHEMES.values():
        sequences = lay_out(a, b, scheme)
        targets = answer_targets(sequences, scheme)
        for x, y, row, target in zip(
            a.tolist(), b.tolist(), sequences.tolist(), targets.tolist(), strict=True
        ):
            answer = [*encode_number(x + y, scheme), scheme.end]
            prompt = [*encode_number(x, scheme), scheme.plus, *encode_number(y, scheme), scheme.equals]
            expected = prompt + answer
            assert row == expected + [scheme.pad] * (len(row) - len(expected)), f"layout of {x}+{y}"
            assert [token for token in target if token != IGNORE] == answer, f"loss mask of {x}+{y}"
            assert target[len(prompt) - 1 : len(expected) - 1] == answer, f"loss mask position of {x}+{y}"


def _check_operands_have_the_requested_length(generator: torch.Generator) -> None:
    for length in range(1, OPERAND_DIGITS_MAX + 1):
        mixed = torch.tensor([length, 1, OPERAND_DIGITS_MAX]).repeat(1000)
        drawn = sample_operands(mixed, generator)[::3]
        assert int(drawn.min()) >= 10 ** (length - 1) and int(drawn.max()) < 10**length, "operand length"
    assert sample_operands(torch.ones(2000, dtype=torch.int64), generator).unique().tolist() == list(
        range(1, 10)
    ), "one-digit operands must cover 1 to 9"


def _check_held_out_pairs_never_reach_training(generator: torch.Generator) -> None:
    digits = torch.arange(1, 10)
    a, b = torch.meshgrid(digits, digits, indexing="ij")
    every = pair_keys(a.reshape(-1), b.reshape(-1))
    held_out = every[(a + b).reshape(-1) % 2 == 0]
    seen = []
    redrawn = 0
    for _ in range(SMALL_SPACE_BATCHES):
        x, y, replaced = training_pairs(SMALL_SPACE_BATCH, torch.tensor([1]), held_out, generator)
        seen.append(pair_keys(x, y))
        redrawn += replaced
    seen_keys = torch.cat(seen).unique()
    assert not torch.isin(seen_keys, held_out).any(), "a held-out pair was drawn for training"
    assert redrawn > 0, "the check must exercise the redraw path"
    assert seen_keys.numel() == every.numel() - held_out.numel(), "every pair not held out must be drawable"


def _check_test_set_is_fixed_by_its_seed(params: dict) -> None:
    first = held_out_buckets(params["operand_lengths"], params["test_per_bucket"], params["test_seed"])
    second = held_out_buckets(params["operand_lengths"], params["test_per_bucket"], params["test_seed"])
    assert list(first) == [f"{x}+{y}" for x in params["operand_lengths"] for y in params["operand_lengths"]]
    for name, (a, b) in first.items():
        assert torch.equal(a, second[name][0]) and torch.equal(b, second[name][1]), "test set must be fixed"
        wanted = tuple(int(part) for part in name.split("+"))
        assert {(len(str(x)), len(str(y))) for x, y in zip(a.tolist(), b.tolist(), strict=True)} == {wanted}


def _check_conditions_and_digit_share_match_hand_cases() -> None:
    assert conditions(1234567, 2345678) == ("aligned", "length_match"), "7+7 -> 7 digits"
    assert conditions(9999999, 1000000) == ("misaligned", "length_mismatch"), "7+7 -> 8 digits"
    assert conditions(1000000, 100000000) == ("misaligned", "length_match"), "7+9 -> 9 digits"
    assert conditions(999999999, 999999999) == ("misaligned", "length_mismatch"), "9+9 -> 10 digits"
    assert digit_share(1234, 1244) == 0.75 and digit_share(234, 1234) == 0.75, "digit share by hand"
    assert digit_share(None, 1234) == 0.0 and digit_share(1234, 1234) == 1.0, "digit share bounds"


class _UniformModel(nn.Module):
    """Stands in for a GPT whose next-token distribution is uniform at every position."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, tokens: torch.Tensor, targets: None) -> tuple[torch.Tensor, None]:
        return torch.zeros(*tokens.shape, self.vocab_size), None


def _check_answer_nats_of_a_uniform_model_is_tokens_times_log_vocab() -> None:
    a, b = torch.tensor([1000007, 999999999]), torch.tensor([12345678, 999999999])
    answer_tokens = {"digit": (8 + 1, 10 + 1), "l2r3": (3 + 1, 4 + 1), "r2l3": (3 + 1, 4 + 1)}
    for name, scheme in SCHEMES.items():
        nats = answer_nats(_UniformModel(scheme.vocab_size), a, b, scheme, torch.device("cpu"))
        expected = torch.tensor(answer_tokens[name]) * math.log(scheme.vocab_size)
        assert torch.allclose(nats, expected, atol=1e-4), f"{name}: answer nats of a uniform model"


def _check_parameters_differ_only_in_the_token_embedding(table: dict) -> None:
    others = set()
    for scheme in SCHEMES.values():
        cfg = model_config(table, scheme)
        embedding = scheme.vocab_size * cfg.d_model
        assert count_parameters(GPT(cfg)) == embedding + other_parameters(cfg), "parameter closed form"
        others.add(other_parameters(cfg))
    assert len(others) == 1, "arms must have equal parameters outside the token embedding"


def _check_loss_at_initialisation_is_log_vocab(table: dict, generator: torch.Generator) -> None:
    lengths = torch.randint(7, OPERAND_DIGITS_MAX + 1, (2, 256), generator=generator)
    a, b = sample_operands(lengths[0], generator), sample_operands(lengths[1], generator)
    for scheme in SCHEMES.values():
        torch.manual_seed(0)
        model = GPT(model_config(table, scheme))
        sequences = lay_out(a, b, scheme)
        with torch.no_grad():
            loss = answer_loss(model, sequences, answer_targets(sequences, scheme)).item()
        assert abs(loss - math.log(scheme.vocab_size)) < INIT_LOSS_TOLERANCE_NATS, (
            f"{scheme.name}: loss at initialisation {loss:.3f} is not ln({scheme.vocab_size})"
        )


def _check_one_batch_is_overfit_and_decoded_exactly(table: dict, generator: torch.Generator) -> None:
    small = table | {"d_model": 64, "n_layers": 2, "n_heads": 4}
    lengths = torch.full((OVERFIT_EXAMPLES,), 8)
    a, b = sample_operands(lengths, generator), sample_operands(lengths, generator)
    cfg = LoopConfig(
        batch_size=OVERFIT_EXAMPLES,
        learning_rate=3e-3,
        min_lr_ratio=0.1,
        warmup_steps=10,
        weight_decay=0.0,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        grad_clip_norm=1.0,
        max_steps=OVERFIT_STEPS,
        max_sequences=OVERFIT_STEPS * OVERFIT_EXAMPLES,
        max_wall_seconds=60.0,
        eval_every_steps=OVERFIT_STEPS,
    )
    device = torch.device("cpu")
    for scheme in SCHEMES.values():
        torch.manual_seed(0)
        model_cfg = model_config(small, scheme)
        model = GPT(model_cfg)
        sequences = lay_out(a, b, scheme)
        batch = (sequences, answer_targets(sequences, scheme))
        outcome = train_answer_only(model, lambda batch=batch: batch, cfg, device, time.monotonic, dict)
        assert outcome["last_train_loss_nats"] < OVERFIT_LOSS_NATS, (
            f"{scheme.name}: one batch is not overfit, loss {outcome['last_train_loss_nats']:.3f}"
        )
        decoded = greedy_sums(model, a, b, scheme, model_cfg.context_length, device)
        assert decoded == (a + b).tolist(), f"{scheme.name}: the overfit batch is not decoded exactly"


def verify(params: dict) -> list[str]:
    """Run every check on CPU; an AssertionError here means a component is wrong."""
    generator = torch.Generator().manual_seed(params["test_seed"])
    values = _random_values(generator)
    _check_chunk_boundaries_match_hand_cases()
    _check_round_trip_recovers_integers_with_zero_runs(values.tolist())
    _check_malformed_output_decodes_to_none()
    _check_batch_encoder_equals_string_definition(values)
    _check_layout_and_answer_mask_equal_string_definition(generator)
    _check_operands_have_the_requested_length(generator)
    _check_held_out_pairs_never_reach_training(generator)
    _check_test_set_is_fixed_by_its_seed(params)
    _check_conditions_and_digit_share_match_hand_cases()
    _check_answer_nats_of_a_uniform_model_is_tokens_times_log_vocab()
    _check_parameters_differ_only_in_the_token_embedding(params["model"])
    _check_loss_at_initialisation_is_log_vocab(params["model"], generator)
    _check_one_batch_is_overfit_and_decoded_exactly(params["model"], generator)
    return [
        "chunk_boundaries_match_hand_cases",
        "round_trip_recovers_integers_with_zero_runs",
        "malformed_output_decodes_to_none",
        "batch_encoder_equals_string_definition",
        "layout_and_answer_mask_equal_string_definition",
        "operands_have_the_requested_length",
        "held_out_pairs_never_reach_training",
        "test_set_is_fixed_by_its_seed",
        "conditions_and_digit_share_match_hand_cases",
        "answer_nats_of_a_uniform_model_is_tokens_times_log_vocab",
        "parameters_differ_only_in_the_token_embedding",
        "loss_at_initialisation_is_log_vocab",
        "one_batch_is_overfit_and_decoded_exactly",
    ]
