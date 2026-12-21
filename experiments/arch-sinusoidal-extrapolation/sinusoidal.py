"""Fixed sinusoidal positions added to the token embeddings, with closed-form checks.

Definition (Vaswani et al., section 3.5): for position p and pair index i of a model of width d,
PE(p, 2i) = sin(p / 10000^(2i/d)) and PE(p, 2i+1) = cos(p / 10000^(2i/d)). Nothing is learned, so the
table exists at any length. `scale` multiplies the table before it is added.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from llmlab.config import ModelConfig
from llmlab.models.gpt import GPT

POSITIONS_MAX = 4096
WAVELENGTH_BASE = 10000.0
CHECK_TOLERANCE = 1e-5


def sinusoidal_table(steps: int, width: int, device: torch.device) -> torch.Tensor:
    assert 1 <= steps <= POSITIONS_MAX, f"steps {steps} outside [1, {POSITIONS_MAX}]"
    assert width % 2 == 0, "width must be even: dimensions come in sine and cosine pairs"
    positions = torch.arange(steps, dtype=torch.float32, device=device).unsqueeze(1)
    pairs = torch.arange(0, width, 2, dtype=torch.float32, device=device)
    angles = positions / torch.pow(torch.tensor(WAVELENGTH_BASE, device=device), pairs / width)
    table = torch.zeros(steps, width, device=device)
    table[:, 0::2] = torch.sin(angles)
    table[:, 1::2] = torch.cos(angles)
    return table


class SinusoidalGPT(GPT):
    """The lab's GPT with the learned position table replaced by a fixed sinusoidal one.

    Built from an initialised GPT: at equal seed every remaining weight starts equal to the baseline's.
    """

    def __init__(self, cfg: ModelConfig, scale: float) -> None:
        super().__init__(cfg)
        del self.position_embedding
        self.scale = scale

    def forward(
        self, tokens: torch.Tensor, targets: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        positions = self.scale * sinusoidal_table(tokens.size(1), self.cfg.d_model, tokens.device)
        x = self.dropout(self.token_embedding(tokens) + positions)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_final(x))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))


def _check_table_matches_values_computed_by_hand() -> None:
    table = sinusoidal_table(8, 4, torch.device("cpu"))
    assert table[0].tolist() == [0.0, 1.0, 0.0, 1.0], "position 0 is sin 0, cos 0 in every pair"
    for position in range(8):
        expected = [
            math.sin(position),
            math.cos(position),
            math.sin(position / 100.0),
            math.cos(position / 100.0),
        ]
        assert torch.allclose(table[position], torch.tensor(expected), atol=CHECK_TOLERANCE)


def _check_each_pair_has_unit_norm_and_the_table_has_the_expected_scale() -> None:
    table = sinusoidal_table(64, 16, torch.device("cpu"))
    pair_norms = table[:, 0::2] ** 2 + table[:, 1::2] ** 2
    assert torch.allclose(pair_norms, torch.ones_like(pair_norms), atol=CHECK_TOLERANCE)
    assert torch.allclose(table.pow(2).mean(), torch.tensor(0.5), atol=CHECK_TOLERANCE), "mean square is 1/2"


def _check_a_shift_is_a_rotation_of_each_pair() -> None:
    table = sinusoidal_table(40, 8, torch.device("cpu")).double()
    shift = 7
    for pair in range(4):
        angle = shift / WAVELENGTH_BASE ** (2 * pair / 8)
        sine, cosine = table[:-shift, 2 * pair], table[:-shift, 2 * pair + 1]
        rotated_sine = sine * math.cos(angle) + cosine * math.sin(angle)
        rotated_cosine = cosine * math.cos(angle) - sine * math.sin(angle)
        assert torch.allclose(rotated_sine, table[shift:, 2 * pair], atol=CHECK_TOLERANCE)
        assert torch.allclose(rotated_cosine, table[shift:, 2 * pair + 1], atol=CHECK_TOLERANCE)


def _check_the_table_does_not_depend_on_the_length_requested() -> None:
    short = sinusoidal_table(16, 8, torch.device("cpu"))
    long = sinusoidal_table(64, 8, torch.device("cpu"))
    assert torch.equal(short, long[:16])


def _check_model_is_causal_and_uses_positions(cfg: ModelConfig, scale: float) -> None:
    torch.manual_seed(3)
    model = SinusoidalGPT(cfg, scale).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 24))
    changed = tokens.clone()
    changed[:, 16:] = (changed[:, 16:] + 1) % cfg.vocab_size
    with torch.no_grad():
        base, _ = model(tokens, None)
        future_changed, _ = model(changed, None)
        same_token = torch.full((1, 24), 7)
        repeated, _ = model(same_token, None)
    assert torch.allclose(base[:, :16], future_changed[:, :16], atol=CHECK_TOLERANCE), "future leaked"
    assert not torch.allclose(repeated[0, 0], repeated[0, 1], atol=CHECK_TOLERANCE), "positions are ignored"


def _check_shared_weights_start_equal_to_the_baseline(cfg: ModelConfig, scale: float) -> None:
    torch.manual_seed(4)
    baseline = GPT(cfg)
    torch.manual_seed(4)
    fixed = SinusoidalGPT(cfg, scale)
    reference = dict(baseline.named_parameters())
    names = [name for name, _ in fixed.named_parameters()]
    assert set(names) == set(reference) - {"position_embedding.weight"}
    for name, parameter in fixed.named_parameters():
        assert torch.equal(parameter, reference[name]), f"{name} differs from the baseline at equal seed"


def verify(cfg: ModelConfig, scale: float) -> list[str]:
    """Run every closed-form check on CPU; an AssertionError here means the component is wrong."""
    _check_table_matches_values_computed_by_hand()
    _check_each_pair_has_unit_norm_and_the_table_has_the_expected_scale()
    _check_a_shift_is_a_rotation_of_each_pair()
    _check_the_table_does_not_depend_on_the_length_requested()
    _check_model_is_causal_and_uses_positions(cfg, scale)
    _check_shared_weights_start_equal_to_the_baseline(cfg, scale)
    return [
        "table_matches_values_computed_by_hand",
        "each_pair_has_unit_norm_and_the_table_has_the_expected_scale",
        "a_shift_is_a_rotation_of_each_pair",
        "the_table_does_not_depend_on_the_length_requested",
        "model_is_causal_and_uses_positions",
        "shared_weights_start_equal_to_the_baseline",
    ]
