"""Rotary position embeddings on the lab's GPT, with the closed-form checks the run executes before training.

Local to this experiment: it moves to `src/llmlab/models/` only if it earns its place.
"""

import cmath

import torch

from llmlab.config import ModelConfig
from llmlab.models.gpt import GPT, CausalSelfAttention, causal_attention

ROPE_BASE = 10000.0
POSITIONS_MAX = 4096
CHECK_TOLERANCE = 1e-5


def rope_angles(steps: int, head_dim: int, offset: int, device: torch.device) -> torch.Tensor:
    """Angle of pair i at position m: (m + offset) * ROPE_BASE ** (-2i / head_dim); (steps, pairs)."""
    assert head_dim % 2 == 0, f"rotary embeddings need an even head dimension, got {head_dim}"
    assert steps + offset <= POSITIONS_MAX, f"position {steps + offset} exceeds the bound {POSITIONS_MAX}"
    pairs = torch.arange(head_dim // 2, device=device, dtype=torch.float32)
    frequencies = ROPE_BASE ** (-2.0 * pairs / head_dim)
    positions = torch.arange(offset, offset + steps, device=device, dtype=torch.float32)
    return positions[:, None] * frequencies[None, :]


def rotate(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Rotate each pair (x[2i], x[2i+1]) of the last axis by its angle; x is (..., steps, head_dim)."""
    even, odd = x[..., 0::2], x[..., 1::2]
    cos, sin = angles.cos(), angles.sin()
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class RopeSelfAttention(CausalSelfAttention):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.position_offset = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, width = x.shape
        head_dim = width // self.n_heads
        q, k, v = (
            part.view(batch, steps, self.n_heads, head_dim).transpose(1, 2)
            for part in self.qkv(x).split(width, dim=2)
        )
        angles = rope_angles(steps, head_dim, self.position_offset, x.device)
        mixed = causal_attention(rotate(q, angles), rotate(k, angles), v, self.attn_dropout)
        return self.resid_dropout(self.proj(mixed.transpose(1, 2).reshape(batch, steps, width)))


class RopeGPT(GPT):
    """The lab's GPT without a position table: positions enter only through rotated queries and keys.

    Built from a fully initialised GPT, so at equal seed every shared weight starts equal to the baseline's.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        del self.position_embedding
        for block in self.blocks:
            rotary = RopeSelfAttention(cfg)
            rotary.load_state_dict(block.attn.state_dict())
            block.attn = rotary

    def set_position_offset(self, offset: int) -> None:
        for block in self.blocks:
            block.attn.position_offset = offset

    def forward(
        self, tokens: torch.Tensor, targets: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.dropout(self.token_embedding(tokens))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_final(x))
        if targets is None:
            return logits, None
        loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def _check_rotation_matches_complex_multiplication() -> None:
    generator = torch.Generator().manual_seed(0)
    steps, head_dim = 7, 8
    x = torch.randn(steps, head_dim, generator=generator, dtype=torch.float64)
    angles = rope_angles(steps, head_dim, 0, x.device).double()
    got = rotate(x, angles)
    for position in range(steps):
        for pair in range(head_dim // 2):
            theta = position * ROPE_BASE ** (-2.0 * pair / head_dim)
            expected = complex(x[position, 2 * pair], x[position, 2 * pair + 1]) * cmath.exp(1j * theta)
            assert abs(got[position, 2 * pair].item() - expected.real) < CHECK_TOLERANCE
            assert abs(got[position, 2 * pair + 1].item() - expected.imag) < CHECK_TOLERANCE


def _check_rotation_preserves_norm_and_is_identity_at_position_zero() -> None:
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(2, 4, 9, 16, generator=generator)
    rotated = rotate(x, rope_angles(9, 16, 0, x.device))
    assert torch.allclose(rotated.norm(dim=-1), x.norm(dim=-1), atol=CHECK_TOLERANCE)
    assert torch.allclose(rotated[..., 0, :], x[..., 0, :], atol=CHECK_TOLERANCE)


def _check_scores_depend_only_on_relative_position() -> None:
    generator = torch.Generator().manual_seed(2)
    q = torch.randn(16, generator=generator).expand(40, 16)
    k = torch.randn(16, generator=generator).expand(40, 16)
    angles = rope_angles(40, 16, 0, q.device)
    scores = rotate(q, angles) @ rotate(k, angles).T
    assert torch.allclose(scores[5, 2], scores[33, 30], atol=1e-4), "same offset, same score"
    assert not torch.allclose(scores[5, 2], scores[5, 3], atol=1e-4), "different offsets must differ"


def _check_model_is_causal_and_translation_invariant(cfg: ModelConfig) -> None:
    torch.manual_seed(3)
    model = RopeGPT(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 24))
    changed = tokens.clone()
    changed[:, 16:] = (changed[:, 16:] + 1) % cfg.vocab_size
    with torch.no_grad():
        base, _ = model(tokens, None)
        future_changed, _ = model(changed, None)
        model.set_position_offset(100)
        shifted, _ = model(tokens, None)
        model.set_position_offset(0)
    assert torch.allclose(base[:, :16], future_changed[:, :16], atol=CHECK_TOLERANCE), "future leaked"
    assert not torch.allclose(base[:, 16:], future_changed[:, 16:], atol=CHECK_TOLERANCE)
    assert torch.allclose(base, shifted, atol=1e-3), "logits must not depend on absolute position"


def _check_shared_weights_start_equal_to_the_baseline(cfg: ModelConfig) -> None:
    torch.manual_seed(4)
    baseline = GPT(cfg)
    torch.manual_seed(4)
    rotary = RopeGPT(cfg)
    reference = dict(baseline.named_parameters())
    names = [name for name, _ in rotary.named_parameters()]
    assert "position_embedding.weight" not in names
    assert set(names) == set(reference) - {"position_embedding.weight"}
    for name, parameter in rotary.named_parameters():
        assert torch.equal(parameter, reference[name]), f"{name} differs from the baseline at equal seed"


def verify(cfg: ModelConfig) -> list[str]:
    """Run every closed-form check on CPU; an AssertionError here means the component is wrong."""
    _check_rotation_matches_complex_multiplication()
    _check_rotation_preserves_norm_and_is_identity_at_position_zero()
    _check_scores_depend_only_on_relative_position()
    _check_model_is_causal_and_translation_invariant(cfg)
    _check_shared_weights_start_equal_to_the_baseline(cfg)
    return [
        "rotation_matches_complex_multiplication",
        "rotation_preserves_norm_and_is_identity_at_position_zero",
        "scores_depend_only_on_relative_position",
        "model_is_causal_and_translation_invariant",
        "shared_weights_start_equal_to_the_baseline",
    ]
