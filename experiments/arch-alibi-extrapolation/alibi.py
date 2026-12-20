"""Attention with linear biases (ALiBi) on the lab's GPT, with the closed-form checks run before training.

Definition taken from the paper's text, section 3: the bias -m * (i - j) is added to the scaled query-key
score before the softmax, is not scaled by sqrt(d), is fixed, and the slopes m for n heads are the geometric
sequence starting at 2 ** (-8 / n) with that same ratio. No position embedding is added anywhere.
Local to this experiment: it moves to `src/llmlab/models/` only if it earns its place.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from llmlab.config import ModelConfig
from llmlab.models.gpt import GPT, CausalSelfAttention, causal_attention

POSITIONS_MAX = 4096
CHECK_TOLERANCE = 1e-5


def alibi_slopes(n_heads: int) -> torch.Tensor:
    return torch.tensor([2.0 ** (-8.0 * head / n_heads) for head in range(1, n_heads + 1)])


def alibi_bias(steps: int, n_heads: int, device: torch.device) -> torch.Tensor:
    """Bias of shape (n_heads, steps, steps): -slope * (i - j) where key j is at or before query i."""
    assert steps <= POSITIONS_MAX, f"sequence {steps} exceeds the bound {POSITIONS_MAX}"
    positions = torch.arange(steps, device=device)
    distance = (positions[:, None] - positions[None, :]).clamp(min=0).float()
    return -alibi_slopes(n_heads).to(device)[:, None, None] * distance[None, :, :]


def biased_causal_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor, dropout: nn.Module
) -> torch.Tensor:
    steps = q.size(-2)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1)) + bias
    future = torch.triu(torch.ones(steps, steps, dtype=torch.bool, device=q.device), diagonal=1)
    weights = dropout(F.softmax(scores.masked_fill(future, float("-inf")), dim=-1))
    return weights @ v


class AlibiSelfAttention(CausalSelfAttention):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, width = x.shape
        q, k, v = (
            part.view(batch, steps, self.n_heads, width // self.n_heads).transpose(1, 2)
            for part in self.qkv(x).split(width, dim=2)
        )
        bias = alibi_bias(steps, self.n_heads, x.device)
        mixed = biased_causal_attention(q, k, v, bias, self.attn_dropout)
        return self.resid_dropout(self.proj(mixed.transpose(1, 2).reshape(batch, steps, width)))


class AlibiGPT(GPT):
    """The lab's GPT without a position table: positions enter only through the attention bias.

    Built from a fully initialised GPT, so at equal seed every shared weight starts equal to the baseline's.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        del self.position_embedding
        for block in self.blocks:
            biased = AlibiSelfAttention(cfg)
            biased.load_state_dict(block.attn.state_dict())
            block.attn = biased

    def forward(
        self, tokens: torch.Tensor, targets: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.dropout(self.token_embedding(tokens))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_final(x))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))


def _check_slopes_match_the_values_printed_in_the_paper() -> None:
    eight = alibi_slopes(8).tolist()
    assert eight == [2.0**-power for power in range(1, 9)], "8 heads: 1/2, 1/4, ..., 1/256"
    sixteen = alibi_slopes(16)
    assert abs(sixteen[0].item() - 2.0**-0.5) < CHECK_TOLERANCE, "16 heads start at 1/sqrt(2)"
    assert torch.allclose(sixteen[1:] / sixteen[:-1], torch.full((15,), 2.0**-0.5)), "ratio 1/sqrt(2)"
    assert alibi_slopes(4).tolist() == [2.0**-2, 2.0**-4, 2.0**-6, 2.0**-8]


def _check_bias_is_minus_slope_times_distance() -> None:
    bias = alibi_bias(6, 4, torch.device("cpu"))
    slopes = alibi_slopes(4)
    assert bias.shape == (4, 6, 6)
    assert torch.all(bias.diagonal(dim1=1, dim2=2) == 0), "a token is at distance 0 from itself"
    for head in range(4):
        assert bias[head, 5, 2].item() == -slopes[head].item() * 3
        assert bias[head, 4, 1].item() == bias[head, 5, 2].item(), "the bias depends only on i - j"
        assert bias[head, 3, 0].item() < bias[head, 3, 2].item(), "farther keys are penalised more"


def _check_zero_bias_reduces_to_the_reference_attention() -> None:
    generator = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, 4, 9, 16, generator=generator) for _ in range(3))
    off = nn.Dropout(0.0)
    got = biased_causal_attention(q, k, v, torch.zeros(4, 9, 9), off)
    assert torch.allclose(got, causal_attention(q, k, v, off), atol=CHECK_TOLERANCE)
    reference = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(got, reference, atol=CHECK_TOLERANCE)


def _check_biased_attention_matches_an_explicit_loop() -> None:
    generator = torch.Generator().manual_seed(1)
    q, k, v = (torch.randn(1, 2, 5, 4, generator=generator, dtype=torch.float64) for _ in range(3))
    bias = alibi_bias(5, 2, torch.device("cpu")).double()
    got = biased_causal_attention(q, k, v, bias, nn.Dropout(0.0))
    slopes = alibi_slopes(2).double()
    for head in range(2):
        for i in range(5):
            scores = torch.stack(
                [(q[0, head, i] @ k[0, head, j]) / 2.0 - slopes[head] * (i - j) for j in range(i + 1)]
            )
            expected = torch.softmax(scores, dim=0) @ v[0, head, : i + 1]
            assert torch.allclose(got[0, head, i], expected, atol=1e-10)


def _check_model_is_causal(cfg: ModelConfig) -> None:
    torch.manual_seed(3)
    model = AlibiGPT(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (2, 24))
    changed = tokens.clone()
    changed[:, 16:] = (changed[:, 16:] + 1) % cfg.vocab_size
    with torch.no_grad():
        base, _ = model(tokens, None)
        future_changed, _ = model(changed, None)
    assert torch.allclose(base[:, :16], future_changed[:, :16], atol=CHECK_TOLERANCE), "future leaked"
    assert not torch.allclose(base[:, 16:], future_changed[:, 16:], atol=CHECK_TOLERANCE)


def _check_shared_weights_start_equal_to_the_baseline(cfg: ModelConfig) -> None:
    torch.manual_seed(4)
    baseline = GPT(cfg)
    torch.manual_seed(4)
    biased = AlibiGPT(cfg)
    reference = dict(baseline.named_parameters())
    names = [name for name, _ in biased.named_parameters()]
    assert set(names) == set(reference) - {"position_embedding.weight"}
    for name, parameter in biased.named_parameters():
        assert torch.equal(parameter, reference[name]), f"{name} differs from the baseline at equal seed"


def verify(cfg: ModelConfig) -> list[str]:
    """Run every closed-form check on CPU; an AssertionError here means the component is wrong."""
    _check_slopes_match_the_values_printed_in_the_paper()
    _check_bias_is_minus_slope_times_distance()
    _check_zero_bias_reduces_to_the_reference_attention()
    _check_biased_attention_matches_an_explicit_loop()
    _check_model_is_causal(cfg)
    _check_shared_weights_start_equal_to_the_baseline(cfg)
    return [
        "slopes_match_the_values_printed_in_the_paper",
        "bias_is_minus_slope_times_distance",
        "zero_bias_reduces_to_the_reference_attention",
        "biased_attention_matches_an_explicit_loop",
        "model_is_causal",
        "shared_weights_start_equal_to_the_baseline",
    ]
