"""Key-value sharing on the lab's GPT: grouped-query, multi-query and latent attention, with their checks.

Every definition below was read from its source on 2026-12-20; none is written from memory.

Grouped-query and multi-query attention. Ainslie et al., arXiv 2305.13245, section 2.2: "Grouped-query
attention divides query heads into G groups, each of which shares a single key head and value head", and
"GQA-1, with a single group and therefore single key and value head, is equivalent to MQA, while GQA-h, with
groups equal to number of heads, is equivalent to MHA". The paper does not say which heads form a group.
Here groups are contiguous: query head h reads key-value head h // (n_heads // kv_heads). Trained from
scratch, any other assignment is the same model up to a permutation of the query heads.

Latent attention. DeepSeek-V2, arXiv 2405.04434, sections 2.1.2 and 2.1.3, for a token state h_t:
    (9)  c_KV = W_DKV h_t                 (10) k_C = W_UK c_KV               (11) v_C = W_UV c_KV
    (12) c_Q = W_DQ h_t                   (13) q_C = W_UQ c_Q
    (14) q_R = RoPE(W_QR c_Q), cut into n_h heads of width d_R
    (15) k_R = RoPE(W_KR h_t), one vector of width d_R shared by every head
    (16) q_i = [q_C,i ; q_R,i]            (17) k_i = [k_C,i ; k_R]
    (18) o_t,i = sum over j <= t of Softmax_j(q_t,i . k_j,i / sqrt(d_h + d_R)) v_C,j,i
    (19) u_t = W_O [o_t,1 ; ... ; o_t,n_h]
Decoding stores c_KV and k_R: d_c + d_R elements per token and per layer (table 1, whose caption sets
d_c = 4 d_h and d_R = d_h / 2; the same table gives 2 n_h d_h, 2 n_g d_h and 2 d_h for the three others).
Section 3.1.2 adds "additional RMS Norm layers after the compressed latent vectors". Their placement, on c_Q
and on c_KV but not on k_R, with the normalised latent being the stored one, is read from the public
reference code: github.com/deepseek-ai/DeepSeek-V3, inference/model.py, class MLA (`q_norm`, `kv_norm`), at
commit b15f0dbbbe6a4bc403306175698439ef380f5fb5. That code also stacks W_DKV with W_KR, W_UK with W_UV and
W_UQ with W_QR into single matrices, as is done here.

Left out, and why it is not guessed: the "additional scaling factors at the width bottlenecks" of section
3.1.2 have no published value; and the absorption of W_UK into W_UQ and of W_UV into W_O at inference
(appendix C) is an optimisation of the same function, so the cached decode below re-expands keys and
values from the stored latents at every step.

RoPE. Su et al., arXiv 2104.09864, section 3.2.2, equations 14 to 16: at position m the dimensions
(2i, 2i + 1) are rotated by the angle m * theta_i, theta_i = 10000 ** (-2 i / d) for i = 0 .. d/2 - 1, with
the block [[cos, -sin], [sin, cos]], which is the multiplication of x_2i + i x_2i+1 by exp(i m theta_i).

Local to this experiment: it moves to `src/llmlab/models/` only if it earns its place.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from llmlab.config import ModelConfig
from llmlab.models.gpt import GPT, INIT_STD, CausalSelfAttention, causal_attention, count_parameters

ROPE_BASE = 10000.0
RMS_NORM_EPS = 1e-6
HEADS_MAX = 64
ARMS_MAX = 8
CHECK_TOLERANCE = 1e-5
CHECK_DECODE_TOLERANCE = 1e-4
CHECK_WEIGHT_STD = 0.1
CHECK_BATCH = 2
CHECK_STEPS = 24
CHECK_CHANGED_FROM = 16

ATTENTION_CORE = "core"
ATTENTION_GROUPED = "grouped"
ATTENTION_LATENT = "latent"
ARM_KEYS = {
    ATTENTION_CORE: {"attention"},
    ATTENTION_GROUPED: {"attention", "kv_heads"},
    ATTENTION_LATENT: {
        "attention",
        "kv_latent_head_widths",
        "query_latent_head_widths",
        "rotary_head_divisor",
    },
}


@dataclass(frozen=True, kw_only=True)
class LatentDims:
    """d_c, d_c' and d_R of the paper, in elements."""

    kv_latent: int
    query_latent: int
    rotary: int


def attention_kind(spec: dict) -> str:
    kind = spec.get("attention")
    assert kind in ARM_KEYS, f"arm attention {kind!r} not in {sorted(ARM_KEYS)}"
    assert set(spec) == ARM_KEYS[kind], f"a {kind} arm takes exactly the keys {sorted(ARM_KEYS[kind])}"
    return kind


def head_width(cfg: ModelConfig) -> int:
    assert 1 <= cfg.n_heads <= HEADS_MAX, f"n_heads {cfg.n_heads} outside [1, {HEADS_MAX}]"
    assert cfg.d_model % cfg.n_heads == 0, "d_model must be a multiple of n_heads"
    assert not cfg.linear_bias, "equations 9 to 19 have no bias; every arm is compared without one"
    return cfg.d_model // cfg.n_heads


def latent_dims(cfg: ModelConfig, spec: dict) -> LatentDims:
    head = head_width(cfg)
    assert head % spec["rotary_head_divisor"] == 0, "the rotary width must divide the head width"
    rotary = head // spec["rotary_head_divisor"]
    assert rotary % 2 == 0, f"rotary width {rotary} must be even: RoPE rotates pairs of dimensions"
    return LatentDims(
        kv_latent=spec["kv_latent_head_widths"] * head,
        query_latent=spec["query_latent_head_widths"] * head,
        rotary=rotary,
    )


def rotary_angles(steps: int, width: int) -> torch.Tensor:
    """Angle of pair i at position m, m * ROPE_BASE ** (-2 i / width), as (steps, width // 2)."""
    assert width % 2 == 0, f"rotary width {width} must be even"
    pairs = torch.arange(width // 2, dtype=torch.float32)
    positions = torch.arange(steps, dtype=torch.float32)
    return positions[:, None] * torch.pow(torch.tensor(ROPE_BASE), -2.0 * pairs / width)[None, :]


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate each pair (x[2i], x[2i+1]) of the last axis; x is (..., steps, width), cos is (steps, pairs)."""
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


def _assert_store_ends_at_the_last_query(steps: int, offset: int, stored_steps: int) -> None:
    assert offset + steps == stored_steps, "the store must end at the position of the last query"
    assert steps == 1 or offset == 0, "attend takes a whole sequence or one new position, nothing between"


class GroupedQueryAttention(nn.Module):
    """n_heads query heads over kv_heads key heads and value heads.

    Weights come from an initialised core attention: every query row, the output projection, and for each
    group the key and value rows of its first head. With kv_heads == n_heads it is the core attention.
    """

    def __init__(self, cfg: ModelConfig, kv_heads: int, core: CausalSelfAttention) -> None:
        super().__init__()
        self.head_dim = head_width(cfg)
        assert 1 <= kv_heads <= cfg.n_heads, f"kv_heads {kv_heads} outside [1, {cfg.n_heads}]"
        assert cfg.n_heads % kv_heads == 0, "each key-value head serves the same number of query heads"
        width = cfg.d_model
        self.n_heads = cfg.n_heads
        self.kv_heads = kv_heads
        self.heads_per_group = cfg.n_heads // kv_heads
        self.cache_widths = (kv_heads * self.head_dim, kv_heads * self.head_dim)
        self.q = nn.Linear(width, width, bias=False)
        self.kv = nn.Linear(width, 2 * kv_heads * self.head_dim, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        query_rows, key_rows, value_rows = core.qkv.weight.detach().split(width, dim=0)
        with torch.no_grad():
            self.q.weight.copy_(query_rows)
            self.kv.weight.copy_(
                torch.cat(
                    (self._first_head_of_each_group(key_rows), self._first_head_of_each_group(value_rows))
                )
            )
            self.proj.weight.copy_(core.proj.weight)

    def _first_head_of_each_group(self, rows: torch.Tensor) -> torch.Tensor:
        per_head = rows.view(self.n_heads, self.head_dim, rows.size(1))
        return per_head[:: self.heads_per_group].reshape(self.kv_heads * self.head_dim, rows.size(1))

    def _for_each_query_head(self, stored: torch.Tensor) -> torch.Tensor:
        batch, steps, _ = stored.shape
        shared = stored.view(batch, steps, self.kv_heads, 1, self.head_dim)
        repeated = shared.expand(batch, steps, self.kv_heads, self.heads_per_group, self.head_dim)
        return repeated.reshape(batch, steps, self.n_heads, self.head_dim).transpose(1, 2)

    def cache_entries(self, x: torch.Tensor, offset: int) -> tuple[torch.Tensor, ...]:
        """What decoding stores for the tokens of x: keys and values, each (batch, steps, kv_heads * d_h)."""
        assert offset >= 0, "positions start at 0"
        return self.kv(x).split(self.kv_heads * self.head_dim, dim=2)

    def attend(self, x: torch.Tensor, offset: int, stored: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Output for the positions of x, which start at `offset`, reading only what `stored` holds."""
        batch, steps, width = x.shape
        keys, values = stored
        _assert_store_ends_at_the_last_query(steps, offset, keys.size(1))
        q = self.q(x).view(batch, steps, self.n_heads, self.head_dim).transpose(1, 2)
        mixed = causal_attention(
            q, self._for_each_query_head(keys), self._for_each_query_head(values), self.attn_dropout
        )
        return self.resid_dropout(self.proj(mixed.transpose(1, 2).reshape(batch, steps, width)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attend(x, 0, self.cache_entries(x, 0))


class LatentAttention(nn.Module):
    """Equations 9 to 19 of the module docstring, with the RMS norms of section 3.1.2 on both latents.

    `down_kv_and_rotary_key` is [W_DKV ; W_KR], `up_key_and_value` is [W_UK ; W_UV], `down_query` is W_DQ,
    `up_query_and_rotary_query` is [W_UQ ; W_QR] and `proj` is W_O, copied from the initialised core
    attention. The four others are drawn at the lab's initial standard deviation.
    """

    def __init__(self, cfg: ModelConfig, dims: LatentDims, core: CausalSelfAttention) -> None:
        super().__init__()
        self.head_dim = head_width(cfg)
        width = cfg.d_model
        self.n_heads = cfg.n_heads
        self.dims = dims
        self.cache_widths = (dims.kv_latent, dims.rotary)
        self.down_kv_and_rotary_key = nn.Linear(width, dims.kv_latent + dims.rotary, bias=False)
        self.norm_kv = nn.RMSNorm(dims.kv_latent, eps=RMS_NORM_EPS)
        self.up_key_and_value = nn.Linear(dims.kv_latent, 2 * width, bias=False)
        self.down_query = nn.Linear(width, dims.query_latent, bias=False)
        self.norm_q = nn.RMSNorm(dims.query_latent, eps=RMS_NORM_EPS)
        self.up_query_and_rotary_query = nn.Linear(
            dims.query_latent, width + cfg.n_heads * dims.rotary, bias=False
        )
        self.proj = nn.Linear(width, width, bias=False)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        for drawn in (
            self.down_kv_and_rotary_key,
            self.up_key_and_value,
            self.down_query,
            self.up_query_and_rotary_query,
        ):
            nn.init.normal_(drawn.weight, mean=0.0, std=INIT_STD)
        with torch.no_grad():
            self.proj.weight.copy_(core.proj.weight)
        angles = rotary_angles(cfg.context_length, dims.rotary)
        self.register_buffer("rotary_cos", angles.cos(), persistent=False)
        self.register_buffer("rotary_sin", angles.sin(), persistent=False)

    def _rotated(self, x: torch.Tensor, offset: int) -> torch.Tensor:
        steps = x.size(-2)
        assert offset >= 0, "positions start at 0"
        assert offset + steps <= self.rotary_cos.size(0), "position beyond the context length"
        return rotate(x, self.rotary_cos[offset : offset + steps], self.rotary_sin[offset : offset + steps])

    def cache_entries(self, x: torch.Tensor, offset: int) -> tuple[torch.Tensor, ...]:
        """What decoding stores for the tokens of x: c_KV (batch, steps, d_c) and k_R (batch, steps, d_R)."""
        latent, rotary_key = self.down_kv_and_rotary_key(x).split(list(self.cache_widths), dim=2)
        return self.norm_kv(latent), self._rotated(rotary_key, offset)

    def attend(self, x: torch.Tensor, offset: int, stored: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Output for the positions of x, which start at `offset`, reading only what `stored` holds."""
        batch, steps, width = x.shape
        latent, rotary_key = stored
        stored_steps = latent.size(1)
        _assert_store_ends_at_the_last_query(steps, offset, stored_steps)
        key, value = (
            part.view(batch, stored_steps, self.n_heads, self.head_dim).transpose(1, 2)
            for part in self.up_key_and_value(latent).split(width, dim=2)
        )
        shared_key = rotary_key.unsqueeze(1).expand(batch, self.n_heads, stored_steps, self.dims.rotary)
        query, rotary_query = self.up_query_and_rotary_query(self.norm_q(self.down_query(x))).split(
            [width, self.n_heads * self.dims.rotary], dim=2
        )
        query = query.view(batch, steps, self.n_heads, self.head_dim).transpose(1, 2)
        rotary_query = self._rotated(
            rotary_query.view(batch, steps, self.n_heads, self.dims.rotary).transpose(1, 2), offset
        )
        mixed = causal_attention(
            torch.cat((query, rotary_query), dim=-1),
            torch.cat((key, shared_key), dim=-1),
            value,
            self.attn_dropout,
        )
        return self.resid_dropout(self.proj(mixed.transpose(1, 2).reshape(batch, steps, width)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attend(x, 0, self.cache_entries(x, 0))


class KvSharingGPT(GPT):
    """The lab's GPT with the attention of every block replaced.

    Built from a fully initialised GPT, so at equal seed every weight outside the attention starts equal
    to the core model's. The learned position table is kept in every arm.
    """

    def __init__(self, cfg: ModelConfig, make_attention: Callable[[CausalSelfAttention], nn.Module]) -> None:
        super().__init__(cfg)
        for block in self.blocks:
            block.attn = make_attention(block.attn)


def build_arm(cfg: ModelConfig, spec: dict) -> GPT:
    """The core arm is the core `GPT`, untouched; the others replace its attention."""
    kind = attention_kind(spec)
    if kind == ATTENTION_CORE:
        return GPT(cfg)
    if kind == ATTENTION_GROUPED:
        return KvSharingGPT(cfg, lambda core: GroupedQueryAttention(cfg, spec["kv_heads"], core))
    dims = latent_dims(cfg, spec)
    return KvSharingGPT(cfg, lambda core: LatentAttention(cfg, dims, core))


def cacheable(model: GPT) -> GPT:
    """A model whose attention has `cache_entries` and `attend`.

    A core model is copied and its attention rewritten with one key-value head per query head: same weights,
    same function. The other arms already have the interface and are returned as they are.
    """
    if not isinstance(model.blocks[0].attn, CausalSelfAttention):
        return model
    twin = copy.deepcopy(model)
    device = twin.head.weight.device
    for block in twin.blocks:
        block.attn = GroupedQueryAttention(twin.cfg, twin.cfg.n_heads, block.attn).to(device)
    return twin.train(model.training)


def cached_logits(model: GPT, tokens: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Logits of every position, computed one token at a time from per-layer stores.

    Position t reads the stores of positions 0..t and nothing else from the past. Also returns the number
    of elements the stores hold per token and per layer, counted on the tensors themselves.
    """
    batch, steps = tokens.shape
    assert 1 <= steps <= model.cfg.context_length, f"{steps} positions outside the context length"
    assert not model.training, "cached decoding is defined for a model in eval mode"
    logits = []
    with torch.no_grad():
        stores = [
            tuple(
                tokens.new_zeros(batch, steps, width, dtype=torch.float32)
                for width in block.attn.cache_widths
            )
            for block in model.blocks
        ]
        for position in range(steps):
            token = tokens[:, position : position + 1]
            x = model.dropout(model.token_embedding(token) + model.position_embedding.weight[position])
            for block, store in zip(model.blocks, stores, strict=True):
                normed = block.ln_attn(x)
                for kept, entry in zip(store, block.attn.cache_entries(normed, position), strict=True):
                    kept[:, position] = entry[:, 0]
                visible = tuple(kept[:, : position + 1] for kept in store)
                x = x + block.attn.attend(normed, position, visible)
                x = x + block.mlp(block.ln_mlp(x))
            logits.append(model.head(model.ln_final(x)))
    per_layer = {sum(kept.size(2) for kept in store) for store in stores}
    assert len(per_layer) == 1, "every layer must store the same number of elements per token"
    return torch.cat(logits, dim=1), per_layer.pop()


def cache_elements_per_token_per_layer(cfg: ModelConfig, spec: dict) -> int:
    """Table 1 of the DeepSeek-V2 paper: 2 n_h d_h, 2 n_g d_h (one group for multi-query), d_c + d_R."""
    kind = attention_kind(spec)
    head = head_width(cfg)
    if kind == ATTENTION_CORE:
        return 2 * cfg.n_heads * head
    if kind == ATTENTION_GROUPED:
        return 2 * spec["kv_heads"] * head
    dims = latent_dims(cfg, spec)
    return dims.kv_latent + dims.rotary


def attention_parameters(cfg: ModelConfig, spec: dict) -> int:
    kind = attention_kind(spec)
    head = head_width(cfg)
    width = cfg.d_model
    if kind == ATTENTION_CORE:
        return 4 * width * width
    if kind == ATTENTION_GROUPED:
        return 2 * width * width + 2 * spec["kv_heads"] * head * width
    dims = latent_dims(cfg, spec)
    key_value_side = width * (dims.kv_latent + dims.rotary) + dims.kv_latent + dims.kv_latent * 2 * width
    query_side = (
        width * dims.query_latent
        + dims.query_latent
        + dims.query_latent * (width + cfg.n_heads * dims.rotary)
    )
    return key_value_side + query_side + width * width


def model_parameters(cfg: ModelConfig, spec: dict) -> int:
    width = cfg.d_model
    tables = (cfg.vocab_size + cfg.context_length) * width
    untied_head = 0 if cfg.tie_embeddings else cfg.vocab_size * width
    mlp = 2 * cfg.mlp_ratio * width * width
    layer_norms = 2 * 2 * width
    block = attention_parameters(cfg, spec) + mlp + layer_norms
    return tables + untied_head + cfg.n_layers * block + 2 * width


def sharpened(model: nn.Module) -> nn.Module:
    """Redraw every attention weight at CHECK_WEIGHT_STD and every norm gain in [0.5, 1.5], in place."""
    generator = torch.Generator().manual_seed(20261220)
    attentions = [
        module
        for module in model.modules()
        if isinstance(module, CausalSelfAttention | GroupedQueryAttention | LatentAttention)
    ]
    assert attentions, "no attention module to sharpen"
    with torch.no_grad():
        for attention in attentions:
            for parameter in attention.parameters():
                if parameter.dim() >= 2:
                    parameter.normal_(mean=0.0, std=CHECK_WEIGHT_STD, generator=generator)
                else:
                    parameter.uniform_(0.5, 1.5, generator=generator)
    return model


def _future_mask(steps: int) -> torch.Tensor:
    return torch.triu(torch.ones(steps, steps, dtype=torch.bool), diagonal=1)


def _rotation_as_complex_product(x: torch.Tensor, offset: int) -> torch.Tensor:
    steps, width = x.size(-2), x.size(-1)
    theta = torch.tensor([ROPE_BASE ** (-2.0 * pair / width) for pair in range(width // 2)])
    positions = torch.arange(offset, offset + steps, dtype=torch.float32)
    unit = torch.polar(torch.ones(steps, width // 2), positions[:, None] * theta[None, :])
    pairs = torch.view_as_complex(x.reshape(*x.shape[:-1], width // 2, 2).contiguous())
    return torch.view_as_real(pairs * unit).flatten(-2)


def _check_rotation_matches_complex_multiplication() -> None:
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(3, 5, 9, 8, generator=generator)
    angles = rotary_angles(32, 8)
    for offset in (0, 7, 23):
        got = rotate(x, angles[offset : offset + 9].cos(), angles[offset : offset + 9].sin())
        expected = _rotation_as_complex_product(x, offset)
        assert torch.allclose(got, expected, atol=CHECK_TOLERANCE), f"rotation at offset {offset}"
    start = rotate(x[..., :1, :], angles[:1].cos(), angles[:1].sin())
    assert torch.equal(start, x[..., :1, :]), "position 0 is the identity"


def _check_rotary_scores_depend_only_on_the_distance() -> None:
    generator = torch.Generator().manual_seed(1)
    q = torch.randn(8, generator=generator).expand(40, 8)
    k = torch.randn(8, generator=generator).expand(40, 8)
    angles = rotary_angles(40, 8)
    scores = rotate(q, angles.cos(), angles.sin()) @ rotate(k, angles.cos(), angles.sin()).T
    assert torch.allclose(scores[5, 2], scores[33, 30], atol=1e-4), "same distance, same score"
    assert not torch.allclose(scores[5, 2], scores[5, 3], atol=1e-4), "different distances must differ"


def _check_one_group_per_head_is_the_core_attention(cfg: ModelConfig) -> None:
    torch.manual_seed(2)
    core = sharpened(CausalSelfAttention(cfg)).eval()
    grouped = GroupedQueryAttention(cfg, cfg.n_heads, core).eval()
    x = torch.randn(CHECK_BATCH, CHECK_STEPS, cfg.d_model)
    with torch.no_grad():
        assert torch.allclose(grouped(x), core(x), atol=CHECK_TOLERANCE), "GQA-h must be MHA"


def _check_query_head_h_reads_key_value_head_h_div_group_size(cfg: ModelConfig) -> None:
    torch.manual_seed(3)
    head = head_width(cfg)
    core = sharpened(CausalSelfAttention(cfg))
    core_keys, core_values = core.qkv.weight.detach().split(cfg.d_model, dim=0)[1:]
    x = torch.randn(CHECK_BATCH, CHECK_STEPS, cfg.d_model)
    group_counts = [count for count in range(1, cfg.n_heads + 1) if cfg.n_heads % count == 0]
    for kv_heads in group_counts:
        attention = GroupedQueryAttention(cfg, kv_heads, core).eval()
        group_size = cfg.n_heads // kv_heads
        key_rows, value_rows = attention.kv.weight.detach().split(kv_heads * head, dim=0)
        assert torch.equal(attention.q.weight, core.qkv.weight[: cfg.d_model]), "query rows are the core's"
        outputs = []
        for query_head in range(cfg.n_heads):
            group = query_head // group_size
            first = group * group_size
            rows = slice(group * head, (group + 1) * head)
            first_rows = slice(first * head, (first + 1) * head)
            assert torch.equal(key_rows[rows], core_keys[first_rows]), "group keys: first head's rows"
            assert torch.equal(value_rows[rows], core_values[first_rows]), "group values: first head's rows"
            q = x @ attention.q.weight.detach()[query_head * head : (query_head + 1) * head].T
            k = x @ key_rows[rows].T
            v = x @ value_rows[rows].T
            scores = (q @ k.transpose(1, 2)) / math.sqrt(head)
            weights = F.softmax(scores.masked_fill(_future_mask(CHECK_STEPS), float("-inf")), dim=-1)
            outputs.append(weights @ v)
        expected = torch.cat(outputs, dim=2) @ attention.proj.weight.detach().T
        with torch.no_grad():
            got = attention(x)
            unshared = core(x)
        assert torch.allclose(got, expected, atol=CHECK_TOLERANCE), f"{kv_heads} key-value heads"
        assert kv_heads == cfg.n_heads or not torch.allclose(got, unshared, atol=1e-3), (
            "sharing key-value heads must change the function"
        )


def _check_latent_attention_is_equations_9_to_19_head_by_head(cfg: ModelConfig, dims: LatentDims) -> None:
    torch.manual_seed(4)
    head, width = head_width(cfg), cfg.d_model
    attention = sharpened(LatentAttention(cfg, dims, CausalSelfAttention(cfg))).eval()
    h = torch.randn(CHECK_BATCH, CHECK_STEPS, width)

    def rms_norm(x: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + RMS_NORM_EPS) * gain

    with torch.no_grad():
        w_dkv, w_kr = attention.down_kv_and_rotary_key.weight.split([dims.kv_latent, dims.rotary], dim=0)
        w_uk, w_uv = attention.up_key_and_value.weight.split(width, dim=0)
        w_uq, w_qr = attention.up_query_and_rotary_query.weight.split(
            [width, cfg.n_heads * dims.rotary], dim=0
        )
        c_kv = rms_norm(h @ w_dkv.T, attention.norm_kv.weight)
        c_q = rms_norm(h @ attention.down_query.weight.T, attention.norm_q.weight)
        k_c, v_c, q_c = c_kv @ w_uk.T, c_kv @ w_uv.T, c_q @ w_uq.T
        k_r = _rotation_as_complex_product(h @ w_kr.T, 0)
        q_r = c_q @ w_qr.T
        outputs = []
        for i in range(cfg.n_heads):
            content = slice(i * head, (i + 1) * head)
            rotary = slice(i * dims.rotary, (i + 1) * dims.rotary)
            q_i = torch.cat((q_c[..., content], _rotation_as_complex_product(q_r[..., rotary], 0)), dim=-1)
            k_i = torch.cat((k_c[..., content], k_r), dim=-1)
            scores = (q_i @ k_i.transpose(1, 2)) / math.sqrt(head + dims.rotary)
            weights = F.softmax(scores.masked_fill(_future_mask(CHECK_STEPS), float("-inf")), dim=-1)
            outputs.append(weights @ v_c[..., content])
        expected = torch.cat(outputs, dim=2) @ attention.proj.weight.T
        got = attention(h)
        stored_latent, stored_rotary_key = attention.cache_entries(h, 0)
    assert torch.allclose(got, expected, atol=CHECK_TOLERANCE), "forward differs from equations 9 to 19"
    assert torch.allclose(stored_latent, c_kv, atol=CHECK_TOLERANCE), "the stored latent must be c_KV"
    assert torch.allclose(stored_rotary_key, k_r, atol=CHECK_TOLERANCE), "the stored rotary key must be k_R"


def _check_models_are_causal(cfg: ModelConfig, arms: dict[str, dict]) -> None:
    for name, spec in arms.items():
        torch.manual_seed(5)
        model = sharpened(build_arm(cfg, spec)).eval()
        tokens = torch.randint(0, cfg.vocab_size, (CHECK_BATCH, CHECK_STEPS))
        changed = tokens.clone()
        changed[:, CHECK_CHANGED_FROM:] = (changed[:, CHECK_CHANGED_FROM:] + 1) % cfg.vocab_size
        with torch.no_grad():
            base, _ = model(tokens, None)
            future_changed, _ = model(changed, None)
        past = slice(0, CHECK_CHANGED_FROM)
        assert torch.allclose(base[:, past], future_changed[:, past], atol=CHECK_TOLERANCE), (
            f"{name}: a future token changed a past logit"
        )
        assert not torch.allclose(base[:, -1], future_changed[:, -1], atol=CHECK_TOLERANCE), (
            f"{name}: the last logits ignore the tokens before them"
        )


def _check_weights_outside_the_change_start_equal_to_the_core_model(
    cfg: ModelConfig, arms: dict[str, dict]
) -> None:
    for name, spec in arms.items():
        torch.manual_seed(6)
        reference = dict(GPT(cfg).named_parameters())
        torch.manual_seed(6)
        model = build_arm(cfg, spec)
        compared = 0
        for parameter_name, parameter in model.named_parameters():
            if ".attn." not in parameter_name or parameter_name.endswith(".attn.proj.weight"):
                assert torch.equal(parameter, reference[parameter_name]), f"{name}: {parameter_name}"
                compared += 1
        outside_attention = sum(1 for parameter_name in reference if ".attn.qkv." not in parameter_name)
        assert compared == outside_attention, f"{name}: {compared} of {outside_attention} weights compared"
    torch.manual_seed(7)
    core = GPT(cfg).eval()
    torch.manual_seed(7)
    one_group_per_head = KvSharingGPT(cfg, lambda attn: GroupedQueryAttention(cfg, cfg.n_heads, attn)).eval()
    tokens = torch.randint(0, cfg.vocab_size, (CHECK_BATCH, CHECK_STEPS))
    with torch.no_grad():
        got, expected = one_group_per_head(tokens, None)[0], core(tokens, None)[0]
    assert torch.allclose(got, expected, atol=CHECK_TOLERANCE), "one group per head must be the core model"


def _check_parameter_counts_equal_the_closed_form(cfg: ModelConfig, arms: dict[str, dict]) -> None:
    for name, spec in arms.items():
        counted = count_parameters(build_arm(cfg, spec))
        assert counted == model_parameters(cfg, spec), f"{name}: {counted} != {model_parameters(cfg, spec)}"


def _check_closed_forms_give_the_readme_numbers_at_8_heads_of_width_16() -> None:
    lab = ModelConfig(
        vocab_size=256,
        context_length=256,
        d_model=128,
        n_layers=4,
        n_heads=8,
        mlp_ratio=4,
        dropout=0.0,
        linear_bias=False,
        tie_embeddings=True,
    )
    latent = {
        "attention": ATTENTION_LATENT,
        "kv_latent_head_widths": 4,
        "query_latent_head_widths": 4,
        "rotary_head_divisor": 2,
    }
    expected = (
        ({"attention": ATTENTION_CORE}, 256, 854_272),
        ({"attention": ATTENTION_GROUPED, "kv_heads": 2}, 64, 755_968),
        ({"attention": ATTENTION_GROUPED, "kv_heads": 1}, 32, 739_584),
        (latent, 72, 842_496),
    )
    for spec, elements, parameters in expected:
        assert cache_elements_per_token_per_layer(lab, spec) == elements, f"{spec}: cache elements"
        assert model_parameters(lab, spec) == parameters, f"{spec}: parameters"


def _check_cached_decoding_returns_the_full_forward_logits_and_stores_the_closed_form(
    cfg: ModelConfig, arms: dict[str, dict]
) -> None:
    for name, spec in arms.items():
        torch.manual_seed(8)
        model = sharpened(build_arm(cfg, spec)).eval()
        tokens = torch.randint(0, cfg.vocab_size, (CHECK_BATCH, CHECK_STEPS))
        with torch.no_grad():
            full, _ = model(tokens, None)
        stepwise, stored = cached_logits(cacheable(model), tokens)
        gap = (stepwise - full).abs().max().item()
        assert gap < CHECK_DECODE_TOLERANCE, f"{name}: cached decoding is {gap} away from the full forward"
        assert stored == cache_elements_per_token_per_layer(cfg, spec), f"{name}: {stored} elements stored"


def verify(cfg: ModelConfig, arms: dict[str, dict]) -> list[str]:
    """Run every check on CPU; an AssertionError here means a component is wrong and nothing is trained."""
    assert 1 <= len(arms) <= ARMS_MAX, f"{len(arms)} arms outside [1, {ARMS_MAX}]"
    assert cfg.context_length >= CHECK_STEPS, f"the checks need a context of at least {CHECK_STEPS}"
    latent_arms = [spec for spec in arms.values() if attention_kind(spec) == ATTENTION_LATENT]
    _check_rotation_matches_complex_multiplication()
    _check_rotary_scores_depend_only_on_the_distance()
    _check_one_group_per_head_is_the_core_attention(cfg)
    _check_query_head_h_reads_key_value_head_h_div_group_size(cfg)
    for spec in latent_arms:
        _check_latent_attention_is_equations_9_to_19_head_by_head(cfg, latent_dims(cfg, spec))
    _check_models_are_causal(cfg, arms)
    _check_weights_outside_the_change_start_equal_to_the_core_model(cfg, arms)
    _check_parameter_counts_equal_the_closed_form(cfg, arms)
    _check_closed_forms_give_the_readme_numbers_at_8_heads_of_width_16()
    _check_cached_decoding_returns_the_full_forward_logits_and_stores_the_closed_form(cfg, arms)
    names = [
        "rotation_matches_complex_multiplication",
        "rotary_scores_depend_only_on_the_distance",
        "one_group_per_head_is_the_core_attention",
        "query_head_h_reads_key_value_head_h_div_group_size",
        "models_are_causal",
        "weights_outside_the_change_start_equal_to_the_core_model",
        "parameter_counts_equal_the_closed_form",
        "closed_forms_give_the_readme_numbers_at_8_heads_of_width_16",
        "cached_decoding_returns_the_full_forward_logits_and_stores_the_closed_form",
    ]
    return names + ["latent_attention_is_equations_9_to_19_head_by_head"] * bool(latent_arms)
