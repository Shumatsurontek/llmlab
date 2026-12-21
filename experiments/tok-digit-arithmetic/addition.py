"""Addition problems: operands sampled by digit length, a held-out test set, and the token layout.

One example is `A + B = S <end>` followed by padding, every number most significant token first and
tokenised with the arm's scheme. The sum is never reversed. Loss is taken on the tokens of `S` and on
`<end>` only.
"""

import torch
from numtok import Scheme, encode_batch

OPERAND_DIGITS_MAX = 9
KEY_BASE = 10**OPERAND_DIGITS_MAX
REDRAW_ROUNDS_MAX = 64
IGNORE = -100
POWERS = torch.tensor([10**exponent for exponent in range(OPERAND_DIGITS_MAX + 1)])
Buckets = dict[str, tuple[torch.Tensor, torch.Tensor]]


def sample_operands(lengths: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """One integer per entry of `lengths`, uniform over the integers with that many digits."""
    assert int(lengths.min()) >= 1 and int(lengths.max()) <= OPERAND_DIGITS_MAX, "operand length out of range"
    longest = int(lengths.max())
    raw = torch.randint(0, 9 * 10 ** (longest - 1), lengths.shape, generator=generator)
    return POWERS[lengths - 1] + raw // POWERS[longest - lengths]


def pair_keys(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a * KEY_BASE + b


def held_out_buckets(lengths: list[int], per_bucket: int, seed: int) -> Buckets:
    """`per_bucket` distinct problems for every ordered pair of operand lengths, fixed by `seed`."""
    generator = torch.Generator().manual_seed(seed)
    buckets = {}
    for first in lengths:
        for second in lengths:
            a = sample_operands(torch.full((per_bucket,), first), generator)
            b = sample_operands(torch.full((per_bucket,), second), generator)
            assert pair_keys(a, b).unique().numel() == per_bucket, (
                f"bucket {first}+{second} drew a repeated problem; pick another test_seed"
            )
            buckets[f"{first}+{second}"] = (a, b)
    return buckets


def training_pairs(
    count: int, lengths: torch.Tensor, held_out_keys: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """`count` problems with each operand length uniform over `lengths`, none of them held out.

    Returns the operands and how many draws were replaced because they hit a held-out pair.
    """

    def draw(size: int) -> tuple[torch.Tensor, torch.Tensor]:
        picked = lengths[torch.randint(0, lengths.numel(), (2, size), generator=generator)]
        return sample_operands(picked[0], generator), sample_operands(picked[1], generator)

    a, b = draw(count)
    redrawn = 0
    for _ in range(REDRAW_ROUNDS_MAX):
        hit = torch.isin(pair_keys(a, b), held_out_keys)
        hits = int(hit.sum())
        if hits == 0:
            return a, b, redrawn
        redrawn += hits
        a[hit], b[hit] = draw(hits)
    raise RuntimeError(f"held-out pairs still drawn after {REDRAW_ROUNDS_MAX} redraw rounds")


def lay_out(a: torch.Tensor, b: torch.Tensor, scheme: Scheme) -> torch.Tensor:
    """`A + B = S <end>` per row, left-justified, padded to the arm's fixed sequence length."""

    def symbol(token: int) -> torch.Tensor:
        return torch.full((a.numel(), 1), token)

    parts = [
        encode_batch(a, scheme, OPERAND_DIGITS_MAX),
        symbol(scheme.plus),
        encode_batch(b, scheme, OPERAND_DIGITS_MAX),
        symbol(scheme.equals),
        encode_batch(a + b, scheme, OPERAND_DIGITS_MAX + 1),
        symbol(scheme.end),
    ]
    holed = torch.cat(parts, dim=1)
    order = torch.argsort((holed == scheme.pad).long(), dim=1, stable=True)
    return holed.gather(1, order)


def answer_targets(sequences: torch.Tensor, scheme: Scheme) -> torch.Tensor:
    """Next-token targets for `sequences[:, :-1]`, `IGNORE` everywhere but on the sum and `<end>`."""
    after_equals = (sequences == scheme.equals).cumsum(dim=1) > 0
    answer = after_equals & (sequences != scheme.equals) & (sequences != scheme.pad)
    return torch.where(answer, sequences, IGNORE)[:, 1:]
