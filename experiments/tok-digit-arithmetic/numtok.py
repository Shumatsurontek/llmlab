"""Three tokenisations of a non-negative integer written in base 10, most significant digit first.

- `digit`: one token per digit.
- `l2r3`: groups of three digits counted from the left; the last group holds the remainder.
- `r2l3`: groups of three digits counted from the right; the first group holds the remainder. It is the
  grouping that thousands separators give.

A number token is a digit string of 1 to `chunk` digits, leading zeros included: "7", "07" and "007" are
three different tokens. Detokenising concatenates the digit strings, so it does not depend on the scheme.

Source of the two groupings: Singh and Strouse 2024 (arXiv 2402.14903). Section 1: the GPT tokenizers
break "a long number into 3-digit chunks, left-to-right". Section 2.2: right-to-left is forced by adding
"commas every 3-digits from the right". Section 3.2 gives 8302080 as 8#302#080. The paper's separators are
tokens of their own; here the grouping is applied directly and no separator token exists.

`split_digits` on strings is the definition. `encode_batch` is the vectorised version the training loop
uses; `selfcheck.py` holds it equal to the definition.
"""

from dataclasses import dataclass

import torch

DIGITS_MAX = 18


@dataclass(frozen=True, kw_only=True)
class Scheme:
    name: str
    chunk: int
    from_right: bool

    @property
    def number_tokens(self) -> int:
        return length_offset(self.chunk + 1)

    @property
    def plus(self) -> int:
        return self.number_tokens

    @property
    def equals(self) -> int:
        return self.number_tokens + 1

    @property
    def end(self) -> int:
        return self.number_tokens + 2

    @property
    def pad(self) -> int:
        return self.number_tokens + 3

    @property
    def vocab_size(self) -> int:
        return self.number_tokens + 4


SCHEMES = {
    "digit": Scheme(name="digit", chunk=1, from_right=False),
    "l2r3": Scheme(name="l2r3", chunk=3, from_right=False),
    "r2l3": Scheme(name="r2l3", chunk=3, from_right=True),
}


def length_offset(digits: int) -> int:
    """Id of the first token whose digit string has `digits` digits: 0, 10, 110, 1110."""
    return (10**digits - 10) // 9


def split_digits(text: str, scheme: Scheme) -> list[str]:
    assert text.isdigit(), f"{text!r} is not a digit string"
    head = len(text) % scheme.chunk if scheme.from_right else 0
    groups = [text[start : start + scheme.chunk] for start in range(head, len(text), scheme.chunk)]
    return [text[:head], *groups] if head else groups


def encode_number(value: int, scheme: Scheme) -> list[int]:
    return [length_offset(len(piece)) + int(piece) for piece in split_digits(str(value), scheme)]


def token_text(token: int, scheme: Scheme) -> str:
    assert 0 <= token < scheme.number_tokens, f"token {token} is not a number token of {scheme.name}"
    digits = next(n for n in range(1, scheme.chunk + 1) if token < length_offset(n + 1))
    return f"{token - length_offset(digits):0{digits}d}"


def decode_number(tokens: list[int], scheme: Scheme) -> int | None:
    """The integer the tokens spell, or None when they are not a non-empty run of number tokens."""
    if not tokens or any(not 0 <= token < scheme.number_tokens for token in tokens):
        return None
    return int("".join(token_text(token, scheme) for token in tokens))


def slots(digits_max: int, scheme: Scheme) -> int:
    return -(-digits_max // scheme.chunk)


def encode_batch(values: torch.Tensor, scheme: Scheme, digits_max: int) -> torch.Tensor:
    """Token ids of each value, most significant first, left-justified in `slots` columns, padded."""
    assert 1 <= digits_max <= DIGITS_MAX, f"digits_max {digits_max} outside [1, {DIGITS_MAX}]"
    assert values.dtype == torch.int64 and values.dim() == 1, "values must be a vector of 64-bit integers"
    assert int(values.min()) >= 0 and int(values.max()) < 10**digits_max, "a value has too many digits"
    powers = torch.tensor([10**exponent for exponent in range(digits_max + 1)])
    length = (values[:, None] >= powers[None, 1:digits_max]).sum(dim=1, keepdim=True) + 1
    lead = (
        (scheme.chunk - length % scheme.chunk) % scheme.chunk
        if scheme.from_right
        else torch.zeros_like(length)
    )
    columns = slots(digits_max, scheme)
    index = torch.arange(digits_max)[None, :]
    present = (index < length).long()
    digit = values[:, None] // powers[(length - 1 - index).clamp(min=0)] % 10
    group = ((index + lead) // scheme.chunk).clamp(max=columns - 1)
    last_of_group = torch.minimum((group + 1) * scheme.chunk - lead - 1, length - 1)
    place = powers[(last_of_group - index).clamp(min=0)]
    empty = torch.zeros(values.numel(), columns, dtype=torch.int64)
    value = empty.scatter_add(1, group, digit * place * present)
    width = empty.scatter_add(1, group, present)
    return torch.where(width > 0, (powers[width] - 10) // 9 + value, scheme.pad)
