"""Greedy decoding of the sum and exact-match accuracy by operand-length bucket and by length condition."""

from collections import defaultdict

import torch
from addition import OPERAND_DIGITS_MAX, Buckets, answer_targets, lay_out
from loop import answer_losses
from numtok import Scheme, decode_number, slots
from torch import nn

from llmlab.sample import generate

GREEDY_TOP_K = 1
GREEDY_TEMPERATURE = 1.0
ALL = "all"


def greedy_sums(
    model: nn.Module,
    a: torch.Tensor,
    b: torch.Tensor,
    scheme: Scheme,
    context_length: int,
    device: torch.device,
) -> list[int | None]:
    """The integer each row's greedy continuation of `A + B =` spells before `<end>`, None if malformed.

    Malformed: no `<end>` within the longest possible sum plus one token, an empty sum, or a symbol in it.
    """
    sequences = lay_out(a, b, scheme)
    prompt_tokens = (sequences == scheme.equals).int().argmax(dim=1) + 1
    assert bool((prompt_tokens == prompt_tokens[0]).all()), "one decoding batch holds prompts of one length"
    width = int(prompt_tokens[0])
    grown = generate(
        model,
        sequences[:, :width].to(device),
        slots(OPERAND_DIGITS_MAX + 1, scheme) + 1,
        context_length,
        GREEDY_TEMPERATURE,
        GREEDY_TOP_K,
        torch.Generator().manual_seed(0),
    )
    rows = grown[:, width:].tolist()
    return [
        decode_number(row[: row.index(scheme.end)], scheme) if scheme.end in row else None for row in rows
    ]


def conditions(a: int, b: int) -> tuple[str, str]:
    """`aligned` when both operands and the sum have one length; `length_match` when the sum has the
    length of at least one operand, the condition of Singh and Strouse 2024, Section 4.1."""
    lengths = (len(str(a)), len(str(b)))
    answer = len(str(a + b))
    return (
        "aligned" if lengths[0] == lengths[1] == answer else "misaligned",
        "length_match" if answer in lengths else "length_mismatch",
    )


def digit_share(predicted: int | None, truth: int) -> float:
    """Share of digit positions, aligned on the units, where the prediction equals the truth."""
    if predicted is None:
        return 0.0
    width = max(len(str(predicted)), len(str(truth)))
    pairs = zip(str(predicted).zfill(width), str(truth).zfill(width), strict=True)
    return sum(x == y for x, y in pairs) / width


def answer_nats(
    model: nn.Module, a: torch.Tensor, b: torch.Tensor, scheme: Scheme, device: torch.device
) -> torch.Tensor:
    """Per problem, minus the log-probability of the correct sum followed by `<end>`, teacher-forced."""
    sequences = lay_out(a, b, scheme)
    targets = answer_targets(sequences, scheme)
    model.eval()
    with torch.no_grad():
        return answer_losses(model, sequences.to(device), targets.to(device)).sum(dim=1).cpu()


def score(
    model: nn.Module, buckets: Buckets, scheme: Scheme, context_length: int, device: torch.device
) -> dict:
    """Per group of problems: count, greedy exact match, mean answer nats and mean digit share.

    Groups: `all`, each operand-length bucket, and both values of each condition of `conditions`.
    """
    totals: dict[str, list[float]] = defaultdict(lambda: [0, 0, 0.0, 0.0])
    malformed = 0
    for name, (a, b) in buckets.items():
        sums = greedy_sums(model, a, b, scheme, context_length, device)
        nats = answer_nats(model, a, b, scheme, device).tolist()
        for x, y, predicted, loss in zip(a.tolist(), b.tolist(), sums, nats, strict=True):
            for group in (ALL, name, *conditions(x, y)):
                totals[group][0] += 1
                totals[group][1] += predicted == x + y
                totals[group][2] += loss
                totals[group][3] += digit_share(predicted, x + y)
            malformed += predicted is None
    groups = {
        group: {"problems": n, "accuracy": hit / n, "answer_nats": nats / n, "digit_share": share / n}
        for group, (n, hit, nats, share) in sorted(totals.items())
    }
    return {"groups": groups, "malformed_share": malformed / totals[ALL][0]}
