"""Share of the clean-against-noisy loss gap that an arm recovers, with its standard error and a verdict.

With arm means `n` (noisy pool), `c` (clean pool) and `a`, the recovered share is `r = (n - a) / (n - c)`.
The arms are independent runs, so the first-order standard error of `r` is
`sqrt(se_a^2 + r^2 se_c^2 + (1 - r)^2 se_n^2) / |n - c|`. The standard error of an arm mean is its seed
standard deviation, or the lab's recorded seed standard deviation when that is larger, over the square root
of the number of seeds. No share is computed when the gap is below `gap_min_nats`.
"""

import math
import statistics

HELD, FAILED, UNDECIDED = "held", "failed", "undecided"
UNDECIDED_GAP = "undecided: gap below the pre-registered minimum"
REFERENCE_ARMS = ("clean", "noisy")


def mean_and_standard_error(losses: list[float], seed_stdev_floor: float) -> tuple[float, float]:
    assert len(losses) >= 2, "a seed spread needs at least two runs"
    spread = max(statistics.stdev(losses), seed_stdev_floor)
    return statistics.fmean(losses), spread / math.sqrt(len(losses))


def recovered_share(
    noisy: tuple[float, float], clean: tuple[float, float], arm: tuple[float, float]
) -> tuple[float, float]:
    gap = noisy[0] - clean[0]
    assert gap != 0.0, "a share of a zero gap is undefined"
    share = (noisy[0] - arm[0]) / gap
    variance = arm[1] ** 2 + (share * clean[1]) ** 2 + ((1.0 - share) * noisy[1]) ** 2
    return share, math.sqrt(variance) / abs(gap)


def verdict_at_least(share: float, error: float, threshold: float, standard_errors: float) -> str:
    if share - standard_errors * error >= threshold:
        return HELD
    return FAILED if share + standard_errors * error < threshold else UNDECIDED


def verdict_at_most(share: float, error: float, threshold: float, standard_errors: float) -> str:
    if share + standard_errors * error <= threshold:
        return HELD
    return FAILED if share - standard_errors * error > threshold else UNDECIDED


def summarise(losses: dict[str, list[float]], params: dict) -> dict:
    """Arm means, the gap and, when the gap reaches its minimum, the recovered share of every other arm."""
    arms = {arm: mean_and_standard_error(values, params["seed_stdev_nats"]) for arm, values in losses.items()}
    gap = arms["noisy"][0] - arms["clean"][0]
    resolved = gap >= params["gap_min_nats"]
    shares = {}
    for arm in (name for name in arms if name not in REFERENCE_ARMS):
        if not resolved:
            shares[arm] = {"share": None, "standard_error": None, "verdict": UNDECIDED_GAP}
            continue
        share, error = recovered_share(arms["noisy"], arms["clean"], arms[arm])
        if arm == "random":
            verdict = verdict_at_most(share, error, params["random_recovered_max"], params["standard_errors"])
        else:
            verdict = verdict_at_least(share, error, params["recovered_min"], params["standard_errors"])
        shares[arm] = {"share": share, "standard_error": error, "verdict": verdict}
    return {
        "arm_mean_nats": {arm: mean for arm, (mean, _) in arms.items()},
        "arm_standard_error_nats": {arm: error for arm, (_, error) in arms.items()},
        "gap_nats": gap,
        "gap_standard_error_nats": math.hypot(arms["noisy"][1], arms["clean"][1]),
        "gap_resolved": resolved,
        "recovered": shares,
    }


def verify(params: dict) -> list[str]:
    """Check the share, its standard error, the verdicts and the minimum gap on hand-computed numbers."""
    mean, error = mean_and_standard_error([1.0, 2.0, 3.0], 0.0)
    assert (mean, error) == (2.0, 1.0 / math.sqrt(3.0)), "stdev of 1, 2, 3 is 1; its mean has error 1/sqrt(3)"
    assert mean_and_standard_error([1.0, 1.0, 1.0], 0.3)[1] == 0.3 / math.sqrt(3.0), "the floor replaces 0"
    share, error = recovered_share((2.0, 0.01), (1.0, 0.02), (1.25, 0.03))
    assert share == 0.75, "(2 - 1.25) / (2 - 1) = 0.75"
    assert math.isclose(error, math.sqrt(0.0009 + 0.000225 + 0.00000625)), (
        "sqrt(0.03^2 + (0.75 * 0.02)^2 + (0.25 * 0.01)^2) / 1 = sqrt(0.00113125)"
    )
    assert math.isclose(error, 0.0336341, abs_tol=1e-6), "sqrt(0.00113125) = 0.0336341"
    assert verdict_at_least(1.0, 0.09, 0.8, 2.0) == HELD and verdict_at_least(0.5, 0.1, 0.8, 2.0) == FAILED
    assert (
        verdict_at_least(0.9, 0.1, 0.8, 2.0) == UNDECIDED
        and verdict_at_least(0.7, 0.1, 0.8, 2.0) == UNDECIDED
    )
    assert verdict_at_most(0.0, 0.1, 0.2, 2.0) == HELD and verdict_at_most(0.5, 0.1, 0.2, 2.0) == FAILED
    assert verdict_at_most(0.1, 0.1, 0.2, 2.0) == UNDECIDED, (
        "a share within 2 errors of its bound is undecided"
    )
    floor = (params["seed_stdev_nats"] / math.sqrt(3.0),) * 2
    at_minimum = recovered_share((1.0 + params["gap_min_nats"], floor[0]), (1.0, floor[0]), (1.0, floor[0]))
    assert at_minimum[1] <= 0.1 + 1e-3, (
        "at the minimum gap and the recorded seed spread, a fully recovered share must have an error of 0.10"
    )
    flat = {"clean": [1.0, 1.0, 1.0], "noisy": [1.0, 1.01, 1.02], "random": [1.0, 1.0, 1.0]}
    assert summarise(flat, params)["recovered"]["random"]["verdict"] == UNDECIDED_GAP, (
        "a gap below the minimum must leave every share undecided"
    )
    wide = {
        "clean": [1.0, 1.0, 1.0],
        "noisy": [2.0, 2.0, 2.0],
        "random": [2.0, 2.0, 2.0],
        "kept": [1.0, 1.0, 1.0],
    }
    decided = summarise(wide, params)["recovered"]
    assert (decided["random"]["share"], decided["kept"]["share"]) == (0.0, 1.0), "shares at both ends"
    assert (decided["random"]["verdict"], decided["kept"]["verdict"]) == (HELD, HELD), "both bounds hold"
    return [
        "recovery: share and standard error match a hand-computed case",
        "recovery: verdicts are held, failed or undecided at 2 standard errors",
        "recovery: at the minimum gap a share has a standard error of 0.10; below it shares are undecided",
    ]
