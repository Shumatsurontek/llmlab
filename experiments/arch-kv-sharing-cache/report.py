"""Print every arm, then one line per hypothesis and per backlog statement with its measured number.

Usage: report.py [results.json]. Without an argument it reads the results file next to it.
"""

import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

NATS_TO_BITS = 1.0 / math.log(2.0)
THREE_SEED_THRESHOLD_NATS = 0.023
SEED_STDEV_BEHIND_THE_THRESHOLD_NATS = 0.0140
BACKLOG_THRESHOLD_NATS = 0.01 / NATS_TO_BITS
SEEDS_PER_ARM = 3
REFERENCE, GROUPED, SINGLE, LATENT = "mha8", "gqa2", "mqa", "mla"
EXPECTED_CACHE_ELEMENTS = {REFERENCE: 256, GROUPED: 64, SINGLE: 32, LATENT: 72}
LATENCY_BAND = 0.25
HERE = Path(__file__).parent


def both_units(nats: float) -> str:
    return f"{nats:+.4f} nats ({nats * NATS_TO_BITS:+.4f} bits/byte)"


def verdict(held: bool) -> str:
    return "held" if held else "FAILED"


def single_value(runs: list[dict], key: str) -> int:
    values = {run[key] for run in runs}
    assert len(values) == 1, f"{key} differs between seeds of one arm: {sorted(values)}"
    return values.pop()


def print_arms(arms: dict[str, list[dict]]) -> None:
    for arm, runs in arms.items():
        losses = [run["val_loss_nats"] for run in runs]
        mean, spread = statistics.fmean(losses), statistics.stdev(losses)
        rate = statistics.fmean(run["steady_tokens_per_second"] for run in runs)
        latency = min(run["decode_seconds_per_byte"] for run in runs)
        gap = max(run["decode_max_logit_gap"] for run in runs)
        print(f"{arm}: seeds {', '.join(str(run['seed']) for run in runs)}")
        print(f"  loss per seed (nats): {', '.join(f'{loss:.4f}' for loss in losses)}")
        print(f"  mean {mean:.4f} nats, stdev {spread:.4f}", end="; ")
        print(f"mean {mean * NATS_TO_BITS:.4f} bits/byte, stdev {spread * NATS_TO_BITS:.4f}")
        print(f"  parameters {single_value(runs, 'parameters'):,}", end="; ")
        print(
            f"cache elements per token per layer {single_value(runs, 'cache_elements_per_token_per_layer')}"
        )
        print(f"  steady training {rate:,.0f} bytes/s", end="; ")
        print(f"cached decode on CPU {latency * 1e6:.0f} us/byte (fastest pass), logit gap {gap:.1e}")


def resolution(arms: dict[str, list[dict]]) -> float:
    """The larger of the lab's threshold and two standard errors from this run's own pooled seed spread."""
    variances = [statistics.variance([run["val_loss_nats"] for run in runs]) for runs in arms.values()]
    pooled = math.sqrt(statistics.fmean(variances))
    own = 2.0 * pooled * math.sqrt(2.0 / SEEDS_PER_ARM)
    print(f"pooled seed stdev {pooled:.4f} nats over {len(arms)} arms", end=" ")
    print(
        f"(the 0.023 threshold assumes {SEED_STDEV_BEHIND_THE_THRESHOLD_NATS}); two standard errors {own:.4f}"
    )
    return max(THREE_SEED_THRESHOLD_NATS, own)


def print_loss_hypotheses(means: dict[str, float], threshold: float) -> None:
    grouped_gap = means[GROUPED] - means[REFERENCE]
    single_gap = means[SINGLE] - means[REFERENCE]
    single_over_grouped = means[SINGLE] - means[GROUPED]
    latent_over_grouped = means[LATENT] - means[GROUPED]
    print(f"threshold used below: {threshold:.4f} nats ({threshold * NATS_TO_BITS:.4f} bits/byte)")
    print(f"H1 |gqa2 - mha8| < threshold: {both_units(grouped_gap)}: {verdict(abs(grouped_gap) < threshold)}")
    print(f"H2 mqa - mha8 > threshold: {both_units(single_gap)}: {verdict(single_gap > threshold)}")
    print(f"H3 mqa - gqa2 > threshold: {both_units(single_over_grouped)}", end=": ")
    print(verdict(single_over_grouped > threshold))
    print(f"H4 mla - gqa2 < threshold: {both_units(latent_over_grouped)}", end=": ")
    print(verdict(latent_over_grouped < threshold))
    print(f"mla - mha8, no hypothesis: {both_units(means[LATENT] - means[REFERENCE])}")
    print(f"backlog statements, threshold {BACKLOG_THRESHOLD_NATS:.4f} nats (0.01 bits/byte):")
    within = "refuted" if abs(grouped_gap) > BACKLOG_THRESHOLD_NATS + threshold else "undecided"
    print(f"  gqa2 within 0.01 bits/byte of mha8: {within} (it cannot be confirmed at this resolution)")
    worse = "undecided"
    if single_over_grouped > BACKLOG_THRESHOLD_NATS + threshold:
        worse = "confirmed"
    if single_over_grouped < BACKLOG_THRESHOLD_NATS - threshold:
        worse = "refuted"
    print(f"  mqa worse than gqa2 by more than 0.01 bits/byte: {worse}")
    no_worse = "refuted" if latent_over_grouped > threshold else "not refuted"
    print(f"  mla no worse than gqa2: {no_worse}")


def print_cache_and_latency(arms: dict[str, list[dict]]) -> None:
    counted = {arm: single_value(runs, "cache_elements_per_token_per_layer") for arm, runs in arms.items()}
    print(f"H5 cache elements {counted}: {verdict(counted == EXPECTED_CACHE_ELEMENTS)}")
    latency = {arm: min(run["decode_seconds_per_byte"] for run in runs) for arm, runs in arms.items()}
    ratios = {arm: latency[arm] / latency[REFERENCE] for arm in arms}
    shared_inside = all(abs(ratios[arm] - 1.0) < LATENCY_BAND for arm in (GROUPED, SINGLE))
    print(
        f"H6 decode latency against mha8: {', '.join(f'{arm} x{ratios[arm]:.2f}' for arm in arms)}", end=": "
    )
    print(verdict(shared_inside and ratios[LATENT] > 1.0 + LATENCY_BAND))
    passes = [
        duration / latency[run["arm"]]
        for runs in arms.values()
        for run in runs
        for duration in run["decode_seconds_per_byte_passes"]
    ]
    print(f"  slowest timed pass of any arm: x{max(passes):.2f} its fastest; the band is {LATENCY_BAND:.0%}")


def main(results_path: Path) -> int:
    metrics = json.loads(results_path.read_text())["runs"][0]["metrics"]
    print("self checks passed:", ", ".join(metrics["self_checks"]))
    print("forward and backward pass on the training device before training:", end=" ")
    print(", ".join(metrics["device_preflight_passed"]))
    arms = defaultdict(list)
    for run in metrics["arm_runs"]:
        arms[run["arm"]].append(run)
    assert set(arms) == set(EXPECTED_CACHE_ELEMENTS), f"arms {sorted(arms)} are not the four of the README"
    for arm, runs in arms.items():
        assert len(runs) == SEEDS_PER_ARM, f"{arm}: {len(runs)} runs, the thresholds assume {SEEDS_PER_ARM}"
    print_arms(arms)
    threshold = resolution(arms)
    means = {arm: statistics.fmean(run["val_loss_nats"] for run in runs) for arm, runs in arms.items()}
    print_loss_hypotheses(means, threshold)
    print_cache_and_latency(arms)
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results.json"))
