"""Print one verdict line per hypothesis of the README, then the diagnostics the verdicts rest on."""

import json
import sys
from pathlib import Path

H1_A_RANGE = (0.505, 0.520)
H2_WIDTH_RANGE = (0.040, 0.065)
H3_SHIFT_MIN = 0.03
H4_WIDTH_RATIO_MIN = 10.0
H5_SUM_DEFAULT_DISTANCE_MAX = 0.005
REFERENCE_AGREEMENT_MAX = 1e-4


def verdict(held: bool) -> str:
    return "held" if held else "FAILED"


def interval(bounds: list[float]) -> str:
    return f"[{bounds[0]:.4f}, {bounds[1]:.4f}]"


def main() -> int:
    metrics = json.loads((Path(__file__).parent / "results.json").read_text())["runs"][0]["metrics"]
    procedures, published = metrics["procedures"], metrics["published"]
    mean_default, sum_default, sum_converged = (
        procedures[name] for name in ("mean_default", "sum_default", "sum_converged")
    )
    a_mean, a_sum, a_converged = (one["point"]["a"] for one in (mean_default, sum_default, sum_converged))
    width_mean, width_converged = (
        one["bootstrap"]["a_interval_width"] for one in (mean_default, sum_converged)
    )
    comparison = metrics["comparison"]
    shift, ratio = comparison["a_shift_between_procedures"], comparison["interval_width_ratio"]
    excess = comparison["relative_excess_summed_huber_of_mean_default"]
    boot_mean, boot_converged = mean_default["bootstrap"], sum_converged["bootstrap"]

    print("self checks passed:", ", ".join(metrics["self_checks"]))
    data, bounds = metrics["data"], metrics["bounds"]
    print(
        f"data: {data['rows']} rows, {data['rows_fitted']} fitted; {bounds['initialisations']} starts per "
        f"procedure, {bounds['bootstrap_resamples']} resamples, seed {bounds['bootstrap_seed']}, "
        f"scipy {metrics['scipy_version']}, {metrics['wall_seconds']:.0f} s"
    )
    print(
        f"H1 {verdict(H1_A_RANGE[0] <= a_converged <= H1_A_RANGE[1])}: sum_converged a = {a_converged:.4f}, "
        f"threshold {H1_A_RANGE}, published {published['replication_a']}"
    )
    print(
        f"H2 {verdict(H2_WIDTH_RANGE[0] <= width_converged <= H2_WIDTH_RANGE[1])}: sum_converged 80 % "
        f"interval {interval(boot_converged['a_interval'])} width {width_converged:.4f}, "
        f"threshold {H2_WIDTH_RANGE}, published about {published['replication_a_interval_width']}; "
        f"standard deviation {boot_converged['a_standard_deviation']:.4f}, published "
        f"{published['replication_a_standard_error']}"
    )
    print(
        f"H3 {verdict(shift >= H3_SHIFT_MIN)}: mean_default a = {a_mean:.4f}, "
        f"shift {shift:.4f}, threshold >= {H3_SHIFT_MIN}; "
        f"Hoffmann published {published['hoffmann_a']} on other points"
    )
    print(
        f"H4 {verdict(ratio >= H4_WIDTH_RATIO_MIN)}: mean_default 80 % interval "
        f"{interval(boot_mean['a_interval'])} width {width_mean:.6f}, ratio "
        f"{ratio:.1f}, threshold >= {H4_WIDTH_RATIO_MIN}; Hoffmann published "
        f"{published['hoffmann_a_interval']}"
    )
    print(
        f"H5 {verdict(abs(a_sum - a_converged) <= H5_SUM_DEFAULT_DISTANCE_MAX)}: sum_default "
        f"a = {a_sum:.4f}, {abs(a_sum - a_converged):.5f} from sum_converged, "
        f"threshold <= {H5_SUM_DEFAULT_DISTANCE_MAX}"
    )

    for name, one in procedures.items():
        point, grid, continued = one["point"], one["grid"], one["point_continued_with_the_converged_stopping"]
        print(
            f"{name}: E={point['E']:.4f} A={point['A']:.2f} B={point['B']:.2f} alpha={point['alpha']:.4f} "
            f"beta={point['beta']:.4f} a={point['a']:.4f} summed Huber {point['summed_huber']:.10f} "
            f"gradient {point['summed_gradient_max']:.1e} after {point['iterations']} iterations"
        )
        print(
            f"  grid: {grid['accepted']} of {grid['starts']} accepted, statuses {grid['status_counts']}, "
            f"iterations median {grid['iterations_median']:.0f} max {grid['iterations_max']}, "
            f"{grid['starts_near_best']} starts near the best with a spread over "
            f"{grid['a_range_among_starts_near_best']:.1e}"
        )
        print(
            f"  continued with the converged stopping: a={continued['a']:.4f} summed Huber "
            f"{continued['summed_huber']:.10f} after {continued['iterations']} more iterations"
        )
        if "bootstrap" in one:
            boot = one["bootstrap"]
            print(
                f"  bootstrap: {boot['unaccepted']} of {boot['resamples']} unaccepted, iterations median "
                f"{boot['iterations_median']:.0f} max {boot['iterations_max']}, a moved by "
                f"{boot['median_distance_of_a_from_its_start']:.5f} (median), widths of the two halves "
                f"{[round(width, 5) for width in boot['a_interval_width_of_each_half']]}"
            )
    cross = metrics["bfgs_cross_check_of_sum_converged"]
    agreed = abs(cross["a_change"]) <= REFERENCE_AGREEMENT_MAX
    print(
        f"BFGS from the sum_converged point: summed Huber lower by "
        f"{cross['relative_decrease_of_summed_huber']:.1e} (relative), a changed by "
        f"{cross['a_change']:.1e} after {cross['iterations']} iterations: "
        f"{'converged' if agreed else 'NOT CONVERGED, H1 and H2 are undecided'}"
    )
    print(f"excess summed Huber of mean_default over sum_converged: {excess:.2%}")
    for name, one in metrics["summed_huber_at_published_parameters"].items():
        print(f"published {name}: a={one['a']:.4f}, summed Huber on these points {one['summed_huber']:.10f}")
    print("seconds:", {name: round(value, 1) for name, value in metrics["seconds"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
