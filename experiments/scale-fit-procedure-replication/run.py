"""Refit the Chinchilla law on the points reconstructed by Besiroglu et al., under three procedures.

Trains nothing. The points are fetched from the replication repository at a pinned commit and checksum; run
count, the five dropped points and D = FLOP / (6 N) follow sections 2 and 3 of arXiv 2404.10102 and cells 3
and 15 of its `data_analysis.ipynb`. Self-checks run first and any failure stops the script.
"""

import csv
import dataclasses
import inspect
import itertools
import json
import sys
import time
from pathlib import Path

import fit
import numpy as np
import scipy
from scipy import optimize, special
from scipy.optimize import _lbfgsb_py

from llmlab.config import DataConfig
from llmlab.data.text import fetch

VAL_FRACTION_UNUSED_BY_A_TABLE = 0.0
HUBER_PARITY_SAMPLES = 1000
GRADIENT_CHECK_STEP = 1e-6
GRADIENT_CHECK_OFFSETS = (
    (0.0, 0.0, 0.0, 0.0, 0.0),
    (0.3, -0.2, 0.05, 0.02, -0.01),
    (-1.0, 1.0, -0.2, 0.1, 0.1),
)
SYNTHETIC_PERTURBATION = 0.004
OPTIMUM_BRACKET_LOG_N = (np.log(1e3), np.log(1e16))
LBFGSB_STATUS_NAMES = ("converged", "iteration_or_evaluation_bound", "abnormal_line_search")


def theta_of(law: dict) -> np.ndarray:
    assert set(law) == {"E", "A", "B", "alpha", "beta"}, (
        f"a law names E, A, B, alpha, beta, got {sorted(law)}"
    )
    return np.array([np.log(law["A"]), np.log(law["B"]), np.log(law["E"]), law["alpha"], law["beta"]])


def law_of(theta: np.ndarray) -> dict:
    a, b, e, alpha, beta = (float(value) for value in theta)
    return {
        "A": float(np.exp(a)),
        "B": float(np.exp(b)),
        "E": float(np.exp(e)),
        "alpha": alpha,
        "beta": beta,
        "a": float(fit.compute_optimal_exponent(alpha, beta)),
    }


def exponents_of(fits: list[dict]) -> np.ndarray:
    thetas = np.array([one["theta"] for one in fits])
    return fit.compute_optimal_exponent(thetas[:, 3], thetas[:, 4])


def load_runs(path: Path, columns: dict, rows_expected: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with path.open(newline="") as handle:
        rows = list(itertools.islice(csv.DictReader(handle), rows_expected + 1))
    assert len(rows) == rows_expected, f"the table holds {len(rows)} or more rows, {rows_expected} expected"
    n, flops, loss = (
        np.array([float(row[columns[name]]) for row in rows]) for name in ("parameters", "flops", "loss")
    )
    assert np.all(np.isfinite(n)) and np.all(np.isfinite(flops)) and np.all(np.isfinite(loss)), "a blank cell"
    return n, flops / (fit.FLOPS_PER_PARAMETER_TOKEN * n), loss


def kept_after_dropping_highest_losses(loss: np.ndarray, dropped: int, kept_expected: int) -> np.ndarray:
    threshold = np.sort(loss)[-dropped]
    kept = loss < threshold
    assert int(kept.sum()) == kept_expected, f"{int(kept.sum())} runs kept, {kept_expected} expected"
    return kept


def synthetic_points(synthetic: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    theta = theta_of(synthetic["theta"])
    n, d = (
        np.array(column, dtype=np.float64)
        for column in zip(*itertools.product(synthetic["sizes"], synthetic["tokens"]), strict=True)
    )
    return theta, n, d, fit.direct_law(theta, n, d)


def check_huber(delta: float) -> str:
    inside, outside = 0.5 * delta, 10.0 * delta
    values = fit.huber(np.array([inside, -outside, delta]), delta)
    expected = np.array([0.125 * delta**2, 9.5 * delta**2, 0.5 * delta**2])
    assert np.allclose(values, expected, rtol=1e-12, atol=0.0), (
        "Huber differs from its two closed-form branches"
    )
    residuals = np.random.default_rng(0).normal(0.0, 3.0 * delta, HUBER_PARITY_SAMPLES)
    assert np.allclose(fit.huber(residuals, delta), special.huber(delta, residuals), rtol=1e-12, atol=0.0), (
        "Huber differs from scipy.special.huber"
    )
    return "huber_matches_its_closed_form_and_scipy_special_huber"


def check_parametrisation(synthetic: dict) -> str:
    theta, n, d, loss = synthetic_points(synthetic)
    law = synthetic["theta"]
    by_hand = law["E"] + law["A"] / n ** law["alpha"] + law["B"] / d ** law["beta"]
    assert np.allclose(loss, by_hand, rtol=1e-12, atol=0.0), (
        "direct_law differs from E + A/N^alpha + B/D^beta"
    )
    predicted = np.exp(fit.log_prediction(theta, np.log(n), np.log(d)))
    assert np.allclose(predicted, by_hand, rtol=1e-12, atol=0.0), "exp(LSE) differs from the direct formula"
    return "log_sum_exp_parametrisation_equals_the_direct_formula"


def check_gradient(synthetic: dict, delta: float) -> str:
    theta, n, d, loss = synthetic_points(synthetic)
    wobble = np.exp(SYNTHETIC_PERTURBATION * np.cos(np.arange(n.size)))
    points = fit.points_from(n, d, loss * wobble)
    residual = fit.log_prediction(theta, points.log_n, points.log_d) - points.log_loss
    assert (np.abs(residual) < delta).any() and (np.abs(residual) > delta).any(), (
        "the gradient check must exercise both Huber branches"
    )
    for scale, offset in itertools.product((1.0, 1.0 / n.size), GRADIENT_CHECK_OFFSETS):
        at = theta + np.array(offset)
        _, gradient = fit.objective(at, points, delta, scale)
        numeric = np.array(
            [
                (
                    fit.objective(at + step, points, delta, scale)[0]
                    - fit.objective(at - step, points, delta, scale)[0]
                )
                / (2.0 * GRADIENT_CHECK_STEP)
                for step in GRADIENT_CHECK_STEP * np.eye(len(fit.PARAMETERS))
            ]
        )
        worst = np.max(np.abs(numeric - gradient)) / np.max(np.abs(gradient))
        assert worst <= synthetic["gradient_relative_tolerance"], (
            f"hand-written gradient is {worst:.2e} away from central differences at offset {offset}"
        )
    total, total_gradient = fit.objective(theta, points, delta, fit.reduction_scale("sum", n.size))
    mean, mean_gradient = fit.objective(theta, points, delta, fit.reduction_scale("mean", n.size))
    assert np.isclose(total, n.size * mean, rtol=1e-12) and np.allclose(
        total_gradient, n.size * mean_gradient
    ), "the mean objective must be the summed objective divided by the number of runs"
    return "gradient_matches_central_differences_and_mean_is_sum_over_runs"


def check_recovery(synthetic: dict, delta: float, stopping: fit.Stopping, gradient_max: float) -> str:
    _, n, d, loss = synthetic_points(synthetic)
    points = fit.points_from(n, d, loss)
    fits = fit.fit_all(fit.initialisation_grid(synthetic["grid"]), points, delta, 1.0, stopping)
    best = law_of(fit.best_of(fits, fit.accepted_by_gradient(fits, gradient_max))["theta"])
    truth = synthetic["theta"]
    for name in ("alpha", "beta"):
        assert abs(best[name] - truth[name]) <= synthetic["exponent_tolerance"], (
            f"noiseless recovery: {name} = {best[name]!r}, truth {truth[name]}"
        )
    assert abs(best["E"] / truth["E"] - 1.0) <= synthetic["floor_relative_tolerance"], (
        f"noiseless recovery: E = {best['E']!r}, truth {truth['E']}"
    )
    return "noiseless_synthetic_points_give_back_alpha_beta_and_E"


def check_exponent_formula(synthetic: dict) -> str:
    theta = theta_of(synthetic["theta"])
    budgets = synthetic["budgets"]
    optima = [fit.numerical_optimal_size(theta, budget, *OPTIMUM_BRACKET_LOG_N) for budget in budgets]
    tolerance = synthetic["optimum_relative_tolerance"]
    for budget, optimum in zip(budgets, optima, strict=True):
        closed = fit.closed_form_optimal_size(theta, budget)
        assert abs(optimum / closed - 1.0) <= tolerance, (
            f"N_opt at C={budget:.0e}: {optimum!r} against {closed!r}"
        )
    slope = np.log(optima[-1] / optima[0]) / np.log(budgets[-1] / budgets[0])
    exponent = fit.compute_optimal_exponent(synthetic["theta"]["alpha"], synthetic["theta"]["beta"])
    assert abs(slope - exponent) <= tolerance, (
        f"numerical slope {slope!r} against beta/(alpha+beta) {exponent!r}"
    )
    return "beta_over_alpha_plus_beta_is_the_slope_of_the_numerical_optimum_under_C_equals_6ND"


def check_bootstrap(runs: int, resamples: int, seed: int) -> str:
    first, again = (fit.bootstrap_indices(runs, resamples, seed) for _ in range(2))
    assert np.array_equal(first, again), "the same seed must give the same resamples"
    assert not np.array_equal(first, fit.bootstrap_indices(runs, resamples, seed + 1)), "seed is ignored"
    assert first.shape == (resamples, runs) and first.min() >= 0 and first.max() < runs, "index out of range"
    try:
        fit.bootstrap_indices(runs, fit.BOOTSTRAP_RESAMPLES_MAX + 1, seed)
    except AssertionError:
        return "bootstrap_is_seeded_and_refuses_more_resamples_than_its_bound"
    raise AssertionError("a bootstrap above its bound was accepted")


def check_default_stopping(procedures: dict) -> str:
    signature = inspect.signature(_lbfgsb_py._minimize_lbfgsb).parameters
    installed = {field.name: signature[field.name].default for field in dataclasses.fields(fit.Stopping)}
    declared = [spec["stopping"] for spec in procedures.values() if spec["acceptance"] == "optimizer_success"]
    assert declared, "no procedure is declared at the optimiser's default stopping rule"
    for stopping in declared:
        assert stopping == installed, f"config says default stopping is {stopping}, scipy has {installed}"
    return "default_stopping_in_config_equals_the_installed_scipy_lbfgsb_defaults"


def check_notebook_parity(points: fit.Points, reference: dict, delta: float) -> str:
    value, _ = fit.objective(np.array(reference["theta"]), points, delta, 1.0)
    assert abs(value - reference["summed_huber"]) <= reference["absolute_tolerance"], (
        f"summed Huber at the notebook's optimum is {value!r}, "
        f"the notebook printed {reference['summed_huber']!r}"
    )
    return "summed_huber_at_the_replication_notebook_optimum_matches_its_printed_value"


def grid_summary(fits: list[dict], accepted: np.ndarray, best: dict, near_best_relative: float) -> dict:
    iterations = np.array([one["iterations"] for one in fits])
    statuses = np.bincount([one["status"] for one in fits], minlength=len(LBFGSB_STATUS_NAMES))
    assert statuses.size == len(LBFGSB_STATUS_NAMES), f"unknown L-BFGS-B status among {statuses}"
    summed = np.array([one["summed_huber"] for one in fits])
    near = accepted & (summed <= best["summed_huber"] * (1.0 + near_best_relative))
    return {
        "starts": len(fits),
        "accepted": int(accepted.sum()),
        "status_counts": dict(zip(LBFGSB_STATUS_NAMES, (int(count) for count in statuses), strict=True)),
        "iterations_median": float(np.median(iterations)),
        "iterations_max": int(iterations.max()),
        "starts_near_best": int(near.sum()),
        "a_range_among_starts_near_best": float(np.ptp(exponents_of(fits)[near])),
    }


def bootstrap_summary(
    fits: list[dict], accepted: np.ndarray, start_a: float, percentiles: list[float]
) -> dict:
    exponents = exponents_of(fits)
    thetas = np.array([one["theta"] for one in fits])
    iterations = np.array([one["iterations"] for one in fits])
    low, high = np.percentile(exponents, percentiles)
    half = exponents.size // 2
    half_widths = [
        float(np.subtract(*np.percentile(part, percentiles[::-1]))) for part in np.split(exponents, [half])
    ]
    return {
        "resamples": int(exponents.size),
        "unaccepted": int((~accepted).sum()),
        "a_mean": float(exponents.mean()),
        "a_median": float(np.median(exponents)),
        "a_standard_deviation": float(exponents.std(ddof=1)),
        "a_interval": [float(low), float(high)],
        "a_interval_width": float(high - low),
        "a_interval_width_of_each_half": half_widths,
        "alpha_standard_deviation": float(thetas[:, 3].std(ddof=1)),
        "beta_standard_deviation": float(thetas[:, 4].std(ddof=1)),
        "median_distance_of_a_from_its_start": float(np.median(np.abs(exponents - start_a))),
        "iterations_median": float(np.median(iterations)),
        "iterations_max": int(iterations.max()),
    }


def accepted_fits(fits: list[dict], acceptance: str, gradient_max: float) -> np.ndarray:
    rules = {
        "optimizer_success": lambda: fit.accepted_by_optimizer(fits),
        "gradient": lambda: fit.accepted_by_gradient(fits, gradient_max),
    }
    assert acceptance in rules, f"acceptance {acceptance!r} is not one of {sorted(rules)}"
    return rules[acceptance]()


def point_summary(best: dict) -> dict:
    return law_of(best["theta"]) | {
        "summed_huber": best["summed_huber"],
        "summed_gradient_max": best["summed_gradient_max"],
        "iterations": best["iterations"],
        "status": LBFGSB_STATUS_NAMES[best["status"]],
    }


def reference_point(law: dict, points: fit.Points, delta: float) -> dict:
    theta = theta_of(law)
    return {
        "a": float(fit.compute_optimal_exponent(law["alpha"], law["beta"])),
        "summed_huber": fit.objective(theta, points, delta, 1.0)[0],
    }


def bfgs_cross_check(best: dict, points: fit.Points, delta: float, gtol: float, maxiter: int) -> dict:
    result = optimize.minimize(
        fit.objective,
        best["theta"],
        args=(points, delta, 1.0),
        jac=True,
        method="BFGS",
        options={"gtol": gtol, "maxiter": maxiter},
    )
    return {
        "iterations": int(result.nit),
        "relative_decrease_of_summed_huber": float(
            (best["summed_huber"] - result.fun) / best["summed_huber"]
        ),
        "a_change": float(law_of(result.x)["a"] - law_of(best["theta"])["a"]),
    }


def main(input_path: str, output_path: str) -> int:
    request = json.loads(Path(input_path).read_text())
    params, seed = request["params"], request["seed"]
    delta = params["huber_delta"]
    gradient_max = params["converged_gradient_max"]
    procedures = params["procedures"]
    converged = fit.Stopping(**procedures["sum_converged"]["stopping"])
    clock = time.perf_counter()

    checks = [
        check_huber(delta),
        check_parametrisation(params["synthetic"]),
        check_gradient(params["synthetic"], delta),
        check_recovery(params["synthetic"], delta, converged, gradient_max),
        check_exponent_formula(params["synthetic"]),
        check_bootstrap(params["rows_fitted_expected"], params["bootstrap_resamples"], seed),
        check_default_stopping(procedures),
    ]

    table = fetch(DataConfig(val_fraction=VAL_FRACTION_UNUSED_BY_A_TABLE, **params["data"]))
    n, d, loss = load_runs(table, params["columns"], params["rows_expected"])
    kept = kept_after_dropping_highest_losses(
        loss, params["outliers_dropped"], params["rows_fitted_expected"]
    )
    points = fit.points_from(n[kept], d[kept], loss[kept])
    checks.append(check_notebook_parity(points, params["notebook_reference"], delta))
    ratio = d / n
    seconds = {"self_checks_and_data": time.perf_counter() - clock}

    starts = fit.initialisation_grid(params["grid"])
    indices = fit.bootstrap_indices(int(kept.sum()), params["bootstrap_resamples"], seed)
    results, bests = {}, {}
    for name, spec in procedures.items():
        clock = time.perf_counter()
        stopping = fit.Stopping(**spec["stopping"])
        scale = fit.reduction_scale(spec["reduction"], int(kept.sum()))
        fits = fit.fit_all(starts, points, delta, scale, stopping)
        accepted = accepted_fits(fits, spec["acceptance"], gradient_max)
        best = bests[name] = fit.best_of(fits, accepted)
        continued = fit.fit_once(best["theta"], points, delta, 1.0, converged)
        results[name] = {
            "reduction": spec["reduction"],
            "acceptance": spec["acceptance"],
            "stopping": spec["stopping"],
            "point": point_summary(best),
            "grid": grid_summary(fits, accepted, best, params["near_best_relative_objective"]),
            "point_continued_with_the_converged_stopping": point_summary(continued),
        }
        seconds[f"{name}_grid"] = time.perf_counter() - clock
        if not spec["bootstrap"]:
            continue
        clock = time.perf_counter()
        resampled = fit.bootstrap_fits(best["theta"], points, indices, delta, scale, stopping)
        resampled_accepted = accepted_fits(resampled, spec["acceptance"], gradient_max)
        unaccepted = float((~resampled_accepted).mean())
        if unaccepted > params["bootstrap_unaccepted_fraction_max"]:
            raise RuntimeError(
                f"{name}: {unaccepted:.1%} of the bootstrap fits were not accepted, above the bound "
                f"{params['bootstrap_unaccepted_fraction_max']:.1%}; no interval is reported"
            )
        results[name]["bootstrap"] = bootstrap_summary(
            resampled, resampled_accepted, results[name]["point"]["a"], params["interval_percentiles"]
        )
        seconds[f"{name}_bootstrap"] = time.perf_counter() - clock

    attributed, reference = results["mean_default"], results["sum_converged"]
    published = params["published"]
    report = {
        "self_checks": checks,
        "scipy_version": scipy.__version__,
        "data": {
            "rows": int(n.size),
            "rows_fitted": int(kept.sum()),
            "dropped": int((~kept).sum()),
            "dropped_are_the_lowest_tokens_per_parameter": bool(ratio[~kept].max() < ratio[kept].min()),
            "dropped_tokens_per_parameter_max": float(ratio[~kept].max()),
            "kept_tokens_per_parameter_min": float(ratio[kept].min()),
            "sha256": params["data"]["sha256"],
        },
        "bounds": {
            "initialisations": int(starts.shape[0]),
            "initialisations_max": fit.INITIALISATIONS_MAX,
            "bootstrap_resamples": params["bootstrap_resamples"],
            "bootstrap_resamples_max": fit.BOOTSTRAP_RESAMPLES_MAX,
            "bootstrap_seed": seed,
        },
        "procedures": results,
        "comparison": {
            "a_shift_between_procedures": abs(reference["point"]["a"] - attributed["point"]["a"]),
            "interval_width_ratio": reference["bootstrap"]["a_interval_width"]
            / attributed["bootstrap"]["a_interval_width"],
            "relative_excess_summed_huber_of_mean_default": attributed["point"]["summed_huber"]
            / reference["point"]["summed_huber"]
            - 1.0,
        },
        "bfgs_cross_check_of_sum_converged": bfgs_cross_check(
            bests["sum_converged"],
            points,
            delta,
            params["bfgs_cross_check_gtol"],
            params["bfgs_cross_check_maxiter"],
        ),
        "published": published,
        "summed_huber_at_published_parameters": {
            "hoffmann_equation_4": reference_point(published["hoffmann_theta"], points, delta),
            "replication_equation_3": reference_point(published["replication_theta"], points, delta),
        },
        "seconds": seconds,
    }
    Path(output_path).write_text(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
