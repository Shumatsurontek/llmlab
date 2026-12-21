"""Fit L(N, D) = E + A / N^alpha + B / D^beta by a Huber loss on log L, minimised with L-BFGS-B.

Sources, all from Besiroglu et al., "Chinchilla Scaling: A replication attempt" (arXiv 2404.10102):
- objective: equation 2 (section 3), Huber_delta(LSE(a - alpha log N, b - beta log D, e) - log L) summed over
  runs, with a = log A, b = log B, e = log E and LSE the log-sum-exp;
- Huber_delta itself is not written out in the paper; it is `custom_huber_loss` of `data_analysis.ipynb` in
  the replication repository, which is the definition of `scipy.special.huber`;
- compute-optimal exponent a = beta / (alpha + beta): equation 5 (section 3.2);
- N_opt(C) = G (C / 6)^a with G = (alpha A / (beta B))^(1 / (alpha + beta)): the axis survey, Foundations.

The gradient is written by hand and checked against finite differences by the caller's self-checks.
"""

import dataclasses
import itertools

import numpy as np
from scipy import optimize

PARAMETERS = ("a", "b", "e", "alpha", "beta")
INITIALISATIONS_MAX = 5000
BOOTSTRAP_RESAMPLES_MAX = 4000
FLOPS_PER_PARAMETER_TOKEN = 6.0
LBFGSB_STATUS_CONVERGED = 0
LBFGSB_STATUS_BOUND_REACHED = 1


@dataclasses.dataclass(frozen=True, kw_only=True)
class Points:
    log_n: np.ndarray
    log_d: np.ndarray
    log_loss: np.ndarray

    def __post_init__(self) -> None:
        assert self.log_n.shape == self.log_d.shape == self.log_loss.shape, "one row per run"
        assert self.log_n.ndim == 1 and self.log_n.size >= len(PARAMETERS), "fewer runs than parameters"
        for column in (self.log_n, self.log_d, self.log_loss):
            assert np.all(np.isfinite(column)), "sizes, tokens and losses must be positive and finite"

    def take(self, index: np.ndarray) -> "Points":
        return Points(log_n=self.log_n[index], log_d=self.log_d[index], log_loss=self.log_loss[index])


@dataclasses.dataclass(frozen=True, kw_only=True)
class Stopping:
    """The six L-BFGS-B options of `scipy.optimize.minimize`, all named at the call site."""

    ftol: float
    gtol: float
    maxiter: int
    maxfun: int
    maxcor: int
    maxls: int


def points_from(n: np.ndarray, d: np.ndarray, loss: np.ndarray) -> Points:
    assert np.all(n > 0) and np.all(d > 0) and np.all(loss > 0), "a log of a non-positive value"
    return Points(log_n=np.log(n), log_d=np.log(d), log_loss=np.log(loss))


def huber(residual: np.ndarray, delta: float) -> np.ndarray:
    magnitude = np.abs(residual)
    return np.where(magnitude <= delta, 0.5 * residual**2, delta * (magnitude - 0.5 * delta))


def log_prediction(theta: np.ndarray, log_n: np.ndarray, log_d: np.ndarray) -> np.ndarray:
    a, b, e, alpha, beta = theta
    return np.logaddexp(np.logaddexp(a - alpha * log_n, b - beta * log_d), e)


def direct_law(theta: np.ndarray, n: np.ndarray, d: np.ndarray) -> np.ndarray:
    a, b, e, alpha, beta = theta
    return np.exp(e) + np.exp(a) / n**alpha + np.exp(b) / d**beta


def objective(theta: np.ndarray, points: Points, delta: float, scale: float) -> tuple[float, np.ndarray]:
    """`scale` times the summed Huber loss, and its gradient in (a, b, e, alpha, beta)."""
    a, b, e, alpha, beta = theta
    size_term = a - alpha * points.log_n
    data_term = b - beta * points.log_d
    predicted = np.logaddexp(np.logaddexp(size_term, data_term), e)
    residual = predicted - points.log_loss
    slope = np.clip(residual, -delta, delta)
    size_share = slope * np.exp(size_term - predicted)
    data_share = slope * np.exp(data_term - predicted)
    floor_share = slope * np.exp(e - predicted)
    gradient = np.array(
        [
            size_share.sum(),
            data_share.sum(),
            floor_share.sum(),
            -(size_share * points.log_n).sum(),
            -(data_share * points.log_d).sum(),
        ]
    )
    return scale * float(huber(residual, delta).sum()), scale * gradient


def reduction_scale(reduction: str, runs: int) -> float:
    scales = {"sum": 1.0, "mean": 1.0 / runs}
    assert reduction in scales, f"reduction {reduction!r} is neither 'sum' nor 'mean'"
    return scales[reduction]


def fit_once(theta0: np.ndarray, points: Points, delta: float, scale: float, stopping: Stopping) -> dict:
    result = optimize.minimize(
        objective,
        np.asarray(theta0, dtype=np.float64),
        args=(points, delta, scale),
        jac=True,
        method="L-BFGS-B",
        options=dataclasses.asdict(stopping),
    )
    return {
        "theta": result.x,
        "objective": float(result.fun),
        "iterations": int(result.nit),
        "status": int(result.status),
        "success": bool(result.success),
        "summed_huber": float(result.fun) / scale,
        "summed_gradient_max": float(np.max(np.abs(result.jac))) / scale,
    }


def initialisation_grid(grid: dict[str, list[float]]) -> np.ndarray:
    assert set(grid) == set(PARAMETERS), f"the grid must list exactly {PARAMETERS}"
    count = int(np.prod([len(grid[name]) for name in PARAMETERS]))
    assert 1 <= count <= INITIALISATIONS_MAX, (
        f"{count} initialisations, above the bound {INITIALISATIONS_MAX}"
    )
    return np.array(list(itertools.product(*(grid[name] for name in PARAMETERS))), dtype=np.float64)


def fit_all(starts: np.ndarray, points: Points, delta: float, scale: float, stopping: Stopping) -> list[dict]:
    assert starts.shape[0] <= INITIALISATIONS_MAX, "more starts than the bound"
    return [fit_once(start, points, delta, scale, stopping) for start in starts]


def accepted_by_optimizer(fits: list[dict]) -> np.ndarray:
    """The fits `scipy` calls successful, the replication notebook's selection rule."""
    return np.array([fit["success"] and np.isfinite(fit["objective"]) for fit in fits])


def accepted_by_gradient(fits: list[dict], gradient_max: float) -> np.ndarray:
    """The fits whose final gradient of the summed loss is at most `gradient_max` in max-norm."""
    return np.array(
        [np.isfinite(fit["objective"]) and fit["summed_gradient_max"] <= gradient_max for fit in fits]
    )


def best_of(fits: list[dict], accepted: np.ndarray) -> dict:
    assert accepted.shape == (len(fits),), "one acceptance flag per fit"
    if not accepted.any():
        raise RuntimeError("no start of the grid ended with an accepted fit; nothing to select")
    candidates = [fit for fit, keep in zip(fits, accepted, strict=True) if keep]
    return min(candidates, key=lambda fit: fit["objective"])


def bootstrap_indices(runs: int, resamples: int, seed: int) -> np.ndarray:
    assert 1 <= resamples <= BOOTSTRAP_RESAMPLES_MAX, (
        f"{resamples} resamples, outside [1, {BOOTSTRAP_RESAMPLES_MAX}]"
    )
    return np.random.default_rng(seed).integers(0, runs, size=(resamples, runs))


def bootstrap_fits(
    theta0: np.ndarray, points: Points, indices: np.ndarray, delta: float, scale: float, stopping: Stopping
) -> list[dict]:
    """One fit per resample, each started at `theta0`."""
    assert indices.shape[0] <= BOOTSTRAP_RESAMPLES_MAX, "more resamples than the bound"
    return [fit_once(theta0, points.take(index), delta, scale, stopping) for index in indices]


def compute_optimal_exponent(alpha: float | np.ndarray, beta: float | np.ndarray) -> float | np.ndarray:
    return beta / (alpha + beta)


def closed_form_optimal_size(theta: np.ndarray, compute: float) -> float:
    a, b, _, alpha, beta = theta
    prefactor = (alpha * np.exp(a) / (beta * np.exp(b))) ** (1.0 / (alpha + beta))
    return float(prefactor * (compute / FLOPS_PER_PARAMETER_TOKEN) ** compute_optimal_exponent(alpha, beta))


def numerical_optimal_size(theta: np.ndarray, compute: float, log_n_low: float, log_n_high: float) -> float:
    """Minimise L(N, C / (6 N)) over log N by bounded scalar search; the minimum must be interior."""

    def loss_at(log_n: float) -> float:
        n = np.exp(log_n)
        return float(direct_law(theta, n, compute / (FLOPS_PER_PARAMETER_TOKEN * n)))

    result = optimize.minimize_scalar(
        loss_at, bounds=(log_n_low, log_n_high), method="bounded", options={"xatol": 1e-12, "maxiter": 500}
    )
    assert result.success, f"scalar search did not converge: {result.message}"
    assert log_n_low + 1e-6 < result.x < log_n_high - 1e-6, "the optimum sits on the search bracket"
    return float(np.exp(result.x))
