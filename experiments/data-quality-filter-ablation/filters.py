"""Two document filters scored against ground-truth noise labels; the positive class is noise.

Heuristic filter. A line is a non-empty piece of the document between newlines, stripped of surrounding
whitespace. Three statistics, each with one threshold; a document is flagged when any statistic exceeds its
threshold:
- duplicate-line share: `1 - distinct lines / lines`;
- short-line share: lines shorter than `short_line_bytes` bytes, over lines;
- symbol share: ASCII punctuation bytes over non-whitespace bytes.

Classifier filter. A word is a maximal run of non-whitespace bytes, case kept. A document becomes a vector of
`buckets` values: word 1-grams are hashed into the first half, word 2-grams into the second half, and each
value is the number of occurrences per `PER_MILLE` n-grams of the document. Because of that scaling, writing
a text k times moves its vector only through the 2-grams that straddle two copies. A logistic regression on
those vectors (full batch, scipy's L-BFGS-B on the analytic gradient, L2 penalty on the weights) flags a
document when its noise probability reaches `decision_probability`.
"""

import math
import string
import zlib

import numpy as np
from scipy import optimize, sparse, special

PUNCTUATION = string.punctuation.encode()
WHITESPACE = string.whitespace.encode()
STATISTICS = ("duplicate_line_share", "short_line_share", "symbol_share")
PER_MILLE = 1000.0
PAIR_MULTIPLIER = 0x9E3779B1
PAIR_MODULUS = 2_147_483_647
LBFGS_HISTORY = 20
LBFGS_GRADIENT_TOLERANCE = 1e-7
LBFGS_CHANGE_TOLERANCE = 1e-10
LBFGS_EVALUATIONS_PER_ITERATION = 3
LBFGS_LINE_SEARCH_STEPS = 20
GRADIENT_CHECK_STEP = 1e-6
GRADIENT_CHECK_TOLERANCE = 1e-3
CHECK_BUCKETS = 4096


class ClassifierError(RuntimeError):
    pass


def line_statistics(document: bytes, short_line_bytes: int) -> tuple[float, float, float]:
    lines = [line for line in (piece.strip() for piece in document.split(b"\n")) if line]
    assert lines, "a document must hold at least one non-empty line"
    visible = len(document.translate(None, WHITESPACE))
    symbols = len(document) - len(document.translate(None, PUNCTUATION))
    short = sum(len(line) < short_line_bytes for line in lines)
    return 1.0 - len(set(lines)) / len(lines), short / len(lines), symbols / visible


def statistics_table(documents: tuple[bytes, ...] | list[bytes], short_line_bytes: int) -> np.ndarray:
    return np.array([line_statistics(document, short_line_bytes) for document in documents])


def heuristic_flags(table: np.ndarray, params: dict) -> np.ndarray:
    thresholds = np.array([params[f"{name}_max"] for name in STATISTICS])
    return (table > thresholds).any(axis=1)


def hashed_frequencies(document: bytes, buckets: int) -> tuple[np.ndarray, np.ndarray]:
    """Bucket indices and their occurrences per `PER_MILLE` n-grams, for word 1-grams and 2-grams."""
    assert buckets >= 2 and buckets % 2 == 0, "the buckets are split in two equal halves"
    half = buckets // 2
    words = document.split()
    assert len(words) >= 2, "a document must hold at least one word 2-gram"
    hashes = np.fromiter((zlib.crc32(word) for word in words), dtype=np.uint64, count=len(words))
    pairs = (hashes[:-1] * np.uint64(PAIR_MULTIPLIER) + hashes[1:]) % np.uint64(PAIR_MODULUS)
    ids = np.concatenate([hashes % np.uint64(half), np.uint64(half) + pairs % np.uint64(half)])
    indices, counts = np.unique(ids.astype(np.int64), return_counts=True)
    return indices, counts * (PER_MILLE / ids.size)


def feature_matrix(documents: tuple[bytes, ...] | list[bytes], buckets: int) -> sparse.csr_array:
    rows, columns, values = [], [], []
    for row, document in enumerate(documents):
        indices, frequencies = hashed_frequencies(document, buckets)
        rows.append(np.full(indices.size, row, dtype=np.int64))
        columns.append(indices)
        values.append(frequencies)
    position = (np.concatenate(rows), np.concatenate(columns))
    return sparse.csr_array((np.concatenate(values), position), shape=(len(documents), buckets))


def logits(features: sparse.csr_array, parameters: np.ndarray) -> np.ndarray:
    """Noise logit of every row; `parameters` is the weight of each bucket followed by the bias."""
    return features @ parameters[:-1] + parameters[-1]


def objective_and_gradient(
    parameters: np.ndarray, features: sparse.csr_array, targets: np.ndarray, l2_penalty: float
) -> tuple[float, np.ndarray]:
    """Mean logistic loss plus `l2_penalty` times the squared norm of the weights, and its gradient."""
    margins = logits(features, parameters)
    loss = np.mean(np.logaddexp(0.0, margins) - targets * margins)
    residual = (special.expit(margins) - targets) / targets.size
    gradient = np.append(features.T @ residual + 2.0 * l2_penalty * parameters[:-1], residual.sum())
    return float(loss + l2_penalty * parameters[:-1] @ parameters[:-1]), gradient


def fit_logistic(
    features: sparse.csr_array, is_noise: np.ndarray, l2_penalty: float, max_iterations: int
) -> tuple[np.ndarray, dict]:
    """Parameters and the optimiser's record; raises when L-BFGS has not stopped by itself in time."""
    result = optimize.minimize(
        objective_and_gradient,
        np.zeros(features.shape[1] + 1),
        args=(features, is_noise.astype(np.float64), l2_penalty),
        method="L-BFGS-B",
        jac=True,
        options={
            "maxcor": LBFGS_HISTORY,
            "ftol": LBFGS_CHANGE_TOLERANCE,
            "gtol": LBFGS_GRADIENT_TOLERANCE,
            "maxiter": max_iterations,
            "maxfun": max_iterations * LBFGS_EVALUATIONS_PER_ITERATION,
            "maxls": LBFGS_LINE_SEARCH_STEPS,
        },
    )
    if not result.success or not math.isfinite(result.fun):
        raise ClassifierError(
            f"L-BFGS did not converge within {max_iterations} iterations at l2_penalty {l2_penalty} "
            f"(objective {result.fun:.6f}, {result.message}); raise classifier.max_iterations or the penalty"
        )
    record = {"iterations": int(result.nit), "evaluations": int(result.nfev), "objective": float(result.fun)}
    return result.x, record


def decision_logit(params: dict) -> float:
    return math.log(params["decision_probability"] / (1.0 - params["decision_probability"]))


def classifier_flags(
    documents: tuple[bytes, ...] | list[bytes], parameters: np.ndarray, params: dict
) -> np.ndarray:
    threshold = decision_logit(params)
    batch = params["score_batch_documents"]
    flags = [
        logits(feature_matrix(documents[start : start + batch], params["buckets"]), parameters) >= threshold
        for start in range(0, len(documents), batch)
    ]
    return np.concatenate(flags)


def scores(is_noise: np.ndarray, flagged: np.ndarray) -> dict:
    """Confusion counts with precision, recall and F1 of the noise class; an undefined ratio is None."""
    true_positive = int((is_noise & flagged).sum())
    false_positive = int((~is_noise & flagged).sum())
    false_negative = int((is_noise & ~flagged).sum())
    true_negative = int((~is_noise & ~flagged).sum())
    predicted, actual = true_positive + false_positive, true_positive + false_negative
    denominator = 2 * true_positive + false_positive + false_negative
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "precision": true_positive / predicted if predicted else None,
        "recall": true_positive / actual if actual else None,
        "f1": 2 * true_positive / denominator if denominator else None,
    }


def select_penalty(
    features: sparse.csr_array, is_noise: np.ndarray, params: dict, rng: np.random.Generator
) -> tuple[float, list[dict]]:
    """The penalty with the best F1 on a development share of the given documents; first wins a tie."""
    order = rng.permutation(is_noise.size)
    held = round(params["development_share"] * is_noise.size)
    assert 0 < held < is_noise.size, "the development share must leave documents on both sides"
    development, fitting = np.sort(order[:held]), np.sort(order[held:])
    trials = []
    for penalty in params["l2_penalties"]:
        parameters, record = fit_logistic(
            features[fitting], is_noise[fitting], penalty, params["max_iterations"]
        )
        flagged = logits(features[development], parameters) >= decision_logit(params)
        f1 = scores(is_noise[development], flagged)["f1"]
        trials.append({"l2_penalty": penalty, "development_f1": f1, **record})
    best = max(trials, key=lambda trial: -1.0 if trial["development_f1"] is None else trial["development_f1"])
    return best["l2_penalty"], trials


def verify(params: dict) -> list[str]:
    """Check the statistics, the features, the classifier and the scores on hand-built cases."""
    page = b"Home | About\n  Home | About\nA long line of ordinary prose, with a comma.\n\n"
    duplicate, short, symbol = line_statistics(page, 30)
    assert math.isclose(duplicate, 1 / 3), "2 distinct lines out of 3 give a duplicate-line share of 1/3"
    assert math.isclose(short, 2 / 3), "2 of 3 lines are under 30 bytes"
    assert math.isclose(symbol, 4 / 56), "4 punctuation bytes over 56 non-whitespace bytes"
    limits = {"duplicate_line_share_max": 0.5, "short_line_share_max": 0.5, "symbol_share_max": 0.5}
    table = np.array([[0.5, 0.5, 0.5], [0.0, 0.6, 0.0], [0.0, 0.0, 0.0]])
    assert heuristic_flags(table, limits).tolist() == [False, True, False], (
        "a document is flagged when one statistic is strictly above its threshold"
    )

    buckets = 64
    half = buckets // 2
    indices, values = hashed_frequencies(b"a b a", buckets)
    assert math.isclose(values.sum(), PER_MILLE), "frequencies must sum to PER_MILLE"
    assert math.isclose(values[indices < half].sum(), PER_MILLE * 3 / 5), "3 of 5 n-grams are 1-grams"
    assert zlib.crc32(b"a") % half != zlib.crc32(b"b") % half, "the hand case needs two distinct buckets"
    assert math.isclose(values[indices == zlib.crc32(b"a") % half].item(), PER_MILLE * 2 / 5), (
        "the word seen twice among 5 n-grams must weigh 2/5"
    )
    forward = feature_matrix([b"a b c d"], buckets).toarray()[0]
    backward = feature_matrix([b"d c b a"], buckets).toarray()[0]
    assert np.array_equal(forward[:half], backward[:half]), "word order must not move 1-gram mass"
    assert not np.array_equal(forward[half:], backward[half:]), "word order must move 2-gram mass"

    def cycle(pattern: bytes, turns: int) -> bytes:
        return b" ".join([pattern] * turns)

    for turns in (10, 40):
        indices, values = hashed_frequencies(cycle(b"w x y z", turns), CHECK_BUCKETS)
        assert indices.size == 8, "the cycle check needs its 4 words and 4 pairs in 8 distinct buckets"
        expected = PER_MILLE * turns / (8 * turns - 1)
        assert np.allclose(np.sort(values)[1:], expected), "7 n-grams of a k-turn cycle weigh k/(8k-1)"
        assert math.isclose(values.min(), PER_MILLE * (turns - 1) / (8 * turns - 1)), (
            "the pair that closes the cycle is seen k-1 times"
        )
    ordered, permuted = b"w x y z", b"w y x z"
    train = [cycle(ordered, turns) for turns in range(3, 9)] + [
        cycle(permuted, turns) for turns in range(3, 9)
    ]
    labels = np.array([False] * 6 + [True] * 6)
    features = feature_matrix(train, buckets)
    penalty = params["l2_penalties"][-1]
    probe = np.random.default_rng(0).normal(size=buckets + 1)
    slope_error = optimize.check_grad(
        lambda point: objective_and_gradient(point, features, labels.astype(np.float64), penalty)[0],
        lambda point: objective_and_gradient(point, features, labels.astype(np.float64), penalty)[1],
        probe,
        epsilon=GRADIENT_CHECK_STEP,
    )
    assert slope_error < GRADIENT_CHECK_TOLERANCE, "the analytic gradient must match finite differences"
    parameters, _ = fit_logistic(features, labels, penalty, params["max_iterations"])
    held_out = [cycle(ordered, 11), cycle(ordered, 12), cycle(permuted, 11), cycle(permuted, 12)]
    flagged = classifier_flags(held_out, parameters, params | {"buckets": buckets})
    assert flagged.tolist() == [False, False, True, True], (
        "two classes with the same words in a different order must be separated on held-out documents"
    )

    hand = scores(
        np.array([True] * 12 + [False] * 8), np.array([True] * 8 + [False] * 4 + [True] * 2 + [False] * 6)
    )
    assert (hand["true_positive"], hand["false_positive"], hand["false_negative"]) == (8, 2, 4)
    assert math.isclose(hand["precision"], 0.8) and math.isclose(hand["recall"], 2 / 3), "8/10 and 8/12"
    assert math.isclose(hand["f1"], 8 / 11), "F1 = 2TP / (2TP + FP + FN) = 16/22"
    assert math.isclose(hand["f1"], 2 * 0.8 * (2 / 3) / (0.8 + 2 / 3)), "F1 is the harmonic mean"
    return [
        "filters: line statistics match a hand-counted page",
        "filters: hashed n-gram frequencies match closed forms and see word order in 2-grams only",
        "filters: the logistic gradient matches finite differences",
        "filters: the classifier separates two hand-built classes that share their 1-grams",
        "filters: precision, recall and F1 match a hand-built confusion matrix",
    ]
