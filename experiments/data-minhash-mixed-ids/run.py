"""Same measurement as data-minhash-lsh-parity, with every id passed through mix_ids before hashing."""

import json
import sys
from pathlib import Path

import numpy as np

from llmlab.data.minhash import (
    MODULUS,
    band_matches,
    collision_probability,
    estimate_jaccard,
    exact_jaccard,
    hash_coefficients,
    mix_ids,
    signatures,
)


def universes(layout: str, rng: np.random.Generator, pairs: int, size: int) -> np.ndarray:
    if layout == "random":
        return np.stack([rng.choice(MODULUS, size=size, replace=False) for _ in range(pairs)])
    if layout == "consecutive":
        return rng.integers(0, MODULUS - size, size=(pairs, 1)) + np.arange(size)[None, :]
    raise ValueError(f"unknown layout {layout!r}")


def measure_level(layout: str, intersection: int, params: dict, rng: np.random.Generator, seed: int) -> dict:
    union, pairs, chunk = params["union_size"], params["pairs_per_level"], params["pairs_per_hash_family"]
    assert (union - intersection) % 2 == 0, "the two sets must have the same size"
    assert pairs % chunk == 0, "pairs_per_level must be a multiple of pairs_per_hash_family"
    set_size = intersection + (union - intersection) // 2
    similarity = intersection / union
    flags, estimates = [], []
    for family in range(pairs // chunk):
        universe = universes(layout, rng, chunk, union)
        left, right = universe[:, :set_size], universe[:, union - set_size :]
        assert exact_jaccard(left[0], right[0]) == similarity, "pair construction must give the exact Jaccard"
        multipliers, offsets = hash_coefficients(params["num_hashes"], seed + 1000 * intersection + family)
        sig_left = signatures(mix_ids(left), multipliers, offsets)
        sig_right = signatures(mix_ids(right), multipliers, offsets)
        flags.append(band_matches(sig_left, sig_right, params["bands"], params["rows"]))
        estimates.append(estimate_jaccard(sig_left, sig_right))
    flagged, estimate = np.concatenate(flags), np.concatenate(estimates)
    closed_rate = collision_probability(similarity, params["bands"], params["rows"])
    closed_rmse = (similarity * (1 - similarity) / params["num_hashes"]) ** 0.5
    rmse = float(np.sqrt(np.mean((estimate - similarity) ** 2)))
    return {
        "layout": layout,
        "similarity": similarity,
        "pairs": int(flagged.size),
        "flag_rate": float(flagged.mean()),
        "flag_rate_closed_form": closed_rate,
        "flag_rate_abs_error": abs(float(flagged.mean()) - closed_rate),
        "flag_rate_standard_error": (closed_rate * (1 - closed_rate) / flagged.size) ** 0.5,
        "estimate_mean": float(estimate.mean()),
        "estimate_bias": float(estimate.mean()) - similarity,
        "estimate_rmse": rmse,
        "estimate_rmse_closed_form": closed_rmse,
        "estimate_rmse_ratio": rmse / closed_rmse,
    }


def main(input_path: str, output_path: str) -> int:
    request = json.loads(Path(input_path).read_text())
    params, seed = request["params"], request["seed"]
    rng = np.random.default_rng(seed)
    levels = [
        measure_level(layout, intersection, params, rng, seed)
        for layout in params["layouts"]
        for intersection in params["intersections"]
    ]
    Path(output_path).write_text(json.dumps({"levels": levels}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
