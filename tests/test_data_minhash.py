import numpy as np
import pytest

from llmlab.data.minhash import (
    MODULUS,
    NUM_HASHES_MAX,
    MinHashError,
    band_matches,
    byte_shingles,
    collision_probability,
    estimate_jaccard,
    exact_jaccard,
    hash_coefficients,
    mix_ids,
    signatures,
)


def reference_signature(elements: list[int], multipliers: list[int], offsets: list[int]) -> list[int]:
    return [min((a * x + b) % MODULUS for x in elements) for a, b in zip(multipliers, offsets, strict=True)]


def random_sets(rng: np.random.Generator, batch: int, size: int) -> np.ndarray:
    return np.stack([rng.choice(MODULUS, size=size, replace=False) for _ in range(batch)])


def test_signatures_match_a_pure_python_reference_with_exact_integers():
    rng = np.random.default_rng(0)
    sets = random_sets(rng, batch=6, size=40)
    multipliers, offsets = hash_coefficients(32, seed=7)
    got = signatures(sets, multipliers, offsets)
    for row, elements in zip(got, sets, strict=True):
        expected = reference_signature(elements.tolist(), multipliers.tolist(), offsets.tolist())
        assert row.tolist() == expected, "vectorised MinHash must equal the big-integer reference"


def test_largest_element_and_coefficients_do_not_overflow_64_bits():
    sets = np.array([[MODULUS - 1, MODULUS - 2]])
    multipliers = np.array([MODULUS - 1], dtype=np.uint64)
    offsets = np.array([MODULUS - 1], dtype=np.uint64)
    expected = reference_signature([MODULUS - 1, MODULUS - 2], [MODULUS - 1], [MODULUS - 1])
    assert signatures(sets, multipliers, offsets)[0].tolist() == expected


def test_signature_ignores_element_order_and_duplicates():
    multipliers, offsets = hash_coefficients(64, seed=1)
    base = np.array([[5, 9, 1234, 77, 31337]])
    shuffled_with_duplicate = np.array([[31337, 5, 77, 9, 1234, 5]])
    assert np.array_equal(
        signatures(base, multipliers, offsets), signatures(shuffled_with_duplicate, multipliers, offsets)
    )


def test_exact_jaccard_closed_values():
    assert exact_jaccard(np.array([1, 2, 3, 4]), np.array([3, 4, 5, 6])) == pytest.approx(2 / 6)
    assert exact_jaccard(np.array([1, 2]), np.array([1, 2])) == 1.0
    assert exact_jaccard(np.array([1, 2]), np.array([3])) == 0.0
    with pytest.raises(MinHashError, match="undefined"):
        exact_jaccard(np.array([], dtype=np.int64), np.array([], dtype=np.int64))


def test_estimate_is_one_for_identical_sets_and_near_zero_for_disjoint_sets():
    rng = np.random.default_rng(3)
    multipliers, offsets = hash_coefficients(256, seed=3)
    sets = random_sets(rng, batch=2, size=100)
    sig = signatures(sets, multipliers, offsets)
    assert estimate_jaccard(sig[0], sig[0]) == 1.0
    assert estimate_jaccard(sig[0], sig[1]) < 0.05, "disjoint random sets share almost no minima"


def test_estimate_is_unbiased_at_jaccard_one_third_within_three_standard_errors():
    rng = np.random.default_rng(11)
    pairs, num_hashes = 400, 128
    universe = random_sets(rng, batch=pairs, size=150)
    left, right = universe[:, :100], universe[:, 50:]
    assert exact_jaccard(left[0], right[0]) == pytest.approx(1 / 3)
    multipliers, offsets = hash_coefficients(num_hashes, seed=11)
    estimates = estimate_jaccard(
        signatures(left, multipliers, offsets), signatures(right, multipliers, offsets)
    )
    standard_error = ((1 / 3) * (2 / 3) / (num_hashes * pairs)) ** 0.5
    assert abs(estimates.mean() - 1 / 3) < 3 * standard_error


def test_collision_probability_closed_form_values():
    assert collision_probability(0.0, 14, 8) == 0.0
    assert collision_probability(1.0, 14, 8) == 1.0
    assert collision_probability(0.8, 14, 8) == pytest.approx(1 - (1 - 0.8**8) ** 14)
    assert collision_probability(0.8, 14, 8) == pytest.approx(0.924, abs=5e-4)
    assert collision_probability(0.5, 1, 1) == 0.5
    with pytest.raises(MinHashError, match="similarity"):
        collision_probability(1.2, 14, 8)


def test_band_matches_agrees_with_a_band_by_band_loop():
    rng = np.random.default_rng(5)
    left = rng.integers(0, 3, size=(200, 12)).astype(np.uint64)
    right = rng.integers(0, 3, size=(200, 12)).astype(np.uint64)
    got = band_matches(left, right, bands=4, rows=3)
    expected = [
        any(a[i : i + 3].tolist() == b[i : i + 3].tolist() for i in range(0, 12, 3))
        for a, b in zip(left, right, strict=True)
    ]
    assert got.tolist() == expected
    assert 0 < sum(expected) < 200, "the case must contain both matching and non-matching pairs"


def test_band_matches_rejects_a_band_layout_that_does_not_cover_the_signature():
    sig = np.zeros((2, 12), dtype=np.uint64)
    with pytest.raises(MinHashError, match="must equal the signature length"):
        band_matches(sig, sig, bands=5, rows=3)


def test_byte_shingles_match_a_python_loop_and_are_distinct_and_sorted():
    data = b"the quick brown fox jumps over the lazy dog, the quick brown fox"
    width = 5
    expected = set()
    for start in range(len(data) - width + 1):
        value = 0
        for byte in data[start : start + width]:
            value = (value * 257 + byte) % MODULUS
        expected.add(value)
    got = byte_shingles(data, width)
    assert got.tolist() == sorted(expected)
    assert len(got) < len(data) - width + 1, "the repeated phrase must collapse to shared shingles"


def test_bounds_are_enforced_instead_of_truncating():
    with pytest.raises(MinHashError, match="num_hashes"):
        hash_coefficients(NUM_HASHES_MAX + 1, seed=0)
    with pytest.raises(MinHashError, match="num_hashes"):
        hash_coefficients(0, seed=0)
    multipliers, offsets = hash_coefficients(4, seed=0)
    with pytest.raises(MinHashError, match="set elements"):
        signatures(np.array([[MODULUS]]), multipliers, offsets)
    with pytest.raises(MinHashError, match="non-empty"):
        signatures(np.zeros((1, 0), dtype=np.int64), multipliers, offsets)
    with pytest.raises(MinHashError, match="at least 5 bytes"):
        byte_shingles(b"abc", 5)
    with pytest.raises(MinHashError, match="shapes differ"):
        estimate_jaccard(np.zeros(4), np.zeros(5))


def reference_mix(value: int) -> int:
    mask = 2**64 - 1
    z = (value + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return (z ^ (z >> 31)) % MODULUS


def test_mix_ids_matches_a_big_integer_reference_including_wraparound():
    ids = np.array([0, 1, 2, 255, MODULUS - 1, 2**40 + 17, 2**63 - 1])
    assert mix_ids(ids).tolist() == [reference_mix(value) for value in ids.tolist()]
    assert mix_ids(ids).max() < MODULUS


def test_mix_ids_keeps_shape_and_rejects_negative_ids():
    ids = np.arange(12).reshape(3, 4)
    assert mix_ids(ids).shape == (3, 4)
    with pytest.raises(MinHashError, match="non-negative"):
        mix_ids(np.array([3, -1]))


def test_mixing_removes_the_estimator_bias_on_consecutive_ids():
    rng = np.random.default_rng(21)
    pairs, num_hashes, union, set_size = 600, 112, 200, 170
    universe = rng.integers(0, MODULUS - union, size=(pairs, 1)) + np.arange(union)[None, :]
    left, right = universe[:, :set_size], universe[:, union - set_size :]
    multipliers, offsets = hash_coefficients(num_hashes, seed=21)

    def mean_estimate(a: np.ndarray, b: np.ndarray) -> float:
        return float(
            estimate_jaccard(signatures(a, multipliers, offsets), signatures(b, multipliers, offsets)).mean()
        )

    standard_error = (0.7 * 0.3 / (num_hashes * pairs)) ** 0.5
    assert abs(mean_estimate(left, right) - 0.7) > 0.03, "raw consecutive ids must show the known bias"
    assert abs(mean_estimate(mix_ids(left), mix_ids(right)) - 0.7) < 4 * standard_error
