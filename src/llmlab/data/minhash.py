"""MinHash signatures and banded LSH for near-duplicate detection, with their closed forms.

Hash family: h(x) = (a * x + b) mod p with p = 2**31 - 1, so every product fits in an unsigned 64-bit integer.
Elements are integers in [0, p). The family is 2-universal, not min-wise independent: the estimator is
unbiased only approximately. On random ids the error is invisible; on structured ids (consecutive integers)
it is large: `experiments/data-minhash-lsh-parity`. Pass structured ids through `mix_ids` first.
"""

import numpy as np

MODULUS = 2**31 - 1
NUM_HASHES_MAX = 4096
SHINGLE_BASE = 257
SIGNATURE_DTYPE = np.uint64
MIX_INCREMENT = 0x9E3779B97F4A7C15
MIX_MULTIPLIER_1 = 0xBF58476D1CE4E5B9
MIX_MULTIPLIER_2 = 0x94D049BB133111EB


class MinHashError(ValueError):
    pass


def hash_coefficients(num_hashes: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if not 1 <= num_hashes <= NUM_HASHES_MAX:
        raise MinHashError(f"num_hashes must be in [1, {NUM_HASHES_MAX}], got {num_hashes}")
    rng = np.random.default_rng(seed)
    multipliers = rng.integers(1, MODULUS, size=num_hashes, dtype=np.uint64)
    offsets = rng.integers(0, MODULUS, size=num_hashes, dtype=np.uint64)
    return multipliers, offsets


def mix_ids(ids: np.ndarray) -> np.ndarray:
    """Scramble integer ids with a 64-bit avalanche mixer, then reduce them to [0, p).

    The reduction to 31 bits can merge two distinct ids: about n**2 / 2**32 expected merges in a set of n.
    """
    if ids.size and ids.min() < 0:
        raise MinHashError("ids must be non-negative")
    z = ids.astype(np.uint64) + np.uint64(MIX_INCREMENT)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(MIX_MULTIPLIER_1)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(MIX_MULTIPLIER_2)
    z = z ^ (z >> np.uint64(31))
    return z % np.uint64(MODULUS)


def signatures(sets: np.ndarray, multipliers: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Signatures of a batch of equally sized sets: (batch, size) in, (batch, num_hashes) out."""
    if sets.ndim != 2 or sets.shape[1] == 0:
        raise MinHashError(f"sets must be a non-empty (batch, size) array, got shape {sets.shape}")
    if sets.min() < 0 or sets.max() >= MODULUS:
        raise MinHashError(f"set elements must be in [0, {MODULUS})")
    elements = sets.astype(np.uint64)[:, :, None]
    hashed = (elements * multipliers[None, None, :] + offsets[None, None, :]) % np.uint64(MODULUS)
    return hashed.min(axis=1).astype(SIGNATURE_DTYPE)


def exact_jaccard(left: np.ndarray, right: np.ndarray) -> float:
    a, b = set(left.tolist()), set(right.tolist())
    if not a and not b:
        raise MinHashError("Jaccard similarity of two empty sets is undefined")
    return len(a & b) / len(a | b)


def estimate_jaccard(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Share of equal signature positions, over the last axis."""
    if left.shape != right.shape:
        raise MinHashError(f"signature shapes differ: {left.shape} and {right.shape}")
    return (left == right).mean(axis=-1)


def band_matches(left: np.ndarray, right: np.ndarray, bands: int, rows: int) -> np.ndarray:
    """True where at least one band of `rows` consecutive positions is identical in both signatures."""
    if left.shape != right.shape:
        raise MinHashError(f"signature shapes differ: {left.shape} and {right.shape}")
    if bands < 1 or rows < 1 or bands * rows != left.shape[-1]:
        raise MinHashError(
            f"bands * rows = {bands} * {rows} must equal the signature length {left.shape[-1]}"
        )
    equal = (left == right).reshape(*left.shape[:-1], bands, rows)
    return equal.all(axis=-1).any(axis=-1)


def collision_probability(similarity: float, bands: int, rows: int) -> float:
    """Closed form of banded LSH with independent hashes: 1 - (1 - s**rows)**bands."""
    if not 0.0 <= similarity <= 1.0:
        raise MinHashError(f"similarity must be in [0, 1], got {similarity}")
    return 1.0 - (1.0 - similarity**rows) ** bands


def byte_shingles(data: bytes, width: int) -> np.ndarray:
    """Sorted distinct ids of every `width`-byte window: a polynomial hash in base 257 modulo p."""
    if width < 1 or len(data) < width:
        raise MinHashError(f"need at least {width} bytes for shingles of width {width}, got {len(data)}")
    raw = np.frombuffer(data, dtype=np.uint8).astype(np.uint64)
    windows = np.lib.stride_tricks.sliding_window_view(raw, width)
    ids = np.zeros(windows.shape[0], dtype=np.uint64)
    for column in range(width):
        ids = (ids * np.uint64(SHINGLE_BASE) + windows[:, column]) % np.uint64(MODULUS)
    return np.unique(ids)
