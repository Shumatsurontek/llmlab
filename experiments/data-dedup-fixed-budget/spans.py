"""Verbatim spans of a sample inside a corpus, found through hashed anchor blocks and verified byte by byte.

Every corpus substring of at least `2 * anchor_bytes - 1` bytes contains one block of `anchor_bytes` bytes
that starts at a multiple of `anchor_bytes`. The index hashes those blocks. A sample window with the hash of
a block is extended in both directions by comparing bytes, so every reported span is verified and every
span of at least `2 * anchor_bytes - 1` bytes is reported. Shorter spans can be missed.

`summarize` counts two things per span length: samples that hold such a span, and sample bytes inside one.
The second is the criterion of section 6.2 of arXiv 2107.06499 ("part of a 50-token substring that is
exactly contained in the training data") with bytes in place of tokens.
"""

from dataclasses import dataclass

import numpy as np

ANCHOR_BASE = np.uint64(0x100000001B3)
CANDIDATES_MAX = 5_000_000
PLANTED_LENGTHS = (49, 50, 137, 200)
BRUTE_FORCE_ANCHOR_BYTES = 4
BRUTE_FORCE_SAMPLES = 8


class SpanError(RuntimeError):
    pass


@dataclass(frozen=True, kw_only=True)
class SpanIndex:
    corpus: np.ndarray
    anchor_bytes: int
    hashes: np.ndarray
    positions: np.ndarray


def _hashes(windows: np.ndarray) -> np.ndarray:
    values = np.zeros(windows.shape[0], dtype=np.uint64)
    for column in range(windows.shape[1]):
        values = values * ANCHOR_BASE + windows[:, column]
    return values


def build_index(corpus: np.ndarray, anchor_bytes: int) -> SpanIndex:
    assert corpus.dtype == np.uint8 and corpus.ndim == 1, "the corpus must be a flat array of bytes"
    blocks = corpus.size // anchor_bytes
    if anchor_bytes < 1 or blocks < 1:
        raise SpanError(f"a corpus of {corpus.size} bytes holds no block of {anchor_bytes} bytes")
    hashes = _hashes(corpus[: blocks * anchor_bytes].reshape(blocks, anchor_bytes))
    order = np.argsort(hashes, kind="stable")
    return SpanIndex(
        corpus=corpus, anchor_bytes=anchor_bytes, hashes=hashes[order], positions=order * anchor_bytes
    )


def _matched(
    sample: np.ndarray, corpus: np.ndarray, sample_at: np.ndarray, corpus_at: np.ndarray, step: int
) -> np.ndarray:
    """Number of consecutive equal bytes from each pair of positions, moving by `step` in both arrays."""
    length = np.zeros(sample_at.size, dtype=np.int64)
    alive = np.ones(sample_at.size, dtype=bool)
    for _ in range(sample.size):
        here, there = sample_at + step * length, corpus_at + step * length
        alive &= (here >= 0) & (here < sample.size) & (there >= 0) & (there < corpus.size)
        alive[alive] = sample[here[alive]] == corpus[there[alive]]
        if not alive.any():
            break
        length += alive
    return length


def verbatim_spans(sample: np.ndarray, index: SpanIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One verified maximal span per anchor hit: start, end in the sample, anchor position in the corpus."""
    assert sample.dtype == np.uint8 and sample.ndim == 1, "a sample must be a flat array of bytes"
    width = index.anchor_bytes
    if sample.size < width:
        raise SpanError(f"a sample of {sample.size} bytes is shorter than one anchor of {width}")
    hashes = _hashes(np.lib.stride_tricks.sliding_window_view(sample, width))
    low = np.searchsorted(index.hashes, hashes, side="left")
    counts = np.searchsorted(index.hashes, hashes, side="right") - low
    total = int(counts.sum())
    if total > CANDIDATES_MAX:
        raise SpanError(f"{total} anchor hits for one sample exceed the bound {CANDIDATES_MAX}")
    within = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    sample_at = np.repeat(np.arange(hashes.size), counts)
    corpus_at = index.positions[np.repeat(low, counts) + within]
    forward = _matched(sample, index.corpus, sample_at, corpus_at, 1)
    backward = _matched(sample, index.corpus, sample_at - 1, corpus_at - 1, -1)
    return sample_at - backward, sample_at + forward, corpus_at


def covered_bytes(starts: np.ndarray, ends: np.ndarray, size: int) -> int:
    """Number of sample positions inside at least one of the half-open spans."""
    marks = np.zeros(size + 1, dtype=np.int64)
    np.add.at(marks, starts, 1)
    np.add.at(marks, ends, -1)
    return int((np.cumsum(marks[:-1]) > 0).sum())


def summarize(samples: np.ndarray, index: SpanIndex, in_cluster: np.ndarray, thresholds: list[int]) -> dict:
    """Per threshold: samples holding a span that long, those whose span sits in a cluster, bytes covered."""
    assert min(thresholds) >= 2 * index.anchor_bytes - 1, (
        "a threshold below 2 * anchor_bytes - 1 is not exact"
    )
    with_span = dict.fromkeys(thresholds, 0)
    with_cluster_span = dict.fromkeys(thresholds, 0)
    covered = dict.fromkeys(thresholds, 0)
    longest = 0
    for sample in samples:
        starts, ends, corpus_at = verbatim_spans(sample, index)
        lengths = ends - starts
        inside = in_cluster[corpus_at]
        longest = max(longest, int(lengths.max(initial=0)))
        for threshold in thresholds:
            long_enough = lengths >= threshold
            with_span[threshold] += bool(long_enough.any())
            with_cluster_span[threshold] += bool((long_enough & inside).any())
            covered[threshold] += covered_bytes(starts[long_enough], ends[long_enough], sample.size)
    return {
        "samples": int(samples.shape[0]),
        "sample_bytes": int(samples.shape[1]),
        "longest_span_bytes": longest,
        "spans": {
            str(threshold): {
                "samples_with_span": with_span[threshold],
                "samples_with_span_in_cluster": with_cluster_span[threshold],
                "covered_bytes": covered[threshold],
            }
            for threshold in thresholds
        },
    }


def _brute_force(sample: bytes, corpus: bytes, threshold: int) -> tuple[int, int]:
    """Longest substring of `sample` found in `corpus`, and sample bytes inside a found span of `threshold`.

    Quadratic: for hand-built cases only.
    """
    longest = 0
    for start in range(len(sample)):
        for end in range(start + longest + 1, len(sample) + 1):
            if sample[start:end] not in corpus:
                break
            longest = end - start
    covered = np.zeros(len(sample), dtype=bool)
    for start in range(len(sample) - threshold + 1):
        if sample[start : start + threshold] in corpus:
            covered[start : start + threshold] = True
    return longest, int(covered.sum())


def verify(anchor_bytes: int, seed: int) -> list[str]:
    """Planted spans of known length, then parity with a brute-force search on a two-letter alphabet."""
    rng = np.random.default_rng(seed)
    corpus = rng.integers(0, 256, size=6000, dtype=np.uint8)
    index = build_index(corpus, anchor_bytes)
    for planted in PLANTED_LENGTHS:
        assert planted >= 2 * anchor_bytes - 1, "a planted span must be long enough to be found for certain"
        sample = rng.integers(0, 256, size=512, dtype=np.uint8)
        at, source = 100, 1003
        sample[at : at + planted] = corpus[source : source + planted]
        sample[at - 1] = corpus[source - 1] ^ 1
        sample[at + planted] = corpus[source + planted] ^ 1
        starts, ends, corpus_at = verbatim_spans(sample, index)
        best = int(np.argmax(ends - starts))
        assert (int(starts[best]), int(ends[best])) == (at, at + planted), (
            f"a span of {planted} bytes planted at {at} must be found with its exact bounds"
        )
        assert source <= int(corpus_at[best]) < source + planted, (
            "the anchor must lie inside the planted span"
        )
    threshold = 2 * BRUTE_FORCE_ANCHOR_BYTES - 1
    letters = rng.integers(0, 2, size=2000, dtype=np.uint8)
    small = build_index(letters, BRUTE_FORCE_ANCHOR_BYTES)
    for _ in range(BRUTE_FORCE_SAMPLES):
        sample = rng.integers(0, 2, size=60, dtype=np.uint8)
        starts, ends, _ = verbatim_spans(sample, small)
        lengths = ends - starts
        longest, covered = _brute_force(sample.tobytes(), letters.tobytes(), threshold)
        assert longest >= threshold, "the two-letter case must contain a span above the exactness bound"
        assert int(lengths.max()) == longest, "the longest verified span must equal the brute-force one"
        assert covered_bytes(starts[lengths >= threshold], ends[lengths >= threshold], 60) == covered, (
            "bytes covered by spans above the bound must equal the brute-force count"
        )
    return ["planted_spans_found_with_exact_bounds", "spans_match_brute_force_search"]
