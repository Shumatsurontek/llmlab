"""Exact-hash and MinHash deduplication of a list of documents, scored against injection labels.

MinHash follows section 3.4 of the FineWeb paper (arXiv 2406.17557): word 5-grams, documents with the same
MinHashes in any bucket are duplicates, clusters are closed transitively, one document is kept per cluster.
Here a word is a run of non-whitespace bytes, and the document kept is the first of its cluster in corpus
order. Signatures and the closed form `1 - (1 - s^r)^b` come from `llmlab.data.minhash`.

Every function returns `roots`: for each document, the index of the document kept for its cluster.
"""

import hashlib
import zlib

import numpy as np

from llmlab.data.minhash import (
    MinHashError,
    band_matches,
    collision_probability,
    exact_jaccard,
    hash_coefficients,
    mix_ids,
    signatures,
)

SHINGLE_BASE = np.uint64(0x100000001B3)
HAND_PAIR_SHINGLES = 200
HAND_PAIR_SHARED = 150


def shingle_ids(document: bytes, width: int) -> np.ndarray:
    """Sorted distinct ids of the `width`-word shingles, mixed and reduced to the hash family's domain."""
    words = np.array([zlib.crc32(word) for word in document.split()], dtype=np.uint64)
    if width < 1 or words.size < width:
        raise MinHashError(f"need at least {width} words for shingles of {width} words, got {words.size}")
    windows = np.lib.stride_tricks.sliding_window_view(words, width)
    ids = np.zeros(windows.shape[0], dtype=np.uint64)
    for column in range(width):
        ids = ids * SHINGLE_BASE + windows[:, column]
    return np.unique(mix_ids(ids))


def sign(shingles: list[np.ndarray], multipliers: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """One signature per document: (documents, num_hashes)."""
    return np.stack([signatures(ids[None, :], multipliers, offsets)[0] for ids in shingles])


def band_keys(signature: np.ndarray, bands: int, rows: int) -> list[tuple[int, bytes]]:
    assert bands * rows == signature.size, f"{bands} bands of {rows} rows do not tile {signature.size} hashes"
    block = signature.reshape(bands, rows)
    return [(band, block[band].tobytes()) for band in range(bands)]


def exact_roots(documents: tuple[bytes, ...] | list[bytes]) -> np.ndarray:
    first: dict[bytes, int] = {}
    return np.array([first.setdefault(hashlib.sha256(doc).digest(), i) for i, doc in enumerate(documents)])


def transitive_roots(signature_rows: np.ndarray, bands: int, rows: int) -> np.ndarray:
    """Smallest index of each transitive cluster of documents linked by one identical band."""
    count = signature_rows.shape[0]
    parent = list(range(count))

    def root(node: int) -> int:
        for _ in range(count):
            if parent[node] == node:
                return node
            parent[node] = parent[parent[node]]
            node = parent[node]
        raise AssertionError("a parent chain cannot be longer than the number of documents")

    first: dict[tuple[int, bytes], int] = {}
    for document in range(count):
        for key in band_keys(signature_rows[document], bands, rows):
            low, high = sorted((root(first.setdefault(key, document)), root(document)))
            parent[high] = low
    return np.array([root(document) for document in range(count)])


def score(roots: np.ndarray, group: np.ndarray) -> dict:
    """Removals counted against the injection labels.

    The truth is one set per injected cluster and one per other document. Inside a cluster found by the
    method, every document beyond the first of its true set is a true removal; every true set beyond the
    first is a removal outside the labels. Recall divides the true removals by the injected copies.
    """
    count = int(roots.size)
    truth = np.where(group >= 0, group, -1 - np.arange(count))
    found_and_true = np.unique(np.stack([roots, truth], axis=1), axis=0).shape[0]
    kept = int(np.unique(roots).size)
    injected = int((group >= 0).sum()) - int(np.unique(group[group >= 0]).size)
    true_removals = int(count - found_and_true)
    return {
        "documents": count,
        "kept": kept,
        "removed": count - kept,
        "true_removals": true_removals,
        "removed_outside_labels": int(found_and_true - kept),
        "injected_copies": injected,
        "recall": true_removals / injected if injected else None,
        "precision": true_removals / (count - kept) if count > kept else None,
    }


def outside_label_jaccards(roots: np.ndarray, group: np.ndarray, shingles: list[np.ndarray]) -> list[float]:
    """Exact Jaccard to the kept document, for each removed document that is not in its injected cluster."""
    truth = np.where(group >= 0, group, -1 - np.arange(roots.size))
    outside = np.flatnonzero((roots != np.arange(roots.size)) & (truth != truth[roots]))
    return sorted(exact_jaccard(shingles[index], shingles[roots[index]]) for index in outside.tolist())


def _word(index: int) -> bytes:
    return b"w%07d" % index


def _hand_pair(first_word: int) -> tuple[bytes, bytes, float]:
    """Two documents of distinct words sharing a prefix, and the Jaccard of their 5-word shingles by hand."""
    words = HAND_PAIR_SHINGLES + 4
    shared_words = HAND_PAIR_SHARED + 4
    left = [_word(first_word + index) for index in range(words)]
    right = left[:shared_words] + [_word(first_word + words + index) for index in range(words - shared_words)]
    similarity = HAND_PAIR_SHARED / (2 * HAND_PAIR_SHINGLES - HAND_PAIR_SHARED)
    return b" ".join(left), b"\n".join(right), similarity


def verify(params: dict, checks: dict, seed: int) -> list[str]:
    """Closed-form checks on hand-built documents, for every band shape of `params`."""
    width = params["shingle_words"]
    assert width == 5, "the hand-built pair is derived for 5-word shingles"
    distinct = b" ".join(_word(index) for index in range(30))
    assert shingle_ids(distinct, width).size == 30 - width + 1, "n distinct words give n - w + 1 shingles"
    assert np.array_equal(
        shingle_ids(distinct.replace(b" ", b" \n\t"), width), shingle_ids(distinct, width)
    ), "shingles must not depend on the whitespace between words"
    left, right, similarity = _hand_pair(0)
    pair = [shingle_ids(left, width), shingle_ids(right, width)]
    assert exact_jaccard(*pair) == similarity == 0.6, "the hand-built pair must have Jaccard 150 / 250"
    names = ["word_shingles_closed_form", "hand_pair_exact_jaccard"]

    a = left
    b = b" ".join(_word(1000 + index) for index in range(HAND_PAIR_SHINGLES + 4))
    c = b" ".join(_word(2000 + index) for index in range(HAND_PAIR_SHINGLES + 4))
    one_word_changed = a.replace(_word(100), _word(3000))
    corpus = [a, b, a, one_word_changed, c]
    assert exact_roots(corpus).tolist() == [0, 1, 0, 3, 4], (
        "exact hashing must remove the byte-identical copy and keep the copy with one changed word"
    )
    names.append("exact_hash_removes_only_byte_identical_copies")
    multipliers, offsets = hash_coefficients(params["num_hashes"], seed)
    corpus_signatures = sign([shingle_ids(doc, width) for doc in corpus], multipliers, offsets)
    for shape, (bands, rows) in params["band_shapes"].items():
        assert transitive_roots(corpus_signatures, bands, rows).tolist() == [0, 1, 0, 0, 4], (
            f"{shape}: MinHash must remove the identical copy and the copy with one changed word of 204"
        )
        names.append(f"minhash_{shape}_removes_identical_and_one_word_copies")

    flags = {shape: 0 for shape in params["band_shapes"]}
    for family in range(checks["hash_families"]):
        multipliers, offsets = hash_coefficients(params["num_hashes"], seed + 1 + family)
        signed = sign(pair, multipliers, offsets)
        for shape, (bands, rows) in params["band_shapes"].items():
            linked = bool(transitive_roots(signed, bands, rows)[1] == 0)
            assert linked == bool(band_matches(signed[0], signed[1], bands, rows)), (
                "two documents are linked exactly when the core's band_matches flags their signatures"
            )
            flags[shape] += linked
    for shape, (bands, rows) in params["band_shapes"].items():
        rate = flags[shape] / checks["hash_families"]
        closed = collision_probability(similarity, bands, rows)
        assert abs(rate - closed) <= checks["flag_rate_tolerance"], (
            f"{shape}: flag rate {rate:.4f} of the hand-built pair is not within "
            f"{checks['flag_rate_tolerance']} of the closed form {closed:.4f}"
        )
        names.append(f"minhash_{shape}_flag_rate_matches_closed_form")

    scored = score(np.array([0, 0, 0, 3, 3, 5]), np.array([7, 7, 7, -1, -1, 8]))
    assert (scored["true_removals"], scored["removed_outside_labels"], scored["injected_copies"]) == (
        2,
        1,
        2,
    ), "three members of one injected cluster merged, two unrelated documents merged: 2 true, 1 outside"
    assert scored["recall"] == 1.0 and scored["precision"] == 2 / 3, "recall 2/2 and precision 2/3 by hand"
    names.append("score_closed_form")
    return names
