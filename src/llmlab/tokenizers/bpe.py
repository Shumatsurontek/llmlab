"""Byte-level BPE: train merges on bytes, apply them in order.

Each step merges the most frequent adjacent pair. Counts include overlapping occurrences (`aaa` holds the
pair `aa` twice). Ties go to the smallest `(left, right)` pair. Merging is greedy from the left, so `aaa`
becomes `[aa, a]`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

BYTE_VOCAB_SIZE = 256
PAIR_COUNT_MIN = 2


class BPETrainingError(ValueError):
    pass


def merge_pair(ids: np.ndarray, left: int, right: int, new: int) -> np.ndarray:
    if ids.size < 2:
        return ids
    hits = np.flatnonzero((ids[:-1] == left) & (ids[1:] == right))
    if hits.size == 0:
        return ids
    if left == right:
        order = np.arange(hits.size)
        starts_run = np.ones(hits.size, dtype=bool)
        starts_run[1:] = np.diff(hits) != 1
        run_start = np.maximum.accumulate(np.where(starts_run, order, 0))
        hits = hits[(order - run_start) % 2 == 0]
    merged = ids.copy()
    merged[hits] = new
    keep = np.ones(ids.size, dtype=bool)
    keep[hits + 1] = False
    return merged[keep]


def most_frequent_pair(ids: np.ndarray, vocab_size: int) -> tuple[int, int, int]:
    codes = ids[:-1].astype(np.int64) * vocab_size + ids[1:]
    unique, counts = np.unique(codes, return_counts=True)
    best = int(np.argmax(counts))
    return int(unique[best] // vocab_size), int(unique[best] % vocab_size), int(counts[best])


def train_bpe(data: bytes, vocab_size: int) -> tuple[np.ndarray, np.ndarray]:
    assert vocab_size > BYTE_VOCAB_SIZE, "a BPE vocabulary extends the 256 bytes"
    ids = np.frombuffer(data, dtype=np.uint8).astype(np.int32)
    merges = np.zeros((vocab_size - BYTE_VOCAB_SIZE, 2), dtype=np.int32)
    for new in range(BYTE_VOCAB_SIZE, vocab_size):
        if ids.size < 2:
            raise BPETrainingError(f"corpus collapsed to {ids.size} token before reaching {vocab_size}")
        left, right, count = most_frequent_pair(ids, vocab_size)
        if count < PAIR_COUNT_MIN:
            raise BPETrainingError(
                f"no pair occurs {PAIR_COUNT_MIN} times at vocabulary {new}; "
                f"corpus too small for {vocab_size}"
            )
        merges[new - BYTE_VOCAB_SIZE] = (left, right)
        ids = merge_pair(ids, left, right, new)
    return merges, ids


def apply_merges(data: bytes, merges: np.ndarray) -> np.ndarray:
    ids = np.frombuffer(data, dtype=np.uint8).astype(np.int32)
    for offset, (left, right) in enumerate(merges.tolist()):
        ids = merge_pair(ids, left, right, BYTE_VOCAB_SIZE + offset)
    return ids


def token_bytes(merges: np.ndarray) -> list[bytes]:
    table = [bytes([value]) for value in range(BYTE_VOCAB_SIZE)]
    for left, right in merges.tolist():
        table.append(table[left] + table[right])
    return table


class BPETokenizer:
    def __init__(self, merges: np.ndarray) -> None:
        assert merges.ndim == 2 and merges.shape[1] == 2, "merges is an (n, 2) array of token ids"
        self.merges = merges
        self.vocab_size = BYTE_VOCAB_SIZE + merges.shape[0]
        self._table = token_bytes(merges)

    def encode(self, text: str) -> list[int]:
        return apply_merges(text.encode("utf-8"), self.merges).tolist()

    def decode(self, ids: Sequence[int]) -> str:
        return b"".join(self._table[token] for token in ids).decode("utf-8")
