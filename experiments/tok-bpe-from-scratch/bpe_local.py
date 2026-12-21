"""Two byte-level BPE trainers held to the contract of `llmlab.tokenizers.bpe.train_bpe`.

`train_bpe_rescan` recounts every pair before every merge, in pure Python. `train_bpe_incremental` keeps
the positions of every pair in a linked list of tokens and updates only the neighbours of each merge.
"""

from __future__ import annotations

import heapq
import time
from collections import Counter
from itertools import pairwise

import numpy as np

from llmlab.tokenizers.bpe import BYTE_VOCAB_SIZE, PAIR_COUNT_MIN, BPETrainingError

NO_TOKEN = -1
TIE_TO_SMALLEST_PAIR = 1
TIE_TO_LARGEST_PAIR = -1

Pair = tuple[int, int]


class RescanBoundExceeded(RuntimeError):
    pass


def _raise_if_untrainable(tokens: int, top_count: int, new: int, vocab_size: int) -> None:
    if tokens < 2:
        raise BPETrainingError(f"corpus collapsed to {tokens} token before reaching {vocab_size}")
    if top_count < PAIR_COUNT_MIN:
        raise BPETrainingError(
            f"no pair occurs {PAIR_COUNT_MIN} times at vocabulary {new}; corpus too small for {vocab_size}"
        )


def merge_rescan(ids: list[int], left: int, right: int, new: int) -> list[int]:
    merged: list[int] = []
    consumed_as_right = False
    last = len(ids) - 1
    for index, token in enumerate(ids):
        if consumed_as_right:
            consumed_as_right = False
        elif token == left and index < last and ids[index + 1] == right:
            merged.append(new)
            consumed_as_right = True
        else:
            merged.append(token)
    return merged


def rescan_step(ids: list[int], new: int, vocab_size: int) -> tuple[Pair, list[int]]:
    counts = Counter(pairwise(ids))
    top = max(counts.values(), default=0)
    _raise_if_untrainable(len(ids), top, new, vocab_size)
    left, right = min(pair for pair, count in counts.items() if count == top)
    return (left, right), merge_rescan(ids, left, right, new)


def train_bpe_rescan(data: bytes, vocab_size: int, deadline: float) -> tuple[np.ndarray, np.ndarray]:
    assert vocab_size > BYTE_VOCAB_SIZE, "a BPE vocabulary extends the 256 bytes"
    ids = list(data)
    merges = np.zeros((vocab_size - BYTE_VOCAB_SIZE, 2), dtype=np.int32)
    for new in range(BYTE_VOCAB_SIZE, vocab_size):
        if time.perf_counter() > deadline:
            raise RescanBoundExceeded(f"rescan trainer passed its wall-clock bound at vocabulary {new}")
        merges[new - BYTE_VOCAB_SIZE], ids = rescan_step(ids, new, vocab_size)
    return merges, np.array(ids, dtype=np.int32)


class PairIndex:
    """Tokens as a doubly linked list over their original positions, with the positions of every pair."""

    def __init__(self, data: bytes) -> None:
        size = len(data)
        self.tokens = list(data)
        self.previous = list(range(-1, size - 1))
        self.following = [*range(1, size), NO_TOKEN][:size]
        self.live = size
        self.occurrences: dict[Pair, set[int]] = {}
        for position, pair in enumerate(pairwise(self.tokens)):
            self.occurrences.setdefault(pair, set()).add(position)

    def merge(self, left: int, right: int, new: int) -> set[Pair]:
        """Merges every occurrence from the left; returns the other pairs whose count moved."""
        tokens, previous, following, occurrences = (
            self.tokens,
            self.previous,
            self.following,
            self.occurrences,
        )
        remaining = occurrences[(left, right)]
        moved: set[Pair] = set()
        for position in sorted(remaining):
            if position not in remaining:
                continue
            partner = following[position]
            before, after = previous[position], following[partner]
            remaining.discard(position)
            if before != NO_TOKEN:
                broken, created = (tokens[before], left), (tokens[before], new)
                occurrences[broken].discard(before)
                occurrences.setdefault(created, set()).add(before)
                moved.update((broken, created))
            if after != NO_TOKEN:
                broken, created = (right, tokens[after]), (new, tokens[after])
                occurrences[broken].discard(partner)
                occurrences.setdefault(created, set()).add(position)
                moved.update((broken, created))
                previous[after] = position
            tokens[position], tokens[partner] = new, NO_TOKEN
            following[position] = after
            self.live -= 1
        assert not remaining, "every occurrence of the merged pair is merged or overlapped by a merge"
        del occurrences[(left, right)]
        moved.discard((left, right))
        return moved

    def ids(self) -> np.ndarray:
        tokens = np.array(self.tokens, dtype=np.int32)
        return tokens[tokens != NO_TOKEN]


def _most_frequent(
    heap: list[tuple[int, int, int]], occurrences: dict[Pair, set[int]], tie_sign: int
) -> tuple[Pair, int]:
    for _ in range(len(heap)):
        negative_count, key_left, key_right = heap[0]
        pair = (tie_sign * key_left, tie_sign * key_right)
        if len(occurrences.get(pair, ())) == -negative_count:
            return pair, -negative_count
        heapq.heappop(heap)
    assert not occurrences, "the heap holds a current entry for every pair that still occurs"
    return (NO_TOKEN, NO_TOKEN), 0


def train_bpe_incremental(
    data: bytes, vocab_size: int, tie_sign: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns merges, ids, the token count before each merge and the count of each merged pair."""
    assert vocab_size > BYTE_VOCAB_SIZE, "a BPE vocabulary extends the 256 bytes"
    assert tie_sign in (TIE_TO_SMALLEST_PAIR, TIE_TO_LARGEST_PAIR), "tie_sign orders equally frequent pairs"
    index = PairIndex(data)
    occurrences = index.occurrences
    heap = [(-len(where), tie_sign * left, tie_sign * right) for (left, right), where in occurrences.items()]
    heapq.heapify(heap)
    steps = vocab_size - BYTE_VOCAB_SIZE
    merges = np.zeros((steps, 2), dtype=np.int32)
    tokens_before = np.zeros(steps, dtype=np.int64)
    pair_counts = np.zeros(steps, dtype=np.int64)
    for new in range(BYTE_VOCAB_SIZE, vocab_size):
        (left, right), count = _most_frequent(heap, occurrences, tie_sign)
        _raise_if_untrainable(index.live, count, new, vocab_size)
        step = new - BYTE_VOCAB_SIZE
        merges[step] = (left, right)
        tokens_before[step] = index.live
        pair_counts[step] = count
        for pair in index.merge(left, right, new):
            where = occurrences[pair]
            if where:
                heapq.heappush(heap, (-len(where), tie_sign * pair[0], tie_sign * pair[1]))
            else:
                del occurrences[pair]
    return merges, index.ids(), tokens_before, pair_counts
