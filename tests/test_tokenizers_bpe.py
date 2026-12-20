from __future__ import annotations

from collections import Counter
from itertools import pairwise

import numpy as np
import pytest

from llmlab.tokenizers.bpe import (
    BPETokenizer,
    BPETrainingError,
    apply_merges,
    merge_pair,
    token_bytes,
    train_bpe,
)

CORPUS = (
    "the quick brown fox jumps over the lazy dog. "
    "she sells sea shells by the sea shore; the shells she sells are sea shells. "
    "aaaa bbbb aaaa abab abab élève naïve 日本語 🙂 "
) * 40


def reference_train(data: bytes, vocab_size: int) -> tuple[list[tuple[int, int]], list[int]]:
    ids = list(data)
    merges = []
    for new in range(256, vocab_size):
        counts = Counter(pairwise(ids))
        top = max(counts.values())
        pair = min(pair for pair, count in counts.items() if count == top)
        merges.append(pair)
        merged, index = [], 0
        while index < len(ids):
            if index + 1 < len(ids) and (ids[index], ids[index + 1]) == pair:
                merged.append(new)
                index += 2
            else:
                merged.append(ids[index])
                index += 1
        ids = merged
    return merges, ids


def test_parity_with_a_rescan_per_merge_reference_on_merges_and_encoding():
    data = CORPUS.encode("utf-8")
    merges, ids = train_bpe(data, 256 + 100)
    reference_merges, reference_ids = reference_train(data, 256 + 100)
    assert [tuple(pair) for pair in merges.tolist()] == reference_merges
    assert ids.tolist() == reference_ids


def test_closed_form_overlapping_pair_merges_greedily_from_the_left():
    ids = np.array([97] * 5 + [98] + [97] * 4, dtype=np.int32)
    assert merge_pair(ids, 97, 97, 256).tolist() == [256, 256, 97, 98, 256, 256]


def test_merge_of_an_absent_pair_returns_the_sequence_unchanged():
    ids = np.array([1, 2, 3], dtype=np.int32)
    assert merge_pair(ids, 3, 1, 256).tolist() == [1, 2, 3]


def test_encoding_new_text_with_trained_merges_equals_training_time_encoding():
    data = CORPUS.encode("utf-8")
    merges, ids = train_bpe(data, 256 + 100)
    assert apply_merges(data, merges).tolist() == ids.tolist()


@pytest.mark.parametrize("text", ["", "a", "the sea shells", "élève 日本語 🙂", "unseen: zzzqqq\n\t{}"])
def test_roundtrip_is_lossless_including_text_never_seen_in_training(text):
    merges, _ = train_bpe(CORPUS.encode("utf-8"), 256 + 100)
    tokenizer = BPETokenizer(merges)
    assert tokenizer.vocab_size == 356
    assert tokenizer.decode(tokenizer.encode(text)) == text
    assert all(0 <= token < tokenizer.vocab_size for token in tokenizer.encode(text))


def test_bpe_compresses_the_training_corpus():
    data = CORPUS.encode("utf-8")
    _, ids = train_bpe(data, 256 + 100)
    assert ids.size < 0.6 * len(data)


def test_every_token_expands_to_the_concatenation_of_its_parts():
    merges, _ = train_bpe(CORPUS.encode("utf-8"), 256 + 20)
    table = token_bytes(merges)
    for offset, (left, right) in enumerate(merges.tolist()):
        assert table[256 + offset] == table[left] + table[right]


def test_corpus_too_small_for_the_requested_vocabulary_raises_instead_of_stopping_early():
    with pytest.raises(BPETrainingError, match="corpus too small"):
        train_bpe(b"abcdefgh", 300)
