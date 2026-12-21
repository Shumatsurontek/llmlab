"""Experimental corpus: a pool of real documents, injected near-duplicate copies with exact labels.

A copy keeps the whitespace of its source and replaces each word, independently with probability
`substitution_rate`, by a different word drawn uniformly from the vocabulary of the unique training
documents. A word is a maximal run of non-whitespace bytes, the same definition as `bytes.split`.
"""

import re
from dataclasses import dataclass

import numpy as np

SEPARATOR = b"\x00"
WORD = re.compile(rb"\S+")


class CorpusError(RuntimeError):
    pass


@dataclass(frozen=True, kw_only=True)
class Corpus:
    """Training documents in corpus order; `group` is the injected cluster of each one, -1 outside any."""

    documents: tuple[bytes, ...]
    group: np.ndarray
    is_copy: np.ndarray
    sources: tuple[bytes, ...]
    heldout_candidates: tuple[bytes, ...]
    words_copied: int
    words_substituted: int


def stored_bytes(documents: tuple[bytes, ...] | list[bytes]) -> int:
    return sum(len(document) + len(SEPARATOR) for document in documents)


def joined(documents: tuple[bytes, ...] | list[bytes]) -> bytes:
    return b"".join(document + SEPARATOR for document in documents)


def eligible_documents(raw: bytes, params: dict) -> list[bytes]:
    pool = raw.split(SEPARATOR)[: params["pool_documents"]]
    return [doc for doc in pool if params["words_min"] <= len(doc.split()) <= params["words_max"]]


def substitute_words(
    document: bytes, rate: float, vocabulary: list[bytes], rank: dict[bytes, int], rng: np.random.Generator
) -> tuple[bytes, int]:
    """The copy and its number of substituted words; every word of `document` must be in `vocabulary`."""
    words = list(WORD.finditer(document))
    chosen = np.flatnonzero(rng.random(len(words)) < rate)
    draws = rng.integers(0, len(vocabulary) - 1, size=chosen.size)
    pieces, cursor = [], 0
    for position, draw in zip(chosen.tolist(), draws.tolist(), strict=True):
        word = words[position]
        pieces += [document[cursor : word.start()], vocabulary[draw + (draw >= rank[word.group()])]]
        cursor = word.end()
    copy = b"".join([*pieces, document[cursor:]])
    assert len(copy.split()) == len(words), "a substitution must keep the number of words"
    return copy, int(chosen.size)


def _unique_training_documents(candidates: list[bytes], target_bytes: int) -> list[bytes]:
    sizes = np.cumsum([len(document) + len(SEPARATOR) for document in candidates])
    if sizes.size == 0 or sizes[-1] < target_bytes:
        raise CorpusError(
            f"the pool holds {int(sizes[-1]) if sizes.size else 0} bytes, {target_bytes} needed"
        )
    return candidates[: int(np.searchsorted(sizes, target_bytes)) + 1]


def build(raw: bytes, params: dict, seed: int) -> Corpus:
    rng = np.random.default_rng(seed)
    pool = eligible_documents(raw, params)
    if len(pool) <= params["validation_documents"]:
        raise CorpusError(f"{len(pool)} eligible documents cannot hold out {params['validation_documents']}")
    order = rng.permutation(len(pool)).tolist()
    heldout = [pool[index] for index in order[: params["validation_documents"]]]
    unique = _unique_training_documents(
        [pool[index] for index in order[params["validation_documents"] :]], params["unique_train_bytes"]
    )
    vocabulary = sorted({word for document in unique for word in document.split()})
    rank = {word: index for index, word in enumerate(vocabulary)}
    share = params["duplicate_share"]
    target_bytes = share / (1.0 - share) * stored_bytes(unique)
    copies: list[bytes] = []
    copy_group: list[int] = []
    words_copied = words_substituted = duplicate_bytes = 0
    for source_id, source in enumerate(unique):
        if duplicate_bytes >= target_bytes:
            break
        for _ in range(params["copies_per_source"]):
            copy, substituted = substitute_words(source, params["substitution_rate"], vocabulary, rank, rng)
            copies.append(copy)
            copy_group.append(source_id)
            words_copied += len(source.split())
            words_substituted += substituted
            duplicate_bytes += len(copy) + len(SEPARATOR)
    if duplicate_bytes < target_bytes:
        raise CorpusError(f"every unique document is a source and copies are still under {share} of bytes")
    sources = len(set(copy_group))
    documents = unique + copies
    group = np.array([*(i if i < sources else -1 for i in range(len(unique))), *copy_group])
    is_copy = np.arange(len(documents)) >= len(unique)
    shuffled = rng.permutation(len(documents))
    return Corpus(
        documents=tuple(documents[index] for index in shuffled.tolist()),
        group=group[shuffled],
        is_copy=is_copy[shuffled],
        sources=tuple(unique[:sources]),
        heldout_candidates=tuple(heldout),
        words_copied=words_copied,
        words_substituted=words_substituted,
    )


def substituted_word_counts(copy: bytes, source: bytes) -> tuple[int, int]:
    """Words that differ at the same position, and words compared; the two must have as many words."""
    ours, theirs = copy.split(), source.split()
    assert len(ours) == len(theirs), "a copy must have as many words as its source"
    return sum(a != b for a, b in zip(ours, theirs, strict=True)), len(theirs)


def verify(seed: int) -> list[str]:
    """Closed-form checks of the substitution on a hand-built document."""
    rng = np.random.default_rng(seed)
    vocabulary = sorted(b"w%04d" % index for index in range(2000))
    rank = {word: index for index, word in enumerate(vocabulary)}
    gaps = (b" ", b"\n", b"  ", b"\t\n")
    document = b"".join(vocabulary[index] + gaps[index % len(gaps)] for index in range(1000))
    assert [found.group() for found in WORD.finditer(document)] == document.split(), (
        "the word pattern and bytes.split must cut the same words"
    )
    untouched, none = substitute_words(document, 0.0, vocabulary, rank, rng)
    assert (untouched, none) == (document, 0), "rate 0 must return the document itself"
    everything, count = substitute_words(document, 1.0, vocabulary, rank, rng)
    assert count == 1000 and substituted_word_counts(everything, document) == (1000, 1000), (
        "rate 1 must replace every word by a different one"
    )
    trio = [b"a", b"b", b"c"]
    repeated = b" ".join(trio[index % 3] for index in range(1200))
    replaced, count = substitute_words(
        repeated, 1.0, trio, {word: index for index, word in enumerate(trio)}, rng
    )
    assert substituted_word_counts(replaced, repeated) == (1200, 1200), (
        "with three words, rate 1 must still never draw the word it replaces"
    )
    after_a = replaced.split()[0::3]
    assert abs(after_a.count(b"b") / 400 - 0.5) < 0.1, "the two other words must be drawn equally often"
    copy, count = substitute_words(document, 0.2, vocabulary, rank, rng)
    assert substituted_word_counts(copy, document) == (count, 1000), (
        "the reported number of substitutions must equal the number of words that differ"
    )
    assert WORD.sub(b"", copy) == WORD.sub(b"", document), "a copy must keep the whitespace of its source"
    assert set(copy.split()) <= set(vocabulary), "a substituted word must come from the vocabulary"
    assert abs(count / 1000 - 0.2) < 0.05, "1,000 draws at rate 0.2 must give 0.2 within 4 standard errors"
    return ["substitution_keeps_layout_and_replaces_the_counted_words"]
