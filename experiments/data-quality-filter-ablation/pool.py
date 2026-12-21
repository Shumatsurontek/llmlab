"""Labelled document pools built from the pinned corpus: every source document has exactly one role.

Eligible documents are the distinct documents of the file whose word count lies in `[words_min, words_max]`
and that hold at least `letter_runs_min` letter runs. A seeded permutation of them is cut, in this order,
into: pilot clean, pilot noise sources, validation, classifier-train clean, classifier-train noise sources,
language-model clean, language-model noise sources. A part is its clean documents followed by one noise
document per noise source; noise types are dealt in turn, so each type has the same number of documents.
"""

from dataclasses import dataclass
from fractions import Fraction

import noise
import numpy as np

SEPARATOR = b"\x00"
CLEAN = "clean"
PARTS = ("pilot", "classifier_train", "lm")
ROLE_STREAM = 0
PART_STREAMS = {"pilot": 1, "classifier_train": 2, "lm": 3}


class PoolError(RuntimeError):
    pass


@dataclass(frozen=True, kw_only=True)
class Part:
    """Documents of one part with their ground truth; `source` indexes the eligible documents."""

    documents: tuple[bytes, ...]
    kinds: tuple[str, ...]
    source: tuple[int, ...]

    @property
    def is_noise(self) -> np.ndarray:
        return np.array([kind != CLEAN for kind in self.kinds])


def eligible_documents(raw: bytes, params: dict) -> list[bytes]:
    distinct = dict.fromkeys(raw.split(SEPARATOR))
    return [
        document
        for document in distinct
        if params["words_min"] <= len(document.split()) <= params["words_max"]
        and len(noise.LETTER_RUN.findall(document)) >= params["letter_runs_min"]
    ]


def noise_count(documents: int, params: dict) -> int:
    count = Fraction(str(params["noise_share"])) * documents
    types = len(params["noise_types"])
    if count.denominator != 1 or count % types != 0:
        raise PoolError(
            f"{documents} documents at noise share {params['noise_share']} do not give a whole number "
            f"of noise documents per type ({types} types)"
        )
    return int(count)


def assign_roles(eligible: int, params: dict, seed: int) -> dict[str, np.ndarray]:
    sizes: dict[str, int] = {}
    for part in PARTS:
        noisy = noise_count(params[f"{part}_documents"], params)
        sizes[f"{part}_clean"] = params[f"{part}_documents"] - noisy
        sizes[f"{part}_noise"] = noisy
        if part == "pilot":
            sizes["validation"] = params["validation_documents"]
    needed = sum(sizes.values())
    if needed > eligible:
        raise PoolError(f"the roles need {needed} documents, only {eligible} are eligible")
    order = np.random.default_rng([seed, ROLE_STREAM]).permutation(eligible)
    bounds = np.cumsum([0, *sizes.values()])
    return {role: order[bounds[i] : bounds[i + 1]] for i, role in enumerate(sizes)}


def build_part(
    part: str,
    eligible: list[bytes],
    roles: dict[str, np.ndarray],
    params: dict,
    noise_params: dict,
    seed: int,
) -> Part:
    rng = np.random.default_rng([seed, PART_STREAMS[part]])
    clean = roles[f"{part}_clean"].tolist()
    sources = roles[f"{part}_noise"].tolist()
    types = params["noise_types"]
    kinds = [types[position % len(types)] for position in range(len(sources))]
    generated = [
        noise.generate(kind, eligible[index], noise_params, rng)
        for kind, index in zip(kinds, sources, strict=True)
    ]
    return Part(
        documents=(*(eligible[index] for index in clean), *generated),
        kinds=(*[CLEAN] * len(clean), *kinds),
        source=(*clean, *sources),
    )


def stored_bytes(documents: list[bytes] | tuple[bytes, ...]) -> int:
    return sum(len(document) + len(SEPARATOR) for document in documents)


def joined(documents: list[bytes] | tuple[bytes, ...]) -> bytes:
    return b"".join(document + SEPARATOR for document in documents)


def composition(part: Part, kept: np.ndarray) -> dict:
    """Documents, stored bytes and the share of those bytes per ground-truth kind among the kept ones."""
    documents = [document for document, keep in zip(part.documents, kept.tolist(), strict=True) if keep]
    kinds = [kind for kind, keep in zip(part.kinds, kept.tolist(), strict=True) if keep]
    total = stored_bytes(documents)
    by_kind = dict.fromkeys((CLEAN, *noise.NOISE_TYPES), 0)
    for document, kind in zip(documents, kinds, strict=True):
        by_kind[kind] += len(document) + len(SEPARATOR)
    return {
        "documents": len(documents),
        "bytes": total,
        "byte_share": {kind: size / total for kind, size in by_kind.items()},
    }


def verify(
    parts: dict[str, Part], roles: dict[str, np.ndarray], eligible: list[bytes], params: dict
) -> list[str]:
    """Check the invariants of the built pool and return the names of those that hold."""
    assert len(set(eligible)) == len(eligible), "eligible documents must be distinct byte strings"
    everything = np.concatenate(list(roles.values()))
    assert len(set(everything.tolist())) == everything.size, "a source document must have exactly one role"
    types = params["noise_types"]
    for name, part in parts.items():
        counts = {kind: part.kinds.count(kind) for kind in (CLEAN, *types)}
        noisy = len(part.documents) - counts[CLEAN]
        assert Fraction(noisy, len(part.documents)) == Fraction(str(params["noise_share"])), (
            f"part {name} must hold exactly the stated share of noise documents"
        )
        assert len({counts[kind] for kind in types}) == 1, f"part {name} must hold as many documents per type"
        own = set(roles[f"{name}_clean"].tolist()) | set(roles[f"{name}_noise"].tolist())
        assert set(part.source) == own, f"part {name} must be built from the sources of its own roles only"
    held_out = set(roles["validation"].tolist())
    used = {index for part in parts.values() for index in part.source}
    assert not held_out & used, "a validation document must be neither in a pool nor the source of noise"
    held_out_text = {eligible[index] for index in held_out}
    assert not held_out_text & {document for part in parts.values() for document in part.documents}, (
        "no pool document may be byte-identical to a validation document"
    )
    assert not set(parts["classifier_train"].source) & set(parts["lm"].source), (
        "the classifier must not be trained on a source document of the pool it is scored on"
    )
    assert not set(parts["pilot"].source) & (
        set(parts["classifier_train"].source) | set(parts["lm"].source)
    ), "a pilot document must be excluded from every later part"
    return [
        "pool: every part holds exactly the stated noise share, equally split between the noise types",
        "pool: pilot, validation, classifier-train and language-model parts are disjoint by source document",
        "pool: no validation document is in a pool or the source of a noise document",
    ]
