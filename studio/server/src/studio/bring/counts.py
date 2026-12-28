"""How many rows hold each value, counted by Hugging Face on the whole dataset when it has done it."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from studio import hub
from studio.errors import StudioError

LABELLED = ("string_label", "class_label", "bool")


@dataclass(frozen=True, kw_only=True)
class Counted:
    """`rows` is how many were counted, and `whole` whether that is all of them."""

    values: dict[str, int]
    rows: int
    whole: bool


def of_the_whole(dataset: str, config: str, split: str) -> dict[str, Counted]:
    """Each column of labels that Hugging Face has counted. Empty when it has no count for this part, or
    failed to make it: the page then counts the rows it reads."""
    try:
        told = hub._json(f"{hub.VIEWER}/statistics", dataset=dataset, config=config, split=split)
    except hub.Unreachable:
        raise
    except StudioError:
        return {}
    return {
        column["column_name"]: Counted(
            values={str(name): count for name, count in column["column_statistics"]["frequencies"].items()},
            rows=told["num_examples"],
            whole=not told.get("partial"),
        )
        for column in told["statistics"]
        if column["column_type"] in LABELLED and column["column_statistics"].get("frequencies")
    }


def of_values(values: Iterable[str]) -> Counted:
    held = Counter(values)
    return Counted(values=dict(held), rows=held.total(), whole=False)
