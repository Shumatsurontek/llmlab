"""A few public datasets to start from, two for each thing a model can learn.

Their columns, counts, licence and one real row come with the studio, so that the first page opens at once
and offline. `studio.bring.picks` reads them on Hugging Face and writes `chosen.json`.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from studio import hub

FILE = Path(__file__).with_name("chosen.json")
GOALS = ("Sort", "Extract", "Answer", "Call tools", "Write")


@lru_cache(maxsize=1)
def _held() -> dict:
    return json.loads(FILE.read_text(encoding="utf-8"))


def listed() -> dict:
    """Reads nothing outside this Mac."""
    shown = ("goal", "dataset", "config", "name", "by", "says", "rows", "hills", "message", "answer", "same")
    return {
        "goals": list(GOALS),
        "read_on": _held()["read_on"],
        "datasets": [
            {**{key: entry[key] for key in shown}, "language": hub.LANGUAGES.get(entry["config"], "English")}
            for entry in _held()["datasets"]
        ],
    }


def name_of(dataset: str, config: str) -> str:
    """The name of a dataset on the first page. Empty when it isn't there."""
    held = _held()["datasets"]
    return next((e["name"] for e in held if (e["dataset"], e["config"]) == (dataset, config)), "")


def columns_for(dataset: str, config: str, split: str) -> dict | None:
    """The columns that were checked for a dataset of the list."""
    place = (dataset, config, split)
    return next(
        (e["chosen"] for e in _held()["datasets"] if (e["dataset"], e["config"], e["split"]) == place), None
    )
