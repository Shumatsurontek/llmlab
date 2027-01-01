"""Where a training stands, so that a job that was stopped goes on from there."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

FOLDER = "trainer"
STATE_NAME = "studio.json"
KEPT_NAME = "kept.safetensors"
CHANCE_NAME = "chance.pt"
PREFIX = "checkpoint-"
TRAINED_PART = ".default."
HEADER_LENGTH_BYTES = 8
MOST_HEADER_BYTES = 16_000_000
FREE_TO_CHANGE = ("gpu", "auto_card", "region", "cores", "memory_gb", "patience", "most_minutes")


def recipe(spec: dict) -> str:
    """What must be the same for a training to go on. The machine and the moment to stop may change. One that
    starts from a trained version also names it, whichever folder holds it."""
    settings = {name: value for name, value in spec["settings"].items() if name not in FREE_TO_CHANGE}
    told = {
        name: spec[name] for name in ("model", "revision", "system", "train", "validation", "most_tokens")
    }
    if "start" in spec:
        told["start"] = spec["start"]["sha"]
    return hashlib.sha256(json.dumps([settings, told], sort_keys=True).encode()).hexdigest()


def write(folder: Path, state: dict, *, spec: dict) -> None:
    """The last file of a checkpoint: without it the checkpoint is incomplete and never used."""
    partial = folder / f"{STATE_NAME}.partial"
    partial.write_text(json.dumps({**state, "recipe": recipe(spec)}, allow_nan=False))
    partial.replace(folder / STATE_NAME)


def latest(spec: dict, jobs: Path) -> tuple[Path, dict] | None:
    """The furthest complete checkpoint that earlier jobs of this training left."""
    wanted, found = recipe(spec), []
    for job in spec["resume"]:
        for file in (jobs / job / FOLDER).glob(f"{PREFIX}*/{STATE_NAME}"):
            state = json.loads(file.read_text())
            if state["recipe"] == wanted:
                found.append((state["step"], file.parent, state))
    if not found:
        return None
    _, folder, state = max(found, key=lambda one: one[0])
    return folder, state


def as_adapter(kept: Path, target: Path) -> None:
    """Writes the best step of a checkpoint as an adapter file. The weights are the same bytes: only their
    names change, from those of a model in memory to those of an adapter on disk."""
    with kept.open("rb") as source:
        length = int.from_bytes(source.read(HEADER_LENGTH_BYTES), "little")
        assert 0 < length <= MOST_HEADER_BYTES, f"{kept.name} says that its header has {length} bytes"
        weights = json.loads(source.read(length))
        weights.pop("__metadata__", None)
        odd = [name for name in weights if name.count(TRAINED_PART) != 1]
        assert weights and not odd, f"{kept.name} holds weights that are not an adapter's: {odd[:3]}"
        renamed = {name.replace(TRAINED_PART, "."): place for name, place in weights.items()}
        header = json.dumps({"__metadata__": {"format": "pt"}, **renamed}).encode()
        header += b" " * (-len(header) % HEADER_LENGTH_BYTES)
        with target.open("wb") as out:
            out.write(len(header).to_bytes(HEADER_LENGTH_BYTES, "little") + header)
            shutil.copyfileobj(source, out)
