"""Learn from its mistakes: a version plays new games, code corrects those where it made a mistake, and the
next version learns the corrected games, starting from this one. It is a run like the others, with its own
first steps. Only a use case made from games can offer it, because there code knows every right call."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from studio_gpu import methods

from studio import catalogue, library
from studio.benchmarks import offered
from studio.benchmarks.offered import Benchmark
from studio.config import Paths
from studio.errors import Refused, StudioError
from studio.games import opening
from studio.limits import GAME_SECONDS, HELD_OUT_GAMES, MAX_ROUNDS, MISTAKE_GAMES
from studio.projects import Project
from studio.settings import MACHINE_ONLY, STARTING_SETTINGS, TrainSettings

ASKED = "mistakes"
BENCHMARKS = ("crafting", "gsm8k")
OUTSIDE = ("gsm8k", "arc-easy")
SAME = ("method", "lora_rank")
ONLY_GAMES = "Only a version trained on the crafting game can do this: there, code knows every right call."
ONLY_LORA = "Only a version trained with LoRA can go on from where it is."
NO_FILE = "Its model file is no longer on this Mac."
NO_WEIGHTS = "Its trained weights are no longer on this Mac."
NOT_SCORED = "Wait for its scores first."
ELSEWHERE = "It was made in the other mode of the studio."
TOO_MANY = f"Its line already learned from its mistakes {MAX_ROUNDS} times, the most allowed."
GOES_ON = "It goes on from version {version}, so its method and its size stay the same."


def game(project: Project) -> Benchmark | None:
    """The game whose mistakes code can correct, or nothing."""
    found = offered.game_of(project.suggested_benchmarks)
    return found if found is not None and project.training_prompt == opening.RULES else None


def weights(paths: Paths, asked: dict) -> Path:
    return paths.run_dir(asked["pipeline_id"], asked["loop"]) / "adapter"


def start_of(paths: Paths, asked: dict) -> dict:
    """What a training needs to go on from a version. Its print makes this training unlike any other."""
    folder = weights(paths, asked)
    if not all((folder / name).is_file() for name in methods.ADAPTER_FILES):
        raise StudioError(f"The trained weights of version {asked['version']} are no longer on this Mac.")
    digest = hashlib.sha256()
    for name in methods.ADAPTER_FILES:
        digest.update((folder / name).read_bytes())
    return {"folder": str(folder), "sha": digest.hexdigest()}


def line(connection: sqlite3.Connection, asked: dict | None) -> list[dict]:
    """The version a run goes on from, then those it came from itself, up to one that learned from none."""
    found: list[dict] = []
    for _ in range(MAX_ROUNDS + 1):
        if asked is None:
            return found
        found.append(asked)
        row = connection.execute(
            "SELECT config FROM pipelines WHERE id = ?", (asked["pipeline_id"],)
        ).fetchone()
        asked = json.loads(row["config"]).get(ASKED)
    raise AssertionError(f"a line of versions is longer than {MAX_ROUNDS}")


def learned(connection: sqlite3.Connection, project: Project, asked: dict) -> set[str]:
    """The names of every game behind a version, with those of the versions it came from."""
    names: set[str] = set()
    for one in line(connection, asked):
        data = library.outputs(connection, one["pipeline_id"], one["loop"])["approve"]["version"]
        row = connection.execute(
            "SELECT rows FROM datasets WHERE project = ? AND version = ?", (project.id, data)
        ).fetchone()
        names |= {example.get("conversation", "") for example in json.loads(row["rows"])}
    return names


def _refusal(
    connection: sqlite3.Connection, paths: Paths, trainer: str, project: Project, version: dict
) -> str:
    if game(project) is None:
        return ONLY_GAMES
    made = connection.execute(
        "SELECT trainer FROM pipelines WHERE id = ?", (version["pipeline_id"],)
    ).fetchone()
    if made["trainer"] != trainer:
        return ELSEWHERE
    if version["settings"]["method"] != methods.LORA:
        return ONLY_LORA
    if version["state"] not in ("scored", "scored aside"):
        return NOT_SCORED
    if not version["on_this_mac"]:
        return NO_FILE
    if not all((weights(paths, version) / name).is_file() for name in methods.ADAPTER_FILES):
        return NO_WEIGHTS
    return TOO_MANY if len(line(connection, _asked(version))) >= MAX_ROUNDS else ""


def _asked(version: dict) -> dict:
    return {name: version[name] for name in ("pipeline_id", "loop", "version", "train_job")}


def seconds(model: str, games: int) -> int:
    """As timed on this Mac with Qwen3 1.7B, four games at a time."""
    return round(games * GAME_SECONDS * catalogue.model(model).answering_time)


def offer(
    connection: sqlite3.Connection, paths: Paths, trainer: str, project: Project, pipeline_id: str, loop: int
) -> dict:
    """Whether a version can learn from its mistakes, why not in one sentence, and what starting takes."""
    version = _version(connection, paths, project, pipeline_id, loop)
    return {
        "refusal": _refusal(connection, paths, trainer, project, version),
        "games": MISTAKE_GAMES,
        "seconds": seconds(version["model"], MISTAKE_GAMES),
        "held_out": HELD_OUT_GAMES,
    }


def _version(
    connection: sqlite3.Connection, paths: Paths, project: Project, pipeline_id: str, loop: int
) -> dict:
    everyone = library.models(connection, paths, project)
    found = next((v for v in everyone if (v["pipeline_id"], v["loop"]) == (pipeline_id, loop)), None)
    if found is None:
        raise StudioError("There is no such version")
    return found


def config(
    connection: sqlite3.Connection, paths: Paths, trainer: str, project: Project, pipeline_id: str, loop: int
) -> dict:
    """The run that makes the next version, with the settings that were measured. The machine is the one that
    trained this version, and the person can change it with the price."""
    version = _version(connection, paths, project, pipeline_id, loop)
    refusal = _refusal(connection, paths, trainer, project, version)
    if refusal:
        raise Refused(refusal)
    before = version["settings"]
    made = connection.execute(
        "SELECT config FROM pipelines WHERE id = ?", (version["pipeline_id"],)
    ).fetchone()
    readers = {name: json.loads(made["config"])[name] for name in ("writer_model", "pilot_model")}
    settings = STARTING_SETTINGS.model_copy(
        update={
            **{name: before[name] for name in (*MACHINE_ONLY, *SAME)},
            **{"epochs": 1, "learning_rate": 1e-4, "batch_size": 4},
            **{"keep": "last_step", "patience": 0, "checks": 4},
        }
    )
    return {
        "model": version["model"],
        "settings": TrainSettings.model_validate(settings.model_dump()).model_dump(),
        "score_tests": True,
        "keep_weights": False,
        "benchmarks": list(BENCHMARKS),
        "new_examples": 0,
        "focus": "",
        "claude_ceiling_usd": 0.0,
        **readers,
        ASKED: _asked(version),
    }


def refuse_other_settings(config: dict, settings: TrainSettings) -> str:
    """An add-on that goes on learning keeps its shape."""
    asked = config.get(ASKED)
    if asked is None:
        return ""
    same = all(getattr(settings, name) == config["settings"][name] for name in SAME)
    return "" if same else GOES_ON.format(version=asked["version"])
