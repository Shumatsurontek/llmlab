"""The agents: every version of every use case and every original on this Mac, each with a name, an animal and
a color. An original comes with a character too. A trained version has none until the person writes one, since
what it learned is its character. What the person changed is kept in the database."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

from studio import catalogue, library, measure
from studio.config import Paths
from studio.db import now
from studio.errors import Refused
from studio.projects import Project, list_projects
from studio.swarms import thread
from studio.swarms.colors import CLOSE_COLORS, COLORS
from studio.swarms.limits import (
    AGENT_CHARACTER_CHARS,
    AGENT_NAME_CHARS,
    HEARD_ANSWER_CHARS,
    HEARD_IN_LAST,
    HEARD_QUESTION_CHARS,
    TALK_AGENTS,
)
from studio.trainer import Trainer

ORIGINAL = "original"
ANIMALS = ("owl", "hare", "bird", "hedgehog")
SUGGESTED_TALKERS = 3
NOT_PLAIN = re.compile(r"[`{}<>|\\\n]|\$[^$]+\$|\*\*|__|^\s*(?:#|[-*] |\d+\. )")
ROOM_GB = {"LiquidAI/LFM3-1.7B": 0.4, "LiquidAI/LFM2.5-1.2B-Instruct": 0.4}
MOST_ROOM_GB = 1.2
FREE_ANSWER = "We could meet by the river at noon and see how it goes."
NAME = re.compile(rf"^[^\W\d_]{{2,{AGENT_NAME_CHARS}}}$")

FACES = {thread.EMOJI: "hare", thread.CALL: "hedgehog", thread.LABEL: "owl"}

ORIGINALS = {
    "LiquidAI/LFM3-1.7B": (
        "Otto",
        "owl",
        "Careful and a bit gloomy. Always sees what can go wrong, and wants a plan B.",
    ),
    "Qwen/Qwen3-1.7B": (
        "Mira",
        "hedgehog",
        "Impatient and practical. Hates long talks and wants to decide now.",
    ),
    "LiquidAI/LFM2.5-1.2B-Instruct": (
        "Juno",
        "bird",
        "A dreamer. Loves odd, bold ideas and finds ordinary plans boring.",
    ),
    "Qwen/Qwen3-0.6B": (
        "Pip",
        "hare",
        "Young and curious. Asks the simple questions that nobody dares to ask.",
    ),
}
NAMES = {
    ORIGINAL: ("Nils", "Alma", "Remy", "Tess", "Bruno", "Olga", "Milo", "Greta"),
    thread.WORDS: ("Nora", "Hugo", "Iris", "Basil", "Vera", "Felix", "Ada", "Oscar", "Lena", "Theo"),
    thread.EMOJI: (
        *("Momo", "Kiki", "Zuzu", "Lulu", "Bibi", "Coco", "Fifi", "Toto", "Mimi", "Dodo", "Gigi", "Juju"),
        *("Nini", "Zaza", "Bobo", "Riri", "Yoyo", "Nono", "Vivi", "Didi", "Jojo", "Rara", "Sisi", "Lala"),
    ),
    thread.CALL: ("Dash", "Bolt", "Gizmo", "Ratchet", "Tilt", "Cog", "Lever", "Turbo"),
    thread.LABEL: ("Tally", "Nib", "Stamp", "Tab", "Slot", "Index", "Clip", "Quill"),
}
MORE_CHARACTERS = (
    "Counts every cost. Asks who pays and how long it takes.",
    "Friendly and stubborn. Never gives up a good idea.",
    "Loves facts. Wants an example before believing anything.",
    "Easily amused. Finds the funny side of every plan.",
)


def is_here(agent: dict) -> bool:
    return Path(agent["file"]).is_file()


def memory_gb(model: str, file: Path) -> float:
    """What a model takes while it talks: its file, and the room for the thread, measured on a Mac with the
    room of a conversation. One that was never measured counts as the largest."""
    size = file.stat().st_size / 1e9 if file.is_file() else 0.0
    return size + ROOM_GB.get(model, MOST_ROOM_GB)


def way_of(project: Project) -> str:
    """How a version of this use case can speak: what its training teaches, and nothing else."""
    if project.form.name in (thread.EMOJI, thread.CALL):
        return project.form.name
    return thread.LABEL if project.problems("", FREE_ANSWER) else thread.WORDS


def _pick(names: tuple[str, ...], taken: set[str]) -> str:
    """The first free name, then the same names with a second syllable that no list uses."""
    for ending in ("", "bert", "ette", "ino", "ella", "ard", "son", "wen"):
        for name in names:
            if name + ending not in taken:
                return name + ending
    raise AssertionError("more agents than names")


def _originals(paths: Paths, trainer: Trainer, taken: set[str]) -> list[dict]:
    found = []
    for place, model in enumerate(catalogue.MODELS):
        usual = ("", ANIMALS[place % len(ANIMALS)], MORE_CHARACTERS[place % len(MORE_CHARACTERS)])
        name, animal, character = ORIGINALS.get(model.id, usual)
        name = name or _pick(NAMES[ORIGINAL], taken)
        taken.add(name)
        file = paths.base_gguf(model.id, model.revision)
        if not file.is_file() and trainer.name != "fake":
            continue
        found.append(
            {
                "id": f"{ORIGINAL}:{model.id}",
                "name": name,
                "animal": animal,
                "character": character,
                "way": thread.WORDS,
                "made": f"{model.name}, original",
                "score": None,
                "version": None,
                "use_case": "",
                "system": "",
                "file": str(file),
                "bytes": file.stat().st_size if file.is_file() else None,
                "memory_gb": memory_gb(model.id, file),
                "weight": model.download_gb,
            }
        )
    return found


def _versions(connection: sqlite3.Connection, projects: dict[str, Project], taken: set[str]) -> list[dict]:
    """Names are given in the order the versions were made, deleted ones too, so that none ever changes."""
    found = []
    rows = connection.execute(
        """SELECT v.project, v.number, v.pipeline_id, v.loop, p.config
           FROM versions v JOIN pipelines p ON p.id = v.pipeline_id ORDER BY v.rowid"""
    ).fetchall()
    for row in rows:
        project = projects.get(row["project"])
        if project is None:
            continue
        way = way_of(project)
        name = _pick(NAMES[way], taken)
        taken.add(name)
        exported = library.outputs(connection, row["pipeline_id"], row["loop"]).get("export", {})
        file = Path(exported.get("path") or "missing")
        if not file.is_file():
            continue
        found.append(
            {
                "id": f"{project.id}:{row['number']}",
                "name": name,
                "animal": FACES.get(way, ANIMALS[row["number"] % len(ANIMALS)]),
                "character": "",
                "way": way,
                "made": f"Version {row['number']}, {project.name}",
                "score": None,
                "version": row["number"],
                "use_case": project.id,
                "system": project.training_prompt,
                "file": str(file),
                "bytes": file.stat().st_size,
                "memory_gb": memory_gb(json.loads(row["config"])["model"], file),
                "weight": 0.0,
            }
        )
    return found


def _add_scores(connection: sqlite3.Connection, project: Project, agents: list[dict]) -> None:
    """The latest score of each version on the main test of its use case."""
    rows = connection.execute(
        """SELECT v.number, m.metrics FROM measurements m JOIN versions v USING (project, pipeline_id, loop)
           WHERE m.variant = ? AND m.project = ? AND m.test = ? ORDER BY m.created_at""",
        (measure.TRAINED, project.id, project.main_test),
    ).fetchall()
    scores = {row["number"]: json.loads(row["metrics"]).get(project.main_metric) for row in rows}
    for agent in agents:
        if agent["use_case"] == project.id:
            agent["score"] = scores.get(agent["version"])


def _add_colors(connection: sqlite3.Connection, agents: list[dict]) -> None:
    """Each agent takes, once and for good, the color that the fewest agents of its animal wear,
    and rather one that isn't close to theirs for somebody who confuses red and green."""
    known = {row["id"]: row["color"] for row in connection.execute("SELECT * FROM agent_colors").fetchall()}
    for agent in agents:
        if agent["id"] not in known:
            family = [one for one in agents if one["id"] in known and one["animal"] == agent["animal"]]
            alike, worn = Counter(known[one["id"]] for one in family), Counter(known.values())
            close = Counter(two[1 - side] for two in CLOSE_COLORS for side in (0, 1) if two[side] in alike)
            known[agent["id"]] = min(COLORS, key=lambda color: (alike[color], close[color], worn[color]))
            connection.execute(
                "INSERT OR IGNORE INTO agent_colors VALUES (?, ?)", (agent["id"], known[agent["id"]])
            )
        agent["color"] = known[agent["id"]]


def everyone(connection: sqlite3.Connection, paths: Paths, trainer: Trainer) -> list[dict]:
    """The originals first, because they can talk, then the versions, the newest first."""
    projects = {project.id: project for project in list_projects(paths.projects, paths.own_projects)}
    changed = {row["id"]: row for row in connection.execute("SELECT * FROM agents").fetchall()}
    taken: set[str] = set()
    originals, versions = _originals(paths, trainer, taken), _versions(connection, projects, taken)
    _add_colors(connection, originals + versions)
    agents = originals + versions[::-1]
    known = set()
    for agent in agents:
        agent["older"] = agent["way"] != thread.WORDS and agent["use_case"] in known
        known.add(agent["use_case"])
    for project in projects.values():
        if any(agent["use_case"] == project.id for agent in agents):
            _add_scores(connection, project, agents)
    for agent in agents:
        own = changed.get(agent["id"])
        agent["changed"] = own is not None
        if own is not None:
            agent |= {key: own[key] for key in ("name", "animal", "character")}
    return agents


def _said(connection: sqlite3.Connection, agent: dict) -> dict | None:
    """Its first message in its latest conversation, the nearest to the subject, if it fits on a card."""
    for row in connection.execute(
        """SELECT id, subject, agents FROM conversations WHERE instr(agents, ?) > 0
           ORDER BY created_at DESC LIMIT ?""",
        (json.dumps(agent["id"]), HEARD_IN_LAST),
    ).fetchall():
        seat = [one["id"] for one in json.loads(row["agents"])].index(agent["id"])
        found = connection.execute(
            """SELECT text FROM conversation_messages WHERE conversation = ? AND seat = ? AND ending = 'done'
               AND length(text) <= ? ORDER BY place""",
            (row["id"], seat, HEARD_ANSWER_CHARS),
        ).fetchall()
        plain = [one["text"] for one in found if not NOT_PLAIN.search(one["text"])]
        if plain:
            return {"asked": row["subject"], "answered": plain[0]}
    return None


def _scored(connection: sqlite3.Connection, agent: dict) -> dict | None:
    """An answer to a test, right or wrong. Each agent shows another message. One that talks only shows
    plain words, since a card has two lines and shows the marks of code and lists as they are."""
    if agent["version"] is None:
        rows = connection.execute(
            "SELECT answers FROM measurements WHERE variant = 'original' AND model = ? ORDER BY created_at",
            (agent["id"].removeprefix(f"{ORIGINAL}:"),),
        ).fetchall()
    else:
        rows = connection.execute(
            """SELECT answers FROM measurements JOIN versions USING (project, pipeline_id, loop)
               WHERE variant = ? AND project = ? AND number = ? ORDER BY created_at""",
            (measure.TRAINED, agent["use_case"], agent["version"]),
        ).fetchall()
    short = [
        {"asked": one["question"], "answered": one["answer"]}
        for row in rows
        for one in json.loads(row["answers"])
        if one.get("finished")
        and not one.get("history")
        and 0 < len(one.get("question", "")) <= HEARD_QUESTION_CHARS
        and 0 < len(one["answer"].strip()) <= HEARD_ANSWER_CHARS
        and "</think>" not in one["answer"]
    ]
    if agent["way"] == thread.WORDS:
        short = [one for one in short if not NOT_PLAIN.search(one["answered"].strip())]
    return short[sum(map(ord, agent["id"])) % len(short)] if short else None


def heard(connection: sqlite3.Connection, agent: dict) -> dict | None:
    """Something this agent really said, and what it was told: a message from a conversation when it talks,
    an answer to a test otherwise. Nothing when there is none yet."""
    said = _said(connection, agent) if agent["way"] == thread.WORDS else None
    return said or _scored(connection, agent)


def suggested(agents: list[dict]) -> list[str]:
    """Models that can talk, the largest first, and the specialist with the best score."""
    talkers = [agent for agent in agents if agent["way"] == thread.WORDS]
    talkers.sort(key=lambda agent: -agent["weight"])
    others = [agent for agent in agents if agent["way"] != thread.WORDS]
    others.sort(key=lambda agent: -(agent["score"] or 0))
    chosen = talkers[:SUGGESTED_TALKERS] + others[:1]
    return [agent["id"] for agent in chosen[:TALK_AGENTS]]


def change(
    connection: sqlite3.Connection,
    agents: list[dict],
    agent_id: str,
    *,
    name: str,
    animal: str,
    character: str,
) -> None:
    name, character = name.strip(), " ".join(character.split())
    if agent_id not in {agent["id"] for agent in agents}:
        raise Refused("This agent has no model on this Mac")
    if not NAME.match(name):
        raise Refused(f"A name is one word of 2 to {AGENT_NAME_CHARS} letters")
    if any(agent["name"].lower() == name.lower() for agent in agents if agent["id"] != agent_id):
        raise Refused(f"Another agent is already called {name}. They call each other by name.")
    if animal not in ANIMALS:
        raise Refused("Choose one of the animals shown")
    if len(character) > AGENT_CHARACTER_CHARS:
        raise Refused(f"A character has at most {AGENT_CHARACTER_CHARS} characters")
    connection.execute(
        """INSERT INTO agents VALUES (?, ?, ?, ?, ?) ON CONFLICT (id) DO UPDATE SET name = excluded.name,
           animal = excluded.animal, character = excluded.character, changed_at = excluded.changed_at""",
        (agent_id, name, animal, character, now()),
    )


def forget(connection: sqlite3.Connection, agent_id: str) -> None:
    """Back to the name, the animal and the character it came with."""
    connection.execute("DELETE FROM agents WHERE id = ?", (agent_id,))
