"""Makes a use case from games: a perfect player's calls to learn, and single moments of other games as its
test. Whole games are played by the benchmark, on games that are in neither."""

from __future__ import annotations

import random
import shutil
import sqlite3

from studio import examples
from studio.config import PROJECT_FILE, Paths
from studio.db import now, transaction
from studio.errors import Refused, StudioError
from studio.games import opening, rules
from studio.games.worlds import batch
from studio.projects import load_project
from studio.traces import lengths, share, usecase

NAME, PROJECT = "Crafting player", "crafting-player"
GOAL = "Play the crafting game: look recipes up, craft in the right order, and end the game when it is won."
AMOUNTS = (500, 1000, 2000)
TEST_SEED, TEST_GAMES = 23, 100
KINDS = {list: "list", str: "text", int: "integer", dict: "object"}
TOOLS = {tool: {name: KINDS[kind] for name, kind in given.items()} for tool, given in rules.TOOLS.items()}
SOURCE = "the call of a perfect player"
NOTE = (
    f"One moment of {TEST_GAMES} games that it never studied. The right call is the one that a perfect "
    "player makes."
)
CAUTION = "The next call counts one right answer, and another call can be good too."


def _conversation(game: dict, *, last: int | None = None) -> dict:
    """A game up to one of its turns, or to its end. Every call in it is an answer to learn."""
    turns = opening.perfect(game["book"], game["task"])[: None if last is None else last + 1]
    *earlier, (message, call) = turns
    history = [
        {"role": role, "content": text}
        for turn in earlier
        for role, text in zip(("user", "assistant"), turn, strict=True)
    ]
    return {
        "conversation": game["task"]["id"],
        "history": history,
        "learned": list(range(1, len(history), 2)),
        "question": message,
        "answer": call,
        "topic": f"Recipe depth {game['task']['depth']}",
        "language": "",
    }


def _moments() -> list[dict]:
    """One turn of each test game, drawn once and for all."""
    rng, found = random.Random(TEST_SEED), []
    for game in batch(TEST_SEED, TEST_GAMES):
        turns = len(opening.perfect(game["book"], game["task"]))
        row = _conversation(game, last=rng.randrange(turns))
        found.append({"prompt": row["question"], "history": row["history"], "reference": row["answer"]})
    return found


def _longest(rows: list[dict]) -> int:
    """The tokens of the longest game, for the model that needs the most."""
    said = [
        [
            ("system", opening.RULES),
            *((turn["role"], turn["content"]) for turn in row["history"]),
            ("user", row["question"]),
            ("assistant", row["answer"]),
        ]
        for row in rows
    ]
    texts = list(dict.fromkeys(text for messages in said for _, text in messages))
    counted = dict(zip(texts, lengths.most(texts), strict=True))
    return share.TOKENS_KEPT_FREE + max(
        lengths.of_messages([(role, counted[text]) for role, text in messages]) for messages in said
    )


def made(paths: Paths) -> str | None:
    """The use case that these games already made, to open it instead of making another."""
    return PROJECT if (paths.own_projects / PROJECT / PROJECT_FILE).is_file() else None


def create(connection: sqlite3.Connection, paths: Paths, *, seed: int, games: int) -> dict:
    """The use case and its examples, which wait for approval like any other."""
    if games not in AMOUNTS:
        raise StudioError(f"Choose {', '.join(map(str, AMOUNTS))} games")
    if made(paths):
        raise Refused(f"These games already made a use case, {NAME}")
    rows, test = [_conversation(game) for game in batch(seed, games)], _moments()
    shape = usecase.Shape(kind=usecase.CALLS, tools=TOOLS, values={}, labels=(), problem="")
    with usecase.new_folder(paths, NAME) as (folder, project_id):
        assert project_id == PROJECT, project_id
        usecase.save(
            folder,
            shape,
            name=NAME,
            goal=GOAL,
            about={"benchmarks": {"suggested": ["crafting"]}},
            writing={
                "examples": 0,
                "languages": [],
                "instructions": GOAL,
                "themes": [],
                "topics": usecase.shares_of([row["topic"] for row in rows]),
            },
            question_chars=max(len(row["question"]) for row in [*rows, *_as_rows(test)]),
            tokens=usecase.room_for(_longest([*rows, *_as_rows(test)])),
            system=opening.RULES,
            prompt=opening.RULES,
            shown=list(opening.solved()),
            learnt=[answer for row in rows for answer in usecase.taught(row)],
            test=test,
            source=SOURCE,
            test_name="Next call",
            note=NOTE,
            caution=CAUTION,
        )
    try:
        project = load_project(paths.own_projects, project_id)
        batch_id = f"{examples.GAMES}-{project_id}"
        with transaction(connection):
            if connection.execute("SELECT 1 FROM batches WHERE id = ?", (batch_id,)).fetchone():
                raise Refused("The examples of this use case are already here")
            connection.execute(
                "INSERT INTO batches VALUES (?, ?, NULL, NULL, ?, '', '', 0, ?, 0, ?)",
                (batch_id, project_id, examples.GAMES, len(rows), now()),
            )
            examples.add(connection, project_id, batch_id=batch_id, source=examples.GAMES, rows=rows)
            checked = examples.recheck(connection, project, writer="claude")
    except BaseException:
        shutil.rmtree(paths.own_projects / project_id)
        raise
    return {"project": project_id, "added": len(rows), "test": len(test), **checked}


def _as_rows(test: list[dict]) -> list[dict]:
    return [{**row, "question": row["prompt"], "answer": row["reference"]} for row in test]
