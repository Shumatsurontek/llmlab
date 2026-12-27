"""One game as a use case: its saved games, scored again from the calls, its games to learn from, and the
version trained outside the studio, which comes in only when the person asks."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import subprocess
import threading
import tomllib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from studio import catalogue, measure
from studio.benchmarks import offered
from studio.config import GAME_FILE, Paths
from studio.errors import Refused, StudioError
from studio.games import rules, teach, worlds
from studio.model_file import SPARE_BYTES
from studio.projects import PROJECT_ID, read_lines

SIDES = ("original", "trained")
THROUGH = "through-the-studio"
THROUGH_SIDES = (*SIDES, "outside")
LOOP, TURNS, WRONG, FINISHED = "loop", "turns", "format", "finished"
PAGE = 50
COPY_SECONDS = 120
CHUNK = 1 << 20
MODEL_FILE = "model.gguf"
ABOUT_FILE = "version.json"
MIDDLE_DEPTH = 3
SHORT_GAME = 10
LONG_CHAIN = 3
LAST_CALLS, FEW_DIFFERENT = 12, 3
ADDING = threading.Lock()


@dataclass(frozen=True, kw_only=True)
class Play:
    """One finished game. Each turn is what the model wrote, what the game replied, and whether it refused."""

    won: bool
    end: str
    turns: tuple[tuple[str, str, bool], ...]
    guessed: bool
    crafts: int
    seconds: float


@dataclass(frozen=True, kw_only=True)
class Example:
    id: str
    folder: Path
    about: dict
    book: dict[str, dict]
    tasks: dict[str, dict]
    sides: dict[str, dict[str, Play] | None]


def replayed(book: dict[str, dict], task: dict, calls: list[str], seconds: float = 0.0) -> Play:
    """Plays saved calls again. The replies, the end and the win come from the rules, not from the file."""
    assert 0 < len(calls) <= rules.MOST_TURNS, f"{task['id']}: {len(calls)} calls"
    game = rules.Game(book, task)
    turns, asked, invalid, same, crafts, guessed, end = [], set(), 0, 0, 0, False, ""
    for text in calls:
        assert not end, f"{task['id']}: calls follow the end of the game"
        same = same + 1 if turns and turns[-1][0] == text else 1
        try:
            call = rules.read_call(text)
        except rules.NotACall as problem:
            turns.append((text, str(problem), True))
            invalid += 1
        else:
            reply, refused = game.play(call)
            turns.append((text, reply, refused))
            invalid = 0
            if call["tool"] == "get_info":
                asked.update(call["arguments"]["items"])
            if call["tool"] == "craft":
                guessed = guessed or call["arguments"]["item"] not in asked
                crafts += not refused
        if game.finished:
            end = FINISHED
        elif invalid == rules.MOST_INVALID_IN_A_ROW:
            end = WRONG
        elif same == rules.MOST_SAME_IN_A_ROW:
            end = LOOP
        elif len(turns) == rules.MOST_TURNS:
            last = {text for text, _, _ in turns[-LAST_CALLS:]}
            end = LOOP if len(last) <= FEW_DIFFERENT else TURNS
    assert end, f"{task['id']}: the saved game stops before its end"
    return Play(won=game.won(), end=end, turns=tuple(turns), guessed=guessed, crafts=crafts, seconds=seconds)


def _side(path: Path, book: dict[str, dict], tasks: dict[str, dict]) -> dict[str, Play] | None:
    if not path.is_file():
        return None
    rows = {row["id"]: row for row in read_lines(path)}
    assert set(rows) == set(tasks), f"{path.name} doesn't hold every game once"
    return {id_: replayed(book, tasks[id_], rows[id_]["calls"], rows[id_]["seconds"]) for id_ in tasks}


@lru_cache(maxsize=4)
def load(root: Path, game_id: str) -> Example:
    folder = root / game_id
    if not PROJECT_ID.match(game_id) or not (folder / GAME_FILE).is_file():
        raise StudioError(f"There is no game named {game_id!r}")
    about = tomllib.loads((folder / GAME_FILE).read_text(encoding="utf-8"))
    book = json.loads((folder / "recipes.json").read_text(encoding="utf-8"))
    tasks = {row["id"]: row for row in read_lines(folder / "tasks.jsonl")}
    return Example(
        id=game_id,
        folder=folder,
        about=about,
        book=book,
        tasks=tasks,
        sides={side: _side(folder / "games" / f"{side}.jsonl", book, tasks) for side in SIDES},
    )


def listed(root: Path) -> list[dict]:
    """What the menu needs. The games themselves are read only when their page opens."""
    found = []
    for path in sorted(root.glob(f"*/{GAME_FILE}")):
        about = tomllib.loads(path.read_text(encoding="utf-8"))
        found.append({"id": path.parent.name, "name": about["name"], "goal": about["goal"]})
    return found


def _score(plays: list[Play]) -> dict:
    return _share([play.won for play in plays])


def _share(games: list[bool]) -> dict:
    won = sum(games)
    low, high = measure.interval(won, len(games))
    return {"won": won, "of": len(games), "low": round(low, 4), "high": round(high, 4)}


def _guesses(plays: list[Play]) -> dict:
    lost, won = [p for p in plays if not p.won], [p for p in plays if p.won]
    return {
        "lost": len(lost),
        "lost_after_a_guess": sum(play.guessed for play in lost),
        "won": len(won),
        "won_after_a_guess": sum(play.guessed for play in won),
    }


@lru_cache(maxsize=4)
def through_the_studio(root: Path, game_id: str) -> dict | None:
    """The training that the studio did itself, against the original and against the version trained outside.
    The three played the same games."""
    folder, about = root / game_id / THROUGH, load(root, game_id).about.get("through_the_studio")
    if about is None:
        return None
    lessons = {one["task"]["id"]: one for one in worlds.batch(offered.GAMES_SEED, offered.GAMES)}
    won: dict[str, dict[str, bool]] = {}
    for side in THROUGH_SIDES:
        rows = {row["id"]: row["calls"] for row in read_lines(folder / f"{side}.jsonl")}
        assert set(rows) == set(lessons), f"{side} doesn't hold every game once"
        won[side] = {id_: replayed(one["book"], one["task"], rows[id_]).won for id_, one in lessons.items()}
    shares = {side: [{"share": float(each)} for each in found.values()] for side, found in won.items()}
    deepest = max(one["task"]["depth"] for one in lessons.values())
    last = [won["trained"][id_] for id_, one in lessons.items() if one["task"]["depth"] == deepest]
    return {
        **about,
        "scores": {side: _share(list(found.values())) for side, found in won.items()},
        "against_original": measure.versus(shares["trained"], shares["original"]),
        "against_outside": measure.versus(shares["trained"], shares["outside"]),
        "deepest": {"depth": deepest, **_share(last)},
    }


def _items_in(example: Example, id_: str) -> int:
    return sum(item["tree"] for item in items_of(example.book, example.tasks[id_]))


def _chain(book: dict[str, dict], item: str) -> int:
    """How many things must be made one after the other to get this item."""
    if item not in book:
        return 0
    return 1 + max(_chain(book, part) for part in book[item]["from"])


def _nearest(example: Example, ids: list[str], size: Callable[[str], tuple]) -> str | None:
    """The smallest game at the middle depth, or at any depth when that one has none."""
    middle = [id_ for id_ in ids if example.tasks[id_]["depth"] == MIDDLE_DEPTH]
    return min(middle or ids, key=lambda id_: (*size(id_), id_), default=None)


def shown_first(example: Example) -> dict:
    """A game won and a game lost, by the same two rules whatever the version."""
    original, trained = example.sides["original"], example.sides["trained"]
    if trained is None:
        return {"won": None, "lost": None}
    own = [id_ for id_, play in trained.items() if play.won and not (original and original[id_].won)]
    short = [
        id_
        for id_ in own
        if len(trained[id_].turns) < SHORT_GAME
        and (original is None or len(original[id_].turns) < SHORT_GAME)
        and all(_chain(example.book, item) == LONG_CHAIN for item in example.tasks[id_]["wanted"])
    ]
    lost = [id_ for id_, play in trained.items() if not play.won]
    return {
        "won": _nearest(example, short or own, lambda id_: (_items_in(example, id_),)),
        "lost": _nearest(example, lost, lambda id_: (trained[id_].crafts,)),
    }


def result(paths: Paths, game_id: str) -> dict:
    example = load(paths.projects, game_id)
    sides = {name: list(plays.values()) if plays else None for name, plays in example.sides.items()}
    depths = sorted({task["depth"] for task in example.tasks.values()})

    def of_depth(side: str, depth: int) -> dict | None:
        plays = example.sides[side]
        if plays is None:
            return None
        return _score([play for id_, play in plays.items() if example.tasks[id_]["depth"] == depth])

    both = all(sides.values())
    shares = {side: [{"share": float(play.won)} for play in plays or []] for side, plays in sides.items()}
    return {
        "id": example.id,
        **{key: example.about[key] for key in ("name", "goal", "note", "model", "benchmark")},
        "model_name": catalogue.model(example.about["model"]).name,
        "use_case": teach.made(paths),
        "amounts": teach.AMOUNTS,
        "games": len(example.tasks),
        "playing": None,
        "scores": {side: _score(plays) if plays else None for side, plays in sides.items()},
        "each_seconds": {
            side: round(sum(play.seconds for play in plays) / len(plays), 1) if plays else None
            for side, plays in sides.items()
        },
        "versus": measure.versus(shares["trained"], shares["original"]) if both else None,
        "depths": [{"depth": d, **{side: of_depth(side, d) for side in SIDES}} for d in depths],
        "guesses": _guesses(sides["trained"]) if sides["trained"] else None,
        "list": [
            {
                "id": id_,
                "depth": task["depth"],
                **{side: plays[id_].won if plays else None for side, plays in example.sides.items()},
            }
            for id_, task in example.tasks.items()
        ],
        "first": shown_first(example),
        "training": example.about["training"],
        "through": through_the_studio(paths.projects, game_id),
        "version": version(paths, example),
    }


def items_of(book: dict[str, dict], task: dict) -> list[dict]:
    """Every item of a game: those of the recipe from the goal down, then the starting items it doesn't use.
    `make` and `use` are what a perfect player makes and uses of each."""
    order = list(task["wanted"])
    for item in order:
        order += [part for part in book.get(item, {"from": {}})["from"] if part not in order]
    make, use = Counter(), Counter()
    for call in rules.solve(book, task):
        if call["tool"] == "craft":
            make[call["arguments"]["item"]] += call["arguments"]["count"]
            use.update(call["arguments"]["ingredients"])
    tree = set(order)
    return [
        {
            "code": item,
            "tree": item in tree,
            "start": task["stock"].get(item, 0),
            "make": make[item],
            "use": use[item],
            "recipe": {"gives": book[item]["makes"], "parts": list(book[item]["from"].items())}
            if make[item]
            else None,
        }
        for item in [*order, *(item for item in task["stock"] if item not in tree)]
    ]


def _told(book: dict[str, dict], task: dict, sides: dict[str, Play | None]) -> dict:
    (wanted,) = task["wanted"].values()
    return {
        "id": task["id"],
        "depth": task["depth"],
        "goal": wanted,
        "items": items_of(book, task),
        **{
            side: {"won": play.won, "end": play.end, "turns": play.turns} if play else None
            for side, play in sides.items()
        },
    }


def one_game(paths: Paths, game_id: str, task_id: str) -> dict:
    example = load(paths.projects, game_id)
    if task_id not in example.tasks:
        raise StudioError("This game isn't in the benchmark")
    sides = {side: plays[task_id] if plays else None for side, plays in example.sides.items()}
    return _told(example.book, example.tasks[task_id], sides)


def _lessons(example: Example) -> tuple[dict, ...]:
    return worlds.batch(example.about["training"]["seed"], example.about["training"]["games"])


def training_games(paths: Paths, game_id: str, *, page: int, depth: int | None) -> dict:
    lessons = _lessons(load(paths.projects, game_id))
    chosen = [n for n, lesson in enumerate(lessons) if depth is None or lesson["task"]["depth"] == depth]
    pages = max(1, -(-len(chosen) // PAGE))
    if not 0 <= page < pages:
        raise StudioError(f"There is no page {page + 1}")
    rows = []
    for number in chosen[page * PAGE : (page + 1) * PAGE]:
        book, task = lessons[number]["book"], lessons[number]["task"]
        turns, items = len(rules.solve(book, task)), len(items_of(book, task))
        rows.append({"number": number, "depth": task["depth"], "turns": turns, "items": items})
    return {
        "games": rows,
        "total": len(chosen),
        "pages": pages,
        "depths": sorted({lesson["task"]["depth"] for lesson in lessons}),
    }


def training_game(paths: Paths, game_id: str, number: int) -> dict:
    lessons = _lessons(load(paths.projects, game_id))
    if not 0 <= number < len(lessons):
        raise StudioError("This game isn't among those to learn from")
    book, task = lessons[number]["book"], lessons[number]["task"]
    play = replayed(book, task, [json.dumps(call) for call in rules.solve(book, task)])
    assert play.won, f"{task['id']}: a perfect game is won"
    return _told(book, task, {"original": None, "trained": play})


def make_use_case(connection: sqlite3.Connection, paths: Paths, game_id: str, games: int) -> dict:
    """The first games of those to learn from, as the examples of a use case of its own."""
    seed = load(paths.projects, game_id).about["training"]["seed"]
    return teach.create(connection, paths, seed=seed, games=games)


def outside_file(paths: Paths, game_id: str) -> Path:
    """Where a version trained outside waits, next to the code and out of the repository."""
    return paths.projects.parent / "outside" / game_id / MODEL_FILE


def _own(paths: Paths, game_id: str) -> Path:
    return paths.games / game_id


def version(paths: Paths, example: Example) -> dict:
    """`here` once added, `offered` while its file waits on this Mac, `absent` otherwise."""
    about, own, waiting = example.about["version"], _own(paths, example.id), outside_file(paths, example.id)
    here = (own / MODEL_FILE).is_file() and (own / ABOUT_FILE).is_file()
    offered = waiting.is_file() and waiting.stat().st_size == about["file_bytes"]
    return {
        **{key: value for key, value in about.items() if key != "file_sha256"},
        "state": "here" if here else "offered" if offered else "absent",
        "path": str(own / MODEL_FILE) if here else None,
        "added_at": json.loads((own / ABOUT_FILE).read_text(encoding="utf-8"))["added_at"] if here else None,
    }


def _digest(path: Path) -> str:
    found = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            found.update(chunk)
    return found.hexdigest()


def add_version(paths: Paths, game_id: str) -> dict:
    """Copies the file into the studio's own folder. It appears whole or not at all."""
    example = load(paths.projects, game_id)
    about, own, waiting = example.about["version"], _own(paths, game_id), outside_file(paths, game_id)
    with ADDING:
        state = version(paths, example)["state"]
        if state == "here":
            return result(paths, game_id)
        if state == "absent":
            raise Refused("The file of this version isn't on this Mac, so there is nothing to add.")
        paths.games.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(paths.games).free
        if free < about["file_bytes"] + SPARE_BYTES:
            raise Refused(f"The Mac has {free / 1e9:.1f} GB free, and this version needs more.")
        part = paths.games / f".{game_id}-part"
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir()
        try:
            subprocess.run(["cp", str(waiting), str(part / MODEL_FILE)], check=True, timeout=COPY_SECONDS)
            if _digest(part / MODEL_FILE) != about["file_sha256"]:
                raise Refused("The file of this version isn't the one that was scored. Nothing was added.")
            kept = {
                "added_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "origin": "trained outside the studio with the same method",
                "model": example.about["model"],
                "scores": result(paths, game_id)["scores"],
                **about,
            }
            (part / ABOUT_FILE).write_text(json.dumps(kept, indent=2) + "\n", encoding="utf-8")
            if own.exists():
                raise Refused(f"There is already something in {own}. Nothing was added.")
            part.rename(own)
        finally:
            shutil.rmtree(part, ignore_errors=True)
    return result(paths, game_id)


def remove_version(paths: Paths, game_id: str) -> dict:
    """Deletes the two files that `add_version` wrote. The one that waits outside stays."""
    example, own = load(paths.projects, game_id), _own(paths, game_id)
    with ADDING:
        if version(paths, example)["state"] != "here":
            raise Refused("This version isn't in the studio.")
        for name in (MODEL_FILE, ABOUT_FILE):
            (own / name).unlink()
        own.rmdir()
    return result(paths, game_id)
