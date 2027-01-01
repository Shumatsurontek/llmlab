"""The steps of a run that learns from the mistakes of a version: it plays, code corrects, and both versions
play the same games in the end."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections import Counter
from pathlib import Path
from statistics import mean

from studio import catalogue, examples, gpu_job, inside, library, llama, measure
from studio import mistakes as asked
from studio.benchmarks import desk as benchmark_desk
from studio.benchmarks import offered, results
from studio.benchmarks.offered import Benchmark
from studio.config import Paths
from studio.errors import NothingToDo, NotSent, Skipped, StepFailed
from studio.games import corrections, player, sets
from studio.limits import (
    LEAST_CORRECTIONS,
    LEAST_GAMES_WON,
    MISTAKE_TOKENS,
    MOST_CORRECTIONS,
    MOST_GAMES_WON,
    PERFECT_ASIDE,
    PERFECT_PER_CORRECTION,
    PLAY_MAX_SECONDS,
    TOKENS_KEPT_FREE,
)
from studio.pipeline.context import Context
from studio.pipeline.scoring import compare as compare_with_prompts
from studio.traces import lengths
from studio.trainer import Job

KIND = "benchmark"
NEW_GAMES, HELD_OUT = "new-games", "held-out-games"
BEFORE, AFTER = "before", "after"
TOO_WEAK = (
    "Version {version} won {won} of {games} games. Under {least}%, its mistakes don't show it how to win. "
    "Train it on more perfect games first."
)
TOO_STRONG = (
    "Version {version} won {won} of {games} games. Over {most}%, too few mistakes are left to learn from."
)
TOO_FEW = (
    "Only {count} games of version {version} can be corrected, and it takes {least} to learn from them. "
    "It won {won} of {games}."
)


def _source(context: Context) -> dict:
    return context.config[asked.ASKED]


def _game(context: Context) -> Benchmark:
    game = asked.game(context.project)
    assert game is not None, f"{context.project.id} isn't made from games"
    return game


def _turn(context: Context) -> int:
    return len(asked.line(context.connection, _source(context))) - 1


def _learned(context: Context) -> tuple[dict, ...]:
    return sets.named(asked.learned(context.connection, context.project, _source(context)))


def _to_play(context: Context) -> tuple[dict, ...]:
    return sets.played(_turn(context), sets.trees(_learned(context)))


def _task(context: Context, name: str, games: tuple[dict, ...]) -> dict:
    label = "New games" if name == NEW_GAMES else "Games of the comparison"
    return offered.games(_game(context), games, name=name, label=label)


def _model_file(connection: sqlite3.Connection, version: dict) -> str:
    """Said before a job starts, so that a deleted file costs no try."""
    exported = library.outputs(connection, version["pipeline_id"], version["loop"]).get("export", {})
    path = exported.get("path")
    if not path or not Path(path).is_file():
        raise NotSent(f"The model file of version {version['version']} is no longer on this Mac.")
    return path


def _play(context: Context, tasks: list[dict], players: list[dict]) -> dict:
    """The players answer on this Mac, for free. Each finished game stays on the disk, so a run that is
    stopped goes on from there."""
    simulated = context.trainer.name == "fake"
    sizes = [Path(one["gguf"]).stat().st_size / 1e9 for one in players]
    refusal = inside._not_now(context.trainer, max(sizes) + benchmark_desk.MEMORY_FOR_ANSWERS_GB)
    if refusal:
        raise NotSent(refusal)

    def make() -> Job:
        return Job(
            id=f"{context.id}-{context.loop}-games-{uuid.uuid4().hex[:6]}",
            kind=KIND,
            gpu=benchmark_desk.MACHINE,
            **catalogue.USUAL_MACHINE,
            max_seconds=PLAY_MAX_SECONDS,
            download_gb=0.0,
            spec={
                "server": "" if simulated else llama.binary(),
                "parts": str(context.paths.parts),
                "tasks": tasks,
                "subjects": players,
                "read_on_disk": True,
            },
        )

    return gpu_job.run(context, make, download=lambda _: [])


def _part(paths: Paths, key: str) -> dict:
    """What a job left on the disk. Its games are won or lost by the rules, never by what was written."""
    path = paths.parts / f"{key}-answers.json"
    if not path.is_file():
        raise StepFailed("The answers of this step are no longer on this Mac.")
    return json.loads(path.read_text(encoding="utf-8"))


def _calls(part: dict) -> list[list[str]]:
    return [answer["answer"].split("\n") for answer in part["answers"]]


def play(context: Context) -> dict:
    version, games = _source(context), _to_play(context)
    sets.refuse_crossing(learned=_learned(context), played=games, test=sets.held_out())
    task = _task(context, NEW_GAMES, games)
    key = offered.games_key(task, model=context.config["model"], train_job=version["train_job"])
    context.save_inputs({"games": len(games), "version": version["version"]})
    if not (context.paths.parts / f"{key}-answers.json").is_file():
        simulated = {"skill": "player"} if context.trainer.name == "fake" else {}
        one = {
            "name": BEFORE,
            "label": f"version {version['version']}",
            "gguf": _model_file(context.connection, version),
            "keys": {NEW_GAMES: key},
            **simulated,
        }
        _play(context, [task], [one])
    part = _part(context.paths, key)
    won = sum(
        player.outcome(game["book"], game["task"], calls).won
        for game, calls in zip(games, _calls(part), strict=True)
    )
    return {"key": key, "games": len(games), "won": won, "play_seconds": part["seconds"]}


def _fits(context: Context, rows: list[dict]) -> list[bool]:
    """Whether each example can be read whole. A training refuses one that is too long."""
    model = context.config["model"]
    said = [
        [
            ("system", context.project.training_prompt),
            *((turn["role"], turn["content"]) for turn in row["history"]),
            ("user", row["question"]),
            ("assistant", row["answer"]),
        ]
        for row in rows
    ]
    texts = list(dict.fromkeys(text for messages in said for _, text in messages))
    counted = dict(zip(texts, lengths.count(texts, model), strict=True))
    return [
        lengths.of_messages([(role, counted[text]) for role, text in messages]) + TOKENS_KEPT_FREE
        < MISTAKE_TOKENS
        for messages in said
    ]


def _named(game: dict, example: dict, **more) -> dict:
    return {
        **example,
        "conversation": game["task"]["id"],
        "topic": f"Recipe depth {game['task']['depth']}",
        "meaning": "",
        "language": "",
        "approved_by": "checks",
        "speaker": "user",
        **more,
    }


def _corrected(context: Context, games: tuple[dict, ...], calls: list[list[str]]) -> list[dict]:
    found = [
        (game, example)
        for game, said in zip(games, calls, strict=True)
        if (example := corrections.corrected(game["book"], game["task"], said)) is not None
    ]
    kept = _fits(context, [example for _, example in found]) if found else []
    return [
        _named(game, example, aside=False) for (game, example), fits in zip(found, kept, strict=True) if fits
    ]


def _nothing_to_do(version: int, *, won: int, games: int, corrected: int) -> str:
    """Why this version can't learn from its mistakes, in one sentence, before anything is paid."""
    told = {"version": version, "won": won, "games": games}
    if won < LEAST_GAMES_WON * games:
        return TOO_WEAK.format(**told, least=measure.whole(LEAST_GAMES_WON))
    if won > MOST_GAMES_WON * games:
        return TOO_STRONG.format(**told, most=measure.whole(MOST_GAMES_WON))
    if corrected < LEAST_CORRECTIONS:
        return TOO_FEW.format(**told, count=corrected, least=LEAST_CORRECTIONS)
    return ""


def correct(context: Context) -> dict:
    """Code alone finds the mistakes and writes the right calls after them."""
    games, told = _to_play(context), context.outputs("write")
    found = _corrected(context, games, _calls(_part(context.paths, told["key"])))
    outputs = {
        **{name: told[name] for name in ("games", "won")},
        "corrected": len(found),
        "kinds": dict(Counter(row["mistake"] for row in found).most_common()),
    }
    reason = _nothing_to_do(
        _source(context)["version"], won=told["won"], games=told["games"], corrected=len(found)
    )
    if reason:
        raise NothingToDo(reason, outputs)
    return outputs


def gather(context: Context) -> dict:
    """The corrected games and a share of perfect ones, in the proportion that was measured."""
    games, told = _to_play(context), context.outputs("write")
    found = _corrected(context, games, _calls(_part(context.paths, told["key"])))[:MOST_CORRECTIONS]
    share = round(len(found) * PERFECT_PER_CORRECTION)
    away = sets.trees(games) | sets.trees(sets.held_out())
    won = sets.perfect(_turn(context), share + PERFECT_ASIDE, away_from=away)
    known = {row["conversation"] for row in found}
    sets.refuse_crossing(
        learned=(*_learned(context), *won),
        played=games,
        test=sets.held_out(),
    )
    assert known <= {game["task"]["id"] for game in games}, "only games that were played are corrected"
    perfect = [
        _named(game, corrections.perfect(game["book"], game["task"]), aside=place >= share)
        for place, game in enumerate(won)
    ]
    long = _fits(context, perfect).count(False)
    assert not long, f"{long} perfect games are too long to be read whole"
    data = examples.keep(context.connection, context.project, [*found, *perfect], folder=context.folder)
    return {"approved_now": 0, "left_out": 0, **data, "corrected": len(found), "perfect": share}


def games_seconds(context: Context) -> int:
    """What the comparison adds to the run, at the pace of the games that were just played. The older version
    may have played them before."""
    played = context.outputs("write")
    pace = played["play_seconds"] / played["games"]
    left = [key for key in _keys(context, trained=False).values() if not _known(context, key)]
    return round(pace * len(sets.held_out()) * (1 + len(left)))


def _known(context: Context, key: str) -> bool:
    return (context.paths.parts / f"{key}-answers.json").is_file()


def _keys(context: Context, *, trained: bool) -> dict[str, str]:
    """The name of what each version answers in the games of the comparison."""
    task = _task(context, HELD_OUT, sets.held_out())
    jobs = {BEFORE: _source(context)["train_job"]}
    if trained:
        jobs[AFTER] = context.outputs("train")["job"]
    return {
        side: offered.games_key(task, model=context.config["model"], train_job=job)
        for side, job in jobs.items()
    }


def _missing_outside(context: Context) -> dict[str, str]:
    """The general checks that the older version never took, asked the way the new one was."""
    version = {**_source(context), "model": context.config["model"]}
    keys = {
        name: results.keys(context.paths, version, offered.one(name))[measure.TRAINED]
        for name in asked.OUTSIDE
    }
    return {name: key for name, key in keys.items() if measure.find(context.connection, key) is None}


def _play_both(context: Context, keys: dict[str, str]) -> None:
    """Only what nobody answered yet. A version that was compared before doesn't play again."""
    source, simulated = _source(context), context.trainer.name == "fake"
    outside = _missing_outside(context)
    own = {BEFORE: outside, AFTER: {}}
    left = {
        side: {**own[side], **({} if _known(context, key) else {HELD_OUT: key})} for side, key in keys.items()
    }
    numbers = {BEFORE: source["version"], AFTER: _number(context)}
    files = {
        BEFORE: lambda: _model_file(context.connection, source),
        AFTER: lambda: context.outputs("export")["path"],
    }
    players = [
        {
            **{"name": side, "label": f"version {numbers[side]}", "gguf": files[side](), "keys": held},
            **({"skill": {BEFORE: "player", AFTER: "corrected"}[side]} if simulated else {}),
        }
        for side, held in left.items()
        if held
    ]
    if not players:
        return
    tasks = [_task(context, HELD_OUT, sets.held_out())]
    for name in outside:
        benchmark = offered.one(name)
        rows = offered.rows(context.paths.projects, benchmark)
        right = {"right": benchmark_desk.rights(benchmark, rows)} if simulated else {}
        tasks.append({**offered.task(context.paths.projects, benchmark), **right})
    _play(context, tasks, players)
    version = {**source, "model": context.config["model"]}
    for name, key in outside.items():
        event = {"benchmark": name, "subject": measure.TRAINED, **_part(context.paths, key)}
        benchmark_desk._keep(context.connection, context.paths, context.project, version, event)


def _number(context: Context) -> int:
    number = library.version_of(context.connection, context.id, context.loop)
    assert number is not None, "a version has its number once it is trained"
    return number


def _side(answers: list[dict]) -> dict:
    passed = sum(answer["share"] for answer in answers)
    low, high = measure.interval(passed, len(answers))
    return {"score": passed / len(answers), "low": low, "high": high}


def _played(paths: Paths, games: tuple[dict, ...], key: str) -> list[dict]:
    return [
        {
            "share": float(player.outcome(game["book"], game["task"], calls).won),
            "calls": len(calls),
            "depth": game["task"]["depth"],
        }
        for game, calls in zip(games, _calls(_part(paths, key)), strict=True)
    ]


def _outside(context: Context) -> list[dict]:
    """Arithmetic and science: what the new version scores there, against the one it goes on from."""
    versions = {
        BEFORE: _source(context),
        AFTER: {"train_job": context.outputs("train")["job"]},
    }
    found = []
    for name in asked.OUTSIDE:
        benchmark = offered.one(name)
        answers = {}
        for side, version in versions.items():
            held = {"train_job": version["train_job"], "model": context.config["model"]}
            key = results.keys(context.paths, held, benchmark)[measure.TRAINED]
            measured = measure.find(context.connection, key)
            answers[side] = None if measured is None else measured["answers"]
        if None in answers.values():
            continue
        gap = measure.versus(answers[AFTER], answers[BEFORE], checks=len(asked.OUTSIDE))
        found.append(
            {
                **{"id": name, "name": benchmark.name, "questions": len(answers[AFTER]), "gap": gap},
                "meaning": benchmark_desk.meaning_of(
                    gap, score=mean(one["share"] for one in answers[AFTER]), guessing=benchmark.guessing
                ),
                **{side: _side(rows) for side, rows in answers.items()},
            }
        )
    return found


def said(numbers: dict[str, int], won: dict[str, int], games: int, *, certain: bool) -> str:
    """The one sentence of the result. A gap that could be chance never looks like a gain."""
    after, before = numbers[AFTER], numbers[BEFORE]
    if not certain:
        return f"Versions {after} and {before} are too close to tell on {games} new games"
    return f"Version {after} wins {won[AFTER]} of {games} new games, and version {before} won {won[BEFORE]}"


def compare(context: Context) -> dict:
    """The usual comparison, then both versions on the same games and the same general checks."""
    usual, games = compare_with_prompts(context), sets.held_out()
    keys = _keys(context, trained=True)
    context.save_inputs({"games": len(games), "versions": [_source(context)["version"], _number(context)]})
    _play_both(context, keys)
    sides = {side: _played(context.paths, games, key) for side, key in keys.items()}
    gap = measure.versus(sides[AFTER], sides[BEFORE])
    won = {side: round(sum(one["share"] for one in rows)) for side, rows in sides.items()}
    numbers = {BEFORE: _source(context)["version"], AFTER: _number(context)}
    outside = _outside(context)
    fell = [one["name"] for one in outside if one["gap"]["certain"] and one["gap"]["gain"] < 0]
    headline = said(numbers, won, len(games), certain=gap["certain"])
    return {
        **usual,
        "mistakes": {
            "said": headline + (f", but scores lower in {results.in_one_line(fell)}" if fell else ""),
            "games": len(games),
            "gap": gap,
            "meaning": benchmark_desk.meaning_of(gap, score=_side(sides[AFTER])["score"], guessing=0.0),
            "sides": {
                side: {
                    **_side(rows),
                    "version": numbers[side],
                    "won": won[side],
                    "calls": round(mean(one["calls"] for one in rows), 1),
                }
                for side, rows in sides.items()
            },
            "depths": [
                {
                    "depth": depth,
                    "games": sum(one["depth"] == depth for one in sides[AFTER]),
                    **{
                        side: round(sum(one["share"] for one in rows if one["depth"] == depth))
                        for side, rows in sides.items()
                    },
                }
                for depth in sets.HELD_OUT_DEPTHS
            ],
            "outside": outside,
            "unmeasured": [
                offered.one(name).name for name in asked.OUTSIDE if name not in {one["id"] for one in outside}
            ],
        },
    }


def end(context: Context) -> dict:
    """The person chooses what comes next, from the page of this version. Claude proposes nothing here."""
    raise Skipped(context.outputs("compare")["mistakes"]["said"], {})
