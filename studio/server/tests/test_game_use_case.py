"""Training on whole games: the use case made from them, and the benchmark that plays others."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from conftest import PROJECTS
from fastapi.testclient import TestClient
from studio.api import create_app
from studio.benchmarks import offered
from studio.errors import Refused
from studio.games import desk, opening, player, rules, teach, worlds
from studio.trainer.benchmark_job import _play
from studio.trainer.score_job import Lines

from studio import examples
from studio.projects import load_project

ORIGIN = "http://127.0.0.1:4600"
GAMES = 500
BENCHMARK = offered.one("crafting")
FINISH = json.dumps({"tool": "finish", "arguments": {"message": "done"}})


@pytest.fixture
def made(studio):
    told = desk.make_use_case(studio.connection, studio.paths, "crafting", GAMES)
    return told, load_project(studio.paths.own_projects, told["project"])


def names(book: dict, task: dict) -> set[str]:
    return {*book, *task["stock"], *task["wanted"]}


def perfect_answer(book: dict, task: dict):
    calls = iter(json.dumps(call) for call in rules.solve(book, task))
    return lambda history, message: next(calls)


def test_every_call_of_a_game_is_learned_and_nothing_the_game_says(studio, made):
    rows = examples.pool(studio.connection, made[1].id, writer="claude", status=None)
    assert len(rows) == GAMES
    for row, game in zip(rows, worlds.batch(20, GAMES), strict=True):
        said = [*row["history"], {"role": "user", "content": row["question"]}]
        calls = [said[place]["content"] for place in row["learned"]] + [row["answer"]]
        assert [json.loads(call) for call in calls] == rules.solve(game["book"], game["task"])
        assert {said[place]["role"] for place in row["learned"]} <= {"assistant"}
        assert sum(turn["role"] == "assistant" for turn in said) == len(row["learned"])
        assert said[0]["content"] == opening.first_message(game["task"])


def test_the_games_learned_the_test_and_the_benchmark_share_no_item():
    learned, tested, played = (
        set().union(*(names(game["book"], game["task"]) for game in worlds.batch(seed, count)))
        for seed, count in ((20, 3000), (teach.TEST_SEED, teach.TEST_GAMES), (offered.GAMES_SEED, 60))
    )
    shown = {item for task in opening.SOLVED for item in names(opening.BOOK, task)}
    alone = [names(game["book"], game["task"]) for game in worlds.batch(20, 3000)]
    for game in (*worlds.batch(teach.TEST_SEED, teach.TEST_GAMES), *worlds.batch(offered.GAMES_SEED, 60)):
        assert names(game["book"], game["task"]) not in alone, "a whole game was studied"
        assert opening.first_message(game["task"]) not in {
            opening.first_message(lesson["task"]) for lesson in worlds.batch(20, 3000)
        }
    assert not shown & (learned | tested | played)


def test_most_examples_can_be_approved_and_those_close_to_the_test_cannot(made):
    told, _ = made
    assert told["added"] == told["clean"] + told["flagged"] == GAMES
    assert told["clean"] >= 0.9 * GAMES and set(told["problems"]) == {"Too close to a test question"}


def test_the_test_asks_for_one_moment_of_each_game(made):
    _, project = made
    (test,) = project.tests
    assert len(test.rows) == teach.TEST_GAMES
    assert all(project.form.settled(row["reference"], row["reference"]) for row in test.rows)
    assert len({json.loads(row["reference"])["tool"] for row in test.rows}) == 3
    assert project.suggested_benchmarks == (BENCHMARK.id,)
    assert project.baseline_examples == opening.solved(), "the best prompt gets the same games solved"


def test_games_make_one_use_case_only(studio, made):
    assert desk.result(studio.paths, "crafting")["use_case"] == made[1].id
    with pytest.raises(Refused, match="already made a use case"):
        desk.make_use_case(studio.connection, studio.paths, "crafting", GAMES)


def test_a_perfect_player_wins_every_game_of_the_benchmark_and_a_quitter_none():
    asked = offered.rows(PROJECTS, BENCHMARK)
    assert len(asked) == offered.GAMES
    answers = [
        {"answer": "\n".join(call for _, call in opening.perfect(row["book"], row["task"])), "finished": True}
        for row in asked
    ]
    assert all(entry["share"] == 1 for entry in offered.grade(BENCHMARK, asked, answers))
    lost = offered.grade(BENCHMARK, asked, [{"answer": FINISH, "finished": True}] * len(asked))
    assert {entry["why"] for entry in lost} == {player.ENDED}


def test_the_whole_path_from_the_games_to_the_benchmark(studio):
    app = create_app(studio.paths, studio.trainer, None, with_worker=False)
    with TestClient(app, base_url=ORIGIN, headers={"Origin": ORIGIN}) as page:
        assert page.post("/api/games/crafting/use-case", json={"games": 7}).status_code == 422
        told = page.post("/api/games/crafting/use-case", json={"games": GAMES}).json()
        assert page.post("/api/games/crafting/use-case", json={"games": GAMES}).status_code == 409
        projects = {entry["id"]: entry for entry in page.get("/api/studio").json()["projects"]}
        assert projects[told["project"]]["suggested_benchmarks"] == [BENCHMARK.id]
        run = studio.to_training(
            project=told["project"], examples=0, model="Qwen/Qwen3-1.7B", benchmarks=(BENCHMARK.id,)
        )
        assert studio.advance(run) == "done"
        studio.score_every_prompt()
        spec = json.loads((studio.paths.run_dir(run, 1) / "train.jsonl").read_text().splitlines()[-1])
        assert spec["learned"], "the frozen data of the run says which calls to learn"
        table = page.get(f"/api/pipelines/{run}/loops/1/checks")
        rows = {row["id"]: row for row in table.json()["rows"]}
        assert rows[BENCHMARK.id]["questions"] == offered.GAMES
        assert rows[BENCHMARK.id]["after"]["score"] > rows[BENCHMARK.id]["before"]["score"]
        assert "traces" in rows, "the use case's own test is beside it"


def test_only_the_same_game_counts_as_studied(studio, made):
    rows = examples.pool(studio.connection, made[1].id, writer="claude", status=None)
    asked = offered.rows(PROJECTS, BENCHMARK)
    assert offered.studied(BENCHMARK, asked, rows) == []
    held = {"question": "", "history": [{"role": "user", "content": asked[4]["question"]}]}
    assert offered.studied(BENCHMARK, asked, [*rows, held]) == [4]


@pytest.mark.parametrize(
    ("said", "why"),
    [
        ([FINISH], player.ENDED),
        (["no"] * 3, player.INVALID),
        ([json.dumps({"tool": "view_inventory", "arguments": {}})] * 4, player.LOOP),
        ([json.dumps({"tool": "get_info", "arguments": {"items": [f"x{n}"]}}) for n in range(32)], None),
        ([json.dumps({"tool": "get_info", "arguments": {"items": ["x" * 9000]}})], player.TOO_LONG),
    ],
)
def test_a_game_always_ends_and_says_why(said, why):
    game, left = worlds.batch(offered.GAMES_SEED, 60)[0], iter(said)
    calls = player.play(lambda history, message: next(left), game["book"], game["task"])
    assert calls == said
    assert player.outcome(game["book"], game["task"], calls).why == (why or player.OUT_OF_TURNS)


def test_a_model_sees_the_whole_game_so_far_and_a_stopped_job_keeps_its_finished_games(tmp_path):
    task, asked = offered.task(PROJECTS, BENCHMARK), []
    task = {**task, "questions": task["questions"][:6]}
    players = {q["prompt"]: perfect_answer(q["book"], q["task"]) for q in task["questions"]}

    def ask(variant, question, sampling):
        first = question["history"][0]["content"] if question["history"] else question["prompt"]
        asked.append(len(question["history"]))
        assert variant["system"] == opening.RULES and not variant["thinking_tokens"]
        return {"answer": players[first](question["history"], question["prompt"]), "finished": True}

    gate = SimpleNamespace(wait=lambda: None, paused_seconds=0.0)
    lines = Lines(tmp_path / "games.jsonl")
    lines.add({"index": 0, "calls": [FINISH]})
    found = _play(SimpleNamespace(ask=ask), task, lines, gate)
    lines.close()
    rows = offered.rows(PROJECTS, BENCHMARK)[:6]
    shares = [entry["share"] for entry in offered.grade(BENCHMARK, rows, found["answers"])]
    assert shares == [0, 1, 1, 1, 1, 1]
    assert max(asked) >= 4 and asked.count(0) == 5, "a game already played isn't played again"


def test_the_time_of_a_game_counts_every_session_and_an_older_save_still_opens(tmp_path):
    task = offered.task(PROJECTS, BENCHMARK)
    task = {**task, "questions": task["questions"][:4]}
    gate = SimpleNamespace(wait=lambda: None, paused_seconds=0.0)
    lines = Lines(tmp_path / "games.jsonl")
    lines.add({"index": 0, "calls": [FINISH]})
    lines.add({"index": 1, "calls": [FINISH], "won": False, "run": "before the stop", "seconds": 40.0})
    lines.add({"index": 2, "calls": [FINISH], "won": False, "run": "before the stop", "seconds": 70.0})
    ask = SimpleNamespace(ask=lambda *given: {"answer": FINISH, "finished": True})
    found = _play(ask, task, lines, gate)
    lines.close()
    assert 70 <= found["seconds"] < 75, "the longest of each session, added up, never only the last session"
    again = Lines(tmp_path / "games.jsonl")
    assert _play(ask, task, again, gate)["seconds"] == found["seconds"], "reading it again adds no time"
    again.close()
