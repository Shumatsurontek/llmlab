"""The crafting game: its rules, its games to learn from, its saved results and the version from outside."""

from __future__ import annotations

import dataclasses
import json
import shutil
from hashlib import sha256

import pytest
from conftest import PROJECTS
from studio.errors import Refused
from studio.games import desk, rules, worlds

from studio.projects import ONLY_A_GAME, list_projects, load_project

GAME = "crafting"
BOOK = {
    "gear": {"makes": 1, "from": {"plate": 2, "ore": 1}},
    "plate": {"makes": 2, "from": {"ore": 2}},
}
TASK = {"id": "one", "goal": "", "wanted": {"gear": 1}, "stock": {"ore": 9}, "depth": 2}
SMALL = b"a small file that stands for the model"


def call(tool: str, **arguments) -> str:
    return json.dumps({"tool": tool, "arguments": arguments})


ASK, DONE = call("get_info", items=["gear", "plate"]), call("finish", message="done")
PLATES = call("craft", item="plate", count=2, ingredients={"ore": 2})
GEAR = call("craft", item="gear", count=1, ingredients={"plate": 2, "ore": 1})


def test_a_game_is_won_by_making_the_item_and_saying_so():
    play = desk.replayed(BOOK, TASK, [ASK, PLATES, GEAR, DONE])
    assert play.won and play.end == "finished" and not play.guessed and play.crafts == 2


def test_finishing_without_the_item_loses():
    play = desk.replayed(BOOK, TASK, [ASK, PLATES, DONE])
    assert not play.won and play.end == "finished"


def test_an_item_held_at_the_start_does_not_count_as_made():
    held = {**TASK, "stock": {"gear": 1, "ore": 9}}
    assert not desk.replayed(BOOK, held, [DONE]).won


@pytest.mark.parametrize(
    ("wrong", "said"),
    [
        (call("craft", item="plate", count=1, ingredients={"ore": 1}), "not a multiple"),
        (call("craft", item="plate", count=2, ingredients={}), "missing required ingredient ore"),
        (call("craft", item="plate", count=2, ingredients={"ore": 3}), "wrong amount of ore. Need 2"),
        (call("craft", item="plate", count=2, ingredients={"ore": 2, "x": 1}), "extra ingredients"),
        (call("craft", item="plate", count=20, ingredients={"ore": 20}), "not enough in the inventory"),
        (call("craft", item="ore", count=1, ingredients={}), "no recipe found for ore"),
    ],
)
def test_a_refused_craft_changes_nothing(wrong, said):
    game = rules.Game(BOOK, TASK)
    reply, refused = game.play(rules.read_call(wrong))
    assert refused and said in reply and game.stock == TASK["stock"]


@pytest.mark.parametrize(
    "text",
    ["", "gear", "[]", '{"tool": "craft"}', call("fly"), call("get_info", items="gear"), f"Sure! {DONE}"],
)
def test_anything_but_one_call_is_refused(text):
    with pytest.raises(rules.NotACall):
        rules.read_call(text)


def test_a_game_that_goes_nowhere_ends():
    assert desk.replayed(BOOK, TASK, [ASK] * rules.MOST_SAME_IN_A_ROW).end == "loop"
    assert desk.replayed(BOOK, TASK, ["no"] * rules.MOST_INVALID_IN_A_ROW).end == "format"
    looks = [call("get_info", items=[f"x{number}"]) for number in range(rules.MOST_TURNS)]
    assert desk.replayed(BOOK, TASK, looks).end == "turns"


def test_making_an_item_before_asking_how_is_a_guess():
    assert desk.replayed(BOOK, TASK, [PLATES, ASK, DONE]).guessed


def test_saved_games_that_stop_early_or_go_on_after_the_end_are_refused():
    with pytest.raises(AssertionError, match="before its end"):
        desk.replayed(BOOK, TASK, [ASK])
    with pytest.raises(AssertionError, match="follow the end"):
        desk.replayed(BOOK, TASK, [DONE, ASK])


def test_the_perfect_player_wins_every_game_to_learn_from():
    lessons = desk._lessons(desk.load(PROJECTS, GAME))
    assert len(lessons) == 3000
    for lesson in lessons[::50]:
        calls = [json.dumps(made) for made in rules.solve(lesson["book"], lesson["task"])]
        play = desk.replayed(lesson["book"], lesson["task"], calls)
        assert play.won and not play.guessed and not any(refused for _, _, refused in play.turns)


def test_one_seed_always_gives_the_same_games():
    first = json.dumps(worlds.batch(20, 40))
    worlds.batch.cache_clear()
    assert json.dumps(worlds.batch(20, 40)) == first
    digest = sha256(first.encode()).hexdigest()
    assert digest.startswith("cc95d2c9c9c7ec38"), "the games that the version learned from can't change"


def test_no_game_to_learn_from_shares_a_name_with_the_tests():
    example = desk.load(PROJECTS, GAME)
    tested = {item for task in example.tasks.values() for item in (*task["wanted"], *task["stock"])}
    learned = {
        item for lesson in desk._lessons(example) for item in (*lesson["book"], *lesson["task"]["stock"])
    }
    assert not learned & (tested | set(example.book))


def test_the_training_done_by_the_studio_is_counted_from_its_saved_games(paths):
    told = desk.result(paths, GAME)["through"]
    won = {side: (score["won"], score["of"]) for side, score in told["scores"].items()}
    assert won == {"original": (5, 60), "trained": (46, 60), "outside": (55, 60)}
    assert (told["against_original"]["better"], told["against_original"]["worse"]) == (42, 1)
    behind = told["against_outside"]
    assert (behind["better"], behind["worse"], behind["certain"]) == (2, 11, True)
    assert (told["deepest"]["depth"], told["deepest"]["won"], told["deepest"]["of"]) == (4, 6, 15)
    assert told["scores"]["trained"]["won"] >= told["needed"], "the bar was set before the training"


def test_a_missing_game_of_the_studio_s_training_is_never_counted_as_lost(tmp_path):
    shutil.copytree(PROJECTS / GAME, tmp_path / GAME)
    saved = tmp_path / GAME / desk.THROUGH / "trained.jsonl"
    saved.write_text("\n".join(saved.read_text().splitlines()[1:]) + "\n")
    with pytest.raises(AssertionError, match="every game once"):
        desk.through_the_studio(tmp_path, GAME)


def test_the_results_are_counted_from_the_saved_games(paths):
    result = desk.result(paths, GAME)
    assert (result["games"], result["scores"]["original"]["won"], result["scores"]["trained"]["won"]) == (
        73,
        4,
        65,
    )
    told = [
        (d["depth"], d["original"]["won"], d["trained"]["won"], d["trained"]["of"]) for d in result["depths"]
    ]
    assert told == [(2, 4, 25, 25), (3, 0, 21, 24), (4, 0, 19, 24)]
    assert result["guesses"] == {"lost": 8, "lost_after_a_guess": 7, "won": 65, "won_after_a_guess": 0}
    assert (result["versus"]["better"], result["versus"]["worse"]) == (61, 0)
    assert result["first"] == {"won": "val-easy-00484", "lost": "val-easy-00267"}


def test_a_changed_saved_game_changes_the_score(paths, tmp_path):
    shutil.copytree(PROJECTS / GAME, tmp_path / "projects" / GAME)
    saved = tmp_path / "projects" / GAME / "games" / "trained.jsonl"
    rows = [json.loads(line) for line in saved.read_text().splitlines()]
    rows[0]["calls"] = [DONE]
    saved.write_text("".join(json.dumps(row) + "\n" for row in rows))
    changed = dataclasses.replace(paths, projects=tmp_path / "projects")
    assert desk.result(changed, GAME)["scores"]["trained"]["won"] == 64


def test_one_side_alone_or_none_is_told_as_such(paths, tmp_path):
    folder = tmp_path / "projects" / GAME
    shutil.copytree(PROJECTS / GAME, folder)
    alone = dataclasses.replace(paths, projects=tmp_path / "projects")
    (folder / "games" / "original.jsonl").unlink()
    result = desk.result(alone, GAME)
    assert result["scores"]["original"] is None and result["versus"] is None and result["first"]["won"]
    assert desk.one_game(alone, GAME, result["first"]["won"])["original"] is None
    (folder / "games" / "trained.jsonl").unlink()
    desk.load.cache_clear()
    result = desk.result(alone, GAME)
    assert result["scores"] == {"original": None, "trained": None} and result["guesses"] is None


@pytest.fixture
def waiting(paths, tmp_path):
    """A copy of the example with a small file in place of the model."""
    folder = tmp_path / "studio" / "projects" / GAME
    shutil.copytree(PROJECTS / GAME, folder)
    about = (folder / "game.toml").read_text()
    size, digest = desk.load(PROJECTS, GAME).about["version"]["file_bytes"], sha256(SMALL).hexdigest()
    old = desk.load(PROJECTS, GAME).about["version"]["file_sha256"]
    (folder / "game.toml").write_text(about.replace(str(size), str(len(SMALL))).replace(old, digest))
    own = dataclasses.replace(paths, projects=tmp_path / "studio" / "projects")
    file = desk.outside_file(own, GAME)
    file.parent.mkdir(parents=True)
    file.write_bytes(SMALL)
    return own


def test_the_version_comes_in_only_when_asked_and_leaves_whole(waiting, connection):
    before = connection.total_changes
    assert desk.result(waiting, GAME)["version"]["state"] == "offered"
    assert not waiting.games.exists(), "reading the page writes nothing"
    version = desk.add_version(waiting, GAME)["version"]
    kept = json.loads((waiting.games / GAME / "version.json").read_text())
    assert version["state"] == "here" and version["path"].endswith("model.gguf")
    assert kept["origin"] == "trained outside the studio with the same method"
    assert kept["scores"]["trained"]["won"] == 65 and kept["trained_on"] == "2026-12-27"
    assert desk.add_version(waiting, GAME)["version"] == version, "a second click adds nothing"
    assert desk.remove_version(waiting, GAME)["version"]["state"] == "offered"
    assert list(waiting.games.iterdir()) == [] and desk.outside_file(waiting, GAME).is_file()
    assert connection.total_changes == before


def test_another_file_is_never_added(waiting):
    desk.outside_file(waiting, GAME).write_bytes(SMALL[::-1])
    with pytest.raises(Refused, match="isn't the one that was scored"):
        desk.add_version(waiting, GAME)
    assert list(waiting.games.iterdir()) == []


def test_a_full_disk_refuses_the_version(waiting, monkeypatch):
    monkeypatch.setattr(desk.shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(1, 1, 500))
    with pytest.raises(Refused, match="needs more"):
        desk.add_version(waiting, GAME)


def test_without_its_file_there_is_nothing_to_add_or_delete(waiting):
    desk.outside_file(waiting, GAME).unlink()
    with pytest.raises(Refused, match="nothing to add"):
        desk.add_version(waiting, GAME)
    with pytest.raises(Refused, match="isn't in the studio"):
        desk.remove_version(waiting, GAME)


def test_a_game_is_not_a_use_case_to_train(paths):
    assert GAME not in {project.id for project in list_projects(paths.projects)}
    with pytest.raises(Refused, match="Make a use case from its games"):
        load_project(paths.holding(GAME), GAME)


def test_the_pages_read_the_game_and_every_other_address_refuses_it(client, monkeypatch, tmp_path):
    monkeypatch.setattr(desk, "outside_file", lambda *_: tmp_path / "none.gguf")
    assert [game["id"] for game in client.get("/api/studio").json()["games"]] == [GAME]
    result = client.get(f"/api/games/{GAME}").json()
    one = client.get(f"/api/games/{GAME}/tests/{result['first']['lost']}").json()
    assert one["trained"]["won"] is False and one["items"][0]["make"] > 0
    page_of = client.get(f"/api/games/{GAME}/training", params={"depth": 4, "page": 14}).json()
    assert page_of["pages"] == 15 and len(page_of["games"]) == 50
    assert client.get(f"/api/games/{GAME}/training/2999").json()["trained"]["won"]
    for wrong in ("tests/none", "training/3000", "training/-1", "training?page=99"):
        assert client.get(f"/api/games/{GAME}/{wrong}").status_code == 400
    assert client.get("/api/games/emoji").status_code == 400
    assert client.post(f"/api/games/{GAME}/version", json={}).status_code == 409
    for path in ("benchmark", "models", "data", "talk"):
        refused = client.get(f"/api/projects/{GAME}/{path}")
        assert refused.status_code == 409 and refused.json()["error"] == ONLY_A_GAME
