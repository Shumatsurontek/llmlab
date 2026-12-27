"""For a use case made from games, whole games compare the versions. The next call is a detail."""

from __future__ import annotations

import json

import pytest
from studio.benchmarks import desk, offered, results
from studio.games import desk as games

from studio import advice, library, measure, tools
from studio.projects import load_project

VERSION = {"version": 1, "settings": {"method": "lora"}}
GAME = offered.one("crafting")


def _row(name, asked, after, before, tone, questions, *, decides=False, detail=False):
    gap = {"certain": tone != "quiet", "detectable": 0.05}
    sides = {"after": {"score": after}, "before": {"score": before}}
    return {
        **{"id": name, "name": name, "asked": asked, "general": asked == "questions", "decides": decides},
        **{"detail": detail, "questions": questions, "gap": gap, "meaning": {"tone": tone}, **sides},
        "chosen_on": measure.ASIDE,
        "cut": "",
    }


def _games(won: int, *, certain: bool) -> dict:
    return {"said": results.games_said("Version 1", won=won, before=4, games=60, certain=certain)}


@pytest.mark.parametrize(
    ("tone", "won", "said"),
    [
        ("good", 36, "Version 1 wins 36 of 60 games, and the original won 4"),
        ("bad", 0, "Version 1 wins 0 of 60 games, and the original won 4"),
        ("quiet", 6, "Version 1 and the original are too close to tell on whole games"),
    ],
)
def test_whole_games_give_the_headline_of_a_use_case_made_from_games(tone, won, said):
    rows = [
        _row("crafting", "games", won / 60, 4 / 60, tone, 60, decides=True),
        _row("next", "messages", 0.98, 1.0, "quiet", 100, detail=True),
        _row("arc-easy", "questions", 0.72, 0.74, "quiet", 200),
    ]
    title, figures = desk._headline(VERSION, rows, None, _games(won, certain=tone != "quiet"))
    assert title == said
    assert "arc-easy: 72%" in figures, "the general questions stay beside the games"
    alone = [{**rows[1], "decides": True, "detail": False}, rows[2]]
    title, _ = desk._headline(VERSION, alone, None, None)
    assert title == "Version 1 doesn't clearly beat the best prompt", "other use cases keep their headline"


def test_a_loss_elsewhere_is_never_hidden_by_won_games():
    rows = [
        _row("crafting", "games", 0.6, 4 / 60, "good", 60, decides=True),
        _row("arc-easy", "questions", 0.4, 0.74, "bad", 200),
    ]
    lost = {"ids": ["arc-easy"], "said": "loses 34 points"}
    title, _ = desk._headline(VERSION, rows, lost, _games(36, certain=True))
    assert title.endswith(", but loses 34 points")


@pytest.fixture
def two(studio):
    """Two versions of a player. `win` says how many games one of them won."""
    told = games.make_use_case(studio.connection, studio.paths, "crafting", 500)
    project = load_project(studio.paths.own_projects, told["project"])
    asked = {"project": project.id, "examples": 0, "model": "Qwen/Qwen3-1.7B", "benchmarks": (GAME.id,)}
    for seed in (1, 2):
        run = studio.to_training(**asked) if seed == 1 else studio.create(**asked, seed=seed)
        if seed == 2:
            assert studio.advance(run) == "waiting"
            studio.approve_price(run)
        assert studio.advance(run) == "done"

    def win(number: int, won: int | None) -> None:
        line = next(one for one in library.models(*here) if one["version"] == number)
        for side, count in ((measure.TRAINED, won), (results.ORIGINAL, 4)):
            key = results.keys(studio.paths, line, GAME)[side]
            if count is None:
                studio.connection.execute("DELETE FROM measurements WHERE key = ?", (key,))
                return
            answers = measure.find(studio.connection, key)["answers"]
            for place, answer in enumerate(answers):
                answer.update(share=float(place < count), passed=place < count)
            studio.connection.execute(
                "UPDATE measurements SET answers = ? WHERE key = ?", (json.dumps(answers), key)
            )

    here = (studio.connection, studio.paths, project)
    return here, win


def _desk(here) -> tools.Desk:
    return tools.Desk(connection=here[0], paths=here[1], project=here[2], writer="stand-in")


def test_two_versions_are_compared_game_by_game(two):
    here, win = two
    win(1, 36)
    win(2, 51)
    told = library.versions(*here, on=GAME.id, data_version=None)
    assert (told["name"], told["questions"]) == (GAME.name, 60)
    assert {one["version"]: round(one["score"] * 60) for one in told["versions"]} == {1: 36, 2: 51}
    second = next(one for one in told["versions"] if one["version"] == 2)
    (gap,) = second["gaps"].values()
    assert gap["certain"] and gap["gain"] == pytest.approx(15 / 60)


def test_saphira_is_told_that_whole_games_decide(two):
    here, win = two
    win(1, 36)
    win(2, 51)
    told = tools.overview(_desk(here))
    assert told["test_that_decides"]["name"] == GAME.name
    newest = told["versions_newest_first"][0]
    assert newest["whole_games_that_decide"]["won"] == 51
    assert "score_on_the_test_that_decides" not in newest, "the next call must not look like the decision"
    _, compared = tools._compare(_desk(here), tools.Read(tool="compare", version=2, other=1))
    assert compared["whole_games_that_decide"]["won"] == [51, 36]
    assert not any(test["decides_which_version_is_better"] for test in compared["tests"])


def test_a_version_that_has_not_played_gets_no_verdict_from_the_next_call(two):
    here, win = two
    win(1, 36)
    win(2, None)
    line = next(one for one in library.models(*here) if one["version"] == 2)
    assert line["games"] == {"played": False, "said": "Version 2 hasn't played whole games"}
    _, compared = tools._compare(_desk(here), tools.Read(tool="compare", version=2, other=1))
    assert compared["whole_games_that_decide"] == (
        "Version 2 hasn't played whole games. Nothing says yet which one is better."
    )
    told = advice.reading(_desk(here), 2)
    assert told["rows"][0] == {"title": "Whole games", "text": "Version 2 hasn't played whole games."}
    assert told["task"] is None, "the next call is never drawn as the result"


def test_what_a_version_gained_starts_with_its_games(two):
    here, win = two
    win(1, 36)
    told = advice.reading(_desk(here), 1)
    assert told["rows"][0]["text"] == "Version 1 wins 36 of 60 games, and the original won 4."
    assert (told["task"]["name"], told["task"]["questions"]) == (GAME.name, 60)
    assert sum("Crafting game" in row["text"] for row in told["rows"]) == 0, "the games are said once"


def test_only_a_use_case_made_from_games_has_games(studio):
    assert library.game_of(studio.project) is None
    told = tools.overview(_desk((studio.connection, studio.paths, studio.project)))
    assert "messages" in told["test_that_decides"]


def test_a_diagnosis_about_the_games_is_read_against_the_games(two):
    here, win = two
    win(1, 36)
    line = next(one for one in library.models(*here) if one["version"] == 1)
    text = "Version 1 wins 36 of 60 games, and the original won 4."
    changed = here[0].execute(
        """UPDATE steps SET outputs = json_set(outputs, '$.diagnosis', ?)
           WHERE pipeline_id = ? AND name = 'propose'""",
        (text, line["pipeline_id"]),
    )
    assert changed.rowcount == 1
    told = library.corrections(*here, line["pipeline_id"], line["loop"])
    assert not [one for one in told if "says something else" in one], told
