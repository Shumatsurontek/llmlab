"""A version plays new games, code corrects its mistakes, and the next version learns from them."""

from __future__ import annotations

import json
import shutil
import sys
import threading
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import wait_until
from modal_world import JOB
from studio.benchmarks import offered
from studio.db import session
from studio.errors import Refused, StepFailed
from studio.games import corrections, sets, teach, worlds
from studio.games import desk as games
from studio.limits import (
    HELD_OUT_GAMES,
    LEAST_CORRECTIONS,
    MISTAKE_GAMES,
    PERFECT_ASIDE,
    PERFECT_PER_CORRECTION,
)
from studio.settings import STARTING_SETTINGS
from studio.trainer import modal_gpu
from studio_gpu import checkpoints

from studio import engine, examples, library, mistakes, saphira
from studio.projects import load_project

STUDY = Path(__file__).parents[2] / "studies" / "corrected-games"
QWEN = "Qwen/Qwen3-1.7B"


@pytest.fixture
def player(studio):
    """A use case made from games, with one version trained and scored."""
    told = games.make_use_case(studio.connection, studio.paths, "crafting", 500)
    project = load_project(studio.paths.own_projects, told["project"])
    run = studio.to_training(project=project.id, examples=0, model=QWEN, benchmarks=("crafting",))
    assert studio.advance(run) == "done"
    return SimpleNamespace(project=project, run=run)


def learn(studio, player, run: str | None = None) -> str:
    return engine.learn_from_mistakes(
        studio.connection, studio.paths, studio.trainer, player.project, (run or player.run, 1)
    )


def offer(studio, player, trainer: str = "fake") -> str:
    found = mistakes.offer(studio.connection, studio.paths, trainer, player.project, player.run, 1)
    return found["refusal"]


def finished(studio, pipeline_id: str) -> dict:
    """The run once its price is approved and everything is played. Returns its result."""
    assert studio.advance(pipeline_id) == "waiting", studio.pipeline(pipeline_id)["reason"]
    studio.approve_price(pipeline_id)
    assert studio.advance(pipeline_id) == "done", studio.pipeline(pipeline_id)["reason"]
    return studio.step(pipeline_id, "compare")["outputs"]["mistakes"]


def progress(studio, pipeline_id: str, step: str) -> list[dict]:
    rows = studio.connection.execute(
        """SELECT payload FROM events WHERE pipeline_id = ? AND step = ? AND type = 'progress'
           ORDER BY seq""",
        (pipeline_id, step),
    )
    return [json.loads(row["payload"]) for row in rows]


@contextmanager
def working(studio, pipeline_id: str):
    def work() -> None:
        with session(studio.paths.database) as connection:
            engine.advance(connection, studio.paths, studio.trainer, pipeline_id, lambda _: None)

    thread = threading.Thread(target=work)
    thread.start()
    try:
        yield
    finally:
        thread.join(timeout=60)
        assert not thread.is_alive()


def test_the_whole_path_makes_a_version_and_compares_both_on_the_same_games(studio, player):
    assert offer(studio, player) == ""
    run = learn(studio, player)
    assert studio.advance(run) == "waiting"
    assert studio.step(run, "price")["status"] == "waiting", "only the price waits for the person"
    played, data = studio.step(run, "write")["outputs"], studio.step(run, "approve")["outputs"]
    assert played["games"] == MISTAKE_GAMES
    assert data["corrected"] >= LEAST_CORRECTIONS
    assert data["perfect"] == round(data["corrected"] * PERFECT_PER_CORRECTION)
    assert (data["train"], data["validation"]) == (data["corrected"] + data["perfect"], PERFECT_ASIDE)
    told = finished(studio, run)
    sides = told["sides"]
    assert told["games"] == HELD_OUT_GAMES
    assert sides["after"]["won"] > sides["before"]["won"]
    assert sides["after"]["low"] < sides["after"]["score"] < sides["after"]["high"]
    assert {one["id"] for one in told["outside"]} == {"gsm8k", "arc-easy"}
    assert told["said"] == studio.pipeline(run)["reason"]
    newest = library.models(studio.connection, studio.paths, player.project)[0]
    assert (newest["version"], newest["goes_on_from"]) == (2, 1)
    spent = Counter(
        entry["step"] for entry in studio.ledger() if entry["spent_usd"] and entry["pipeline_id"] == run
    )
    assert spent["train"] == 1


def test_the_training_starts_from_the_version_and_learns_only_right_calls(studio, player, monkeypatch):
    sent = []
    submit = studio.trainer.submit
    monkeypatch.setattr(studio.trainer, "submit", lambda job: sent.append(job) or submit(job))
    finished(studio, learn(studio, player))
    spec = next(job.spec for job in sent if job.kind == "train")
    assert spec["start"]["folder"] == str(studio.paths.run_dir(player.run, 1) / "adapter")
    settings = spec["settings"]
    assert (settings["epochs"], settings["learning_rate"], settings["keep"]) == (1, 1e-4, "last_step")
    solved = [text for turn in corrections.opening.solved() for text in turn]
    for row in (*spec["train"], *spec["validation"]):
        assert [turn["content"] for turn in row["history"][: len(solved)]] == solved
        assert min(row["learned"]) >= len(solved), "the solved games are read and never learned"


@pytest.mark.parametrize(
    ("fault", "said"),
    [
        ("loses", "Under 20%, its mistakes don't show it how to win"),
        ("wins", "Over 85%, too few mistakes are left to learn from"),
        ("few", f"it takes {LEAST_CORRECTIONS} to learn from them"),
    ],
)
def test_a_version_with_nothing_to_learn_ends_before_any_price(studio, player, monkeypatch, fault, said):
    monkeypatch.setenv("STUDIO_FAKE_FAULT", fault)
    run = learn(studio, player)
    assert studio.advance(run) == "done", "it is a result, not a failure to try again"
    assert said in studio.pipeline(run)["reason"]
    states = {step["name"]: step["status"] for step in engine.steps_of(studio.connection, run)}
    assert states["check"] == "done"
    assert {states[name] for name in ("approve", "price", "train", "compare", "propose")} == {"skipped"}
    assert not [entry for entry in studio.ledger() if entry["pipeline_id"] == run and entry["reserved_usd"]]
    assert len(library.models(studio.connection, studio.paths, player.project)) == 1


def test_a_stopped_run_keeps_every_finished_game(studio, player, monkeypatch):
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "150")
    monkeypatch.setattr("studio.trainer.benchmark_job.TELL_SECONDS", 0.2)
    run = learn(studio, player)
    with working(studio, run):
        wait_until(lambda: progress(studio, run, "write"), seconds=30)
        assert engine.stop(studio.connection, studio.trainer, run)["gpu_off"]
    assert studio.pipeline(run)["status"] == "stopped"
    (kept,) = studio.paths.parts.glob("*-answers.jsonl")
    before = kept.read_text().splitlines()
    assert 0 < len(before) < MISTAKE_GAMES
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "3000")
    engine.resume(studio.connection, studio.paths, studio.trainer, run)
    assert studio.advance(run) == "waiting"
    after = kept.read_text().splitlines()
    assert after[: len(before)] == before
    assert sorted(json.loads(line)["index"] for line in after) == list(range(MISTAKE_GAMES)), "none twice"


def test_a_comparison_stopped_in_the_middle_goes_on_without_training_again(studio, player, monkeypatch):
    run = learn(studio, player)
    assert studio.advance(run) == "waiting"
    studio.approve_price(run)
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "300")
    monkeypatch.setattr("studio.trainer.benchmark_job.TELL_SECONDS", 0.2)
    with working(studio, run):
        wait_until(lambda: progress(studio, run, "compare"), seconds=60)
        assert engine.stop(studio.connection, studio.trainer, run)["gpu_off"]
    assert studio.pipeline(run)["status"] == "stopped"
    assert studio.step(run, "compare")["status"] == "stopped"
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "3000")
    engine.resume(studio.connection, studio.paths, studio.trainer, run)
    assert studio.advance(run) == "done", "the price was approved once and is not asked again"
    trained = [one for one in studio.ledger() if (one["pipeline_id"], one["step"]) == (run, "train")]
    assert len(trained) == 1
    for path in studio.paths.parts.glob("*-answers.jsonl"):
        places = [json.loads(line)["index"] for line in path.read_text().splitlines()]
        assert sorted(places) == list(range(len(places))), "no game is played twice"


def test_a_price_past_the_limit_is_refused_before_anything_is_sent(studio, player, monkeypatch):
    spent = sum(entry["spent_usd"] for entry in studio.ledger())
    monkeypatch.setenv("STUDIO_GPU_BUDGET_USD", f"{spent + 0.5:.2f}")
    run = learn(studio, player)
    assert studio.advance(run) == "waiting"
    plan = studio.step(run, "price")["outputs"]
    assert not plan["allowed"]
    assert "limit" in plan["refusal"]
    with pytest.raises(Refused, match="limit"):
        studio.approve_price(run)
    here = next(place for place in plan["places"] if place["gpu"] == "mac")
    assert "limit" not in here["refusal"], "this Mac is free"


def test_an_add_on_that_learns_further_keeps_its_shape(studio, player):
    run = learn(studio, player)
    assert studio.advance(run) == "waiting"
    plan = studio.step(run, "price")["outputs"]
    for change in ({"lora_rank": 32}, {"method": "dora"}):
        decision = {"settings": {**plan["settings"], **change}, "approved_usd": plan["worst_usd"]}
        with pytest.raises(Refused, match="goes on from version 1"):
            engine.decide(studio.connection, studio.paths, studio.trainer, run, "price", decision)
    assert {place["settings"]["batch_size"] for place in plan["places"]} == {4}


def test_the_version_that_plays_keeps_its_file_until_the_run_ends(studio, player):
    run = learn(studio, player)
    assert studio.advance(run) == "waiting"
    with pytest.raises(Refused, match="learning from this version"):
        library.delete_model(studio.connection, studio.paths, player.run, 1)
    engine.stop(studio.connection, studio.trainer, run)
    library.delete_model(studio.connection, studio.paths, player.run, 1)
    assert offer(studio, player) == mistakes.NO_FILE


def test_it_is_only_offered_where_code_can_correct(studio):
    run = studio.to_training()
    assert studio.advance(run) == "done"
    told = mistakes.offer(studio.connection, studio.paths, "fake", studio.project, run, 1)
    assert told["refusal"] == mistakes.ONLY_GAMES
    with pytest.raises(Refused, match="code knows every right call"):
        engine.learn_from_mistakes(studio.connection, studio.paths, studio.trainer, studio.project, (run, 1))


def test_it_needs_the_weights_and_the_same_mode_of_the_studio(studio, player):
    assert offer(studio, player, trainer="real") == mistakes.ELSEWHERE
    shutil.rmtree(studio.paths.run_dir(player.run, 1) / "adapter")
    assert offer(studio, player) == mistakes.NO_WEIGHTS


def test_only_lora_was_measured_so_only_lora_goes_on(studio):
    told = games.make_use_case(studio.connection, studio.paths, "crafting", 500)
    project = load_project(studio.paths.own_projects, told["project"])
    run = studio.to_training(project=project.id, examples=0, model=QWEN, method="dora")
    assert studio.advance(run) == "done"
    found = mistakes.offer(studio.connection, studio.paths, "fake", project, run, 1)
    assert found["refusal"] == mistakes.ONLY_LORA


def test_a_second_round_plays_other_games_and_never_the_old_version_again(studio, player, monkeypatch):
    first = learn(studio, player)
    before = finished(studio, first)
    asked = {"pipeline_id": first, "loop": 1, "version": 2}
    learned = sets.named(mistakes.learned(studio.connection, player.project, asked))
    assert {1000, 2000, 20} == {int(game["task"]["id"].split("-")[1]) for game in learned}
    second = learn(studio, player, first)
    monkeypatch.setattr("studio.pipeline.mistakes.MOST_GAMES_WON", 1.0)
    monkeypatch.setattr("studio.pipeline.mistakes.LEAST_CORRECTIONS", 20)
    after = finished(studio, second)
    assert after["sides"]["before"] == before["sides"]["after"]
    lines = [json.loads(path.read_text().splitlines()[0]) for path in studio.paths.parts.glob("*.jsonl")]
    assert len(lines) == 5, "two sets of new games, and one comparison for each of the three versions"


def test_the_three_sets_share_no_recipe_tree():
    learned = worlds.batch(20, 2000)
    test, played = sets.held_out(), sets.played(0, sets.trees(learned))
    away = sets.trees(test) | sets.trees(played)
    perfect = sets.perfect(0, 590, away_from=away)
    sets.refuse_crossing(learned=(*learned, *perfect), played=played, test=test)
    assert {game["task"]["depth"] for game in test} == {3, 4}
    assert {game["task"]["depth"] for game in played} == {4}
    assert (len(test), len(played)) == (HELD_OUT_GAMES, MISTAKE_GAMES)
    for seed, count in ((20, 2000), (offered.GAMES_SEED, offered.GAMES), (teach.TEST_SEED, teach.TEST_GAMES)):
        assert not sets.trees(test) & sets.trees(worlds.batch(seed, count))


def test_a_game_on_both_sides_is_refused_even_under_another_name():
    test = sets.held_out()
    renamed = json.loads(json.dumps(test[0]).replace("raw_", "other_"))
    with pytest.raises(Refused, match="share 1 recipe trees"):
        sets.refuse_crossing(learned=[renamed], played=[], test=test)
    with pytest.raises(Refused, match="share 1 recipe trees"):
        sets.refuse_crossing(learned=[], played=[renamed], test=test)


def test_a_version_that_learned_unknown_games_is_refused():
    with pytest.raises(Refused, match="can't be told apart"):
        sets.named(["a game from a file"])


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(STUDY))
    monkeypatch.delitem(sys.modules, "corrections", raising=False)
    import corrections as published

    yield published
    sys.modules.pop("corrections", None)


def _losing(game: dict) -> list[str]:
    right = [call for _, call in corrections.opening.perfect(game["book"], game["task"])]
    return [*right[:2], json.dumps(corrections.FINISH)]


def _repeating(game: dict) -> list[str]:
    right = [call for _, call in corrections.opening.perfect(game["book"], game["task"])]
    return [right[0], *[right[-2]] * 4]


def test_corrections_are_those_of_the_study_that_measured_them(study):
    for game in worlds.batch(7, 60):
        if game["task"]["depth"] > 1:
            calls = _losing(game)
            mine = corrections.corrected(game["book"], game["task"], calls)
            assert mine is not None
            assert mine == study.corrected(game["book"], game["task"], calls)


def test_no_correction_starts_after_the_end_of_a_real_game(study):
    ended = 0
    for game in worlds.batch(7, 200):
        if game["task"]["depth"] == 1:
            continue
        calls = _repeating(game)
        mistakes_found, _ = corrections.find_mistakes(game["book"], game["task"], calls)
        assert mistakes_found[-1].at == len(calls), "the last refusal ended this game"
        mine = corrections.corrected(game["book"], game["task"], calls)
        shown = sum(turn["role"] == "assistant" for turn in mine["history"]) - len(mine["learned"])
        assert shown - len(corrections.opening.solved()) < len(calls)
        ended += mine != study.corrected(game["book"], game["task"], calls)
    assert ended, "the study kept some of these, and the studio leaves them out"


def test_a_perfect_game_is_read_like_a_corrected_one():
    game = worlds.batch(7, 4)[3]
    example = corrections.perfect(game["book"], game["task"])
    right = corrections.opening.perfect(game["book"], game["task"])
    taught = [example["history"][place]["content"] for place in example["learned"]] + [example["answer"]]
    assert taught == [call for _, call in right]


def test_a_training_that_goes_on_from_a_version_is_unlike_any_other():
    spec = {
        **{"settings": {"epochs": 1}, "model": "m", "revision": "r", "system": "s"},
        **{"train": [], "validation": [], "most_tokens": 4096},
    }
    plain = checkpoints.recipe(spec)
    first = checkpoints.recipe({**spec, "start": {"folder": "/a", "sha": "1"}})
    assert plain == checkpoints.recipe(dict(spec)), "trainings stopped before this still go on"
    assert len({plain, first, checkpoints.recipe({**spec, "start": {"folder": "/a", "sha": "2"}})}) == 3
    assert first == checkpoints.recipe({**spec, "start": {"folder": "/elsewhere", "sha": "1"}})


@pytest.fixture
def volume(monkeypatch, tmp_path):
    """Modal's storage, as a folder of this test."""
    kept = SimpleNamespace(files={}, removed=[], fails=False)

    @contextmanager
    def batch_upload(force):
        assert force
        if kept.fails:
            raise OSError("no network")
        yield SimpleNamespace(put_file=lambda here, there: kept.files.update({there: Path(here).read_text()}))

    monkeypatch.setattr(
        "modal.Volume.from_name",
        lambda *_, **__: SimpleNamespace(
            batch_upload=batch_upload, remove_file=lambda name, **_: kept.removed.append(name)
        ),
    )
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        (tmp_path / name).write_text(name)
    kept.job = replace(JOB, spec={**JOB.spec, "start": {"folder": str(tmp_path), "sha": "1"}})
    return kept


def test_modal_gets_the_version_before_anything_is_paid(volume):
    import modal

    trainer = modal_gpu.ModalTrainer(Path("studio.db"))
    trainer._send_start(modal, volume.job)
    assert volume.files == {
        "job-start/adapter_config.json": "adapter_config.json",
        "job-start/adapter_model.safetensors": "adapter_model.safetensors",
    }
    volume.fails = True
    with pytest.raises(StepFailed, match="nothing was started"):
        trainer._send_start(modal, volume.job)


def test_what_was_sent_to_modal_is_deleted_with_the_job(volume, monkeypatch):
    monkeypatch.setattr("modal.Dict.from_name", lambda *_, **__: SimpleNamespace(pop=lambda *_: None))
    modal_gpu.ModalTrainer(Path("studio.db")).release(volume.job)
    assert volume.removed == ["job", "job-start"]


def test_the_rows_of_this_training_say_what_was_corrected(studio, player):
    run = learn(studio, player)
    assert studio.advance(run) == "waiting"
    data = studio.step(run, "approve")["outputs"]
    rows = library.data_version(studio.connection, player.project, data["version"])["rows"]
    assert sum("mistake" in row for row in rows) == data["corrected"]
    aside = [row for row in rows if row["validation"]]
    assert (
        len(aside) == data["validation"] == len(examples.frozen(studio.paths.run_dir(run, 1), "validation"))
    )
    assert not any("mistake" in row for row in aside), "what is kept aside is always a perfect game"


def test_the_page_offers_it_and_starts_it(client, studio, player):
    place = f"/api/pipelines/{player.run}/loops/1/mistakes"
    told = client.get(place).json()
    assert (told["refusal"], told["games"], told["held_out"]) == ("", MISTAKE_GAMES, HELD_OUT_GAMES)
    assert 900 < told["seconds"] < 1000, "about 16 minutes on this Mac"
    started = client.post(place, json={}).json()["id"]
    assert client.get(f"/api/pipelines/{started}").json()["config"]["mistakes"]["version"] == 1


def test_the_simulated_saphira_says_nothing_of_a_test_without_a_verdict():
    found = {"on_the_tests": [{"test": "First test"}, {"test": "Harder test", "verdict": "Level"}]}
    said = saphira.StandInVoice().say(
        {
            "question": "What next?",
            "summary": {"versions_newest_first": [], "usual_settings": STARTING_SETTINGS.model_dump()},
            "looked_at": [found],
        },
        looks=0,
        model="",
        config_dir="",
        max_usd=0.0,
        should_stop=lambda: False,
    )
    assert [row["text"] for row in said.data["rows"]] == ["Harder test: Level."]
