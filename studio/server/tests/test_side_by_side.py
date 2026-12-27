"""Two or three versions side by side, with the simulated trainer: what is refused, what is set aside, what
happens to the others, and how one is chosen."""

from __future__ import annotations

import contextlib
import json
import os
import random
from dataclasses import replace

import pytest
from modal_world import holds
from studio.db import initialise, session
from studio.errors import Refused, StepFailed, StudioError
from studio.settings import STARTING_SETTINGS, Version

from studio import catalogue, engine, estimate, ledger, library, together


def of(*methods: str) -> tuple[Version, ...]:
    return tuple(Version(method=method, learning_rate=2e-4) for method in methods)


THREE = of("lora", "dora", "qlora")


def to_price(studio, versions=THREE, **options) -> tuple[str, dict]:
    pipeline_id = studio.create(versions=versions, **{"score_tests": False, **options})
    studio.advance(pipeline_id)
    studio.approve_examples(pipeline_id)
    assert studio.advance(pipeline_id) == "waiting"
    return pipeline_id, studio.step(pipeline_id, "price")["outputs"]["together"]


def approve(studio, pipeline_id: str, plan: dict, versions=THREE) -> None:
    decision = {
        "settings": plan["settings"],
        "approved_usd": plan["worst_usd"],
        "versions": [version.model_dump() for version in versions],
        "at": "test",
    }
    engine.decide(studio.connection, studio.paths, studio.trainer, pipeline_id, "price", decision)


def group(studio, versions=THREE, **options) -> tuple[str, list[str]]:
    pipeline_id, plan = to_price(studio, versions, **options)
    approve(studio, pipeline_id, plan, versions)
    group_id = together.group_of(studio.connection, pipeline_id)
    return group_id, together.runs_of(studio.connection, group_id)


def finish(studio, runs: list[str]) -> None:
    for one in runs:
        while studio.pipeline(one)["status"] == "running":
            studio.advance(one)


def page(studio, group_id: str) -> dict:
    seen = together.page(studio.connection, studio.paths, group_id)
    holds(seen)
    return seen


def failing(studio, monkeypatch, *broken: str) -> None:
    """The machines of these runs can't be sent."""
    submit = studio.trainer.submit

    def refuse(job):
        if job.kind == "train" and job.id.split("-")[0] in broken:
            raise StepFailed("Modal refused this machine")
        return submit(job)

    monkeypatch.setattr(studio.trainer, "submit", refuse)


def dies_while_training(studio, monkeypatch, dies=lambda: True) -> None:
    """The machines end from outside once they have been paid for."""
    poll = studio.trainer.poll

    def ended(job, call_id, cursor):
        update = poll(job, call_id, cursor)
        if job.kind != "train" or update.state != "succeeded" or not dies():
            return update
        return replace(update, state="failed", result=None, error="It was ended from outside.")

    monkeypatch.setattr(studio.trainer, "poll", ended)


class TestWhatTheServerRefuses:
    @pytest.mark.parametrize(
        "versions, options, words",
        [
            (of("lora", "dora", "qlora", "loraplus"), {}, "At most 3"),
            (of("lora", "lora"), {}, "is there twice"),
            (of("lora"), {}, "nothing to be compared with"),
            (THREE, {"gpu": "mac"}, "one version at a time"),
            (THREE, {"score_tests": True}, "messages kept aside"),
            (THREE, {"loops": 2}, "made once"),
        ],
    )
    def test_before_anything_is_written(self, studio, versions, options, words):
        with pytest.raises(Refused, match=words):
            studio.create(versions=versions, **{"score_tests": False, **options})
        assert studio.connection.execute("SELECT COUNT(*) FROM pipelines").fetchone()[0] == 0

    def test_a_sum_over_what_is_left_and_taking_one_out_makes_room(self, studio, monkeypatch):
        pipeline_id, plan = to_price(studio)
        two = plan["worst_usd"] - plan["versions"][2]["worst_usd"]
        monkeypatch.setattr("studio.pipeline.pricing.gpu_budget_usd", lambda: two + 0.01)
        monkeypatch.setattr("studio.ledger.gpu_budget_usd", lambda: two + 0.01)
        with pytest.raises(Refused, match="Take one out"):
            approve(studio, pipeline_id, plan)
        assert studio.connection.execute("SELECT COUNT(*) FROM pipelines").fetchone()[0] == 1
        settings = STARTING_SETTINGS.model_validate(plan["settings"])
        left = engine.preview(
            studio.connection, studio.paths, studio.trainer, pipeline_id, settings, THREE[:2]
        )["together"]
        assert (left["allowed"], left["worst_usd"]) == (True, pytest.approx(two))
        approve(studio, pipeline_id, left, THREE[:2])
        assert (
            len(together.runs_of(studio.connection, together.group_of(studio.connection, pipeline_id))) == 2
        )

    def test_a_price_that_is_not_the_one_shown(self, studio):
        pipeline_id, plan = to_price(studio)
        with pytest.raises(Refused, match="price changed"):
            approve(studio, pipeline_id, {**plan, "worst_usd": plan["worst_usd"] - 0.1})

    def test_a_version_that_was_never_asked_for(self, studio):
        pipeline_id, plan = to_price(studio, THREE[:2])
        with pytest.raises(Refused, match="not the versions"):
            approve(studio, pipeline_id, plan, THREE)

    def test_other_settings_when_one_is_priced_again(self, studio, monkeypatch):
        _group_id, runs = group(studio)
        config = studio.pipeline(runs[1])["config"]["settings"]
        other = STARTING_SETTINGS.model_validate({**config, "gpu": "A10"})
        with pytest.raises(Refused, match="only its time limit"):
            together.refuse_other_settings(studio.connection, studio.pipeline(runs[1]), other)
        longer = STARTING_SETTINGS.model_validate({**config, "most_minutes": 90})
        together.refuse_other_settings(studio.connection, studio.pipeline(runs[1]), longer)


class TestOnePriceForAll:
    def test_the_amount_is_the_sum_and_the_time_is_the_longest(self, studio):
        _, plan = to_price(studio)
        each = plan["versions"]
        assert [one["settings"]["method"] for one in each] == ["lora", "dora", "qlora"]
        assert plan["worst_usd"] == pytest.approx(sum(one["worst_usd"] for one in each))
        assert plan["train_seconds"] == max(one["train_seconds"] for one in each)

    def test_one_card_is_chosen_for_the_most_demanding_method_and_frozen(self, studio, monkeypatch):
        cards = tuple(replace(card, tried=card.id in ("L4", "L40S")) for card in catalogue.CARDS)
        monkeypatch.setattr(catalogue, "CARDS", cards)
        lacks = estimate.plan

        def too_small_for_dora(*args, settings, **kwargs):
            found = lacks(*args, settings=settings, **kwargs)
            small = settings.method == "dora" and settings.gpu == "L4"
            return {**found, "lacks_memory": "This card is too small."} if small else found

        monkeypatch.setattr(estimate, "plan", too_small_for_dora)
        pipeline_id, plan = to_price(studio, auto_card=True)
        assert {one["settings"]["gpu"] for one in plan["versions"]} == {"L40S"}
        approve(studio, pipeline_id, plan)
        runs = together.runs_of(studio.connection, together.group_of(studio.connection, pipeline_id))
        kept = [studio.pipeline(one)["config"]["settings"] for one in runs]
        assert {(one["gpu"], one["auto_card"]) for one in kept} == {("L40S", False)}

    def test_only_the_method_differs(self, studio):
        _, runs = group(studio)
        configs = [studio.pipeline(one)["config"]["settings"] for one in runs]
        assert [config.pop("method") for config in configs] == ["lora", "dora", "qlora"]
        assert configs[0] == configs[1] == configs[2]
        files = [(studio.paths.run_dir(one, 1) / "train.jsonl").read_bytes() for one in runs]
        assert files[0] == files[1] == files[2]

    def test_with_one_version_left_it_is_an_ordinary_run(self, studio):
        pipeline_id, _ = to_price(studio)
        plan = studio.step(pipeline_id, "price")["outputs"]
        settings = STARTING_SETTINGS.model_validate({**plan["settings"], "method": "dora"})
        alone = engine.preview(studio.connection, studio.paths, studio.trainer, pipeline_id, settings)
        approve(studio, pipeline_id, alone, of("dora"))
        assert together.group_of(studio.connection, pipeline_id) is None
        assert studio.pipeline(pipeline_id)["config"]["settings"]["method"] == "dora"
        finish(studio, [pipeline_id])
        assert studio.pipeline(pipeline_id)["status"] == "done"


def dearer(monkeypatch, *, times: float = 2) -> None:
    cards = tuple(replace(gpu, usd_per_second=gpu.usd_per_second * times) for gpu in catalogue.GPUS)
    monkeypatch.setattr(catalogue, "GPUS", cards)


class TestAPriceThatRisesAfterTheClick:
    def waits(self, studio) -> list[str]:
        rows = studio.connection.execute("SELECT id FROM pipelines WHERE status = 'waiting'").fetchall()
        return [row["id"] for row in rows]

    def test_nothing_leaves_and_the_whole_comparison_is_asked_again(self, studio, monkeypatch):
        first, plan = to_price(studio)
        approve(studio, first, plan)
        copies = together.runs_of(studio.connection, together.group_of(studio.connection, first))[1:]
        dearer(monkeypatch)
        assert studio.advance(first) == "waiting"
        assert studio.ledger() == [], "nothing is reserved, so nothing was sent"
        assert self.waits(studio) == [first] and together.group_of(studio.connection, first) is None
        again = studio.step(first, "price")["outputs"]["together"]
        assert again["no_longer_usd"] == plan["worst_usd"] < again["worst_usd"]
        assert again["first_version"] == plan["first_version"]
        assert [one["settings"]["method"] for one in again["versions"]] == ["lora", "dora", "qlora"]
        assert not any(studio.paths.run_dir(one, 1).parent.exists() for one in copies)
        for table in ("pipelines", "steps", "events", "versions"):
            key = "id" if table == "pipelines" else "pipeline_id"
            found = {row[0] for row in studio.connection.execute(f"SELECT {key} FROM {table}")}
            assert not found & set(copies), table

    def test_the_new_price_trains_all_three_once(self, studio, monkeypatch):
        first, plan = to_price(studio)
        approve(studio, first, plan)
        dearer(monkeypatch)
        studio.advance(first)
        approve(studio, first, studio.step(first, "price")["outputs"]["together"])
        runs = together.runs_of(studio.connection, together.group_of(studio.connection, first))
        finish(studio, runs)
        assert [studio.pipeline(one)["status"] for one in runs] == ["done"] * 3
        trained = [entry["pipeline_id"] for entry in studio.ledger() if entry["step"] == "train"]
        assert sorted(trained) == sorted(runs)

    def test_only_the_sum_counts(self, studio, monkeypatch):
        first, plan = to_price(studio)
        approve(studio, first, plan)
        real = together.guesser

        def moved(context):
            change = {"lora": 0.05, "dora": -0.03, "qlora": -0.02}
            guess = real(context)

            def also(one):
                made = guess(one)
                return {**made, "worst_usd": round(made["worst_usd"] + change[one.method], 4)}

            return also

        monkeypatch.setattr(together, "guesser", moved)
        runs = together.runs_of(studio.connection, together.group_of(studio.connection, first))
        finish(studio, runs)
        assert [studio.pipeline(one)["status"] for one in runs] == ["done"] * 3

    def test_a_longer_guess_changes_nothing_once_the_sum_is_set_aside(self, studio, monkeypatch):
        first, plan = to_price(studio)
        approve(studio, first, plan)
        runs = together.runs_of(studio.connection, together.group_of(studio.connection, first))
        assert together.set_aside(studio.connection, studio.trainer, runs) == ([], "")
        monkeypatch.setattr(estimate, "SAFETY_FACTOR", estimate.SAFETY_FACTOR * 40)
        finish(studio, runs)
        assert [studio.pipeline(one)["status"] for one in runs] == ["done"] * 3
        assert sum(entry["reserved_usd"] for entry in studio.ledger()) <= plan["worst_usd"] + 1e-3

    def test_a_dearer_card_after_the_sum_is_set_aside_sends_nothing(self, studio, monkeypatch):
        first, plan = to_price(studio)
        approve(studio, first, plan)
        runs = together.runs_of(studio.connection, together.group_of(studio.connection, first))
        together.set_aside(studio.connection, studio.trainer, runs)
        dearer(monkeypatch)
        finish(studio, runs)
        assert [studio.pipeline(one)["status"] for one in runs] == ["failed"] * 3
        assert "Nothing was started or spent" in studio.pipeline(first)["reason"]
        assert all(entry["state"] == "settled" and entry["spent_usd"] == 0 for entry in studio.ledger())
        engine.resume(studio.connection, studio.paths, studio.trainer, first)
        assert studio.advance(first) == "waiting" and studio.step(first, "price")["status"] == "waiting"

    def test_with_one_already_stopped_the_two_others_each_ask(self, studio, monkeypatch):
        first, plan = to_price(studio)
        approve(studio, first, plan)
        group_id = together.group_of(studio.connection, first)
        runs = together.runs_of(studio.connection, group_id)
        engine.stop(studio.connection, studio.trainer, runs[1])
        dearer(monkeypatch)
        finish(studio, runs)
        assert studio.ledger() == []
        assert [studio.pipeline(one)["status"] for one in runs] == ["waiting", "stopped", "waiting"]
        assert all(studio.step(one, "price")["outputs"]["no_longer_usd"] for one in (runs[0], runs[2]))
        seen = page(studio, group_id)
        assert [(run["at"], run["training"], run["approved_usd"]) for run in seen["runs"][::2]] == [
            ("price", False, 0.0)
        ] * 2, "the amount that was approved no longer holds"

    def test_one_that_is_tried_again_asks_its_new_price_on_a_page_that_opens(self, studio, monkeypatch):
        group_id, runs = group(studio)
        dies_while_training(studio, monkeypatch)
        finish(studio, runs)
        assert all(run["status"] == "failed" and run["usd"] > 0 for run in page(studio, group_id)["runs"])
        engine.resume(studio.connection, studio.paths, studio.trainer, runs[0])
        assert page(studio, group_id)["runs"][0]["training"] is False, "it is only being priced again"
        finish(studio, runs)
        waits = page(studio, group_id)["runs"][0]
        assert (waits["status"], waits["at"], waits["training"]) == ("waiting", "price", False)
        assert waits["seconds_left"] is None and waits["most_usd"] == waits["usd"] > 0
        assert engine.stop(studio.connection, studio.trainer, runs[0])["gpu_off"]
        assert page(studio, group_id)["runs"][0]["status"] == "stopped"


MOVES = 14


class TestThePageOpensAtEveryStep:
    """Moves drawn at random, by the studio and by the person, with the page read after each one."""

    @pytest.mark.parametrize("seed", range(int(os.environ.get("STUDIO_RANDOM_PAGES", 12))))
    def test_whatever_the_order(self, studio, monkeypatch, seed):
        draw, broken = random.Random(seed), set()
        first, plan = to_price(studio)
        approve(studio, first, plan)
        submit = studio.trainer.submit

        def sometimes(job):
            if job.kind in broken:
                raise StepFailed("Modal refused this machine")
            return submit(job)

        monkeypatch.setattr(studio.trainer, "submit", sometimes)
        dies_while_training(studio, monkeypatch, lambda: draw.random() < 0.6)
        for _ in range(MOVES):
            group_id = together.group_of(studio.connection, first)
            if group_id is None:
                approve(studio, first, studio.step(first, "price")["outputs"]["together"])
                continue
            one = draw.choice(together.runs_of(studio.connection, group_id))
            status, move = studio.pipeline(one)["status"], draw.random()
            if move < 0.12:
                dearer(monkeypatch, times=1.5)
            elif move < 0.24:
                broken ^= {draw.choice(("train", "export"))}
            elif status == "running" and move < 0.85:
                try:
                    studio.advance(one)
                except StudioError:
                    assert together.group_of(studio.connection, first) is None, "all are asked again as one"
            elif status in ("running", "waiting") and move < 0.93:
                engine.stop(studio.connection, studio.trainer, one)
            elif status == "waiting":
                own = studio.step(one, "price")["outputs"]
                decision = {"settings": own["settings"], "approved_usd": own["worst_usd"], "at": "test"}
                engine.decide(studio.connection, studio.paths, studio.trainer, one, "price", decision)
            elif status in ("failed", "stopped"):
                with contextlib.suppress(Refused):
                    engine.resume(studio.connection, studio.paths, studio.trainer, one)
            group_id = together.group_of(studio.connection, first)
            if group_id is not None:
                page(studio, group_id)


class TestTheSumIsSetAside:
    def held(self, studio) -> list[tuple]:
        return [(row["pipeline_id"], row["state"], row["reserved_usd"]) for row in studio.ledger()]

    def test_before_the_first_machine(self, studio, monkeypatch):
        _, runs = group(studio)
        total = sum(studio.step(one, "price")["outputs"]["approved_usd"] for one in runs)
        seen, submit = [], studio.trainer.submit

        def look(job):
            with session(studio.paths.database) as opened:
                rows = opened.execute("SELECT reserved_usd FROM ledger WHERE step = 'train'").fetchall()
            seen.append(sum(row["reserved_usd"] for row in rows))
            return submit(job)

        monkeypatch.setattr(studio.trainer, "submit", look)
        studio.advance(runs[0])
        assert seen[:3] == [pytest.approx(total)] * 3

    def test_all_or_none(self, studio, monkeypatch):
        _, runs = group(studio)
        first = studio.step(runs[0], "price")["outputs"]["approved_usd"]
        monkeypatch.setattr("studio.ledger.gpu_budget_usd", lambda: first * 2.5)
        studio.advance(runs[0])
        assert [studio.pipeline(one)["status"] for one in runs] == ["failed"] * 3
        assert self.held(studio) == [], "two of them would have fitted, and none was sent"


class TestWhatHappensToTheOthers:
    def test_when_one_cannot_be_sent(self, studio, monkeypatch):
        group_id, runs = group(studio)
        failing(studio, monkeypatch, runs[1])
        finish(studio, runs)
        assert [studio.pipeline(one)["status"] for one in runs] == ["done", "failed", "done"]
        assert all(row["state"] == "settled" for row in studio.ledger())
        seen = page(studio, group_id)
        assert seen["left_alone"] is None and "refused this machine" in seen["runs"][1]["error"]
        assert seen["verdict"]["kind"] in ("keep", "close") and runs[1] not in seen["verdict"]["gaps"]

    def test_when_only_one_is_left_it_can_go_on_as_an_ordinary_run(self, studio, monkeypatch):
        group_id, runs = group(studio)
        failing(studio, monkeypatch, *runs[:2])
        studio.advance(runs[0])
        seen = page(studio, group_id) if studio.pipeline(runs[2])["status"] == "running" else None
        if seen is not None:
            assert seen["left_alone"] == runs[2]
        assert together.make_ordinary(studio.connection, group_id) == runs[2]
        assert together.group_of(studio.connection, runs[2]) is None
        finish(studio, [runs[2]])
        assert studio.pipeline(runs[2])["status"] == "done"
        assert runs[2] not in library.undecided(studio.connection)

    def test_two_left_are_still_a_comparison(self, studio, monkeypatch):
        group_id, runs = group(studio)
        failing(studio, monkeypatch, runs[0])
        studio.advance(runs[0])
        with pytest.raises(Refused, match="still something to compare"):
            together.make_ordinary(studio.connection, group_id)

    def test_stopping_one_leaves_the_others(self, studio):
        _group_id, runs = group(studio)
        engine.stop(studio.connection, studio.trainer, runs[1])
        finish(studio, runs)
        assert [studio.pipeline(one)["status"] for one in runs] == ["done", "stopped", "done"]

    def test_stop_all(self, studio):
        group_id, runs = group(studio)
        assert engine.stop_together(studio.connection, studio.trainer, group_id)["gpu_off"]
        finish(studio, runs)
        assert [studio.pipeline(one)["status"] for one in runs] == ["stopped"] * 3
        assert page(studio, group_id)["verdict"]["kind"] == "none"

    def test_a_studio_that_reopens_finishes_every_one(self, studio, monkeypatch):
        """The studio closes once the sum is set aside and before any machine is sent."""
        _, runs = group(studio)
        with monkeypatch.context() as closed:
            closed.setattr(engine, "threading", None)
            with pytest.raises(AttributeError):
                studio.advance(runs[0])
        assert len(studio.ledger()) == 3
        finish(studio, runs)
        assert [studio.pipeline(one)["status"] for one in runs] == ["done"] * 3
        trainings = [row for row in studio.ledger() if row["step"] == "train"]
        assert sorted(row["pipeline_id"] for row in trainings) == sorted(runs)

    def test_a_version_stopped_before_it_was_sent_gives_its_amount_back(self, studio, monkeypatch):
        """The studio closed with the sum set aside. One version is stopped before the others go on."""
        _, runs = group(studio)
        with monkeypatch.context() as closed:
            closed.setattr(engine, "threading", None)
            with pytest.raises(AttributeError):
                studio.advance(runs[0])
        engine.stop(studio.connection, studio.trainer, runs[1])
        finish(studio, runs)
        rows = {row["pipeline_id"]: row for row in studio.ledger() if row["step"] == "train"}
        assert (rows[runs[1]]["state"], rows[runs[1]]["spent_usd"]) == ("settled", 0)
        assert [studio.pipeline(one)["status"] for one in runs] == ["done", "stopped", "done"]

    def test_the_mac_works_on_one_version_at_a_time_after_all_are_trained(self, studio, monkeypatch):
        _, runs = group(studio)
        order, submit = [], studio.trainer.submit

        def noted(job):
            order.append((job.kind, job.id.split("-")[0]))
            return submit(job)

        monkeypatch.setattr(studio.trainer, "submit", noted)
        finish(studio, runs)
        assert {kind for kind, _ in order[:3]} == {"train"}
        after = [one for kind, one in order[3:] if kind == "export"]
        assert after == runs


class TestTheScoresStayHidden:
    def test_until_every_version_is_scored(self, studio):
        group_id, runs = group(studio)
        finish(studio, runs[:2])
        seen = page(studio, group_id)
        assert seen["verdict"] is None and all("scores" not in run for run in seen["runs"])
        entries = {
            entry["pipeline_id"]: entry
            for entry in library.models(studio.connection, studio.paths, studio.project)
        }
        assert all(entries[one]["aside"] is None for one in runs if one in entries)
        with pytest.raises(Refused, match="Wait until every version"):
            engine.score_on_tests(studio.connection, studio.paths, runs[0])
        finish(studio, runs[2:])
        seen = page(studio, group_id)
        assert seen["verdict"]["checks"] == 3 and all(run["scores"] for run in seen["runs"])

    def test_the_verdict_is_decided_once(self, studio):
        group_id, runs = group(studio)
        finish(studio, runs)
        first = page(studio, group_id)["verdict"]
        studio.connection.execute(
            "UPDATE ledger SET spent_usd = spent_usd * 100 WHERE pipeline_id = ?", runs[:1]
        )
        assert page(studio, group_id)["verdict"] == first

    def test_only_the_version_kept_meets_the_tests(self, studio):
        group_id, runs = group(studio)
        finish(studio, runs)
        engine.score_on_tests(studio.connection, studio.paths, runs[1])
        assert page(studio, group_id)["kept"] == runs[1]
        for other in (runs[0], runs[2]):
            with pytest.raises(Refused):
                together.go_on(studio.connection, other)
        scores = [studio.step(one, "score")["outputs"] for one in (runs[0], runs[2])]
        assert all(not one.get("tests") for one in scores)

    def test_the_page_keeps_the_scores_that_the_choice_was_made_from(self, studio):
        group_id, runs = group(studio)
        finish(studio, runs)
        before = page(studio, group_id)
        engine.score_on_tests(studio.connection, studio.paths, runs[1])
        finish(studio, runs)
        outputs = studio.step(runs[1], "score")["outputs"]
        for row in outputs["validation"]["answers"]:
            row.update(share=0.0, passed=False)
        studio.connection.execute(
            "UPDATE steps SET outputs = ? WHERE pipeline_id = ? AND name = 'score'",
            (json.dumps(outputs), runs[1]),
        )
        after = page(studio, group_id)
        assert after["verdict"] == before["verdict"]
        assert [run["scores"] for run in after["runs"]] == [run["scores"] for run in before["runs"]]


def answers(share: float, count: int, seed: int) -> list[dict]:
    draw = random.Random(seed)
    return [{"share": float(draw.random() < share)} for _ in range(count)]


def one(name: str, rows: list[dict], *, cost: float = 0.1, lost: bool = False) -> dict:
    return {"id": name, "answers": rows, "cost": cost, "lost": lost}


class TestTheChoice:
    LOW, HIGH = [{"share": 0.0}] * 60 + [{"share": 1.0}] * 40, [{"share": 1.0}] * 90 + [{"share": 0.0}] * 10

    def test_a_clear_winner_is_kept(self):
        found = together.decide([one("a", self.LOW), one("b", self.HIGH, cost=0.9), one("c", self.LOW)])
        assert (found["kind"], found["pick"], found["checks"]) == ("keep", "b", 3)

    def test_too_close_to_tell_keeps_the_cheapest(self):
        rows = [{"share": 0.0}] * 30 + [{"share": 1.0}] * 70
        better = [{"share": 1.0}] * 2 + rows[2:]
        found = together.decide(
            [one("a", better, cost=0.3), one("b", rows, cost=0.1), one("c", rows, cost=0.2)]
        )
        assert (found["kind"], found["best"], found["pick"], found["cheapest"]) == ("close", "a", "b", True)

    def test_at_the_same_price_to_the_cent_the_best_score_is_kept(self):
        """93% at $0.0312 and 80% at $0.0309: both show $0.03, and 13 points are not worth $0.0003."""
        high = [{"share": 1.0}] * 28 + [{"share": 0.0}] * 2
        low = [{"share": 0.0}] * 4 + [{"share": 1.0}] * 24 + [{"share": 0.0}] * 2
        found = together.decide([one("a", low, cost=0.0309), one("b", high, cost=0.0312)])
        assert (found["kind"], found["pick"], found["cheapest"]) == ("close", "b", False)
        assert found["reason"] == "higher"

    @pytest.mark.parametrize(
        "costs, lost, pick, reason",
        [
            ((0.10, 0.03, 0.05), "", "b", "cheapest"),
            ((0.10, 0.031, 0.030), "", "b", "higher"),
            ((0.03, 0.03, 0.03), "", "a", "higher"),
            ((0.10, 0.03, 0.03), "b", "c", "sound"),
            ((0.10, 0.03, 0.05), "b", "c", "sound"),
            ((0.03, 0.03, 0.05), "b", "a", "higher"),
            ((0.10, 0.03, 0.05), "abc", "b", "cheapest"),
        ],
    )
    def test_the_reason_is_true_of_every_level_version(self, costs, lost, pick, reason):
        """a, b and c are level, each one point behind the one before."""
        rows = [[{"share": 1.0}] * (72 - at) + [{"share": 0.0}] * (28 + at) for at in range(3)]
        versions = [
            one(n, row, cost=cost, lost=n in lost) for n, row, cost in zip("abc", rows, costs, strict=True)
        ]
        for order in (versions, versions[::-1]):
            found = together.decide(order)
            assert (found["pick"], found["reason"]) == (pick, reason)

    def test_the_same_score_at_the_same_price(self):
        rows = answers(0.7, 100, 1)
        two = [one("a", rows, cost=0.031), one("b", rows, cost=0.029)]
        assert together.decide(two)["reason"] == "equal"
        assert together.decide([{**two[0], "lost": True}, two[1]])["reason"] == "sound"

    def test_the_best_lost_another_ability(self):
        found = together.decide([one("a", self.LOW), one("b", self.HIGH, lost=True)])
        assert (found["kind"], found["best"]) == ("lost", "b")

    def test_among_level_versions_one_without_a_loss_is_preferred(self):
        rows = answers(0.7, 100, 1)
        found = together.decide([one("a", rows, cost=0.1, lost=True), one("b", rows, cost=0.2)])
        assert (found["kind"], found["pick"], found["cheapest"]) == ("close", "b", False)

    def test_a_gap_that_is_real_alone_is_not_among_three(self):
        """Fourteen better and three worse out of 100: real when it is the only gap, not one of three."""
        base = [{"share": 0.0}] * 20 + [{"share": 1.0}] * 80
        found = {}
        for better in range(5, 20):
            best = [{"share": 1.0}] * better + [{"share": 0.0}] * (20 - better + 2) + [{"share": 1.0}] * 78
            two = together.decide([one("a", best), one("b", base)])["kind"]
            three = together.decide([one("a", best), one("b", base), one("c", base)])["kind"]
            found[better] = (two, three)
        assert ("keep", "close") in found.values() and ("close", "keep") not in found.values()

    def test_equal_versions_are_rarely_called_different(self):
        """Three versions of the same true strength, 100 messages, 200 times."""
        wrong = 0
        for seed in range(200):
            rows = [answers(0.75, 100, 3 * seed + place) for place in range(3)]
            gaps = together.decide([one(str(place), row) for place, row in enumerate(rows)])
            wrong += gaps["kind"] == "keep"
        assert wrong / 200 <= 0.05

    def test_the_flattery_comes_from_the_real_answers(self):
        few = together.flattery([answers(0.75, 50, seed) for seed in range(3)])
        many = together.flattery([answers(0.75, 500, seed) for seed in range(3)])
        assert 0.03 < few < 0.07 and 0.008 < many < 0.025
        assert together.flattery([answers(1.0, 50, seed) for seed in range(3)]) == 0

    def test_nothing_or_one_left(self):
        assert together.decide([])["kind"] == "none"
        assert together.decide([one("a", self.LOW)])["kind"] == "alone"


def test_claude_reads_the_kept_version_with_the_amount_of_the_whole_comparison(studio):
    _, runs = group(studio)
    first = studio.pipeline(runs[0])["config"] | {"claude_ceiling_usd": 2.0}
    studio.connection.execute("UPDATE pipelines SET config = ? WHERE id = ?", (json.dumps(first), runs[0]))
    finish(studio, runs)
    engine.score_on_tests(studio.connection, studio.paths, runs[2])
    ceilings = [studio.pipeline(one)["config"]["claude_ceiling_usd"] for one in runs]
    assert sum(ceilings) == pytest.approx(2.0) and ceilings[2] > 0 and ceilings[1] == 0


def test_a_studio_from_before_opens_with_its_open_reservation(studio):
    """The old rule allowed one open job. Its row stays valid under the new one."""
    studio.connection.executescript(
        """DROP TABLE side_by_side_runs; DROP TABLE side_by_side; DROP INDEX one_gpu_job_per_run;
           CREATE UNIQUE INDEX one_gpu_job_at_a_time ON ledger (account)
           WHERE account IN ('modal', 'mac', 'fake') AND state != 'settled';"""
    )
    for _ in range(2):
        initialise(studio.paths.database)
    names = {row["name"] for row in studio.connection.execute("SELECT name FROM sqlite_master")}
    assert {"side_by_side", "side_by_side_runs", "one_gpu_job_per_run"} <= names
    assert "one_gpu_job_at_a_time" not in names


class TestTheAddresses:
    def test_a_comparison_from_its_price_to_its_stop(self, studio, client):
        pipeline_id, plan = to_price(studio)
        asked = "versions=lora:0.0002,dora:0.0002"
        settings = "&".join(f"{key}={value}" for key, value in plan["settings"].items())
        two = client.get(f"/api/pipelines/{pipeline_id}/price?{settings}&{asked}")
        assert two.status_code == 200, two.text
        assert len(two.json()["together"]["versions"]) == 2
        body = {
            "settings": plan["settings"],
            "approved_usd": two.json()["together"]["worst_usd"],
            "versions": [version.model_dump() for version in THREE[:2]],
        }
        assert client.post(f"/api/pipelines/{pipeline_id}/price", json=body).status_code == 200
        group_id = client.get(f"/api/pipelines/{pipeline_id}").json()["group"]
        assert {row["group"] for row in client.get("/api/studio").json()["pipelines"]} == {group_id}
        assert len(client.get(f"/api/side-by-side/{group_id}").json()["runs"]) == 2
        assert client.post(f"/api/side-by-side/{group_id}/stop", json={}).json()["gpu_off"]

    def test_no_address_tells_a_score_before_all_are_scored(self, studio, client):
        _, runs = group(studio)
        finish(studio, runs[:1])
        assert studio.step(runs[0], "score")["outputs"]["validation"]["answers"]
        steps = {step["name"]: step for step in client.get(f"/api/pipelines/{runs[0]}").json()["steps"]}
        assert (steps["score"]["status"], steps["score"]["outputs"]) == ("done", {})
        listed = {row["id"]: row for row in client.get("/api/studio").json()["pipelines"]}
        assert listed[runs[0]]["score"] is None
        finish(studio, runs)
        steps = {step["name"]: step for step in client.get(f"/api/pipelines/{runs[0]}").json()["steps"]}
        assert steps["score"]["outputs"]["validation"]

    def test_the_wrong_versions_are_refused(self, studio, client):
        pipeline_id, _ = to_price(studio)
        for wrong in ("lora", "magic:0.1", "lora:x", "lora:0.0002:3"):
            answer = client.get(f"/api/pipelines/{pipeline_id}/price?versions={wrong}")
            assert answer.status_code == 422, wrong

    def test_an_unknown_comparison(self, client):
        assert client.get("/api/side-by-side/nothing").status_code in (404, 409, 400)


def test_this_mac_never_holds_two_models_of_one_comparison(studio):
    _, runs = group(studio)
    export = {"account": "mac", "loop": 1, "step": "export", "worst_usd": 0.0}
    ledger.reserve_gpu(studio.connection, job_id="a", pipeline_id=runs[0], **export)
    ledger.mark_unconfirmed(studio.connection, "a", "may still run")
    with pytest.raises(Refused, match="may still be running"):
        ledger.reserve_gpu(studio.connection, job_id="b", pipeline_id=runs[1], **export)
    ledger.settle(studio.connection, "a", spent_usd=0.0, note="stopped")
    ledger.reserve_gpu(studio.connection, job_id="b", pipeline_id=runs[1], **export)


def test_a_refused_approval_leaves_no_folder(studio):
    first, plan = to_price(studio)
    with pytest.raises(Refused):
        approve(studio, first, {**plan, "worst_usd": plan["worst_usd"] / 2})
    studio.connection.execute("UPDATE steps SET status = 'done' WHERE name = 'price'")
    with pytest.raises(Refused, match="not waiting"):
        together.approve(
            studio.connection,
            engine.context_for(
                studio.connection,
                studio.paths,
                studio.trainer,
                engine.get(studio.connection, first),
                "price",
            ),
            {
                "settings": plan["settings"],
                "approved_usd": plan["worst_usd"],
                "versions": [version.model_dump() for version in THREE],
                "at": "test",
            },
        )
    runs = studio.paths.run_dir(first, 1).parent
    assert [folder.name for folder in runs.parent.iterdir()] == [first]


def test_a_refusal_names_a_saved_step_only_where_the_page_offers_it(studio, monkeypatch):
    dies_while_training(studio, monkeypatch)

    def refused(pipeline_id: str) -> str:
        for _ in range(engine.MAX_FAILURES_PER_STEP - 1):
            assert studio.advance(pipeline_id) == "failed"
            engine.resume(studio.connection, studio.paths, studio.trainer, pipeline_id)
            assert studio.advance(pipeline_id) == "waiting"
            studio.approve_price(pipeline_id)
        assert studio.advance(pipeline_id) == "failed"
        assert engine.last_checkpoint(studio.connection, pipeline_id, 1) is not None
        with pytest.raises(Refused) as told:
            engine.resume(studio.connection, studio.paths, studio.trainer, pipeline_id)
        return str(told.value)

    alone = studio.to_training()
    assert "Make a version from its best saved step" in refused(alone)
    _, runs = group(studio)
    assert refused(runs[0]) == "This step failed 3 times. Start a new run."


def test_players_side_by_side_are_never_picked_on_the_next_call(studio, monkeypatch):
    monkeypatch.setattr(together.offered, "game_of", lambda _: together.offered.one("crafting"))
    group_id, runs = group(studio)
    finish(studio, runs)
    told = together.verdict(studio.connection, studio.paths, group_id)
    assert (told["pick"], told["games_decide"]) == (None, True)
    assert told["best"] in runs and set(told["gaps"]) == set(runs), "the gaps stay as a detail"
