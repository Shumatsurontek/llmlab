"""What a version still does when only some blocks keep their training, measured on request."""

import json
import threading
from dataclasses import replace

import pytest
from conftest import wait_until
from fastapi.testclient import TestClient
from studio.api import create_app
from studio.errors import Refused
from studio.memory import available_gb
from studio.trainer.fake import FAULT_VARIABLE, SPEED_VARIABLE
from studio_gpu.inside import FIRST, LAST, kept, order, points, together

from studio import engine, forms, inside, ledger, measure
from studio.projects import load_project

VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                              100000.
Pages active:                           1394081.
Pages inactive:                          200000.
Pages speculative:                         1000.
Pages purgeable:                           4976.
"""


@pytest.fixture
def trained(studio):
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "done"
    return pipeline_id


def look(studio, pipeline_id, project=None):
    return inside.read(studio.connection, studio.paths, project or studio.project, pipeline_id, 1)


def ask(studio, pipeline_id, project=None):
    inside.ask(studio.connection, studio.paths, studio.trainer, project or studio.project, pipeline_id, 1)


def work(studio):
    engine._work_once(studio.paths, studio.trainer)


def test_the_line_covers_every_block_from_both_sides_and_a_stop_leaves_it_even():
    places = points(24)
    assert len(places) == len(set(places)) == 48, "none and all are the same model on both sides"
    assert places[:4] == [(FIRST, 0), (FIRST, 24), (FIRST, 16), (LAST, 16)]
    assert sorted(order(24)) == list(range(1, 24))
    assert order(24)[:5] == [16, 8, 4, 12, 20]
    assert kept(FIRST, 2, 5) == {0, 1} and kept(LAST, 2, 5) == {3, 4} and kept(LAST, 0, 5) == set()


def test_prompts_read_in_groups_are_each_read_once_with_others_of_close_length():
    lengths = [900, 40, 500, 45, 910, 505, 42]
    groups = together(lengths, 3)
    assert groups == [[1, 6, 3], [2, 5, 0], [4]]
    assert together(lengths, 7) == [[0, 1, 2, 3, 4, 5, 6]], "short messages keep the order they had"


def test_long_conversations_are_measured_on_a_few_answers_spread_over_all_of_them(
    studio, trained, monkeypatch
):
    monkeypatch.setattr(inside, "INSIDE_LONG_MESSAGES", 3)
    long = replace(studio.project, most_tokens=1024)
    rows, everyone = inside._messages(studio.paths, long, trained, 1)
    whole, _ = inside._messages(studio.paths, studio.project, trained, 1)
    assert everyone == len(whole) > len(rows) == inside.INSIDE_LONG_MESSAGES
    assert rows == [whole[index * everyone // len(rows)] for index in range(len(rows))]
    quick = inside.estimate(studio.connection, studio.project, "LiquidAI/LFM3-1.7B", 30)
    slow = inside.estimate(studio.connection, long, "LiquidAI/LFM3-1.7B", 30)
    assert slow["seconds"] > quick["seconds"] and slow["memory_gb"] > quick["memory_gb"]
    ask(studio, trained, long)
    inside.work_one(studio.connection, studio.paths, studio.trainer, long, (trained, 1, studio.project.id))
    found = look(studio, trained, long)
    assert (found["status"], found["messages"], found["of_messages"]) == ("done", len(rows), everyone)
    other = replace(long, id="another")
    assert not inside.estimate(studio.connection, other, "LiquidAI/LFM3-1.7B", 30)["measured"], (
        "conversations of another use case say nothing about how long these take"
    )


def test_nothing_is_measured_until_the_person_asks(studio, trained):
    work(studio)
    found = look(studio, trained)
    assert (found["status"], found["lines"], found["cannot"]) == ("none", None, "")
    assert found["estimate"]["measured"] is False


def test_a_measure_saves_every_place_and_costs_nothing(studio, trained):
    ask(studio, trained)
    assert look(studio, trained)["status"] == "waiting"
    work(studio)
    found = look(studio, trained)
    assert found["status"] == "done"
    assert found["points_done"] == found["points_total"] == 2 * len(found["blocks"]["kinds"])
    for side in (FIRST, LAST):
        assert [place["blocks"] for place in found["lines"][side]] == list(range(17))
    ends = [[found["lines"][side][place] for side in (FIRST, LAST)] for place in (0, -1)]
    assert all(first == last for first, last in ends), "both sides meet at the original and at the version"
    assert found["estimate"]["measured"] is True
    entry = studio.ledger()[-1]
    assert (entry["step"], entry["state"], entry["spent_usd"]) == ("inside", "settled", 0.0)
    with pytest.raises(Refused, match="already measured"):
        ask(studio, trained)


def test_every_score_comes_with_its_count_and_its_range(studio, trained):
    ask(studio, trained)
    work(studio)
    found = look(studio, trained)
    names = {look["name"] for group in found["looks"]["groups"] for look in group["looks"]}
    for place in found["lines"][FIRST]:
        assert set(place["scores"]) <= names
        for right, of, low, high in place["scores"].values():
            assert 0 <= low <= right / of <= high <= 1
    assert len(found["shown"]) == len(found["lines"][FIRST][0]["answers"]) == 5
    assert all(message["pieces"] for message in found["shown"])


def test_a_run_goes_before_a_measure(studio, trained):
    ask(studio, trained)
    run = studio.create(examples=0)
    work(studio)
    assert studio.pipeline(run)["status"] == "waiting", "the run moved first"
    assert look(studio, trained)["status"] == "waiting"
    work(studio)
    assert look(studio, trained)["status"] == "done"


def test_a_stop_keeps_what_is_measured_and_the_rest_can_follow(studio, trained, monkeypatch):
    monkeypatch.setenv(SPEED_VARIABLE, "10")
    ask(studio, trained)
    worker = threading.Thread(target=work, args=(studio,))
    worker.start()
    wait_until(lambda: look(studio, trained)["points_done"] >= 3)
    inside.stop(studio.connection, studio.paths, studio.project, trained, 1)
    worker.join(timeout=10)
    found = look(studio, trained)
    assert (found["status"], found["reason"]) == ("stopped", "You stopped it.")
    before = found["points_done"]
    assert 3 <= before < found["points_total"] and found["lines"] is not None
    assert studio.ledger()[-1]["state"] == "settled", "the Mac is free again"
    monkeypatch.setenv(SPEED_VARIABLE, "3000")
    ask(studio, trained)
    work(studio)
    found = look(studio, trained)
    assert found["status"] == "done" and found["points_done"] == found["points_total"]
    jobs = sorted((studio.paths.home / "fake-gpu").glob(f"{trained}-1-inside-*/result.json"))
    assert [json.loads(path.read_text())["points"] for path in jobs] == [found["points_total"] - before]


def test_a_measure_that_waits_can_be_cancelled(studio, trained):
    ask(studio, trained)
    inside.stop(studio.connection, studio.paths, studio.project, trained, 1)
    assert look(studio, trained)["status"] == "none"
    assert inside.next_asked(studio.connection) is None


def test_a_job_that_breaks_says_why_and_keeps_its_places(studio, trained, monkeypatch):
    monkeypatch.setenv(FAULT_VARIABLE, "crash")
    ask(studio, trained)
    work(studio)
    found = look(studio, trained)
    assert found["status"] == "stopped" and "out of memory" in found["reason"]
    assert found["points_done"] > 0


def test_a_studio_that_was_closed_takes_its_measure_back(studio, trained):
    ask(studio, trained)
    version, _ = inside._version(studio.connection, studio.paths, studio.project, trained, 1)
    job = inside._make_job(studio.paths, studio.project, version, None)
    assert inside._start(studio.connection, studio.trainer, job)["call_id"]
    assert look(studio, trained)["status"] == "running"
    work(studio)
    assert look(studio, trained)["status"] == "done"


def test_it_waits_while_another_job_holds_the_mac(studio, trained, monkeypatch):
    monkeypatch.setattr("studio.gpu_job.POLL_ERROR_BACKOFF_SECONDS", 0)
    ledger.reserve_gpu(
        studio.connection, account="fake", job_id="x", pipeline_id="x", loop=1, step="train", worst_usd=0.0
    )
    ask(studio, trained)
    work(studio)
    assert look(studio, trained)["status"] == "waiting"


def test_a_version_without_its_weights_says_why_it_cannot_be_measured(studio, trained):
    for path in (studio.paths.run_dir(trained, 1) / "adapter").glob("*.safetensors"):
        path.unlink()
    assert "full fine-tuning" in look(studio, trained)["cannot"]
    with pytest.raises(Refused, match="full fine-tuning"):
        ask(studio, trained)


def test_points_of_another_training_are_never_shown(studio, trained):
    ask(studio, trained)
    work(studio)
    path = studio.paths.run_dir(trained, 1) / inside.FILE
    path.write_text(json.dumps({**json.loads(path.read_text()), "train_job": "another"}))
    found = look(studio, trained)
    assert (found["status"], found["lines"]) == ("none", None)


def test_a_score_moved_only_when_the_range_of_the_gap_excludes_zero():
    def score(right, asked):
        return {"it": [right, asked, *measure.interval(right, asked)]}

    assert inside.moved(score(85, 92), score(92, 92)) == {"it": 1}, "7 more of 92, none lost"
    assert inside.moved(score(92, 92), score(85, 92)) == {"it": -1}
    assert inside.moved(score(12, 16), score(9, 16)) == {"it": 0}, "3 of 16 could be chance"
    assert inside.moved(score(5, 20), score(15, 20)) == {"it": 1}


def test_the_order_of_the_settings_does_not_hide_the_other_seeds(studio, trained):
    other = studio.create(examples=0, seed=43)
    studio.advance(other)
    studio.approve_price(other)
    assert studio.advance(other) == "done"
    config = json.loads(
        studio.connection.execute("SELECT config FROM pipelines WHERE id = ?", (other,)).fetchone()[0]
    )
    config["settings"] = dict(reversed(config["settings"].items()))
    studio.connection.execute("UPDATE pipelines SET config = ? WHERE id = ?", (json.dumps(config), other))
    for run in (trained, other):
        ask(studio, run)
        work(studio)
    assert len(look(studio, trained)["twins"]) == 1


def test_versions_that_differ_only_by_their_seed_are_shown_beside(studio, trained):
    other = studio.create(examples=0, seed=43)
    assert studio.advance(other) == "waiting"
    studio.approve_price(other)
    assert studio.advance(other) == "done"
    for run in (trained, other):
        ask(studio, run)
        work(studio)
    (twin,) = look(studio, trained)["twins"]
    assert twin["version"] == 2 and len(twin[FIRST]) == 17


def test_another_use_case_counts_its_own_scores(studio):
    project = load_project(studio.paths.projects, "tool-call")
    pipeline_id = studio.to_training(project="tool-call", examples=100)
    assert studio.advance(pipeline_id) == "done"
    ask(studio, pipeline_id, project)
    work(studio)
    found = look(studio, pipeline_id, project)
    assert found["looks"]["known"] == "tool_in_any_form"
    assert found["lines"][FIRST][-1]["scores"]["call_right"][0] > 0


@pytest.mark.parametrize(
    ("reference", "answer", "scores", "note"),
    [
        ("6️⃣3️⃣", "6️⃣3️⃣", {"number_in_any_form": True, "number_right": True}, ""),
        ("6️⃣3️⃣", "🔢 63", {"number_in_any_form": True, "number_right": False}, "right number"),
        ("6️⃣3️⃣", "6️⃣4️⃣", {"number_in_any_form": False, "number_right": False}, ""),
        ("1️⃣0️⃣", "🔟", {"number_in_any_form": True, "number_right": False}, "right number"),
        ("✅", "❌", {"yes_no_given": True, "yes_no_right": False}, ""),
        ("✅", "Yes ✅", {"yes_no_given": False, "yes_no_right": False}, "no ✅ or ❌"),
    ],
)
def test_the_right_answer_and_its_agreed_form_are_two_scores(reference, answer, scores, note):
    looks = forms.load("emoji", {}).looks
    found = looks.grade(reference, answer, True)
    found.pop("only_emoji")
    assert found == scores
    assert looks.mark(reference, answer, True).note == note


def test_only_the_right_tool_named_alone_counts_in_another_form():
    looks = forms.load(
        "tool_call", {"tools": {"send": {"to": "text"}, "nothing": {}}, "same_call_is_a_copy": True}
    ).looks
    right = '{"tool": "send", "arguments": {"to": "Léa"}}'
    assert looks.grade(right, "I would use send for Léa", True)["tool_in_any_form"]
    assert not looks.grade(right, "send or nothing", True)["tool_in_any_form"]
    assert looks.mark(right, '{"tool": "send", "arguments": {"to": "Tom"}}', True).note == "right tool"


def test_free_text_cannot_be_counted_without_a_reader():
    assert forms.load("text", {}).looks is None
    assert forms.load("text", {"one_of": ["refund", "delivery"]}).looks.known == "value_in_any_form"


def test_memory_is_read_before_a_measure(monkeypatch, studio, trained):
    assert available_gb(VM_STAT) == pytest.approx(301000 * 16384 / 1e9)
    monkeypatch.setattr("studio.memory.read", lambda: VM_STAT)
    assert "18 GB" in inside._no_memory(18) and "5 GB" in inside._no_memory(18)
    assert inside._no_memory(4) == ""


def test_the_page_can_ask_read_and_stop(paths, trainer, studio, trained):
    with TestClient(
        create_app(paths, trainer, None, with_worker=False),
        base_url="http://127.0.0.1:4600",
        headers={"origin": "http://127.0.0.1:4600"},
    ) as page:
        path = f"/api/pipelines/{trained}/loops/1/inside"
        assert page.get(path).json()["status"] == "none"
        assert page.post(path, json={}).json()["status"] == "waiting"
        assert page.post(path, json={}).status_code == 409
        assert page.post(f"{path}/stop", json={}).json()["status"] == "none"
        assert page.get(f"/api/pipelines/{trained}/loops/9/inside").status_code == 400
