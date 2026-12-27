from __future__ import annotations

import json
import time
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from studio.api import create_app
from studio.changes import desk, ops, voice
from studio.changes.ops import Step, carry_out, in_words
from studio.claude_cli import ClaudeFailed
from studio.errors import Refused, StudioError

from studio import examples, ledger
from studio.projects import load_project

SONNET = "claude-sonnet-5-6"
NOTHING = {"field": "message", "test": "", "text": "", "put": "", "count": 0}


def step(do: str, **given) -> Step:
    return Step.model_validate({**NOTHING, "do": do, **given})


def _row(number: int, question: str, answer: str = "🙂", topic: str = "a", history=()) -> dict:
    return {
        "id": number,
        "question": question,
        "answer": answer,
        "topic": topic,
        "history": list(history),
        "conversation": "",
    }


def _studied(count: int, first: int = 0) -> list[str]:
    """Messages that training studies: none of them is kept aside."""
    made = (f"message {number}" for number in range(first, first + 3 * count + 30))
    return [said for said in made if not examples.is_validation(said)][:count]


class Hears:
    """Stands for Claude: keeps what it was sent and gives one answer."""

    def __init__(self, *steps: Step, error: Exception | None = None, **more) -> None:
        self.asked, self.error = [], error
        self.data = {
            "steps": [entry.model_dump() for entry in steps],
            "note": "",
            "new_examples": 0,
            "focus": "",
            **more,
        }

    def hear(self, asked, **_):
        self.asked.append(asked)
        if self.error:
            raise self.error
        return voice.Heard(data=self.data, cost_usd=0.02)


@pytest.fixture
def table(connection, paths, monkeypatch):
    class Table:
        project = load_project(paths.projects, "emoji")

        def put(self, *rows: tuple[str, str], topic: str = "greetings") -> None:
            made = [{"question": q, "answer": a, "language": "English", "topic": topic} for q, a in rows]
            examples.add(connection, "emoji", batch_id="b", source="claude", rows=made)
            examples.recheck(connection, self.project, writer="claude")

        def held(self) -> list[tuple[str, str]]:
            return [
                (row["question"], row["answer"]) for row in desk._rows(connection, self.project, "claude")
            ]

        def ask(self, claude: Hears, said: str = "change this") -> dict:
            monkeypatch.setitem(voice.VOICES, "claude", claude)
            work = desk.ask(
                connection,
                self.project,
                said=said,
                model=SONNET,
                max_usd=0.10,
                writer="claude",
                trainer="modal",
            )
            desk.read(paths, work, lambda: False)
            return desk.view(connection, self.project, work.change, writer="claude")

        def hand(self, *steps: Step) -> dict:
            made = desk.by_hand(connection, self.project, steps=list(steps), writer="claude")
            return desk.view(connection, self.project, made, writer="claude")

        def apply(self, change: dict) -> dict:
            return desk.apply(
                connection, self.project, change["id"], sha=change["preview"]["sha"], writer="claude"
            )

        def undo(self, change: dict) -> dict:
            return desk.undo(connection, self.project, change["id"], writer="claude")

    return Table()


ROWS = [
    ("Cancel {{Order Number}} please", "❌📦"),
    ("Good night to {{Name}} and {{Other}}", "🌙"),
    ("I love cats", "🐱"),
    ("It is snowing on the hill", "❄️"),
]


def test_a_star_finds_a_text_between_marks_and_nothing_else():
    rows = [_row(n, question) for n, (question, _) in enumerate(ROWS)]
    done = carry_out(rows, [step("replace", text="{{*}}", put="")])
    assert {n: new["question"] for n, new in done.changed.items()} == {
        0: "Cancel please",
        1: "Good night to and",
    }
    assert carry_out(rows, [step("remove", test="contains", text="{{*}}")]).removed == (0, 1)
    assert carry_out(rows, [step("remove", test="contains", text=".*")]).removed == (), "no other pattern"


def test_a_search_over_a_long_line_ends_quickly():
    rows = [_row(1, "a" * 20_000)]
    began = time.monotonic()
    carry_out(rows, [step("remove", test="contains", text="a*a*a*b")])
    assert time.monotonic() - began < 2


@pytest.mark.parametrize(
    ("sought", "text", "found"),
    [
        ("yes*", "Yes, please", True),
        ("yes*", "Oh yes", False),
        ("*please*now", "say please right now", True),
        ("*please*now", "now please", False),
        ("ab*ba", "aba", False),
    ],
)
def test_a_whole_text_can_have_stars(sought, text, found):
    removed = carry_out([_row(1, text)], [step("remove", test="is", text=sought)]).removed
    assert bool(removed) == found


def test_kinds_are_balanced_and_the_same_rows_are_always_drawn():
    rows = [_row(n, said, topic="a" if n < 30 else "b") for n, said in enumerate(_studied(35))]
    done = [carry_out(rows, [step("at_most", count=5)]) for _ in range(2)]
    assert done[0] == done[1] and len(done[0].removed) == 25
    assert all(number < 30 for number in done[0].removed)
    assert len(carry_out(rows, [step("keep", count=7)]).removed) == 28


@pytest.mark.parametrize("limit", [step("at_most", count=20), step("keep", count=30)])
def test_a_limit_leaves_the_messages_kept_aside_alone(limit):
    rows = [_row(n, f"message {n}", topic="a" if n % 3 else "b") for n in range(400)]
    aside = {row["id"] for row in rows if examples.is_validation(row["question"])}
    removed = set(carry_out(rows, [limit]).removed)
    assert len(aside) > 20, "the case is worth testing"
    assert removed and not removed & aside, "a limit only draws among the examples to learn from"


def test_the_preview_says_when_messages_kept_aside_leave(table):
    table.put(*((f"message {n}", "🙂") for n in range(200)))
    aside = sum(examples.is_validation(said) for said, _ in table.held())
    limited = table.hand(step("at_most", count=10))["preview"]
    assert limited["aside"] == {"before": aside, "after": aside}
    assert limited["left"] == 10 + aside
    assert limited["kinds"] == [{"name": "greetings", "before": 200 - aside, "after": 10}]
    emptied = table.hand(step("remove", test="contains", text="1"))["preview"]
    left = sum(examples.is_validation(said) for said, _ in table.held() if "1" not in said)
    assert emptied["aside"] == {"before": aside, "after": left} and left < aside


def test_steps_follow_each_other_and_an_emptied_example_leaves():
    rows = [
        _row(1, "<b>"),
        _row(2, "<b>hello"),
        _row(3, "bye", history=[{"role": "user", "content": "<b>hi"}]),
    ]
    done = carry_out(rows, [step("replace", text="<b>"), step("remove", test="is", text="HELLO")])
    assert done.removed == (1, 2)
    assert done.changed[3]["history"][0]["content"] == "hi", "earlier messages of a conversation change too"


@pytest.mark.parametrize(
    "wrong",
    [
        {"do": "remove"},
        {"do": "remove", "test": "longer_than"},
        {"do": "replace"},
        {"do": "at_most"},
        {"do": "remove", "test": "contains", "text": "**"},
        {"do": "remove", "test": "contains", "text": "a*b*c*d*e"},
        {"do": "delete_the_test", "text": "a"},
        {"do": "remove", "test": "regex", "text": "a"},
    ],
)
def test_a_step_outside_the_closed_list_is_refused(wrong):
    with pytest.raises(ValidationError):
        Step.model_validate({**NOTHING, **wrong})


def test_each_step_is_said_in_plain_words():
    said = [
        in_words(entry)
        for entry in (
            step("remove", test="contains", text="{{*}}", field="either"),
            step("replace", text="(*)"),
            step("at_most", count=1200),
        )
    ]
    assert said == [
        "Leave out the examples whose message or answer contains “{{*}}”",
        "Take out “(*)” in the messages",
        "Keep at most 1,200 of each kind to learn from, drawn at random",
    ]


def test_nothing_moves_before_the_click_then_exactly_what_was_shown_moves(table):
    table.put(*ROWS)
    change = table.ask(Hears(step("remove", test="contains", text="{{*}}")), "without the placeholders")
    preview = change["preview"]
    assert table.held() == ROWS, "a proposal changes nothing"
    assert (preview["total"], preview["left"], preview["removed"], preview["changed"]) == (4, 2, 2, 0)
    assert [sample["after"] for sample in preview["samples"]] == [None, None]
    applied = table.apply(change)
    assert applied["state"] == "applied" and table.held() == ROWS[2:]
    assert table.undo(change) == {"restored": 2, "kept": 0} and table.held() == ROWS


def test_an_example_edited_since_keeps_its_edit_when_the_change_is_undone(table, connection):
    table.put(*ROWS)
    change = table.hand(step("replace", text="{{*}}", put="my order"))
    table.apply(change)
    first = desk._rows(connection, table.project, "claude")[0]
    nothing = {"writer": "claude", "answer": None, "status": None}
    examples.edit(connection, table.project, first["id"], question="Cancel my parcel please", **nothing)
    assert table.undo(change) == {"restored": 1, "kept": 1}
    assert [question for question, _ in table.held()][:2] == ["Cancel my parcel please", ROWS[1][0]]


def test_a_change_stops_when_the_examples_moved_since_it_was_shown(table):
    table.put(*ROWS)
    change = table.hand(step("remove", test="contains", text="cats"))
    table.put(("Hello there my friend", "👋"))
    with pytest.raises(Refused, match="changed since"):
        table.apply(change)
    assert len(table.held()) == 5


def test_a_change_waits_for_the_end_of_a_run(table, connection, studio):
    table.put(*ROWS)
    change = table.hand(step("remove", test="contains", text="cats"))
    run = studio.create()
    connection.execute("UPDATE pipelines SET status = 'running' WHERE id = ?", (run,))
    with pytest.raises(Refused, match="going on"):
        table.apply(change)


def test_a_change_never_leaves_nothing(table):
    table.put(*ROWS)
    with pytest.raises(Refused, match="no example"):
        table.apply(table.hand(step("remove", test="longer_than", count=1)))
    with pytest.raises(Refused, match="changes nothing"):
        table.apply(table.hand(step("remove", test="contains", text="zebra")))


def test_only_the_last_change_can_be_undone(table):
    table.put(*ROWS)
    first = table.hand(step("remove", test="contains", text="cats"))
    table.apply(first)
    second = table.hand(step("remove", test="contains", text="snowing"))
    table.apply(second)
    with pytest.raises(Refused, match="later changes first"):
        table.undo(first)
    table.undo(second)
    table.undo(first)
    assert table.held() == ROWS


def test_a_changed_example_waits_for_approval_and_its_problems_are_counted_before(table, connection):
    table.put(*ROWS)
    connection.execute("UPDATE examples SET status = 'approved', approved_by = 'person'")
    change = table.hand(step("replace", field="answer", text="🐱", put="cat"))
    assert change["preview"]["broken"] == 1, "the preview says that this answer would no longer be only emoji"
    table.apply(change)
    states = {row["question"]: row["status"] for row in desk._rows(connection, table.project, "claude")}
    assert states["I love cats"] == "pending" and states["It is snowing on the hill"] == "approved"


def test_a_frozen_set_never_moves(table, connection, tmp_path):
    table.put(*ROWS)
    connection.execute("UPDATE examples SET status = 'approved', approved_by = 'person', problems = '[]'")
    examples.freeze(connection, table.project, writer="claude", folder=tmp_path / "one")
    before = connection.execute("SELECT rows FROM datasets").fetchone()["rows"]
    table.apply(table.hand(step("remove", test="contains", text="cats")))
    assert connection.execute("SELECT rows FROM datasets").fetchone()["rows"] == before


def test_claude_gets_a_few_samples_and_no_test_message(table):
    table.put(*ROWS)
    claude = Hears(step("remove", test="contains", text="cats"))
    table.ask(claude)
    sent = json.dumps(claude.asked, ensure_ascii=False)
    assert "I love cats" in sent and claude.asked[0]["kinds"] == {"greetings": 4}
    tests = [row["prompt"] for test in table.project.tests for row in test.rows]
    assert not [prompt for prompt in tests if prompt in sent]


def test_nothing_from_private_conversations_goes_to_claude(table):
    private = replace(table.project, stays_here=True)
    asked = desk.told(private, [_row(1, "my secret", topic="secret kind")], "balance the kinds")
    assert asked == {"request": "balance the kinds", "examples": 1}


def test_what_no_step_can_do_is_said_and_offers_new_examples(table, connection):
    table.put(*ROWS)
    change = table.ask(Hears(new_examples=100, focus="short messages", note="I can't write them here."))
    assert change["preview"] is None and (change["new_examples"], change["focus"]) == (100, "short messages")
    with pytest.raises(Refused, match="nothing to apply"):
        desk.apply(connection, table.project, change["id"], sha="0" * 64, writer="claude")


def test_a_failure_counts_its_cost_and_changes_nothing(table, connection):
    table.put(*ROWS)
    change = table.ask(Hears(error=ClaudeFailed("Claude gave no answer", cost_usd=0.03)))
    assert (change["state"], change["error"]) == ("failed", "Claude gave no answer")
    assert table.held() == ROWS and ledger.claude_left(connection, "claude") == pytest.approx(10 - 0.03)


def test_an_impossible_answer_of_claude_is_refused():
    with pytest.raises(StudioError, match="can't be made"):
        voice.checked({"steps": [{**NOTHING, "do": "remove"}], "note": "", "new_examples": 0, "focus": ""})


def test_the_schema_given_to_claude_has_the_same_bounds():
    fields = voice.schema()["properties"]
    assert fields["steps"]["maxItems"] == ops.MOST_STEPS
    assert fields["steps"]["items"]["properties"]["text"]["maxLength"] == ops.TEXT_CHARS


def test_the_page_can_do_the_whole_way_in_the_simulation(paths, trainer, studio):
    studio.advance(studio.create(examples=75))
    with TestClient(create_app(paths, trainer, None, with_worker=False), base_url="http://127.0.0.1") as page:
        page.headers["origin"] = "http://127.0.0.1"
        base = "/api/projects/emoji"
        before = page.get(f"{base}/next-set").json()
        assert before["now"] is None and before["applied"] == [] and len(before["rows"]) >= 75
        asked = page.post(
            f"{base}/changes", json={"said": "Balance the kinds", "model": SONNET, "max_usd": 0.0}
        )
        assert asked.status_code == 200, asked.text
        deadline = time.monotonic() + 10
        while (now := page.get(f"{base}/next-set").json())["now"]["state"] == "reading":
            assert time.monotonic() < deadline
            time.sleep(0.02)
        change = now["now"]
        assert change["steps"] == ["Keep at most 5 of each kind to learn from, drawn at random"]
        done = page.post(f"{base}/changes/{change['id']}/apply", json={"sha": change["preview"]["sha"]})
        assert done.status_code == 200, done.text
        after = page.get(f"{base}/next-set").json()
        assert len(after["rows"]) == change["preview"]["left"] and after["now"] is None
        assert [entry["id"] for entry in after["applied"]] == [change["id"]]
        page.post(f"{base}/changes/{change['id']}/undo", json={})
        assert len(page.get(f"{base}/next-set").json()["rows"]) == len(before["rows"])
