"""A use case from one sentence. Claude fills in a form, code checks it, and the person decides the doubt."""

from __future__ import annotations

import copy
import json
import threading

import pytest
from fastapi.testclient import TestClient
from studio.api import create_app
from studio.claude_cli import ClaudeFailed
from studio.drafts import desk, idea, make
from studio.errors import Refused, Stopped, StudioError
from studio.examples import STAND_IN
from studio.writer import Written

from studio import examples, ledger, limits
from studio.projects import load_project

SONNET = "claude-sonnet-5-6"
ORIGIN = "http://127.0.0.1:4600"
SENTENCE = "Sort customer emails by reason, in French and English"
AGREED = ["delivery", "refund", "size", "size", "other", "delivery"]


class Recorded:
    """In place of Claude: proposes and writes what the test decides, and keeps what it received."""

    def __init__(self, proposal=None, rows=None, cost: float = 0.02, error: Exception | None = None) -> None:
        self.proposal, self.rows, self.cost, self.error = proposal or idea.EMAILS, rows, cost, error
        self.sheets, self.earlier, self.sentences = [], [], []

    def propose(self, sentence, **_):
        self.sentences.append(sentence)
        if self.error:
            raise self.error
        return idea.Proposed(data=copy.deepcopy(self.proposal), model="claude-test", cost_usd=self.cost)

    def write(self, sheet, *, call, count, earlier, **_):
        self.sheets.append(sheet)
        self.earlier.append(earlier)
        if self.error:
            raise self.error
        rows = self.rows(call, count) if self.rows else [_row(call * 100 + n) for n in range(count)]
        return Written(examples=rows, prompt="", model="claude-test", cost_usd=self.cost)


WORDS = (
    "apple",
    "river",
    "stone",
    "cloud",
    "lemon",
    "tiger",
    "piano",
    "candle",
    "forest",
    "window",
    "garden",
)


def _row(number: int, answer: str = "refund", **changes) -> dict:
    picked = [WORDS[(number // 11**place) % 11] for place in range(3)]
    said = f"{picked[0]} {number} {picked[1]} {number * 7919} {picked[2]} {number * 104729}"
    return {
        "question": said,
        "answer": answer,
        "meaning": "",
        "language": "French",
        "topic": "refund",
    } | changes


@pytest.fixture
def table(studio, monkeypatch, fake_claude):
    fake_claude("raise SystemExit('no test may start Claude')")
    return Table(studio, monkeypatch)


class Table:
    def __init__(self, studio, monkeypatch) -> None:
        self.studio, self.connection, self.paths = studio, studio.connection, studio.paths
        self.monkeypatch = monkeypatch

    def use(self, claude: Recorded) -> Recorded:
        self.monkeypatch.setitem(idea.VOICES, "claude", claude)
        self.monkeypatch.setitem(desk.WRITERS, "claude", claude)
        return claude

    def run(self, work: desk.Work) -> dict:
        desk.carry_out(self.paths, work, lambda: False)
        return desk.view(self.connection, work.draft)

    def propose(self, sentence: str = SENTENCE, *, writer="claude", again=None, max_usd=None) -> dict:
        usual = 0.0 if writer == STAND_IN else limits.CLAUDE_ASK_USD[SONNET]
        work = desk.propose(
            self.connection,
            sentence=sentence,
            model=SONNET,
            max_usd=usual if max_usd is None else max_usd,
            writer=writer,
            trainer="fake",
            again=again,
        )
        return self.run(work)

    def opened(self, *, writer="claude", answers=None) -> str:
        draft = self.propose(writer=writer)
        desk.open_draft(self.connection, draft["id"], answers or AGREED)
        return draft["id"]

    def ask(self, draft: str, part: str, count: int, *, writer="claude", max_usd=None) -> desk.Work:
        calls = -(-count // limits.CLAUDE_EXAMPLES_PER_CALL)
        usual = 0.0 if writer == STAND_IN else calls * limits.CLAUDE_WRITE_USD[SONNET]
        return desk.ask_for_rows(
            self.connection,
            self.paths,
            draft,
            part=part,
            count=count,
            model=SONNET,
            max_usd=usual if max_usd is None else max_usd,
            writer=writer,
            trainer="fake",
        )

    def write(self, draft: str, part: str, count: int, **more) -> dict:
        return self.run(self.ask(draft, part, count, **more))


def _changed(**changes) -> dict:
    return {**copy.deepcopy(idea.EMAILS), **changes}


def test_only_the_sentence_reaches_claude_and_its_cost_is_counted(table):
    claude = table.use(Recorded())
    draft = table.propose("  Sort customer\nemails  ")
    assert claude.sentences == ["Sort customer emails"]
    assert draft["state"] == "proposed" and draft["proposal"]["answers"] == [
        "refund",
        "delivery",
        "size",
        "other",
    ]
    entry = table.studio.ledger("claude")[0]
    assert (entry["state"], entry["spent_usd"], entry["reserved_usd"]) == ("settled", 0.02, 0.10)


@pytest.mark.parametrize(
    ("proposal", "why"),
    [
        (_changed(pairs=idea.EMAILS["pairs"][:5]), "6 messages"),
        (_changed(pairs=[{"message": "Hi", "answer": "x"}, *idea.EMAILS["pairs"][1:]]), "one of the labels"),
        (_changed(labels=idea.EMAILS["labels"][:1]), "at least two labels"),
        (_changed(labels=[*idea.EMAILS["labels"], {"name": "Refund", "means": ""}]), "same"),
        (_changed(doubtful={**idea.EMAILS["doubtful"], "other": "refund"}), "only one answer"),
        (_changed(test_themes=idea.EMAILS["themes"][:3]), "too few situations"),
        (_changed(start_training=True), "missing or too long"),
    ],
)  # fmt: skip
def test_a_proposal_that_doesnt_hold_together_is_never_shown(table, proposal, why):
    table.use(Recorded(proposal))
    draft = table.propose()
    assert draft["state"] == "failed" and draft["proposal"] is None and why in draft["error"]
    assert draft["cost_usd"] == 0.02, "what was paid is said even when the answer is useless"


def test_a_failed_draft_keeps_its_sentence_and_can_be_asked_again(table):
    table.use(Recorded(error=ClaudeFailed("Claude could not answer", 0.01)))
    draft = table.propose()
    assert (draft["state"], draft["sentence"]) == ("failed", SENTENCE)
    table.use(Recorded())
    again = table.propose(again=draft["id"])
    assert again["id"] == draft["id"] and again["state"] == "proposed" and again["error"] == ""
    assert again["cost_usd"] == pytest.approx(0.03)


def test_a_stopped_proposal_counts_at_its_ceiling(table):
    table.use(Recorded(error=Stopped("You stopped the run while Claude was working")))
    draft = table.propose()
    assert draft["state"] == "stopped" and draft["cost_usd"] == limits.CLAUDE_ASK_USD[SONNET]


def test_a_tone_is_not_something_a_sentence_can_teach(table):
    table.use(Recorded(idea.OWN_TONE))
    draft = table.propose("Answer my customers in our tone")
    assert draft["state"] == "free" and draft["proposal"]["missing"] == "your tone"
    with pytest.raises(Refused, match="no proposal to open"):
        desk.open_draft(table.connection, draft["id"], AGREED)


def test_the_choice_of_the_person_becomes_a_rule_that_claude_follows(table):
    claude = table.use(Recorded())
    draft = table.opened()
    rule = "When a message asks for a refund because of a size, the answer is size."
    assert desk.view(table.connection, draft)["rules"] == [rule]
    table.write(draft, "examples", 5)
    assert f"- {rule}" in claude.sheets[0].instructions
    assert "remboursez-moi. → size" in claude.sheets[0].instructions


def test_a_draft_doesnt_open_with_an_answer_missing_or_not_allowed(table):
    table.use(Recorded())
    draft = table.propose()["id"]
    with pytest.raises(Refused, match="Choose an answer"):
        desk.open_draft(table.connection, draft, [*AGREED[:3], "", *AGREED[4:]])
    with pytest.raises(StudioError, match="not one of the labels"):
        desk.open_draft(table.connection, draft, [*AGREED[:3], "exchange", *AGREED[4:]])


def test_nothing_is_written_at_another_price_than_the_one_shown(table):
    table.use(Recorded())
    draft = table.opened()
    with pytest.raises(Refused, match=r"up to \$0\.20"):
        table.ask(draft, "examples", 60, max_usd=0.10)
    with pytest.raises(Refused, match="at most 300"):
        table.ask(draft, "test", 350)


def test_claude_never_goes_past_its_limit(table):
    table.use(Recorded())
    draft = table.opened()
    table.monkeypatch.setattr(ledger, "CLAUDE_LIMIT_USD", 0.15)
    with pytest.raises(Refused, match="pass the"):
        table.ask(draft, "examples", 100)
    assert desk.view(table.connection, draft)["job"] == ""


def test_one_draft_at_a_time_and_saphira_can_still_answer(table):
    table.use(Recorded())
    draft = table.opened()
    work = table.ask(draft, "examples", 50)
    with pytest.raises(Refused, match="still working"):
        table.ask(draft, "test", 50)
    with pytest.raises(Refused, match="still working on a new use case"):
        table.propose("Another one")
    assert not ledger.question_open(table.connection), "a question to Saphira is another kind of work"
    with pytest.raises(Refused, match="still working"):
        desk.delete(table.connection, draft)
    table.run(work)


def test_the_test_never_reaches_the_prompt_that_writes_the_examples(table):
    claude = table.use(Recorded(rows=lambda call, count: [_row(500 + n) for n in range(count)]))
    draft = table.opened()
    test = table.write(draft, "test", 30)["test"]
    claude.rows = None
    table.write(draft, "examples", 50)
    sheet, earlier = claude.sheets[-1], claude.earlier[-1]
    said = json.dumps([sheet.instructions, sheet.themes, earlier])
    assert test and not [row for row in test if row["message"] in said]
    assert not set(sheet.themes) & set(claude.sheets[0].themes), "the test has situations of its own"


def test_rows_close_to_the_test_or_wrong_are_left_out_and_counted(table):
    claude = table.use(Recorded(rows=lambda call, count: [_row(n) for n in range(30)]))
    draft = table.opened()
    assert len(table.write(draft, "test", 30)["test"]) == 30
    claude.rows = lambda call, count: [_row(3), _row(700), _row(700), _row(701, answer="exchange"), _row(702)]
    found = table.write(draft, "examples", 5)
    assert found["examples"] == 2
    assert found["left_out"]["examples"] == {desk.CLOSE_TO_TEST: 1, desk.REPEATED: 1, desk.NOT_AN_ANSWER: 1}


def test_what_is_already_written_stays_after_a_failure(table):
    claude = table.use(Recorded())
    draft = table.opened()

    def rows(call, count):
        if call:
            raise ClaudeFailed("Claude could not answer", 0.03)
        return [_row(n) for n in range(count)]

    claude.rows = rows
    found = table.write(draft, "examples", 150)
    assert (found["examples"], found["job"], found["state"]) == (50, "", "open")
    assert "could not answer" in found["error"]
    assert table.studio.ledger("claude")[-1]["spent_usd"] == pytest.approx(0.05)


def test_a_stop_between_two_calls_costs_nothing_more(table):
    claude = table.use(Recorded())
    draft = table.opened()

    def rows(call, count):
        desk.stop(table.connection, draft)
        return [_row(call * 100 + n) for n in range(count)]

    claude.rows = rows
    found = table.write(draft, "examples", 150)
    assert found["examples"] == 50 and found["error"] == "You stopped Claude"
    assert table.studio.ledger("claude")[-1]["spent_usd"] == pytest.approx(0.02)


def test_a_studio_that_stops_during_the_writing_counts_the_ceiling(table, paths, trainer):
    table.use(Recorded())
    draft = table.opened()
    table.ask(draft, "examples", 100)
    create_app(paths, trainer, None, with_worker=False)
    found = desk.view(table.connection, draft)
    assert found["job"] == "" and "stopped while Claude was working" in found["error"]
    assert table.studio.ledger("claude")[-1]["spent_usd"] == pytest.approx(0.20)


def test_a_label_still_used_by_a_message_cant_leave_the_list(table):
    table.use(Recorded())
    draft = table.opened()
    table.write(draft, "examples", 5)
    labels = [label for label in idea.EMAILS["labels"] if label["name"] != "refund"]
    kept = {"name": "Emails", "goal": "Sort emails.", "rules": ["One.", " "]}
    with pytest.raises(Refused, match="answer with “refund”"):
        desk.change(table.connection, draft, **kept, labels=labels)
    more = [*idea.EMAILS["labels"], {"name": "invoice", "means": "asks for an invoice"}]
    found = desk.change(table.connection, draft, **kept, labels=more)
    assert found["rules"] == ["One."] and found["proposal"]["answers"][-1] == "invoice"


def test_real_messages_wait_for_an_answer_and_are_never_sent(table):
    claude = table.use(Recorded())
    draft = table.opened()
    found = desk.add_own(
        table.connection, draft, "Ma facture de mars est fausse\n\nWho do I call at night?\n"
    )
    assert [(row["answer"], row["by"]) for row in found["test"]] == [("", "you"), ("", "you")]
    with pytest.raises(Refused, match="Choose an answer"):
        desk.mark_read(table.connection, draft)
    desk.correct(table.connection, draft, 1, "other")
    found = desk.correct(table.connection, draft, 2, None)
    assert [row["answer"] for row in found["test"]] == ["other"]
    assert desk.mark_read(table.connection, draft)["test_read"]
    for part in ("examples", "test"):
        table.write(draft, part, 5)
        assert "facture" not in json.dumps([claude.sheets[-1].instructions, claude.earlier[-1]]), part


def test_new_test_messages_have_to_be_read_too(table):
    table.use(Recorded())
    draft = table.opened()
    table.write(draft, "test", 20)
    desk.mark_read(table.connection, draft)
    table.use(Recorded(rows=lambda call, count: [_row(900 + n) for n in range(count)]))
    assert not table.write(draft, "test", 20)["test_read"]


def _ready(table, *, writer="claude") -> str:
    claude = table.use(Recorded(rows=lambda call, count: [_row(700 + n) for n in range(count)]))
    draft = table.opened(writer=writer)
    table.write(draft, "test", 40, writer=writer)
    claude.rows = None
    table.write(draft, "examples", 50, writer=writer)
    desk.mark_read(table.connection, draft)
    return draft


def test_the_use_case_holds_the_goal_the_rule_and_the_test(table):
    draft = _ready(table)
    made = make.create(table.connection, table.paths, draft, writer="claude")
    project = load_project(table.paths.own_projects, made["project"])
    assert (made["added"], made["test"], made["flagged"]) == (56, 40, 0)
    assert project.writable and not project.stays_here and project.languages == ("English", "French")
    assert "because of a size, the answer is size" in project.baseline_prompt, (
        "the best prompt knows the rule"
    )
    assert "refund (the person wants money back)" in project.baseline_prompt
    assert len(project.baseline_examples) == idea.PAIRS and "written by Claude" in project.tests[0].note
    assert "real messages may score lower" in project.tests[0].caution
    rows = examples.pool(table.connection, project.id, writer="claude", status=None)
    assert {row["status"] for row in rows} == {"pending"}, "the person reads them before any training"
    assert desk.listed(table.connection) == []
    with pytest.raises(Refused, match="already a use case"):
        make.create(table.connection, table.paths, draft, writer="claude")


def test_a_use_case_needs_a_test_that_was_read(table):
    table.use(Recorded())
    draft = table.opened()
    with pytest.raises(Refused, match="at least 20 examples"):
        make.create(table.connection, table.paths, draft, writer="claude")
    table.write(draft, "examples", 50)
    with pytest.raises(Refused, match="at least 20 messages"):
        make.create(table.connection, table.paths, draft, writer="claude")
    table.use(Recorded(rows=lambda call, count: [_row(900 + n) for n in range(count)]))
    table.write(draft, "test", 30)
    with pytest.raises(Refused, match="Read the test first"):
        make.create(table.connection, table.paths, draft, writer="claude")


def test_a_sentence_about_actions_makes_tool_calls(table):
    draft = table.propose("Turn a message into a call for the lights", writer=STAND_IN)
    answers = [pair["answer"] for pair in draft["proposal"]["pairs"]]
    desk.open_draft(table.connection, draft["id"], answers)
    table.write(draft["id"], "examples", 60, writer=STAND_IN)
    found = table.write(draft["id"], "test", 60, writer=STAND_IN)
    assert len(found["test"]) >= limits.LEAST_TEST and {row["topic"] for row in found["test"]} == {
        "set_light",
        "set_heating",
        "no_tool",
    }
    desk.mark_read(table.connection, draft["id"])
    made = make.create(table.connection, table.paths, draft["id"], writer=STAND_IN)
    project = load_project(table.paths.own_projects, made["project"])
    assert project.form.name == "tool_call" and "turn a light on" in project.baseline_prompt


def test_the_page_can_do_the_whole_way_in_the_simulation(paths, trainer):
    app = create_app(paths, trainer, None, with_worker=False)
    with TestClient(app, base_url=ORIGIN, headers={"origin": ORIGIN}) as client:

        def post(path: str, body: dict | None = None) -> dict:
            reply = client.post(f"/api/drafts{path}", json=body or {})
            assert reply.status_code == 200, reply.text
            for thread in threading.enumerate():
                if "carry_out" in thread.name:
                    thread.join(10)
            return reply.json()

        price = {"model": SONNET, "max_usd": 0.0}
        draft = post("", {"sentence": SENTENCE, "again": None, **price})["id"]
        path = f"/{draft}"
        found = client.get(f"/api/drafts{path}").json()
        assert found["state"] == "proposed"
        post(f"{path}/open", {"answers": AGREED})
        post(f"{path}/write", {"part": "examples", "count": 100, **price})
        post(f"{path}/write", {"part": "test", "count": 50, **price})
        post(f"{path}/test/read")
        made = post(f"{path}/use-case")
        listed = client.get("/api/studio").json()["projects"]
        assert made["project"] in {project["id"] for project in listed}
        assert client.get("/api/drafts").json() == {"drafts": []}


def test_the_schema_given_to_claude_has_the_same_bounds():
    held = json.dumps(idea.schema())
    assert "$ref" not in held and "$defs" not in held
    assert held.count('"additionalProperties": false') == 6, "Claude can't add a part that code would ignore"


def test_another_rule_or_label_sends_the_person_back_to_the_test_before_the_use_case_exists(table):
    table.use(Recorded())
    draft = table.opened()
    table.write(draft, "examples", 50)
    table.use(Recorded(rows=lambda call, count: [_row(900 + n) for n in range(count)]))
    table.write(draft, "test", 30)
    held = desk.mark_read(table.connection, draft)
    same = {
        "name": "Other name",
        "goal": held["proposal"]["goal"],
        "rules": held["rules"],
        "labels": held["proposal"]["labels"],
    }
    assert desk.change(table.connection, draft, **same)["test_read"], "a new name changes no answer"
    wider = [{**same["labels"][0], "means": "wants money"}, *same["labels"][1:]]
    for other in ({"rules": ["Anything about money is a refund."]}, {"labels": wider}):
        desk.mark_read(table.connection, draft)
        assert not desk.change(table.connection, draft, **{**same, **other})["test_read"], other
        with pytest.raises(Refused, match="Read the test first"):
            make.create(table.connection, table.paths, draft, writer="claude")


def test_one_choice_never_becomes_a_rule_about_several_cases():
    wide = {**idea.EMAILS["doubtful"], "case": "reports a faulty or missing item and asks for a refund"}
    found = idea.checked({**idea.EMAILS, "doubtful": wide})
    assert idea.rule_of(found, "size") == (
        "When a message is like “J'ai reçu du 38 au lieu du 40, remboursez-moi.”, the answer is size."
    )
    narrow = idea.checked(idea.EMAILS)
    assert (
        idea.rule_of(narrow, "size")
        == "When a message asks for a refund because of a size, the answer is size."
    )
