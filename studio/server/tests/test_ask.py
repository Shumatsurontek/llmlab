"""Claude answers one question. It reads and suggests; it never acts, and it never sees a test message."""

from __future__ import annotations

import json
import uuid

import pytest
from fastapi.testclient import TestClient
from studio.api import create_app
from studio.claude_cli import ClaudeFailed
from studio.db import now
from studio.errors import Refused

from studio import ask as questions
from studio import ledger, limits
from studio.projects import load_project

SONNET = "claude-sonnet-5-6"
ORIGIN = "http://127.0.0.1:4600"
NO_BUTTON = {
    "answer": "It wins.",
    "button": "none",
    "new_examples": 0,
    "focus": "",
    "epochs": 3,
    "learning_rate": 0.0002,
    "lora_rank": 16,
}


class Recorded:
    """In place of Claude: keeps what it was given and answers what the test decides."""

    def __init__(self, data: dict, cost: float = 0.03, error: Exception | None = None) -> None:
        self.data, self.cost, self.error, self.evidence = data, cost, error, []

    def ask(self, question, evidence, **_):
        self.evidence.append(evidence)
        if self.error is not None:
            raise self.error
        return questions.Answered(data=self.data, model="claude-test", cost_usd=self.cost)


@pytest.fixture
def project(paths):
    return load_project(paths.projects, "emoji")


@pytest.fixture
def ask(studio, project, monkeypatch, fake_claude):
    fake_claude("raise SystemExit('no test may start Claude')")

    def run(claude: Recorded, question: str = "Is it better?", place=questions.HOME, **changes):
        monkeypatch.setitem(questions.ASKERS, "claude", claude)
        fields = {"model": SONNET, "max_usd": limits.CLAUDE_ASK_USD[SONNET], "writer": "claude", **changes}
        return questions.ask(
            studio.connection,
            studio.paths,
            project,
            question=question,
            place=place,
            trainer="fake",
            should_stop=lambda: False,
            **fields,
        )

    return run


def everything(connection) -> dict:
    tables = [r["name"] for r in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    return {
        table: [dict(row) for row in connection.execute(f"SELECT * FROM {table}")]
        for table in tables
        if table not in ("questions", "ledger", "sqlite_sequence")
    }


@pytest.fixture
def finished(studio):
    pipeline_id = studio.to_training()
    studio.advance(pipeline_id)
    assert studio.pipeline(pipeline_id)["status"] == "done"
    return pipeline_id


@pytest.mark.parametrize(
    "forbidden",
    [
        {"button": "start_training"},
        {"button": "approve"},
        {"button": "delete_model"},
        {"button": "stop"},
        {"button": "models", "command": "rm -rf ~"},
        {"button": "new_version", "new_examples": 5000},
        {"button": "new_version", "epochs": 400},
        {"button": "https://evil.example"},
    ],
)
def test_the_server_refuses_what_claude_may_not_suggest_and_nothing_moves(ask, studio, forbidden):
    waiting = studio.create()
    studio.advance(waiting)
    before = everything(studio.connection)
    answered = ask(Recorded({**NO_BUTTON, **forbidden}))["last"]
    assert answered["button"] is None
    assert answered["refused"] == questions.REFUSED
    assert answered["answer"] == "It wins.", "the text is still worth reading"
    assert everything(studio.connection) == before


def test_every_allowed_button_only_opens_a_page(ask, studio):
    before = everything(studio.connection)
    for name in questions.Suggestion.model_fields["button"].annotation.__args__:
        found = ask(Recorded({**NO_BUTTON, "button": name, "new_examples": 150, "focus": "sums"}))["last"]
        if name != "none":
            assert found["button"]["href"].startswith("/") and not found["button"]["href"].startswith("/api")
    assert everything(studio.connection) == before


def test_a_new_version_arrives_as_a_filled_form(ask):
    suggested = {"button": "new_version", "new_examples": 150, "focus": "sums & dates"}
    button = ask(Recorded({**NO_BUTTON, **suggested}))["last"]["button"]
    assert button["label"] == "Prepare 150 examples"
    assert (
        button["href"] == "/new/?examples=150&epochs=3&learning_rate=0.0002&lora_rank=16&focus=sums+%26+dates"
    )


@pytest.mark.parametrize("about_the_run", [False, True])
def test_claude_never_receives_a_test_message(ask, project, finished, about_the_run):
    claude = Recorded(NO_BUTTON)
    ask(claude, "Why are some messages wrong?", (finished, 1) if about_the_run else questions.HOME)
    sent = json.dumps(claude.evidence[0], ensure_ascii=False).casefold()
    for test in project.tests:
        for row in test.rows:
            for text in (row["prompt"], row["meaning"]):
                quoted = json.dumps(text, ensure_ascii=False).casefold()
                assert quoted not in sent, f"a message of the test {test.id} reached Claude"


def test_the_answer_says_what_claude_read(ask, finished):
    assert ask(Recorded(NO_BUTTON))["last"]["read"].endswith("It never sees the test messages.")
    about_run = ask(Recorded(NO_BUTTON), place=(finished, 1))["last"]
    assert "curves" in about_run["read"]


def test_a_question_that_repeats_a_test_message_is_refused_before_any_cost(ask, project, studio):
    claude = Recorded(NO_BUTTON)
    long_ones = [
        row["prompt"] for test in project.tests for row in test.rows if len(row["prompt"].split()) > 5
    ]
    for prompt in long_ones[:5]:
        with pytest.raises(Refused, match="repeats a test message"):
            ask(claude, f"Why is this one wrong: {prompt}")
    assert claude.evidence == [] and studio.ledger("claude") == []


def test_the_cost_is_counted_in_the_limit_and_not_in_a_run(ask, studio, finished):
    before = ledger.committed(studio.connection, "claude")[0]
    assert ask(Recorded(NO_BUTTON, cost=0.04), place=(finished, 1))["last"]["cost_usd"] == 0.04
    assert ledger.committed(studio.connection, "claude") == (pytest.approx(before + 0.04), 0)
    assert {row["pipeline_id"] for row in studio.ledger("claude")} == {""}


def test_a_failed_question_still_counts_what_it_cost(ask, studio):
    with pytest.raises(ClaudeFailed):
        ask(Recorded(NO_BUTTON, error=ClaudeFailed("no credit", 0.02)))
    assert ledger.committed(studio.connection, "claude") == (0.02, 0)


def test_a_question_that_could_pass_the_limit_is_refused(ask, studio):
    spent = limits.CLAUDE_LIMIT_USD - limits.CLAUDE_ASK_USD[SONNET] + 0.01
    studio.connection.execute(
        "INSERT INTO ledger VALUES (?, 'claude', 'r', 1, 'write', 'settled', ?, ?, '', ?, ?)",
        (uuid.uuid4().hex, spent, spent, now(), now()),
    )
    claude = Recorded(NO_BUTTON)
    with pytest.raises(Refused, match=r"could pass the \$4.00 limit"):
        ask(claude)
    assert claude.evidence == []


def test_one_question_at_a_time_and_a_lost_one_counts_at_its_ceiling(ask, studio):
    ledger.reserve_question(studio.connection, account="claude", entry_id="lost", worst_usd=0.10)
    with pytest.raises(Refused, match="One at a time"):
        ask(Recorded(NO_BUTTON))
    ledger.close_lost_questions(studio.connection)
    assert ledger.committed(studio.connection, "claude") == (0.10, 0)
    assert ask(Recorded(NO_BUTTON))["last"]["answer"] == "It wins."


def test_the_cost_the_person_saw_is_the_cost_that_applies(ask):
    with pytest.raises(Refused, match=r"up to \$0.10"):
        ask(Recorded(NO_BUTTON), max_usd=0.01)


def test_the_page_asks_and_finds_the_answer_again(paths, trainer, finished):
    app = create_app(paths, trainer, None, with_worker=False)
    body = {
        "question": "Write more examples",
        "pipeline_id": None,
        "loop": None,
        "model": SONNET,
        "max_usd": 0.0,
    }
    with TestClient(app, base_url=ORIGIN, headers={"origin": ORIGIN}) as client:
        shown = client.get("/api/studio").json()["claude"]
        assert (shown["limit_usd"], shown["ask_usd"][SONNET]) == (4.0, 0.0)
        assert client.get("/api/projects/emoji/ask").json() == {"last": None, "busy": False}
        answered = client.post("/api/projects/emoji/ask", json=body).json()
        assert answered["last"]["button"]["href"].startswith("/new/?examples=150")
        assert client.get("/api/projects/emoji/ask").json() == answered
        about_run = {"pipeline_id": finished, "loop": 1}
        assert client.get("/api/projects/emoji/ask", params=about_run).json()["last"] is None
        assert client.post("/api/projects/emoji/ask", json={**body, **about_run}).status_code == 200
        assert client.post("/api/projects/emoji/ask", json={**body, "question": "x" * 501}).status_code == 422
        assert (
            client.post("/api/projects/emoji/ask", json=body, headers={"origin": "null"}).status_code == 403
        )


def test_what_the_examples_should_cover_reaches_the_writer_and_never_a_test_message(studio, project):
    pipeline_id = studio.create(focus="sums and dates")
    assert studio.pipeline(pipeline_id)["config"]["focus"] == "sums and dates"
    prompt = next(row["prompt"] for row in project.tests[0].rows if len(row["prompt"].split()) > 5)
    with pytest.raises(Refused, match="repeats a test message"):
        studio.create(focus=f"messages like {prompt}")
