from __future__ import annotations

import json

import pytest
from studio.checks import Checker, normalise
from studio.errors import Refused, StudioError
from studio.limits import NEAR_DUPLICATE_SIMILARITY
from studio.reader import riddles

from studio import checks, examples, measure
from studio.projects import load_project


@pytest.fixture
def project(paths):
    return load_project(paths.projects, "emoji")


def add(connection, project, *rows: tuple[str, str], source: str = "claude") -> list[dict]:
    kept = [{"question": q, "answer": a, "language": "English", "topic": ""} for q, a in rows]
    examples.add(connection, project.id, batch_id="b", source=source, rows=kept)
    examples.recheck(connection, project, writer="claude")
    return examples.pool(connection, project.id, writer="claude", status=None)


@pytest.mark.parametrize(
    ("question", "answer", "problem"),
    [
        ("How was the museum?", "🖼️👍", None),
        ("How was the museum?", "Great 👍", "Not only emoji: it also says “Great”"),
        ("How was the museum?", "👍👍👍👍", "The answer repeats itself"),
        ("How was the museum?", "❤", "An emoji is malformed (missing variation selector)"),
        ("How was the museum?", "", "No emoji in the answer"),
        ("x" * 241, "👍", "Message over 240 characters"),
        ("What is 12 x 12?", "1️⃣4️⃣2️⃣", "Wrong sum: the result is 144"),
        ("What is 12 x 12?", "1️⃣4️⃣4️⃣", None),
        ("Hi there", "👋", "Too close to a test question"),
        ("my dog died, this morning!!", "💔", "Too close to a test question"),
    ],
)
def test_checks_name_what_is_wrong(project, question, answer, problem):
    found = Checker(project).problems(question, answer, set())
    assert found == ([] if problem is None else [problem])


def test_no_test_question_can_be_trained_on(project):
    checker = Checker(project)
    assert all(checker.overlap(row["prompt"].upper() + " ") for test in project.tests for row in test.rows)


def test_a_duplicate_is_flagged_once(connection, project):
    rows = add(connection, project, ("Where is my key?", "🔑"), ("where is my KEY", "🔑❓"))
    assert [row["problems"] for row in rows] == [[], ["Duplicate message"]]


def test_an_example_with_a_problem_cannot_be_approved_until_it_is_fixed(connection, project):
    row = add(connection, project, ("Where is my key?", "Here 🔑"))[0]
    change = {"writer": "claude", "question": None, "answer": None, "status": "approved"}
    with pytest.raises(Refused, match="Not only emoji"):
        examples.edit(connection, project, row["id"], **change)
    examples.edit(connection, project, row["id"], **change | {"answer": "🔑", "status": None})
    assert examples.edit(connection, project, row["id"], **change)["status"] == "approved"


def test_a_translated_test_question_leaves_the_approved_set(connection, project):
    row = add(connection, project, ("Mon chien est mort ce matin", "💔🐶"))[0]
    assert row["problems"] == []
    change = {"writer": "claude", "question": None, "answer": None, "status": "approved"}
    examples.edit(connection, project, row["id"], **change)
    examples.save_review(connection, [row], ["My dog died this morning."], [""])
    counts = examples.approve_clean(connection, project, writer="claude", by="person")
    assert counts == {"approved_now": 0, "left_out": 1}


def test_changing_the_message_asks_for_a_new_comparison(connection, project):
    row = add(connection, project, ("Mon chien est mort ce matin", "💔🐶"))[0]
    examples.save_review(connection, [row], ["My dog died this morning."], [""])
    change = {"writer": "claude", "question": None, "answer": "💔", "status": None}
    examples.edit(connection, project, row["id"], **change)
    assert examples.unreviewed(connection, project.id, writer="claude") == []
    examples.edit(connection, project, row["id"], **change | {"question": "Mon chat a faim"})
    assert [r["copy_of"] for r in examples.unreviewed(connection, project.id, writer="claude")] == [""]


def test_frozen_data_splits_the_same_way_every_time(connection, project, tmp_path):
    add(connection, project, *((f"Question about thing {i} and number {i * 7}", "👍") for i in range(120)))
    connection.execute("UPDATE examples SET status = 'approved', approved_by = 'checks'")
    first = examples.freeze(connection, project, writer="claude", folder=tmp_path / "a")
    assert first == examples.freeze(connection, project, writer="claude", folder=tmp_path / "b")
    train = {normalise(row["question"]) for row in examples.frozen(tmp_path / "a", "train")}
    held = {normalise(row["question"]) for row in examples.frozen(tmp_path / "a", "validation")}
    assert held and not train & held


@pytest.mark.parametrize(
    "text",
    [
        json.dumps({"question": "Hello you", "answer": "👋"}),
        json.dumps(
            {"messages": [{"role": "user", "content": "Hello you"}, {"role": "assistant", "content": "👋"}]}
        ),
        'prompt,completion\n"Hello you",👋',
    ],
)
def test_import_accepts_jsonl_chat_and_csv(text):
    assert [(row["question"], row["answer"]) for row in examples.parse_import(text)] == [("Hello you", "👋")]


@pytest.mark.parametrize(
    ("text", "message"), [("", "empty"), ("{bad", "not valid JSONL"), ("a,b\n1,2", "Line 1")]
)
def test_import_says_what_is_wrong(text, message):
    with pytest.raises(StudioError, match=message):
        examples.parse_import(text)


def test_stand_in_examples_stay_out_of_the_real_pool(connection, project):
    assert add(connection, project, ("Hello you", "👋"), source="stand-in") == []


def test_automatic_approval_is_never_recorded_as_a_person(connection, project, tmp_path):
    add(connection, project, *((f"Question about thing {i} and number {i * 7}", "👍") for i in range(40)))
    examples.approve_clean(connection, project, writer="claude", by="checks")
    frozen = examples.freeze(connection, project, writer="claude", folder=tmp_path)
    assert (frozen["version"], frozen["approved_by_person"]) == (1, 0)


def test_an_answer_whose_meaning_was_not_guessed_is_left_out(connection, project):
    row = add(connection, project, ("Where is my key?", "🔑"))[0]
    examples.save_guesses(connection, {row["id"]: False})
    counts = examples.approve_clean(connection, project, writer="claude", by="checks")
    assert counts == {"approved_now": 0, "left_out": 1}


def test_a_fact_is_told_apart_from_other_facts_and_not_from_love_letters(project):
    topic = "facts answered by a number"
    assert topic in project.exact_topics
    facts = [
        {"id": i, "question": f"q{i}", "answer": emoji, "meaning": words, "topic": topic}
        for i, (emoji, words) in enumerate((("8️⃣", "eight"), ("4️⃣", "four"), ("6️⃣", "six"), ("9️⃣", "nine")))
    ]
    letters = [
        {
            "id": 10 + i,
            "question": f"l{i}",
            "answer": "💌" * (i + 1),
            "meaning": f"love {i}",
            "topic": "letters",
        }
        for i in range(5)
    ]
    options = riddles(facts[:1], facts + letters, project.exact_topics)[0]["options"]
    assert sorted(options) == ["eight", "four", "nine", "six"]


@pytest.mark.parametrize(
    ("answer", "same"),
    [("8️⃣", True), ("4️⃣", False), ("1️⃣8️⃣", False), ("🖐️🤟", None), ("🤷", None), ("I think 8️⃣", True)],
)
def test_two_numbers_are_compared_and_anything_else_is_judged(project, answer, same):
    assert project.settled("8️⃣", answer) is same


def test_a_wrong_number_never_scores_even_when_the_judge_accepts_it(project):
    rows = [{"question": "How many legs?", "answer": "8️⃣", "topic": "facts answered by a number"}]
    reply = [{"answer": "4️⃣", "finished": True}]
    measured = {"answers": reply, "meaning": [1.0], "read": [["eight", "eight"]]}
    metrics, answers = measure.grade_aside(project, rows, measured)
    assert (metrics[project.main_metric], answers[0]["read"]) == (0.0, [])


def test_the_same_emoji_in_other_words_is_never_offered_as_a_wrong_meaning():
    unknown = [
        {"id": i, "question": f"q{i}", "answer": "🤷", "meaning": words, "topic": "unknown"}
        for i, words in enumerate(("nobody knows", "no way to tell", "it cannot be known"))
    ]
    facts = [
        {"id": 10 + i, "question": f"f{i}", "answer": emoji, "meaning": words, "topic": "facts"}
        for i, (emoji, words) in enumerate((("🐝", "a bee"), ("🌙", "the moon"), ("🍇", "grapes")))
    ]
    for item in riddles(unknown, unknown + facts):
        assert sorted(item["options"]) == sorted(
            [unknown[item["id"]]["meaning"], "a bee", "the moon", "grapes"]
        )


def test_the_quick_comparison_of_two_texts_never_changes_the_verdict():
    said = "the order is late and I want my blue coat back before Monday please"
    words = said.split()
    texts = [" ".join(words[a:b]) for a in range(len(words)) for b in range(a + 1, len(words) + 1)]
    held = [checks.grams(text) for text in texts]
    pairs = [(a, b) for a in held for b in held]
    slow = [len(a & b) / len(a | b) >= NEAR_DUPLICATE_SIMILARITY for a, b in pairs]
    assert [checks.nearly_the_same(a, b) for a, b in pairs] == slow and 0 < sum(slow) < len(slow)
