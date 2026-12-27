"""The right answers that training cost, once the format is set aside."""

from types import SimpleNamespace

import pytest
from studio.benchmarks import results

from studio import forms

RIGHT, WRONG, UNFORMED = "steps\n#### 7", "steps\n#### 8", "The answer is 7."
QUESTIONS = 150
LABELS = {"right_content": "Right number"}


def use_case(form):
    return SimpleNamespace(form=form, problems=form.problems, metric_labels=LABELS)


def measured(form, *answers, cut=0):
    asked = [
        {"question": "q", "answer": answer, "finished": at >= cut, "reference": RIGHT}
        for at, answer in enumerate(answers)
    ]
    graded = form.score(asked)
    held = [
        {**{name: row[name] for name in ("question", "answer", "finished")}, **verdict}
        for row, verdict in zip(asked, graded["verdicts"], strict=True)
    ]
    return {"metrics": graded["metrics"], "answers": held}


@pytest.fixture
def number():
    return forms.load("number", {"marker": "####"})


def said(form, mine, original):
    test = SimpleNamespace(rows=[{"reference": RIGHT}] * QUESTIONS)
    return results.less_right(use_case(form), test, "Version 1", mine, original)


def test_a_version_that_learnt_the_format_and_lost_right_numbers_is_told_so(number):
    mine = measured(number, *[RIGHT] * 98, *[WRONG] * 52)
    original = measured(number, *[UNFORMED] * 117, *[WRONG[:5]] * 33)
    assert original["metrics"]["success"] == 0
    assert said(number, mine, original) == (
        "Version 1 learnt the format, but finds the right number less often than the original: "
        "65% against 78%."
    )


def test_the_two_shares_alone_never_say_it(number):
    better, worse = [RIGHT] * 60 + [WRONG] * 52 + [RIGHT] * 38, [WRONG] * 49 + [RIGHT] * 101
    assert (
        measured(number, *better)["metrics"]["right_content"]
        < measured(number, *worse)["metrics"]["right_content"]
    )
    assert said(number, measured(number, *better), measured(number, *worse)) == ""


def test_the_format_is_not_called_learnt_when_the_original_already_had_it(number):
    mine, original = measured(number, *[RIGHT] * 90, *[WRONG] * 60), measured(number, *[RIGHT] * QUESTIONS)
    assert said(number, mine, original) == (
        "Version 1 finds the right number less often than the original, however it is written: "
        "60% against 100%."
    )


def test_a_cut_answer_holds_nothing_in_the_sentence_as_in_the_column(number):
    original = measured(number, *[UNFORMED] * QUESTIONS, cut=150)
    assert original["metrics"]["right_content"] == 0
    assert said(number, measured(number, *[WRONG] * QUESTIONS), original) == ""


def test_a_score_that_no_longer_matches_its_answers_gives_no_sentence(number):
    mine, original = measured(number, *[WRONG] * QUESTIONS), measured(number, *[RIGHT] * QUESTIONS)
    original["metrics"]["right_content"] = 0.9
    assert said(number, mine, original) == ""


def test_nothing_is_said_without_the_original_or_when_the_form_never_counts_it(number):
    mine = measured(number, *[WRONG] * QUESTIONS)
    assert said(number, mine, None) == ""
    assert said(forms.load("emoji", {}), mine, mine) == ""


OPTIONS = {
    "number": {"marker": "####"},
    "text": {"one_of": ["refund", "order"]},
    "tool_calls": {},
    "sql": {"databases": "none.zip"},
    "tool_call": {"tools": {"stop": {}}, "same_call_is_a_copy": False},
}


@pytest.mark.parametrize("name", OPTIONS)
def test_every_form_that_counts_the_right_content_can_tell_it_for_one_answer(name):
    form = forms.load(name, OPTIONS[name])
    assert "right_content" in form.metrics and form.content is not None
