"""One dataset before anything is taken. Hugging Face is played by a stand-in: no test reaches the network."""

import csv
import io
import json
import random
import urllib.error
from collections import Counter

import pytest
from studio.bring import chosen as shelf
from studio.bring import line, summary, taking, teach, watch
from studio.errors import StudioError
from studio.traces import calls, columns, drops, naming, usecase
from test_datasets import TEXT, Hugging, _said, _sums

from studio import checks, forms, hub, hub_words, licences
from studio.projects import load_project

TOOLS = json.dumps([{"name": "weather", "parameters": {"city": {"type": "string"}}}, {"name": "clock"}])


class Counting(Hugging):
    """Also gives the counts of a whole column, as Hugging Face does for some datasets."""

    off = False

    def __init__(self):
        super().__init__()
        self.counts: dict = {}

    def json(self, address: str, **asked):
        if self.off:
            raise hub.Unreachable("Hugging Face doesn't answer")
        if address.endswith("/rows"):
            rows = self.held[(asked["dataset"], asked["split"])][0][asked["offset"] :][: asked["length"]]
            return {"rows": [{"row_idx": asked["offset"] + at, "row": row} for at, row in enumerate(rows)]}
        if address.endswith("/statistics"):
            if asked["dataset"] not in self.counts:
                raise hub._Absent("Hugging Face answered 404")
            return self.counts[asked["dataset"]]
        return super().json(address, **asked)


@pytest.fixture
def hugging(monkeypatch):
    made = Counting()
    monkeypatch.setattr(hub, "_json", made.json)
    monkeypatch.setattr(hub, "_open", made.open)
    for held in (hub.sample, hub._whole, summary._source, summary._about):
        held.cache_clear()
    yield made
    for held in (hub.sample, hub._whole, summary._source, summary._about):
        held.cache_clear()


def _reasons(count: int) -> list[dict]:
    rows = []
    for number in range(count):
        group = "order" if number % 4 else "refund"
        rows.append({"text": f"{_said(number)} please", "category": group, "intent": f"{group} {number % 8}"})
    return rows


def _of(paths, name: str, **more) -> dict:
    return summary.of(paths, name, **more)


def test_labels_become_hills_and_the_page_says_how_many_rows_were_counted(hugging, paths):
    hugging.add("made/reasons", {"train": _reasons(800)}, {"text": TEXT, "category": TEXT, "intent": TEXT})
    page = _of(paths, "made/reasons")
    first, finer = page["summary"]["answers"]
    assert first["hills"] == [{"name": "order", "count": 600}, {"name": "refund", "count": 200}]
    assert first["counted"] == {"rows": 800, "whole": True}, "all of its rows were read"
    assert (first["goal"], first["fit"], first["says"]) == ("sort", "fair", "One of 2 labels")
    assert first["why"] == "Uneven: always answering order would be right 75 times in 100."
    assert finer["says"] == "One of 8 finer labels", "each one belongs to a single label of the first list"


def test_a_count_of_the_whole_dataset_is_preferred_to_the_rows_read(hugging, paths, monkeypatch):
    monkeypatch.setattr(hub, "MOST_DRAWN", 4_000)
    hugging.add("made/reasons", {"train": _reasons(4_500)}, {"text": TEXT, "category": TEXT})
    counted = {"column_name": "category", "column_type": "string_label"}
    counted["column_statistics"] = {"frequencies": {"order": 9_000, "refund": 40}}
    hugging.counts["made/reasons"] = {"num_examples": 9_040, "partial": False, "statistics": [counted]}
    answer = _of(paths, "made/reasons")["summary"]["answers"][0]
    assert [hill["count"] for hill in answer["hills"]] == [9_000, 40]
    assert answer["counted"] == {"rows": 9_040, "whole": True}
    hugging.counts["made/reasons"]["partial"] = True
    again = summary.made(summary.source_of(hub.about("made/reasons"), "main", "train", None), "")
    assert again["answers"][0]["counted"]["whole"] is False


def test_a_count_that_hugging_face_fails_to_make_does_not_stop_the_page(hugging, paths, monkeypatch):
    hugging.add("made/reasons", {"train": _reasons(800)}, {"text": TEXT, "category": TEXT, "intent": TEXT})
    answers = hugging.json

    def broken(address, **asked):
        if address.endswith("/statistics"):
            raise StudioError("Hugging Face answered with an error (500). Try again.")
        return answers(address, **asked)

    monkeypatch.setattr(hub, "_json", broken)
    first = _of(paths, "made/reasons")["summary"]["answers"][0]
    assert first["counted"] == {"rows": 800, "whole": True}


def test_a_page_too_heavy_is_asked_for_by_pieces_and_what_is_still_too_heavy_counts_as_too_long(
    hugging, paths, monkeypatch
):
    hugging.add("made/heavy", {"train": _sums(1, 400)}, {"question": TEXT, "answer": TEXT})
    monkeypatch.setattr(summary, "HUB_WHOLE_BYTES", 1)
    monkeypatch.setattr(hub, "MOST_DRAWN", 300)
    answers = hugging.json

    def heavy(address, **asked):
        if address.endswith("/rows") and (asked["length"] > 25 or asked["offset"] == 325):
            raise hub.TooMuch("Hugging Face sent more than the studio reads at once")
        return answers(address, **asked)

    monkeypatch.setattr(hub, "_json", heavy)
    answer = _of(paths, "made/heavy")["summary"]["answers"][0]
    assert (answer["counted"]["rows"], answer["read"]) == (375, 375)
    assert answer["watch"] == ["1 row in 16 is too long"]


def test_each_type_has_its_own_examples(hugging, paths):
    hugging.add("made/reasons", {"train": _reasons(800)}, {"text": TEXT, "category": TEXT})
    answer = _of(paths, "made/reasons")["summary"]["answers"][0]
    held = {
        hill["name"]: sum(row["type"] == hill["name"] for row in answer["examples"])
        for hill in answer["hills"]
    }
    assert min(held.values()) >= teach.ROWS_OF_EACH


def test_a_number_is_shown_as_its_result_and_counted_by_steps(hugging, paths):
    hugging.add(
        "made/maths", {"train": _sums(1, 600), "test": _sums(5000, 200)}, {"question": TEXT, "answer": TEXT}
    )
    page = _of(paths, "made/maths")
    answer = page["summary"]["answers"][0]
    assert (answer["kind"], page["tests"]) == (usecase.NUMBERS, ["test"])
    assert all(row["answer"].isdigit() for row in answer["examples"])


def test_two_parts_with_the_same_problems_are_told_apart(hugging, paths):
    asked = [{**row, "answer": f"How many in all? {row['answer']}"} for row in _sums(1, 600)]
    known = {"question": TEXT, "answer": TEXT}
    hugging.add("made/plain", {"train": _sums(1, 600)}, known)
    hugging.add("made/asking", {"train": asked}, known)
    said = [_of(paths, f"made/{one}")["summary"]["answers"][0] for one in ("plain", "asking")]
    assert [one["says"] for one in said] == [
        "The steps, then a number",
        "A question before each step, then a number",
    ]
    assert {one["why"] for one in said} == {"Easy to check: code compares each number."}


def test_columns_that_cannot_be_guessed_are_asked_for(hugging, paths):
    rows = [{"left": _said(n), "right": _said(n + 9_000)} for n in range(60)]
    hugging.add("made/odd", {"train": rows}, {"left": TEXT, "right": TEXT})
    page = _of(paths, "made/odd")
    assert page["summary"]["stop"] and page["summary"]["answers"] == []
    picked = {**page["summary"]["chosen"], "question": "left", "answer": "right"}
    assert _of(paths, "made/odd", chosen=picked)["summary"]["answers"][0]["goal"] == "write"


def test_the_name_of_a_message_column_is_enough_to_read_it(hugging, paths):
    for name in ("sms", "tweet", "review", "comment", "email"):
        hugging.add(
            f"made/{name}",
            {"train": [{name: _said(n), "label": "ab"[n % 2]} for n in range(80)]},
            {name: TEXT, "label": TEXT},
        )
        assert _of(paths, f"made/{name}")["summary"]["answers"][0]["says"] == "One of 2 labels", name


def test_a_second_look_works_without_a_connection_and_says_so(hugging, paths):
    hugging.add("made/reasons", {"train": _reasons(200)}, {"text": TEXT, "category": TEXT})
    seen = _of(paths, "made/reasons")
    hugging.off = True
    kept = _of(paths, "made/reasons")
    assert kept["offline"] and kept["summary"] == seen["summary"]
    with pytest.raises(StudioError):
        _of(paths, "made/never-seen")


def test_a_new_version_of_a_dataset_is_read_again(hugging, paths):
    hugging.add("made/reasons", {"train": _reasons(200)}, {"text": TEXT, "category": TEXT})
    _of(paths, "made/reasons")
    hub.sample.cache_clear()
    hugging.add("made/reasons", {"train": _reasons(400)}, {"text": TEXT, "category": TEXT}, sha="another")
    assert _of(paths, "made/reasons")["summary"]["rows"] == 400


def test_what_is_kept_on_the_mac_has_a_limit(paths, monkeypatch):
    monkeypatch.setattr(summary, "MOST_KEPT", 3)
    for number in range(6):
        summary.keep(paths, summary.file_for(paths, number), {"number": number})
    assert len(list(paths.datasets.glob("*.json"))) == 3


def test_a_dataset_behind_terms_has_no_rows_and_says_why(hugging, paths):
    hugging.add("made/closed", {"train": _reasons(20)}, {"text": TEXT, "category": TEXT}, gated="auto")
    page = _of(paths, "made/closed")
    assert page["summary"] is None and "Accept the terms" in page["about"]["problem"]


def test_a_crude_row_is_never_shown_and_its_share_is_said(hugging, paths):
    rows = [
        {**row, "text": f"{row['text']} shit"} if n % 10 == 0 else row for n, row in enumerate(_reasons(400))
    ]
    hugging.add("made/rude", {"train": rows}, {"text": TEXT, "category": TEXT})
    found = _of(paths, "made/rude")["summary"]
    assert "1 row in 10 has a crude word" in found["watch"]
    assert not any(watch.is_crude(row["message"]) for row in found["answers"][0]["examples"])


@pytest.mark.parametrize(
    ("texts", "said"),
    [
        (
            ["my order {{Order Number}}", "hello", "hi", "thanks"],
            "1 message in 4 has a blank to fill, like {{Order Number}}",
        ),
        (["see [the page](https://x.y)", "hello"], ""),
        (["call [NAME]"] * 3, "Every message has a blank to fill, like [NAME]"),
    ],
)
def test_blanks_are_seen_and_links_are_not(texts, said):
    assert watch.blanks([watch.blank_in(text) for text in texts], "message") == said


def test_the_first_page_needs_no_connection(hugging, client):
    hugging.off = True
    told = client.get("/api/datasets/chosen").json()
    assert {entry["goal"] for entry in told["datasets"]} == set(told["goals"])
    assert all(entry["message"] and entry["answer"] and len(entry["hills"]) > 1 for entry in told["datasets"])


def test_every_chosen_dataset_may_be_shared_and_sold_and_shows_a_clean_row():
    allowed = {licence.name for licence in licences.KNOWN.values() if licence.short == licences.COMMERCIAL}
    for entry in shelf._held()["datasets"]:
        assert entry["licence"] in allowed, entry["dataset"]
        assert not watch.is_crude(f"{entry['message']} {entry['answer']}"), entry["dataset"]
        assert shelf.columns_for(entry["dataset"], entry["config"], entry["split"]) == entry["chosen"]


@pytest.mark.parametrize(
    "written",
    [
        '[{"name": "weather", "arguments": {"city": "Paris"}}]',
        "[{'name': 'weather', 'parameters': {'city': 'Paris'}}]",
        '<tool_call>\n{"name": "weather", "arguments": {"city": "Paris"}}\n</tool_call>',
        '[weather(city="Paris")]',
    ],
)
def test_each_way_of_writing_a_call_is_read_the_same(written):
    assert json.loads(calls.in_studio_form(written)) == {"tool": "weather", "arguments": {"city": "Paris"}}


def test_text_that_is_not_a_call_stays_as_it_is():
    for text in ("I can't do that.", "[1] see the note", "{{Name}}", ""):
        assert calls.in_studio_form(text) == text


def _call(tool: str, **values) -> dict:
    return {"tool": tool, "arguments": values}


@pytest.mark.parametrize(
    ("answer", "right"),
    [
        ([_call("clock"), _call("weather", city="Paris")], True),
        ([_call("weather", city="Paris")], False),
        ([_call("weather", city="Lyon"), _call("clock")], False),
        ([_call("weather", city="Paris"), _call("clock"), _call("clock")], False),
    ],
)
def test_several_calls_are_compared_by_code_in_any_order(answer, right):
    form = forms.load("tool_calls", {})
    expected = json.dumps([_call("weather", city="Paris"), _call("clock")])
    assert form.settled(expected, json.dumps(answer)) is right
    rows = [
        {"answer": said, "reference": expected, "finished": True}
        for said in (json.dumps(answer), "It rains.")
    ]
    assert form.score(rows)["metrics"]["success"] == (0.5 if right else 0)


def test_calls_whose_tools_are_in_the_message_are_checked_by_code_and_not_by_the_judge(hugging, paths):
    rows = []
    for number in range(120):
        asked = [
            {"name": "weather", "arguments": {"city": f"town {number}"}},
            {"name": "clock", "arguments": {}},
        ]
        rows.append({"query": _said(number), "tools": TOOLS, "answers": json.dumps(asked[: 1 + number % 2])})
    hugging.add("made/calls", {"train": rows}, {"query": TEXT, "tools": TEXT, "answers": TEXT})
    answer = _of(paths, "made/calls")["summary"]["answers"][0]
    assert (answer["kind"], answer["goal"], answer["fit"]) == (usecase.CALLS, "call tools", "good")
    assert [hill["name"] for hill in answer["hills"]] == ["1 call", "2 calls"]
    known = {column.name: column for column in hub.columns_of("made/calls", "main", "train")}
    read = columns.messages(rows[0], known, answer["chosen"])
    assert TOOLS in read[0].text, "a model that must choose a tool has to read the tools"


@pytest.mark.parametrize(
    ("typed", "goal", "first"),
    [
        ("sort my customer emails by reason", "sort", "customer email"),
        ("trier mes emails clients par motif", "sort", "email customer"),
        ("extraire les noms d'une facture", "extract", "names invoice"),
        ("corriger des textes", "write", "texts grammar"),
        ("customer support", "", "customer support"),
    ],
)
def test_a_first_verb_gives_the_goal_and_the_other_words_the_subject(typed, goal, first):
    wanted = hub_words.read(typed, hub.LANGUAGES)
    assert (wanted.goal, wanted.terms[0]) == (goal, first)


def test_a_dataset_of_calls_becomes_a_use_case_that_code_can_score(hugging, client, paths):
    rows = []
    for number in range(700):
        asked = [
            {"name": "weather", "arguments": {"city": _said(number)}},
            {"name": "clock", "arguments": {}},
        ]
        rows.append({"query": _said(number), "tools": TOOLS, "answers": json.dumps(asked[: 1 + number % 2])})
    hugging.add("made/calls", {"train": rows}, {"query": TEXT, "tools": TEXT, "answers": TEXT})
    place = {"dataset": "made/calls", "config": "main", "split": "train"}
    seen = client.post("/api/datasets/summary", json={**place, "chosen": None}).json()
    chosen = seen["summary"]["answers"][0]["chosen"]
    report = client.post("/api/datasets/import", json={**place, "chosen": chosen, "rows": 700}).json()
    shares = {**report["usual"], "kind": None}
    plan = client.post(f"/api/traces/{report['id']}/plan", json={**shares, "system": ""}).json()
    assert plan["refusal"] == "", plan["refusal"]
    named = {"name": "Calls", "goal": plan["goal"], "training_prompt": plan["training_prompt"]}
    made = client.post(f"/api/traces/{report['id']}/use-case", json={**shares, **named}).json()
    held = load_project(paths.own_projects, made["project"])
    assert held.form.name == "tool_calls", "no judge is needed to compare calls"
    right = held.tests[0].rows[0]
    assert "weather" in right["prompt"] and held.form.settled(right["reference"], right["reference"])


@pytest.fixture
def client(hugging, client):
    """The stand-in for Hugging Face is always there first: no test here can reach the network."""
    return client


def _drop(client, name: str, rows: list[dict]) -> dict:
    held = io.StringIO()
    out = csv.DictWriter(held, fieldnames=list(rows[0]))
    out.writeheader()
    out.writerows(rows)
    asked = {"name": name, "whole_lines_only": False}
    headers = {"content-type": "application/octet-stream"}
    return client.post(
        "/api/traces/files", params=asked, content=held.getvalue().encode(), headers=headers
    ).json()


def _reason(number: int) -> str:
    return f"about {chr(97 + number // 26)}{chr(97 + number % 26)}"


def _labelled(counts: dict[str, int]) -> list[dict]:
    names = [name for name, count in counts.items() for _ in range(count)]
    return [{"text": _said(number), "label": name} for number, name in enumerate(names)]


def test_different_examples_are_counted_and_not_rows(hugging, paths):
    rows = [{"question": _said(n % 89), "answer": f"Yes, {_said(n % 89)}"} for n in range(200)]
    hugging.add("made/repeats", {"train": rows}, {"question": TEXT, "answer": TEXT})
    held = _of(paths, "made/repeats")["summary"]
    assert (held["rows"], held["examples"], held["few"]) == (200, 89, True)
    assert held["watch"][0] == "Only 89 of its 200 examples are different. The others repeat them."
    assert sum(hill["count"] for hill in held["answers"][0]["hills"]) == 89


def test_without_labels_the_hills_say_what_they_stand_for(hugging, paths):
    long = " ".join(["word"] * 30)
    rows = [{"question": _said(n), "answer": f"Yes, {_said(n)} {long if n % 2 else ''}"} for n in range(600)]
    hugging.add("made/replies", {"train": rows}, {"question": TEXT, "answer": TEXT})
    answer = _of(paths, "made/replies")["summary"]["answers"][0]
    assert (answer["hills_are"], answer["one_kind"]) == (teach.A_LENGTH, False)
    alike = [{**row, "answer": f"Yes, {_said(n)}"} for n, row in enumerate(rows)]
    hugging.add("made/alike", {"train": alike}, {"question": TEXT, "answer": TEXT})
    assert _of(paths, "made/alike")["summary"]["answers"][0]["one_kind"], (
        "one type of answer makes no picture"
    )


def test_uneven_labels_are_evened_for_learning_and_never_in_the_test(client, paths):
    report = _drop(client, "sms.csv", _labelled({"ham": 870, "spam": 130}))
    page = client.get(f"/api/traces/{report['id']}/summary").json()
    assert page["answer"]["why"] == "Uneven: always answering ham would be right 87 times in 100."
    shares = {**page["choices"], "system": ""}
    as_they_are = client.post(f"/api/traces/{report['id']}/plan", json=shares).json()
    evened = client.post(f"/api/traces/{report['id']}/plan", json={**shares, "even": True}).json()
    assert evened["answers"]["test"] == as_they_are["answers"]["test"]
    assert evened["answers"]["aside"] == as_they_are["answers"]["aside"]
    assert sum(label["count"] for label in as_they_are["learns"]) == as_they_are["answers"]["learn"]
    assert len({label["count"] for label in evened["learns"]}) == 1, (
        "the page draws what is learned, once even"
    )
    assert evened["left_out"]["evened"] == as_they_are["answers"]["learn"] - evened["answers"]["learn"] > 0
    named = {"name": "Spam", "goal": "Sort", "training_prompt": "Sort."}
    choices = {**page["choices"], "even": True}
    made = client.post(f"/api/traces/{report['id']}/use-case", json={**choices, **named}).json()
    examples = client.get(f"/api/projects/{made['project']}/examples", params={"writer": "claude"}).json()
    held = Counter(row["answer"] for row in examples["examples"])
    assert held["ham"] < 870 / 2, "the common label no longer drowns the other"
    asked = Counter(
        row["reference"] for row in load_project(paths.own_projects, made["project"]).tests[0].rows
    )
    assert asked["ham"] > 4 * asked["spam"] > 0, "the test keeps the real balance"


def test_the_fifty_most_common_labels_are_kept_and_the_rest_is_counted(client, hugging, paths):
    counts = {_reason(n): 40 - n // 4 for n in range(60)}
    rows = _labelled(counts)
    tests = [{**row, "text": f"{row['text']} again"} for row in rows[:: len(rows) // 300]]
    hugging.add("made/many", {"train": rows, "test": tests}, {"text": TEXT, "label": TEXT})
    answer = _of(paths, "made/many")["summary"]["answers"][0]
    kept, out = sorted(counts, key=lambda name: -counts[name])[:50], sum(sorted(counts.values())[:10])
    assert answer["stop"] == "" and set(answer["keeps"]) == set(kept)
    assert (
        f"The 50 most common are kept, and {out} of its {len(rows):,} examples are left out." in answer["why"]
    )
    assert answer["amounts"][-1] == len(rows) - out
    asked = {"dataset": "made/many", "config": "main", "split": "train", "chosen": answer["chosen"]}
    asked |= {"rows": answer["amounts"][-1], "labels": answer["keeps"], "ticket": "one"}
    report = client.post("/api/datasets/import", json=asked).json()
    plan = client.post(
        f"/api/traces/{report['id']}/plan", json={**report["usual"], "kind": None, "system": ""}
    )
    assert set(plan.json()["kinds"]) == set(kept), "the use case has the labels that the page showed"
    assert client.get("/api/datasets/taking", params={"ticket": "one"}).json() == {"done": 1, "of": 1}


def test_a_file_with_too_many_labels_keeps_the_same_fifty(client):
    counts = {_reason(n): 30 - n // 5 for n in range(60)}
    report = _drop(client, "reasons.csv", _labelled(counts))
    page = client.get(f"/api/traces/{report['id']}/summary").json()
    assert len(page["answer"]["keeps"]) == 50 and page["refusal"] == ""
    plan = client.post(f"/api/traces/{report['id']}/plan", json={**page["choices"], "system": ""}).json()
    assert plan["form"] == "labels" and plan["left_out"]["other_labels"] > 0


def test_a_few_rows_do_not_hide_labels_that_were_counted_on_the_whole(hugging, paths):
    rows = _labelled({_reason(n): 200 for n in range(40)})
    hugging.add("made/forty", {"train": rows}, {"text": TEXT, "label": TEXT})
    column = {"column_name": "label", "column_type": "string_label"}
    column["column_statistics"] = {"frequencies": {_reason(n): 200 for n in range(40)}}
    hugging.counts["made/forty"] = {"num_examples": 8_000, "partial": False, "statistics": [column]}
    made = line.of(paths, "made/forty", "")
    assert made["line"]["says"] == "One of 40 labels" and len(made["line"]["hills"]) == 40


def test_each_result_shows_an_example_or_says_why_it_can_not(hugging, paths):
    hugging.add("made/good", {"train": _reasons(800)}, {"text": TEXT, "category": TEXT})
    hugging.add("made/bare", {"train": _reasons(800)}, {"text": TEXT, "category": TEXT}, tags=())
    hugging.add("made/odd", {"train": [{"a": "x", "b": "y"}] * 50}, {"a": TEXT, "b": TEXT})
    hugging.add("made/alone", {"train": [{"text": "x"}] * 50}, {"text": TEXT})
    hugging.add("made/closed", {"train": _reasons(80)}, {"text": TEXT, "category": TEXT}, gated="auto")
    good = line.of(paths, "made/good", "")
    assert good["line"]["says"] == "One of 2 labels" and good["line"]["message"] and not good["why"]
    bare = line.of(paths, "made/bare", "")
    assert bare["line"]["care"] == [] and not bare["why"], (
        "a dataset without a licence is used like any other"
    )
    why = {name: line.of(paths, f"made/{name}", "")["why"] for name in ("odd", "alone", "closed", "gone")}
    assert why == {
        "odd": line.TO_CHOOSE,
        "alone": line.NOTHING,
        "closed": line.TERMS,
        "gone": line.UNREADABLE,
    }
    hugging.off = True
    assert line.of(paths, "made/good", "")["why"] == line.SILENT


def test_hugging_face_asking_to_wait_is_never_told_as_a_dataset_that_cannot_be_used(monkeypatch, paths):
    def busy(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 429, "Too many requests", {}, None)

    monkeypatch.setattr(hub.urllib.request, "urlopen", busy)
    monkeypatch.setattr(hub.time, "sleep", lambda seconds: None)
    assert line.of(paths, "made/good", "")["why"] == line.SILENT
    with pytest.raises(hub.Unreachable, match="Try again in a few minutes"):
        _of(paths, "made/good")


def test_a_copy_is_known_by_its_rows_and_not_by_its_name(hugging, paths):
    rows, held = _reasons(800), {"text": TEXT, "category": TEXT}
    renamed = [{"message": row["text"], "label": row["category"]} for row in rows]
    relabelled = [{**row, "category": row["intent"]} for row in rows]
    hugging.add("made/reasons", {"train": rows}, held)
    hugging.add("else/kept", {"train": renamed}, {"message": TEXT, "label": TEXT})
    hugging.add("other/reasons", {"train": relabelled}, held)
    hugging.add("short/reasons", {"train": rows[:799]}, held)
    same = {
        name: line.of(paths, name, "")["line"]["same"]
        for name in ("made/reasons", "else/kept", "other/reasons", "short/reasons")
    }
    assert same["made/reasons"] == same["else/kept"], "the same rows under other names are a copy"
    assert len(set(same.values())) == 3, "other answers, or one row less, make another dataset"


def test_a_stopped_reading_keeps_nothing(client, hugging):
    hugging.add("made/reasons", {"train": _reasons(800)}, {"text": TEXT, "category": TEXT})
    chosen = columns.guess([columns.described(name, TEXT) for name in ("text", "category")])
    asked = {"dataset": "made/reasons", "config": "main", "split": "train", "chosen": chosen, "rows": 800}
    taking.stop("two")
    refused = client.post("/api/datasets/import", json={**asked, "ticket": "two"})
    assert refused.status_code == 409 and refused.json()["error"] == "Stopped."
    assert client.get("/api/traces").json()["imports"] == []


def test_the_page_of_a_file_shows_masked_words_and_what_is_left_out(client):
    rows = [
        {"question": f"Call me at ana{n}@mail.com, {_said(n)}", "answer": f"Yes, {_said(n)}"}
        for n in range(120)
    ]
    report = _drop(client, "mails.csv", [*rows, {"question": "Nothing came back", "answer": ""}, rows[0]])
    page = client.get(f"/api/traces/{report['id']}/summary").json()
    assert (page["size"], page["unit"], page["few"], page["refusal"]) == (120, "examples", True, "")
    assert {entry["why"]: entry["count"] for entry in page["left_out"]} == {
        "repeated": 1,
        "because its answer is empty": 1,
    }
    assert next(entry for entry in page["hidden"] if entry["kind"] == "email")["found"] >= 120
    assert "@mail.com" not in json.dumps(page), "the real words never reach the page"


def _csv(rows: list[dict]) -> bytes:
    out = io.StringIO(newline="")
    table = csv.DictWriter(out, list(rows[0]))
    table.writeheader()
    table.writerows(rows)
    return out.getvalue().encode()


def _send(client, path: str, rows: list[dict], **asked):
    return client.post(
        path,
        params={"name": "tickets.csv", "whole_lines_only": False, **asked},
        content=_csv(rows),
        headers={"content-type": "application/octet-stream"},
    )


def test_a_file_with_ordinary_column_names_asks_which_column_is_which(client):
    teams = ("Billing", "Delivery")
    rows = [
        {"Subject": f"Call Ana {n}", "Body": _said(n), "Team": teams[n % 2], "Note": ""} for n in range(80)
    ]
    refused = _send(client, "/api/traces/files", rows)
    assert refused.status_code == 400 and refused.json()["columns"] is True
    seen = _send(client, "/api/traces/files/columns", rows).json()
    assert [column["name"] for column in seen["columns"]] == ["Subject", "Body", "Team", "Note"]
    assert seen["columns"][-1] == {"name": "Note", "kind": "other", "firsts": ["Empty in every row"]}
    assert seen["stop"] and seen["answers"] == [], "nothing is guessed when a name says nothing"
    chosen = json.dumps({**seen["chosen"], "question": "Body", "answer": "Team"})
    told = _send(client, "/api/traces/files/columns", rows, chosen=chosen).json()
    assert (
        told["stop"] == "" and told["answers"][0]["title"] == "It would learn to sort messages into 2 labels"
    )
    assert told["answers"][0]["examples"] == [], "no row leaves the server before it is masked"
    assert client.get("/api/traces").json()["imports"] == [], "looking keeps nothing"
    taken = _send(client, "/api/traces/files", rows, chosen=chosen).json()
    assert client.get(f"/api/traces/{taken['id']}/summary").json()["answer"]["says"] == "One of 2 labels"


def test_the_columns_of_a_file_never_show_a_private_detail(client):
    mails = [f"ana{n}@mail.com" for n in range(2)]
    rows = [{"Subject": f"Write to {mails[0]}", "Owner": mails[n % 2]} for n in range(40)]
    chosen = json.dumps(
        {"question": "Subject", "answer": "Owner", "more": [], "choices": "", "system": "", "messages": ""}
    )
    told = _send(client, "/api/traces/files/columns", rows, chosen=chosen)
    assert told.status_code == 200 and "@mail.com" not in told.text


def test_a_file_whose_answers_are_all_empty_is_told_so(client):
    rows = [{"question": _said(n), "answer": ""} for n in range(40)]
    told = _send(client, "/api/traces/files", rows).json()
    assert '"answer" is empty in every row.' in told["error"] and "columns" not in told


def test_an_import_that_nobody_follows_stops_by_itself(client, hugging, monkeypatch):
    hugging.add("made/reasons", {"train": _reasons(800)}, {"text": TEXT, "category": TEXT})
    chosen = {
        "question": "text",
        "answer": "category",
        "more": [],
        "choices": "",
        "system": "",
        "messages": "",
    }
    asked = {"dataset": "made/reasons", "config": "main", "split": "train", "chosen": chosen, "rows": 800}
    for limit, why in (("UNFOLLOWED_SECONDS", "Its page was closed."), ("MOST_SECONDS", "It took over")):
        with monkeypatch.context() as short:
            short.setattr(taking, limit, -1)
            refused = client.post("/api/datasets/import", json={**asked, "ticket": limit})
        assert refused.status_code == 409 and refused.json()["error"].startswith(why)
    assert client.get("/api/traces").json()["imports"] == []


def test_a_stop_during_the_masking_still_keeps_nothing(client, hugging, monkeypatch):
    hugging.add("made/reasons", {"train": _reasons(200)}, {"text": TEXT, "category": TEXT})
    chosen = {
        "question": "text",
        "answer": "category",
        "more": [],
        "choices": "",
        "system": "",
        "messages": "",
    }
    asked = {"dataset": "made/reasons", "config": "main", "split": "train", "chosen": chosen, "rows": 200}
    mask = drops.masked

    def leaving(*given, **more):
        taking.stop("left")
        return mask(*given, **more)

    monkeypatch.setattr(drops, "masked", leaving)
    assert client.post("/api/datasets/import", json={**asked, "ticket": "left"}).status_code == 409
    assert client.get("/api/traces").json()["imports"] == []


def _long(number: int) -> str:
    return " ".join(f"{_said(number)} {place}" for place in range(400))


def test_texts_too_long_are_not_counted_as_usable_and_others_are_drawn_instead(client, hugging, paths):
    rows = [
        {"text": _long(n) if n % 2 else _said(n), "summary": f"In short, {_said(n)}"} for n in range(5_000)
    ]
    hugging.add("made/news", {"train": rows}, {"text": TEXT, "summary": TEXT})
    page = _of(paths, "made/news")
    answer = page["summary"]["answers"][0]
    assert answer["watch"] == ["1 row in 2 is too long"]
    assert sum(hill["count"] for hill in answer["hills"]) == answer["counted"]["rows"]
    assert answer["counted"] == {"rows": 2_500, "whole": True}, "every row was read, and half can be used"
    asked = {"dataset": "made/news", "config": "main", "split": "train", "chosen": answer["chosen"]}
    taken = client.post("/api/datasets/import", json={**asked, "rows": 1_000}).json()
    assert taken["groups"]["usable"] == 1_000, "it gives as many as it offered"


def test_rows_too_long_are_never_told_as_repeats(hugging, paths):
    rows = [{"question": _said(n), "answer": _long(n)} for n in range(446)]
    rows += [{"question": _said(1_000 + n % 115), "answer": f"Reply {n % 115}"} for n in range(196)]
    hugging.add("made/pairs", {"train": rows}, {"question": TEXT, "answer": TEXT})
    held = _of(paths, "made/pairs")["summary"]
    assert held["watch"][0] == "115 of the 196 that can be learned are different. The others repeat them."
    assert held["examples"] == 115
    assert held["answers"][0]["watch"][0] == "2 rows in 3 are too long"


def test_a_file_of_texts_too_long_says_so(client):
    report = _drop(client, "long.csv", [{"question": _long(n), "answer": "yes"} for n in range(30)])
    answer = client.get(f"/api/traces/{report['id']}/summary").json()["answer"]
    assert answer["stop"] == "Every example is too long. The studio takes about 2,800 words, with the answer."


def test_one_answer_everywhere_teaches_nothing(client, hugging, paths):
    said = 'Every answer is "refund". There is nothing to learn.'
    rows = [{"text": _said(n), "label": "refund"} for n in range(200)]
    hugging.add("made/same", {"train": rows}, {"text": TEXT, "label": TEXT})
    assert _of(paths, "made/same")["summary"]["answers"][0]["stop"] == said
    assert line.of(paths, "made/same", "")["why"] == said
    report = _drop(client, "same.csv", rows)
    page = client.get(f"/api/traces/{report['id']}/summary").json()
    assert (page["refusal"], page["answer"]["title"]) == (said, teach.NOTHING)
    asked = {**page["choices"], "system": ""}
    assert client.post(f"/api/traces/{report['id']}/plan", json=asked).json()["refusal"] == said


def test_the_fast_search_for_copies_of_a_test_finds_what_the_slow_one_does():
    words, draw = _long(3).split()[:60] + _said(8).split(), random.Random(1)
    asked = [" ".join(draw.choices(words, k=draw.randint(1, 30))) for _ in range(60)]
    near = [" ".join(word for word in text.split() if draw.random() > 0.1) for text in asked]
    held = checks.Asked([{"prompt": text} for text in asked])
    found = 0
    for text in [*near, *(" ".join(draw.choices(words, k=12)) for _ in range(100))]:
        own = checks.grams(checks.normalise(text))
        slow = [a for a in asked if checks.nearly_the_same(own, checks.grams(checks.normalise(a)))]
        assert (held.closest(text) is not None) == bool(slow or checks.normalise(text) in held.exact)
        assert not slow or held.closest(text) in (slow[0], asked[0])
        found += bool(slow)
    assert 10 < found < 150, "both answers are tried"


def test_a_chosen_dataset_keeps_the_name_it_has_on_the_first_page():
    entry = shelf._held()["datasets"][0]
    origin = {"id": entry["dataset"], "config": entry["config"]}
    assert naming.suggested(origin, "", [])["name"] == entry["name"]
    assert naming.suggested({"id": "someone/their-own", "config": "main"}, "", [])["name"] == "their-own"
