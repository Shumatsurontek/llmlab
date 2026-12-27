"""A public dataset becomes a use case. Hugging Face is played by a stand-in: no test reaches the network."""

import io
import json
import urllib.error

import pyarrow
import pyarrow.parquet
import pytest
from studio.bring import summary
from studio.errors import Refused, StudioError
from studio.traces import columns, dataset, share

from studio import forms, hub, hub_words, licences, projects
from studio.projects import load_project

TEXT, WHOLE = {"dtype": "string", "_type": "Value"}, {"dtype": "int64", "_type": "Value"}
SHA = "0123456789abcdef"
LABELS = [f"reason_{number}" for number in range(27)]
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


def _said(number: int) -> str:
    """Two of these are never near copies of each other."""
    picked = [WORDS[(number // len(WORDS) ** place) % len(WORDS)] for place in range(3)]
    return f"{picked[0]} {number} {picked[1]} {number * 7919} {picked[2]} {number * 104729}"


def _sums(first: int, count: int, answer=lambda total: f"So the total is that.\u2028Then:\n#### {total}"):
    return [{"question": f"Add {_said(first + n)}", "answer": answer(first + n)} for n in range(count)]


class Reply(io.BytesIO):
    status = 206


class Hugging:
    """Holds made-up datasets and answers as the two public addresses do."""

    def __init__(self) -> None:
        self.entries, self.held, self.features, self.asked, self.cut = {}, {}, {}, [], {}

    def add(self, name: str, parts: dict, features: dict, tags=("license:mit",), **more) -> None:
        self.entries[name] = {"id": name, "downloads": 10, "sha": SHA, "tags": list(tags), **more}
        self.features[name] = features
        for split, rows in parts.items():
            held = io.BytesIO()
            pyarrow.parquet.write_table(pyarrow.Table.from_pylist(rows), held)
            self.held[(name, split)] = (rows, held.getvalue())

    def _parts(self, name: str) -> list:
        return [(split, *held) for (owner, split), held in self.held.items() if owner == name]

    def json(self, address: str, **asked):
        self.asked.append((address, asked))
        if address == f"{hub.SITE}/api/datasets":
            words, tag = asked.get("search", "").casefold().split(), asked.get("filter", "")
            return [
                entry
                for name, entry in self.entries.items()
                if all(word in name.casefold() for word in words) and (not tag or tag in entry["tags"])
            ]
        name = asked.get("dataset") or address.removeprefix(f"{hub.SITE}/api/datasets/")
        if name not in self.entries or (asked.get("dataset") and not self._parts(name)):
            raise hub._Absent("Hugging Face answered 404")
        if address.endswith("/statistics"):
            raise hub._Absent("Hugging Face answered 404")
        if address.endswith("/size"):
            told = [{"config": "main", "split": s, "num_rows": len(rows)} for s, rows, _ in self._parts(name)]
            return {"size": {"splits": told}}
        if address.endswith("/first-rows"):
            told = [{"name": n, "type": kind} for n, kind in self.features[name].items()]
            rows = next((rows for split, rows, _ in self._parts(name) if split == asked["split"]), [])
            return {
                "features": told,
                "rows": [{"row": row, "truncated_cells": self.cut.get(name, [])} for row in rows[:100]],
            }
        if address.endswith("/parquet"):
            base = f"{hub.SITE}/datasets/{name}"
            files = [{"split": s, "size": len(b), "url": f"{base}/{s}"} for s, _, b in self._parts(name)]
            return {"parquet_files": files}
        return self.entries[name]

    def open(self, address: str, headers: dict):
        name, split = address.removeprefix(f"{hub.SITE}/datasets/").rsplit("/", 1)
        first, last = headers["range"].removeprefix("bytes=").split("-")
        return Reply(self.held[(name, split)][1][int(first) : int(last) + 1])


@pytest.fixture
def hugging(monkeypatch):
    made = Hugging()
    monkeypatch.setattr(hub, "_json", made.json)
    monkeypatch.setattr(hub, "_open", made.open)
    for held in (hub.sample, hub._whole, summary._source, summary._about):
        held.cache_clear()
    yield made
    for held in (hub.sample, hub._whole, summary._source, summary._about):
        held.cache_clear()


@pytest.fixture
def maths(hugging):
    parts = {"train": _sums(1, 600), "test": _sums(5000, 200)}
    hugging.add("made/maths", parts, {"question": TEXT, "answer": TEXT})
    return hugging


def _chosen(name: str) -> dict:
    return columns.guess(hub.columns_of(name, "main", "train"))


def _bring(connection, paths, name: str, rows: int) -> dict:
    asked = {"config": "main", "split": "train", "chosen": _chosen(name), "rows": rows}
    return dataset.bring(connection, paths, dataset=name, **asked)


def test_a_search_hides_what_holds_no_text_and_says_how_many(hugging):
    hugging.add("made/talk", {}, {}, tags=["license:mit", "modality:text"])
    hugging.add("made/talk-sounds", {}, {}, tags=["modality:audio"])
    found = hub.search("talk")
    assert [entry["id"] for entry in found["found"]] == ["made/talk"]
    assert found["hidden"] == 1


@pytest.fixture
def shelves(hugging):
    """Names and tags as they are on Hugging Face. The search there only compares words with names."""
    french = ["license:apache-2.0", "language:fra", "language:deu", "language:eng", "modality:text"]
    hugging.add("mteb/amazon_massive_intent", {}, {}, tags=french, downloads=900)
    hugging.add("mteb/mtop_intent", {}, {}, tags=["language:fr", "language:de"], downloads=500)
    hugging.add("made/Home-Assistant-Requests", {}, {}, tags=["license:mit", "language:fr"], downloads=70)
    hugging.add("made/banking-french", {}, {}, downloads=60)
    hugging.add("made/customer-support-tickets", {}, {}, downloads=50)
    hugging.add("made/voice-assistant-speech", {}, {}, tags=["modality:audio"], downloads=9000)
    return hugging


@pytest.mark.parametrize(
    ("typed", "first", "language"),
    [
        ("intent classification French", "mteb/amazon_massive_intent", "French"),
        ("assistant vocal", "mteb/amazon_massive_intent", ""),
        ("voice assistant requests in French", "mteb/amazon_massive_intent", "French"),
        ("Des demandes bancaires, en français : intention", "mteb/amazon_massive_intent", "French"),
        ("banking français", "made/banking-french", "French"),
        ("support client", "made/customer-support-tickets", ""),
    ],
)
def test_a_newcomer_finds_datasets_with_their_own_words(shelves, typed, first, language):
    told = hub.search(typed)
    names = [entry["id"] for entry in told["found"]]
    assert names[0] == first, names
    assert told["searched"] and told["language"] == language, "the page says what was searched instead"
    assert len(shelves.asked) <= 1 + 2 * hub_words.MOST_SEARCHES


def test_one_dataset_found_does_not_stop_the_search_for_wider_words(hugging):
    hugging.add("made/bank-refund-letters", {}, {}, downloads=1)
    hugging.add("made/refund-policies", {}, {}, downloads=900)
    hugging.add("made/bank-names", {}, {}, downloads=800)
    told = hub.search("bank refund")
    names = [entry["id"] for entry in told["found"]]
    assert names == ["made/bank-refund-letters", "made/refund-policies", "made/bank-names"], "closest first"
    assert told["searched"] == ["bank", "refund"]


def test_a_word_that_says_nothing_of_the_subject_is_never_searched_alone(hugging):
    hugging.add("made/banking77", {}, {}, downloads=5)
    hugging.add("made/trivia-questions", {}, {}, downloads=9000)
    assert [entry["id"] for entry in hub.search("banking questions")["found"]] == ["made/banking77"]


def test_words_that_find_enough_are_searched_as_they_were_typed(hugging):
    for number in range(hub.ENOUGH):
        hugging.add(f"made/voice-assistant-{number}", {}, {}, tags=["modality:text"])
    told = hub.search("voice assistant")
    assert (len(told["found"]), told["searched"], len(hugging.asked)) == (hub.ENOUGH, [], 1)


def test_a_long_sentence_asks_a_bounded_number_of_searches(hugging):
    hub.search(" ".join(f"word{number}" for number in range(200)) + " in French")
    assert len(hugging.asked) <= 1 + 2 * hub_words.MOST_SEARCHES


def test_a_copy_shows_its_card_and_the_licence_that_the_original_is_known_to_have(hugging):
    hugging.add("mteb/amazon_massive_intent", {}, {}, tags=["license:apache-2.0"])
    hugging.add("made/intent", {}, {}, tags=["license:apache-2.0"])
    copy, other = (entry["licence"] for entry in hub.search("intent")["found"])
    assert (copy["name"], copy["original"]) == ("Apache 2.0", "CC BY 4.0") and copy["original_link"]
    assert (other["name"], other["original"]) == ("Apache 2.0", ""), "nothing is guessed about the others"


@pytest.mark.parametrize("address", ["made/maths", "https://huggingface.co/datasets/made/maths/viewer?x=1"])
def test_an_address_finds_its_own_dataset(maths, address):
    found = hub.search(address)
    assert [entry["id"] for entry in found["found"]] == ["made/maths"] and found["by_address"]


@pytest.mark.parametrize("name", ["../../etc/passwd", "a b/c", "http://127.0.0.1:4600/api", "made/maths#x"])
def test_only_a_name_of_a_dataset_is_ever_asked_for(maths, name):
    with pytest.raises(StudioError):
        hub.about(name)
    assert maths.asked == [], "nothing was sent"


@pytest.mark.parametrize(
    ("tag", "name", "care"),
    [
        ("mit", "MIT", False),
        ("apache-2.0", "Apache 2.0", False),
        ("cc-by-nc-4.0", "CC BY-NC 4.0", True),
        ("", "", True),
        ("other", "", True),
    ],
)
def test_a_licence_keeps_its_own_name_and_asks_for_care_when_it_limits(tag, name, care):
    read = licences.read(tag, "https://huggingface.co/datasets/made/maths")
    assert read.care is care and read.link.startswith("https://") and read.line
    assert not name or read.name == name


def test_a_dataset_behind_terms_is_not_opened(hugging, connection, paths):
    hugging.add("made/closed", {"train": _sums(1, 50)}, {"question": TEXT, "answer": TEXT}, gated="manual")
    assert "Accept the terms" in hub.about("made/closed")["problem"]
    with pytest.raises(Refused):
        chosen = columns.guess([columns.described("question", TEXT), columns.described("answer", TEXT)])
        asked = {"dataset": "made/closed", "config": "main", "split": "train", "chosen": chosen, "rows": 40}
        dataset.bring(connection, paths, **asked)


def test_a_dataset_without_a_table_says_why_and_runs_nothing(hugging):
    hugging.add("made/program", {}, {})
    assert "never runs a program" in hub.about("made/program")["problem"]


@pytest.mark.parametrize("told", [[], [{"config": "main", "split": "train", "num_rows": 0}]])
def test_a_dataset_without_a_single_row_says_so_instead_of_opening(hugging, monkeypatch, told):
    hugging.add("made/nothing", {}, {})
    usual = hugging.json

    def empty(address: str, **asked):
        return {"size": {"splits": told}} if address.endswith("/size") else usual(address, **asked)

    monkeypatch.setattr(hub, "_json", empty)
    found = hub.about("made/nothing")
    assert found["parts"] == [] and "no table of rows" in found["problem"]


def test_a_message_column_named_body_is_recognised(hugging):
    rows = [{"body": _said(n), "queue": LABELS[n % 3]} for n in range(400)]
    hugging.add("made/tickets", {"train": rows}, {"body": TEXT, "queue": TEXT})
    assert _chosen("made/tickets")["question"] == "body"


def test_a_test_with_hidden_answers_is_passed_over(hugging, connection, paths):
    hidden = _sums(5000, 200, lambda total: "")
    parts = {"train": _sums(1, 300), "test": hidden, "validation": _sums(9000, 100)}
    hugging.add("made/hidden", parts, {"question": TEXT, "answer": TEXT})
    assert _bring(connection, paths, "made/hidden", 300)["origin"]["test_split"] == "validation"


def test_the_name_of_a_label_is_read_before_its_number_and_the_first_answer_wins():
    kinds = {"text": TEXT, "label": WHOLE, "label_text": TEXT}
    assert columns.guess([columns.described(*entry) for entry in kinds.items()])["answer"] == "label_text"
    support = [columns.described(name, TEXT) for name in ("instruction", "category", "intent", "response")]
    assert columns.guess(support)["answer"] == "category"


def _sorted(count: int, first: int = 0) -> list[dict]:
    return [{"text": _said(first + n), "label": LABELS[n % len(LABELS)]} for n in range(count)]


def test_twenty_seven_labels_become_a_use_case_with_every_label_in_the_test(hugging, client, paths):
    hugging.add(
        "made/reasons",
        {"train": _sorted(1350), "test": _sorted(405, 5000)},
        {"text": TEXT, "label": TEXT},
    )
    asked = {"dataset": "made/reasons", "config": "main", "split": "train", "rows": 4000}
    brought = client.post("/api/datasets/import", json={**asked, "chosen": _chosen("made/reasons")})
    assert brought.status_code == 200, brought.text
    report = brought.json()
    assert report["usual"]["test"] == 300, "short answers can afford the larger test"
    shares = {**report["usual"], "kind": None}
    plan = client.post(f"/api/traces/{report['id']}/plan", json={**shares, "system": ""}).json()
    assert plan["refusal"] == "" and len(plan["kinds"]) == 27
    assert plan["labels_without_a_score"] == 0, "300 messages give each of 27 labels at least five"
    named = {"name": "Reasons", "goal": plan["goal"], "training_prompt": plan["training_prompt"]}
    made = client.post(f"/api/traces/{report['id']}/use-case", json={**shares, **named})
    assert made.json()["added"] == 1350, made.text
    held = load_project(paths.own_projects, made.json()["project"])
    assert held.source["id"] == "made/reasons" and held.source["licence"]["name"] == "MIT"
    assert "same dataset" in held.tests[0].caution, "each score of an imported dataset says its limit"
    assert not held.writable, "Claude doesn't write examples for a dataset"
    shown = {answer for _, answer in held.baseline_examples}
    assert len(shown) == 27, "a prompt that never shows a label loses on it, and flatters the training"


def test_an_import_keeps_its_source_and_learns_nothing_from_the_test(maths, connection, paths):
    origin = _bring(connection, paths, "made/maths", 600)["origin"]
    assert (origin["id"], origin["revision"], origin["test_split"]) == ("made/maths", SHA, "test")
    assert origin["licence"]["name"] == "MIT"


def test_a_sample_over_the_download_limit_stops_with_a_message(maths, connection, paths, monkeypatch):
    monkeypatch.setattr(hub, "HUB_WHOLE_BYTES", 10)
    monkeypatch.setattr(hub, "HUB_SAMPLE_BYTES", 1_000)
    with pytest.raises(Refused, match="too long"):
        _bring(connection, paths, "made/maths", 600)


def test_the_same_draw_comes_back_twice(maths):
    first = hub.sample("made/maths", "main", "train", ("question",), 50, SHA).rows
    hub.sample.cache_clear()
    assert hub.sample("made/maths", "main", "train", ("question",), 50, SHA).rows == first


def test_no_connection_is_said_in_one_sentence(monkeypatch):
    def cut(*_, **__):
        raise urllib.error.URLError("no route")

    monkeypatch.setattr(hub.urllib.request, "urlopen", cut)
    monkeypatch.setattr(hub.time, "sleep", lambda seconds: None)
    with pytest.raises(StudioError, match="can't be reached"):
        hub.search("maths")


@pytest.mark.parametrize(
    ("answer", "agreed", "content"),
    [
        ("Three and four.\n#### 7", 1, 1),
        ("Three and four.\n#### 7.0", 1, 1),
        ("The answer is 7.", 0, 1),
        ("The answer is 7, not 8", 0, 0),
        ("No idea", 0, 0),
        ("#### 8", 0, 0),
    ],
)
def test_a_right_number_and_the_agreed_way_are_two_scores(answer, agreed, content):
    form = forms.load("number", {"marker": "####"})
    scored = form.score([{"answer": answer, "reference": "So.\n#### 7", "finished": True}])["metrics"]
    assert (scored["success"], scored["right_content"]) == (agreed, content)


def test_a_line_sign_inside_an_answer_does_not_cut_a_file_of_examples(tmp_path):
    rows = [{"prompt": "one\u2028two\u0085three", "answer": "x"}, {"prompt": "four", "answer": "y"}]
    held = tmp_path / "rows.jsonl"
    held.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    assert list(projects.read_lines(held)) == rows


def test_the_part_kept_for_tests_is_named_once():
    assert hub.test_splits([{"name": "test", "rows": 0}, {"name": "dev", "rows": 5}], "train") == ["dev"]
    assert share.TEST == "test"
