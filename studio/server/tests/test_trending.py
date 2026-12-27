"""The datasets trending on Hugging Face, which is played by a stand-in: no test reaches the network."""

import json

import pytest
from studio.bring import line, trending
from studio.errors import StudioError
from studio.limits import HUB_TRENDING
from test_datasets import LABELS, TEXT, _said, _sums, hugging  # noqa: F401

from studio import hub

IS_TEXT = ("license:mit", "modality:text")


@pytest.fixture
def popular(hugging):  # noqa: F811
    talk = {"question": TEXT, "answer": TEXT}
    odd = [{"left": row["question"], "right": row["answer"]} for row in _sums(1, 600)]
    label = [{"question": f"Sort {_said(n)}", "answer": LABELS[n % 2]} for n in range(600)]
    long = [{"question": f"Write {_said(n)}", "answer": "word " * 30_000} for n in range(40)]
    hugging.add("made/maths", {"train": _sums(1, 600)}, talk, tags=IS_TEXT, trendingScore=9)
    hugging.add("made/closed", {}, {}, tags=IS_TEXT, gated="auto")
    hugging.add("made/pictures", {"train": _sums(1, 600)}, talk, tags=(*IS_TEXT, "modality:image"))
    hugging.add("made/odd", {"train": odd}, {"left": TEXT, "right": TEXT}, tags=IS_TEXT)
    hugging.add("made/labels", {"train": label}, talk, tags=IS_TEXT)
    hugging.add("made/alone", {"train": _sums(1, 600)}, {"text": TEXT}, tags=IS_TEXT)
    hugging.add("made/long", {"train": long}, talk, tags=IS_TEXT)
    hugging.add("made/cut", {"train": _sums(1, 600)}, talk, tags=IS_TEXT)
    hugging.cut["made/cut"] = ["answer"]
    hugging.add("made/nested", {"train": _sums(1, 600)}, {"messages": {"_type": "Json"}}, tags=IS_TEXT)
    hugging.add("made/few", {"train": _sums(1, 20)}, talk, tags=IS_TEXT)
    hugging.add("made/files", {}, {}, tags=IS_TEXT)
    return hugging


def test_each_one_says_what_it_teaches_or_why_it_cannot_be_used_before_the_click(popular, paths):
    told = trending.read(paths)
    said = {entry["id"]: (entry["learns"], entry["why"], entry["rows"]) for entry in told["datasets"]}
    assert said == {
        "made/maths": ("The steps, then a number", "", 600),
        "made/closed": ("", "Asks you to accept its terms", 0),
        "made/odd": ("", "No clear answer column", 600),
        "made/labels": ("One label for each message", "", 600),
        "made/alone": ("", "No answer to learn", 600),
        "made/long": ("", "Its first texts are too long", 40),
        "made/cut": ("", "Its first texts are too long", 600),
        "made/nested": ("", "Can't be read", 600),
        "made/few": ("", "Too few rows for a test", 20),
        "made/files": ("", "Can't be read", 0),
    }
    assert list(said) == [name for name in popular.entries if name in said], "the order of Hugging Face"


def test_the_list_is_one_request_that_says_nothing_about_the_person(popular, paths):
    trending.read(paths)
    address, asked = popular.asked[0]
    assert address == f"{hub.SITE}/api/datasets"
    assert asked == {
        "sort": "trendingScore",
        "direction": -1,
        "limit": 30,
        "filter": "modality:text",
        **hub.ONLY_THE_CARD,
    }
    assert sum(address == f"{hub.SITE}/api/datasets" for address, _ in popular.asked) == 1


def test_the_reads_have_a_limit_and_one_that_has_not_changed_is_not_read_again(hugging, paths):  # noqa: F811
    for number in range(HUB_TRENDING + 4):
        hugging.add(
            f"made/set-{number}", {"train": _sums(1, 600)}, {"question": TEXT, "answer": TEXT}, tags=IS_TEXT
        )
    assert len(trending.read(paths)["datasets"]) == HUB_TRENDING
    assert len(hugging.asked) == 1 + 2 * HUB_TRENDING
    hugging.entries["made/set-3"]["sha"] = "another"
    hugging.asked.clear()
    trending.read(paths)
    assert [asked.get("dataset") for _, asked in hugging.asked] == [None, "made/set-3", "made/set-3"]


@pytest.mark.parametrize("error", [hub.Unreachable("Off"), StudioError("Broken")])
def test_without_an_answer_the_last_list_stays_with_its_date(popular, paths, monkeypatch, error):
    assert trending.held(paths) == {**trending.EMPTY, "old": True}
    first = trending.read(paths)

    def fails(*_, **__):
        raise error

    monkeypatch.setattr(hub, "_json", fails)
    again = trending.read(paths)
    assert (again["datasets"], again["read_at"]) == (first["datasets"], first["read_at"])
    assert again["problem"] == str(error)
    assert trending.held(paths)["problem"] == "", "a failure is told once, and never kept"


def test_a_dataset_that_did_not_answer_is_read_the_next_time(popular, paths, monkeypatch):
    def silent(*_):
        raise hub.Unreachable("Off")

    with monkeypatch.context() as patched:
        patched.setattr(hub, "first_rows", silent)
        said = {entry["id"]: entry["why"] for entry in trending.read(paths)["datasets"]}
    assert (said["made/maths"], said["made/closed"]) == (line.SILENT, line.TERMS)
    assert {entry["id"]: entry["why"] for entry in trending.read(paths)["datasets"]}["made/maths"] == ""


def test_the_whole_reading_has_a_limit_of_time(popular, paths, monkeypatch):
    monkeypatch.setattr(trending, "HUB_TRENDING_SECONDS", 0)
    told = trending.read(paths)["datasets"]
    assert {entry["why"] for entry in told} == {line.SILENT}
    assert len(popular.asked) == 1


def test_an_old_list_is_shown_and_says_that_it_is_old(popular, paths, client):
    trending.read(paths)
    assert client.get("/api/datasets/trending").json()["old"] is False
    kept = json.loads(paths.trending.read_text())
    paths.trending.write_text(json.dumps({**kept, "read_at": "2026-12-01T08:00:00+00:00"}))
    popular.asked.clear()
    told = client.get("/api/datasets/trending").json()
    assert told["old"] is True and len(told["datasets"]) == 10
    assert popular.asked == [], "opening the page asks nothing"
    assert client.post("/api/datasets/trending", json={}).json()["old"] is False
