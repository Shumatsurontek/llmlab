from __future__ import annotations

import json
from pathlib import Path

import pytest
from studio.bring import summary, trending

from studio import hub


@pytest.fixture
def second_page(monkeypatch):
    """Does the same thing whole, from another page, between the draft of the first one and its last move."""

    def set_up(act) -> None:
        write, again = Path.write_text, [act]

        def and_then(file: Path, *args, **options) -> int:
            written = write(file, *args, **options)
            if again:
                again.pop()()
            return written

        monkeypatch.setattr(Path, "write_text", and_then)

    return set_up


def test_two_pages_can_keep_the_first_reading_of_a_dataset_at_once(paths, second_page):
    file = summary.file_for(paths, "a/dataset")
    second_page(lambda: summary.keep(paths, file, {"page": 2}))
    summary.keep(paths, file, {"page": 1})
    assert json.loads(file.read_text()) == {"page": 1}, "the last one to end is the one that stays"
    assert list(paths.datasets.iterdir()) == [file], "no draft is left"


def test_two_pages_can_ask_for_the_trending_datasets_at_once(paths, monkeypatch, second_page):
    monkeypatch.setattr(hub, "trending", list)
    second_page(lambda: trending.read(paths))
    assert trending.read(paths)["problem"] == trending.EMPTY["problem"]
    assert not trending.held(paths)["old"]
    assert not list(paths.trending.parent.glob("*.part")), "no draft is left"


def test_a_reading_that_another_page_just_removed_is_no_error(paths, monkeypatch):
    monkeypatch.setattr(summary, "MOST_KEPT", 1)
    summary.keep(paths, summary.file_for(paths, 1), {})
    gone = summary.file_for(paths, 2)
    listed = Path.glob
    monkeypatch.setattr(Path, "glob", lambda folder, pattern: [*listed(folder, pattern), gone])
    summary.keep(paths, summary.file_for(paths, 3), {})
    assert len(list(paths.datasets.iterdir())) == 1
