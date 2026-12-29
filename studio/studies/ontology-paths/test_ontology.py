"""The made-up graphs: their questions, the walk along a path with its proof, and the score."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from ontology import questions, score, walker, worlds

SMALL = """== school
Book: Novel(Long novel, Short novel), Atlas/atlases
Teacher: Junior teacher(Reading teacher, Maths teacher), Head teacher
Room: Quiet room(Study, Library/libraries), Hall
Club: Evening club(Chess club, Film club), Sports club
chosen_by | Book | Teacher | the {K} who picked {x} | the {K} picked by {x}
hated_by | Book | Teacher | the {K} who can't stand {x} | the {K} that annoy {x}
written_by | Book | Teacher | the {K} who are the authors of {x} | the {K} that came from the pen of {x}
kept_in | Book | Room | the {K} where one finds {x} | the {K} on the shelves of {x}
lost_in | Book | Room | the {K} where nobody can find {x} | the {K} that disappeared in {x}
banned_from | Book | Room | the {K} that don't allow {x} | the {K} not allowed in {x}
leads | Teacher | Club | the {K} run by {x} | the {K} who run {x}
left | Teacher | Club | the {K} abandoned by {x} | the {K} who abandoned {x}
joined | Teacher | Club | the {K} that welcomed {x} | the {K} who are new in {x}
used_by | Room | Club | the {K} that meet in {x} | the {K} where one meets {x}
painted_by | Room | Club | the {K} that gave its colours to {x} | the {K} with the colours of {x}
closed_by | Room | Club | the {K} that locked {x} | the {K} locked by {x}
"""
KINDS = (*questions.IN_THE_GRAPH, *questions.NOT_IN_THE_GRAPH)


@pytest.fixture(scope="module")
def school(tmp_path_factory) -> worlds.World:
    file: Path = tmp_path_factory.mktemp("worlds") / "worlds.txt"
    file.write_text(SMALL, encoding="utf-8")
    return worlds.read(file)["school"]


@pytest.fixture
def graph(school) -> worlds.Graph:
    """Three books, two teachers, two rooms and one club, linked by hand."""
    made = worlds.Graph(school, random.Random(0))
    made.edges.clear()
    made.near.clear()
    made.sort = {
        "Ada": "Reading teacher", "Bo": "Head teacher", "One": "Long novel", "Two": "Atlas",
        "Three": "Short novel", "Hall": "Hall", "Den": "Study", "Chess": "Chess club",
    }  # fmt: skip
    kinds = ("Teacher", "Teacher", "Book", "Book", "Book", "Room", "Room", "Club")
    made.kind = dict(zip(made.sort, kinds, strict=True))
    for link in (
        ("One", "chosen_by", "Ada"), ("Two", "chosen_by", "Ada"), ("Three", "chosen_by", "Bo"),
        ("One", "kept_in", "Den"), ("Two", "kept_in", "Hall"), ("Three", "kept_in", "Den"),
        ("Two", "lost_in", "Den"),
    ):  # fmt: skip
        made.add(*link)
    return made


def path(graph, start: str, text: str) -> walker.Path | None:
    return walker.read(graph.world, graph.kind[start], text)


def test_a_path_gives_its_answers_and_the_links_that_prove_them(graph):
    way = path(graph, "Ada", "chosen_by <- book\nkept_in -> room\nend: only quiet rooms")
    found = walker.run(graph, {"Ada": way})
    assert found.answers == ["Den"]
    assert found.proof == [("One", "chosen_by", "Ada"), ("One", "kept_in", "Den")]


def test_two_named_things_keep_what_both_reach(graph):
    paths = {
        "Ada": path(graph, "Ada", "chosen_by <- book\nend: all"),
        "Den": path(graph, "Den", "kept_in <- book\nend: all"),
    }
    found = walker.run(graph, paths)
    assert found.answers == ["One"]
    assert found.proof == [("One", "chosen_by", "Ada"), ("One", "kept_in", "Den")]


@pytest.mark.parametrize(
    ("start", "text", "reason"),
    [
        ("Ada", "end: missing", "no relation means what is asked about Ada"),
        ("Bo", "leads -> club\nend: all", "the path leads to nothing"),
    ],
)
def test_a_no_says_why(graph, start, text, reason):
    found = walker.run(graph, {start: path(graph, start, text)})
    assert (found.answers, found.proof, found.why_not) == ([], [], reason)


def test_a_name_that_is_not_there_and_a_relation_that_is_gone_are_told_apart(graph):
    way = path(graph, "Ada", "chosen_by <- book\nend: all")
    assert walker.run(graph, {"Zed": way}).why_not == "nothing is called Zed"
    graph.drop("chosen_by")
    assert walker.run(graph, {"Ada": way}).why_not == "this graph has no relation chosen_by"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "end: all",
        "eaten_by <- book\nend: all",
        "kept_in -> room\nend: all",
        "chosen_by <- room\nend: all",
        "chosen_by <- book\nend: only quiet rooms",
        "chosen_by <- book\nend: missing",
        "chosen_by <- book\n" + "chosen_by -> teacher\nchosen_by <- book\n" * 2 + "end: all",
    ],
)
def test_what_is_not_a_path_of_this_world_is_refused(graph, text):
    with pytest.raises(walker.BadPath):
        path(graph, "Ada", text)


def test_the_same_seed_gives_the_same_questions_and_graphs(school):
    counts = {"2 hops": 2, "cut edge": 2}
    first, second = (list(questions.draw({"school": school}, counts, 7)) for _ in range(2))
    assert [(q, g.edges) for _, g, q in first] == [(q, g.edges) for _, g, q in second]


@pytest.mark.parametrize("kind", KINDS)
def test_the_path_meant_wins_and_a_rival_relation_loses(school, kind):
    for _, graph, question in questions.draw({"school": school}, {kind: 3}, 11):
        meant = score.meant(question)
        assert score.won(graph, question, meant)
        for start, way in meant.items():
            if start in graph.kind:
                assert walker.read(school, graph.kind[start], walker.write(school, way)) == way
        assert bool(question.right) == (kind in questions.IN_THE_GRAPH)
        if question.right:
            start, way = next(iter(meant.items()))
            for rival in school.rivals(way.steps[0]):
                if rival != way.steps[0]:
                    wrong = walker.Path((rival, *way.steps[1:]), way.group)
                    assert not score.won(graph, question, {**meant, start: wrong})


def test_a_thing_left_without_a_path_loses(school):
    [(_, graph, question)] = questions.draw({"school": school}, {"two conditions": 1}, 3)
    first = question.named[0]
    assert not score.won(graph, question, {first: score.meant(question)[first]})


def test_a_graph_with_no_free_name_left_stops(school, monkeypatch):
    monkeypatch.setattr(worlds, "SYLLABLES", ["ba"])
    with pytest.raises(AssertionError, match="no free name"):
        worlds.Graph(school, random.Random(0))


def test_the_ranges():
    assert [round(x, 3) for x in score.share(53, 60)] == [0.883, 0.778, 0.942]
    assert [round(x, 3) for x in score.gap([True, True, False], [True, True, False])] == [0.0, -0.392, 0.392]
