"""One real name at a time goes to the page, after a click. These tests hold each limit of that exception."""

import json
import sqlite3

import made_up
import pytest
from fastapi.testclient import TestClient
from studio.api import create_app
from studio.errors import Refused, StudioError
from studio.traces import drops, names, naming, shown

ORIGIN = "http://127.0.0.1:4600"
REAL = ("Mulan", "Ottoline", "Brackwater")


@pytest.fixture
def client(paths, trainer):
    app = create_app(paths, trainer, None, with_worker=False)
    with TestClient(app, base_url=ORIGIN, headers={"origin": ORIGIN}) as opened:
        yield opened


@pytest.fixture
def film(client):
    """An import where a film is masked as a person, and where the first masked "Mulan" is."""
    headers = {"content-type": "application/octet-stream"}
    asked = {"name": "a.jsonl", "whole_lines_only": False}
    text = made_up.lines(made_up.with_a_film()).encode()
    return client.post("/api/traces/files", params=asked, content=text, headers=headers).json()


def masked_text(paths, film) -> str:
    return (paths.traces / film["id"] / drops.MASKED).read_text(encoding="utf-8")


def talk(client, film, conversation="c0") -> list[dict]:
    path = f"/api/traces/{film['id']}/conversation"
    return client.get(path, params={"id": conversation}).json()["messages"]


def places(client, film, conversation="c0") -> list[dict]:
    return [
        {"conversation": conversation, "message": at, "piece": place}
        for at, message in enumerate(talk(client, film, conversation))
        for place, piece in enumerate(message["pieces"])
        if piece.get("kind") == "name"
    ]


def reveal(client, film, place):
    return client.post(f"/api/traces/{film['id']}/reveal", json=place)


def the_film(client, film) -> dict:
    return next(
        found
        for place in places(client, film)
        if (found := reveal(client, film, place).json())["name"] == "Mulan"
    )


def test_one_real_name_is_given_and_every_other_detail_stays_masked(client, film):
    found = the_film(client, film)
    counts = {name: found[name] for name in ("conversations", "free", "said", "longer")}
    assert counts == {"conversations": 7, "free": 5, "said": 1, "longer": 1}
    for pieces in found["excerpts"]:
        said = "".join(piece["text"] for piece in pieces)
        assert "Ottoline" not in said and "Brackwater" not in said and "example.org" not in said
        assert [piece["text"] for piece in pieces if piece.get("real")].count("Mulan") >= 1
    assert "Woodhouse" not in json.dumps(found), "the longer name is another real name"


def test_a_list_a_word_or_a_place_that_hides_no_name_is_refused(client, film):
    place = places(client, film)[0]
    plain = next(
        {"conversation": "c0", "message": at, "piece": spot}
        for at, message in enumerate(talk(client, film))
        for spot, piece in enumerate(message["pieces"])
        if piece.get("kind") == "email"
    )
    refused = [[place, place], {"word": "Mulan"}, {**place, "word": "Mulan"}, {**place, "piece": [0, 1]}]
    refused += [{**place, "message": True}, {**place, "piece": -1}]
    assert [reveal(client, film, asked).status_code for asked in refused] == [422] * len(refused)
    for asked in (plain, {**place, "piece": 999}, {**place, "message": 999}, {**place, "conversation": "x"}):
        answered = reveal(client, film, asked)
        assert answered.status_code == 400 and not any(name in answered.text for name in REAL)


def test_nothing_else_the_page_asks_for_holds_a_real_name(client, film):
    def pages():
        own = f"/api/traces/{film['id']}"
        listed = client.get(f"{own}/conversations", params={"group": "usable", "after": 0})
        assert listed.status_code == 200
        return [
            client.get(own).text,
            listed.text,
            json.dumps(talk(client, film)),
            client.get("/api/traces").text,
        ]

    for text in pages():
        assert not any(name in text for name in REAL)
    the_film(client, film)
    for text in pages():
        assert not any(name in text for name in REAL)


def test_only_this_page_on_this_mac_can_ask(client, film):
    path, place = f"/api/traces/{film['id']}/reveal", places(client, film)[0]
    right = client.post(path, json=place)
    assert right.status_code == 200 and right.headers["cache-control"] == "no-store"
    assert not [name for name in right.headers if name.startswith("access-control")]
    for headers in ({"origin": "http://elsewhere.example"}, {"origin": ""}, {"host": "192.168.1.20:4600"}):
        assert client.post(path, json=place, headers=headers).status_code == 403
    assert client.get(path, params=place).status_code in (404, 405)


def test_a_revealed_name_is_written_nowhere(client, film, paths, capfd, caplog, monkeypatch):
    the_film(client, film)
    reveal(client, film, {**places(client, film)[0], "piece": 999})
    monkeypatch.setattr(shown, "_excerpt", lambda place: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        the_film(client, film)
    said = capfd.readouterr()
    assert not any(name in text for name in REAL for text in (said.out, said.err, caplog.text))
    with sqlite3.connect(paths.database) as held:
        assert not any(name in "\n".join(held.iterdump()) for name in REAL)
    real = paths.traces / film["id"] / drops.REAL
    files = [path for path in paths.home.rglob("*") if path.is_file() and path != real]
    assert files and not any(name.encode() in path.read_bytes() for name in REAL for path in files)


def test_a_word_that_is_nobodys_name_shows_except_where_someone_is_called_so(client, film, paths):
    before = masked_text(paths, film)
    changed = client.post(f"/api/traces/{film['id']}/shown", json={"word": "Mulan"}).json()
    after = masked_text(paths, film)
    kept = [json.loads(line) for line in after.splitlines()]
    assert "for Mulan tonight" in after and "Ottoline" not in after
    assert "Mulan" not in json.dumps([kept[5], kept[6]]), "someone is called so in these two"
    assert "mulan@example.org" not in after, "an email that holds the word stays masked"
    assert changed["shown"] == ["Mulan"]
    assert client.post(f"/api/traces/{film['id']}/shown", json={"word": "mulan"}).status_code == 409
    client.request("DELETE", f"/api/traces/{film['id']}/shown", json={"word": "MULAN"})
    assert masked_text(paths, film) == before, "the same invented names come back"


def test_a_word_someone_is_always_called_never_shows(client, film, paths):
    before = masked_text(paths, film)
    said = client.post(f"/api/traces/{film['id']}/shown", json={"word": "Ottoline Brackwater"})
    assert said.status_code == 409 and "Ottoline" not in said.text
    for word in ("nowhere", "seats", "m"):
        assert client.post(f"/api/traces/{film['id']}/shown", json={"word": word}).status_code == 400
    assert client.post(f"/api/traces/{film['id']}/shown", json={"words": ["Mulan"]}).status_code == 422
    assert masked_text(paths, film) == before


def test_a_word_masked_by_hand_wins_over_a_word_shown_again(client, film, connection, paths):
    shown.change(connection, paths, film["id"], "Mulan", show=True)
    drops.hide(connection, paths, film["id"], "Mulan")
    assert "Mulan" not in masked_text(paths, film)


def test_a_use_case_already_made_keeps_its_masks(client, film, connection, paths):
    place = places(client, film)[0]
    connection.execute("UPDATE traces SET project = 'made' WHERE id = ?", (film["id"],))
    with pytest.raises(Refused, match="already made a use case"):
        shown.change(connection, paths, film["id"], "Mulan", show=True)
    with pytest.raises(Refused, match="already made a use case"):
        shown.reveal(connection, paths, film["id"], **place)


def test_names_that_come_back_are_places_and_never_names(client, film):
    back = client.get(f"/api/traces/{film['id']}").json()["names_that_come_back"]
    assert back["least"] == 5 and back["times"] <= back["of"]
    first = {key: back["places"][0][key] for key in ("conversation", "message", "piece")}
    assert reveal(client, film, first).json()["name"] == "Mulan"
    client.post(f"/api/traces/{film['id']}/shown", json={"word": "Mulan"})
    after = client.get(f"/api/traces/{film['id']}").json()["names_that_come_back"]
    assert back["places"][0]["name"] not in {one["name"] for one in after["places"]}


def test_an_import_read_before_names_were_told_apart_says_so():
    old = {"id": "a", "messages": [{"pieces": [{"text": "Alix", "kind": "name"}]}]}
    assert drops.names_that_come_back([old], set()) is None


def test_a_longer_name_keeps_its_parts_masked():
    texts = ["My name is Emma Woodhouse.", "Emma called."]
    assert "Emma" in names.people(texts, frozenset({"emma"}))
    with_both = names.people(texts, frozenset({"emma", "emma woodhouse"}))
    assert "Emma Woodhouse" in with_both and "Emma" in with_both, "someone says it is their name"


@pytest.mark.parametrize(
    ("file", "tools", "name"),
    [
        (
            "tickettalk-400.jsonl",
            ["find_movies", "book_tickets", "checkTickets", "resolve_movie", "find_theaters"],
            "Movies and tickets",
        ),
        ("shop-chats.jsonl", ["find_order", "check_stock"], "Shop"),
        ("export_2026.jsonl", [], ""),
        ("support.json", [], "Support"),
    ],
)
def test_the_first_name_comes_from_what_the_file_holds(file, tools, name):
    assert naming.suggested({}, file, tools)["name"] == name


def test_the_name_is_kept_and_a_refused_one_leaves_the_last_good_one(client, film):
    path = f"/api/traces/{film['id']}"
    assert client.post(f"{path}/name", json={"name": " Cinema  desk "}).json() == {"name": "Cinema desk"}
    taken = client.post(f"{path}/name", json={"name": "Emoji"})
    assert taken.status_code == 409 and "already a use case" in taken.text
    assert client.get(path).json()["name"] == "Cinema desk"


def test_an_unknown_import_has_no_name_to_give(connection, paths):
    with pytest.raises(StudioError, match="no longer here"):
        shown.reveal(connection, paths, "none", conversation="a", message=0, piece=0)
