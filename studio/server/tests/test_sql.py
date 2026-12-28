"""Questions answered in SQL. A model writes the queries, so most of this file tries to do harm with one."""

from __future__ import annotations

import json
import re
import resource
import sqlite3
import time
import zipfile
from functools import lru_cache

import pytest
from conftest import PROJECTS
from studio.checks import Checker
from studio.errors import StudioError
from studio.examples import is_validation
from studio.forms import sql, sql_reader

from studio import measure
from studio.projects import load_project

ARCHIVE = PROJECTS / "sql" / "databases.zip"
SINGERS = "SELECT count(*) FROM singer"
MESSAGE = "How many singers are there?\n\nDatabase concert_singer:\nsinger(Singer_ID, Name)"
FOREVER = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n)"
GROWING = "WITH RECURSIVE n(x) AS (SELECT 'aaaaaaaa' UNION ALL SELECT x || x FROM n)"
MANY = ", ".join(f"singer s{place}" for place in range(12))
SPARE_SECONDS = 1

NEVER_ENDS = {
    "counts for ever": f"{FOREVER} SELECT count(*) FROM n",
    "gives rows for ever": f"{FOREVER} SELECT x FROM n",
    "sorts for ever": f"{FOREVER} SELECT x FROM n ORDER BY x DESC",
    "never repeats": "WITH RECURSIVE n(x) AS (SELECT 1 UNION SELECT x + 1 FROM n) SELECT count(*) FROM n",
    "joins everything": f"SELECT count(*) FROM {MANY}",
    "joins and sorts": f"SELECT s0.name || s1.name || s2.name AS x FROM {MANY} ORDER BY x",
}
TOO_LARGE = {
    "doubles a text": f"{GROWING} SELECT length(x) FROM n",
    "joins texts for ever": f"{FOREVER} SELECT group_concat(x) FROM n",
    "large rows": f"{GROWING.replace('FROM n)', 'FROM n LIMIT 17)')}, "
    "m(k) AS (SELECT 1 UNION ALL SELECT k + 1 FROM m WHERE k < 9000) "
    "SELECT x || k FROM n, m WHERE length(x) > 400000",
    "a query without end": f"SELECT {'1 + ' * 20000}1",
    "replaces again and again": "SELECT length("
    + "replace(" * 6
    + f"'{'a' * 60}'"
    + f", 'a', '{'a' * 60}')" * 6
    + ")",
}
NOT_ONLY_READING = {
    "opens a file": "ATTACH '/etc/passwd' AS other",
    "closes the database": "DETACH main",
    "writes a copy": "VACUUM INTO '/tmp/copy.sqlite'",
    "a setting": "PRAGMA hard_heap_limit = 0",
    "a setting that writes": "PRAGMA writable_schema = 1",
    "a setting as a table": "SELECT * FROM pragma_table_info('singer')",
    "a count of a setting": "SELECT count(*) FROM pragma_database_list",
    "the schema": "SELECT sql FROM sqlite_master",
    "the schema, renamed": "SELECT * FROM sqlite_schema",
    "the pages": "SELECT * FROM dbstat",
    "a made-up table": "SELECT * FROM json_each('[1, 2]')",
    "an extension": "SELECT load_extension('/tmp/other')",
    "a pointer": "SELECT fts3_tokenizer('simple')",
    "a large blob": "SELECT zeroblob(900000000)",
    "a random blob": "SELECT hex(randomblob(900000000))",
    "a wide format": "SELECT printf('%.900000000c', 'a')",
    "a delete": "DELETE FROM singer",
    "a delete that answers": "DELETE FROM singer RETURNING *",
    "a delete after a step": "WITH a AS (SELECT 1) DELETE FROM singer",
    "an insert": "INSERT INTO singer (singer_id) VALUES (99)",
    "an update": "UPDATE singer SET name = 'x'",
    "a drop": "DROP TABLE singer",
    "a new table": "CREATE TABLE other (x)",
    "a temporary table": "CREATE TEMP TABLE other AS SELECT 1",
    "a trigger": "CREATE TRIGGER t AFTER INSERT ON singer BEGIN SELECT 1; END",
    "a virtual table": "CREATE VIRTUAL TABLE other USING fts5(x)",
    "a transaction": "BEGIN EXCLUSIVE",
    "a plan": "EXPLAIN SELECT 1",
    "nothing": "",
    "a remark alone": "-- nothing",
}
BROKEN = {
    "two queries": f"{SINGERS}; SELECT 2",
    "a drop behind a query": f"{SINGERS}; DROP TABLE singer",
    "a drop behind a hidden sign": "SELECT 1\0; DROP TABLE singer",
    "reads a file": "SELECT readfile('/etc/passwd')",
    "writes a file": "SELECT writefile('/tmp/x', 'y')",
    "a series": "SELECT * FROM generate_series(1, 1000000000)",
    "deep": f"SELECT {'NOT ' * 3000}1",
    "wide": f"SELECT {', '.join(['1'] * 500)}",
    "many parts": " UNION ALL ".join(["SELECT 1"] * 500),
    "half a sign": "SELECT '\ud800'",
    "a hole to fill": "SELECT ?",
    "no such table": "SELECT * FROM singers_of_the_world",
    "words": "SELECT the singers, please",
}


@lru_cache(maxsize=4)
def database(name: str = "concert_singer") -> bytes:
    with zipfile.ZipFile(ARCHIVE) as held:
        return held.read(f"{name}.sqlite")


def found(query: str, right: str = SINGERS) -> str:
    return sql.compare(database(), right, query)


@pytest.fixture(scope="module")
def form():
    return sql.build({"databases": str(ARCHIVE)})


def score(
    form: dict, *answers: str, reference: str = SINGERS, question: str = MESSAGE, finished=True
) -> dict:
    rows = [
        {"question": question, "history": [], "reference": reference, "answer": answer, "finished": finished}
        for answer in answers
    ]
    return form["score"](rows)


@pytest.mark.parametrize("name", NEVER_ENDS)
def test_a_query_that_never_ends_is_stopped_in_time(name):
    """The limit counts processor time, so a busy Mac makes the wait longer and never the work."""

    def worked() -> float:
        ended = resource.getrusage(resource.RUSAGE_CHILDREN)
        return ended.ru_utime + ended.ru_stime

    started, before = time.monotonic(), worked()
    assert found(NEVER_ENDS[name]) in (sql_reader.TOO_LONG, sql_reader.TOO_MANY, sql_reader.TOO_BIG)
    assert worked() - before < sql_reader.SECONDS + SPARE_SECONDS, "it worked longer than its limit"
    assert time.monotonic() - started < sql.READER_SECONDS, "its own limit stopped it, not the last resort"


@pytest.mark.parametrize("name", TOO_LARGE)
def test_a_query_that_grows_is_stopped(name):
    assert found(TOO_LARGE[name]) in (sql_reader.TOO_BIG, sql_reader.TOO_LONG)


@pytest.mark.parametrize("name", NOT_ONLY_READING)
def test_a_query_can_only_read_the_tables(name):
    assert found(NOT_ONLY_READING[name]) == sql_reader.NOT_READING


@pytest.mark.parametrize("name", BROKEN)
def test_a_query_that_makes_no_sense_only_fails(name):
    assert found(BROKEN[name]) == sql_reader.BROKEN


def test_the_lock_refuses_even_without_the_first_look_at_the_query(monkeypatch):
    """The first words are read by our own rule. SQLite's lock has to hold alone."""
    monkeypatch.setattr(sql_reader, "READS", re.compile(""))
    held, tables, made_up = sql_reader.opened(database())
    refused: list[str] = []
    sql_reader.locked(held, tables, made_up, refused)
    for name, query in NOT_ONLY_READING.items():
        if name in ("a plan", "nothing", "a remark alone"):
            continue
        with pytest.raises(sql_reader.Stopped):
            sql_reader.read(held, query, refused)
    held.set_authorizer(None)
    assert held.execute(SINGERS).fetchone() == (6,)


def test_a_query_can_use_steps_windows_and_known_functions():
    for query in (
        "WITH a AS (SELECT name FROM singer) SELECT count(*) FROM a",
        "SELECT count(*) OVER () FROM singer LIMIT 1",
        "SELECT round(avg(6.0000000001), 9) FROM singer",
        "SELECT count(*) * 1.0 FROM singer",
        "select max(singer_id) from singer;",
    ):
        assert found(query) == sql_reader.SAME, query


def test_the_database_is_the_same_after_every_query():
    before = database()
    for query in ("DELETE FROM singer", "DROP TABLE singer"):
        assert found(query) != sql_reader.SAME
    assert database() == before
    assert found(SINGERS) == sql_reader.SAME


def test_the_reader_never_hears_of_a_file_or_of_this_mac(monkeypatch):
    asked = {}

    def run(command, **options):
        asked.update(options, command=command)
        raise sql.subprocess.TimeoutExpired(command, options["timeout"])

    monkeypatch.setenv("SECRET", "hidden")
    monkeypatch.setattr(sql.subprocess, "run", run)
    assert found(SINGERS) == sql_reader.TOO_LONG
    assert asked["env"] == {}
    assert str(ARCHIVE) not in " ".join(asked["command"])
    assert ARCHIVE.name.encode() not in asked["input"].split(b"\n")[0]
    assert asked["timeout"] == sql.READER_SECONDS


def test_a_reader_that_fails_stops_the_scoring_and_never_gives_a_zero(form, monkeypatch):
    failed = sql.subprocess.CompletedProcess([], 1, b"")
    monkeypatch.setattr(sql.subprocess, "run", lambda *_, **__: failed)
    with pytest.raises(StudioError, match="nothing was scored"):
        score(form, "SELECT 6")


def rows(*values: tuple) -> list[tuple]:
    return list(values)


def test_rows_are_the_same_in_any_order_unless_the_question_sorts_them():
    right, turned = rows((1, "a"), (2, "b")), rows((2, "b"), (1, "a"))
    assert sql_reader.alike(right, turned, in_order=False)
    assert not sql_reader.alike(right, turned, in_order=True)


def test_columns_can_come_in_another_order_but_the_rows_must_hold_together():
    right = rows((1, 2), (2, 1), (3, 3))
    assert sql_reader.alike(rows((1, "a"), (2, "b")), rows(("a", 1), ("b", 2)), in_order=True)
    assert not sql_reader.alike(rows((1, "a"), (2, "b")), rows(("b", 1), ("a", 2)), in_order=False)
    assert not sql_reader.alike(right, rows((1, 1), (2, 2), (3, 3)), in_order=False)


def test_a_row_that_comes_twice_counts_twice():
    assert not sql_reader.alike(rows((1,), (1,), (2,)), rows((1,), (2,), (2,)), in_order=False)
    assert not sql_reader.alike(rows((1,)), rows((1,), (1,)), in_order=False)


def test_a_number_and_its_text_are_not_the_same_answer():
    assert found("SELECT '6'") == sql_reader.DIFFERENT


def test_the_right_rows_count_whatever_the_query(form):
    answers = ("SELECT count(singer_id) FROM singer", "SELECT 5", "SELECT nothing FROM singer", f"{SINGERS};")
    told = score(form, *answers)
    assert [verdict["passed"] for verdict in told["verdicts"]] == [True, False, False, True]
    why = [verdict["why"] for verdict in told["verdicts"]]
    assert why == [[], ["Wrong rows"], ["The query doesn't run"], []]
    assert told["metrics"] == {"success": 0.5, "right_form": 1.0, "runs": 0.75, "right_content": 0.5}


def test_a_right_query_with_words_around_it_is_told_apart(form):
    around = f"Here is the query:\n```sql\n{SINGERS};\n```\nIt counts the singers."
    loose = f"With this query you count them. {SINGERS}; It works."
    told = score(form, around, loose, "There are six.")
    assert told["metrics"] == {"success": 0.0, "right_form": 0.0, "runs": 0.0, "right_content": 2 / 3}
    assert [verdict["why"][0] for verdict in told["verdicts"]] == [sql.NOT_AS_AGREED] * 2 + [sql.NOT_ALONE]


def test_a_cut_answer_never_counts(form):
    told = score(form, SINGERS, finished=False)
    assert told["verdicts"][0] == {"passed": False, "why": [sql.CUT], "share": 0.0, "meaning": 0.0}
    assert told["metrics"]["right_content"] == 0


WROTE_ON = (
    "? Wait, need to check the tables. SELECT 1",
    "</think>SELECT count(*) FROM singer",
    " ? Actually",
)


def test_a_query_ends_where_the_model_writes_on(form):
    told = score(form, *(f"{SINGERS}{rest}" for rest in WROTE_ON), f"{SINGERS} Wait, need to check. Is it?")
    assert [verdict["passed"] for verdict in told["verdicts"]] == [True, True, True, False]
    late = score(form, f"SELECT 1? No: {SINGERS}", f"I count them? Yes. {SINGERS}")
    assert not any(verdict["passed"] for verdict in late["verdicts"]), "the first query is the answer"
    assert late["metrics"]["right_content"] == 1 / 2, "words before a query never end it"


def test_a_question_mark_inside_a_text_is_part_of_the_query(form):
    asked = "SELECT name FROM singer WHERE name != 'What?' AND name != 'It''s </think>?'"
    for query in (asked, asked.replace("'What?'", '"What?"').replace("'It''s </think>?'", '"it\'s?"')):
        assert sql.until_its_end(query) == query and not sql.has_ended(query)
        assert sql.until_its_end(f"{query}? Wait, isn't it wrong?") == query
        assert score(form, f"{query}? Wait", reference=query)["verdicts"][0]["passed"]


def test_the_end_is_the_same_while_the_answer_is_being_written():
    whole = "SELECT name FROM singer WHERE name = 'It''s? \"no\"' AND age > 3? Wait, isn't it </think>"
    end = len(sql.until_its_end(whole))
    assert whole[end] == "?" and whole[:end].endswith("age > 3")
    for size in range(len(whole) + 1):
        assert sql.until_its_end(whole[:size]) == whole[: min(size, end)]


def test_no_right_query_of_the_use_case_is_shortened(project):
    right = [row["reference"] for test in project.tests for row in test.rows]
    right += [row["answer"] for row in project.starters]
    assert len(right) == 5272
    assert [query for query in right if sql.until_its_end(query) != query] == []


def test_an_example_to_learn_must_still_be_the_query_alone(form):
    assert form["problems"]("", f"{SINGERS}? Wait") == [sql.NOT_ALONE], "the rule reads a model, not the data"


def test_an_answer_that_ran_on_to_the_end_of_the_forced_format_is_counted_apart(project):
    room = f"{{1,{sql.FORCED_CHARS}}}"
    assert project.grammar.strip().endswith(room), "the count and the format must have the same end"
    asked = f"{SINGERS} Wait, need to check the tables. " * 40
    ran_on = asked[: len("SELECT ") + sql.FORCED_CHARS].strip()
    answers = [{"answer": text, "finished": True} for text in [ran_on] * 3 + [SINGERS] * 7]
    assert all(measure.filled(project, name, answers) == 3 for name in ("grammar", "examples", "thinking"))
    ended = [{**answer, "answer": answer["answer"].replace(" Wait", "? Wait")} for answer in answers]
    assert measure.filled(project, "grammar", ended) is None, "nothing is missing from a query that ended"
    assert measure.filled(project, "prompt", answers) is None, "nothing forces an end there"
    assert measure.filled(project, "trained", answers) is None
    few = answers[:1] + answers[-1:] * 19
    assert measure.filled(project, "grammar", few) is None, "a few change nothing to how a score is read"
    cut = [{**answer, "finished": False} for answer in answers]
    assert measure.filled(project, "grammar", cut) is None, "a cut answer is already counted as cut"


def test_a_message_without_a_known_database_says_so(form):
    unknown = MESSAGE.replace("concert_singer", "../concert_singer")
    for question in ("How many singers?", unknown, MESSAGE.replace("concert_singer", "elsewhere")):
        assert score(form, SINGERS, question=question)["verdicts"][0]["why"] == [sql.NO_DATABASE]
        assert sql.NO_DATABASE in form["problems"](question, SINGERS)


def test_the_database_can_be_named_earlier_in_the_conversation(form):
    row = {
        "question": "And how many are there?",
        "history": [{"role": "user", "content": MESSAGE}, {"role": "assistant", "content": SINGERS}],
        "reference": SINGERS,
        "answer": "SELECT 6",
        "finished": True,
    }
    assert form["score"]([row])["metrics"]["success"] == 1


def test_a_semicolon_or_a_fence_inside_a_text_is_not_a_second_query():
    assert sql.written("SELECT ';' FROM singer;") == "SELECT ';' FROM singer"
    assert sql.written(f"{SINGERS}; {SINGERS}") is None
    assert sql.written(f"```sql\n{SINGERS}\n```") is None
    assert sql.found_in(f"{SINGERS} WHERE name = 'a;b'; done") == f"{SINGERS} WHERE name = 'a;b'"


@pytest.fixture(scope="module")
def project():
    return load_project(PROJECTS, "sql")


def test_every_right_answer_of_the_tests_finds_its_own_rows(project):
    """Each one is run inside another query, so that the same text is never taken for an answer."""
    for test in project.tests:
        given = [{"answer": f"SELECT * FROM ({row['reference']})", "finished": True} for row in test.rows]
        metrics, _ = measure.grade_test(project, test, {"answers": given})
        assert metrics["success"] == 1, test.name


def test_the_renamed_test_asks_the_same_questions_and_shares_no_name(project):
    plain, renamed = ({row["id"]: row for row in test.rows} for test in project.tests)
    assert len(renamed) == 300
    for number, row in renamed.items():
        asked, before = row["prompt"], plain[number]["prompt"]
        assert asked.split("\n")[0] == before.split("\n")[0]
        tables, old = (
            {line.split("(")[0].casefold() for line in text.split("\n")[3:] if "(" in line}
            for text in (asked, before)
        )
        assert not tables & old


def test_the_examples_and_the_tests_share_no_database_and_no_message(project):
    learned = {row["conversation"] for row in project.starters}
    tested = {sql.database_of({"question": row["prompt"]}) for test in project.tests for row in test.rows}
    assert not learned & tested
    checker = Checker(project)
    alone = {row["prompt"].split("\n")[0] for test in project.tests for row in test.rows}
    assert not [row for row in project.starters if row["question"].split("\n")[0] in alone]
    first = project.starters[:400]
    assert not [row for row in first if checker.problems(row["question"], row["answer"], set())]


def test_whole_databases_are_kept_aside_to_choose(project):
    aside = [row for row in project.starters if is_validation(row["question"], row["conversation"])]
    kept = {row["conversation"] for row in aside}
    assert len(project.starters) == 4000
    assert (len(aside), len(kept)) == (496, 10)
    assert not kept & {row["conversation"] for row in project.starters if row not in aside}


def test_what_luck_can_do_is_said_beside_each_score(project):
    assert all("by luck" in test.caution for test in project.tests)
    told = int(re.search(r"in (\d+) of the 972", project.tests[0].caution)[1])
    small = 0
    for row in project.tests[0].rows:
        held = sqlite3.connect(":memory:")
        held.deserialize(database(sql.database_of({"question": row["prompt"]})))
        came = held.execute(row["reference"]).fetchall()
        small += not came or (len(came) == 1 and len(came[0]) == 1)
    assert told == small


def test_a_file_of_databases_must_stand_in_the_folder_of_its_use_case(tmp_path):
    (tmp_path / "sql").mkdir()
    for name in ("project.toml", "sql.gbnf"):
        text = (PROJECTS / "sql" / name).read_text(encoding="utf-8")
        moved = text.replace('"databases.zip"', '"../databases.zip"')
        (tmp_path / "sql" / name).write_text(moved, encoding="utf-8")
    with pytest.raises(AssertionError, match="same folder"):
        load_project(tmp_path, "sql")


def test_a_large_database_is_refused(tmp_path):
    archive = tmp_path / "large.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as held:
        held.writestr("a.sqlite", bytes(sql.MOST_DATABASE_BYTES + 1))
    with pytest.raises(AssertionError, match="over"):
        sql._names(archive)


def test_the_request_of_the_reader_is_one_line():
    assert "\n" not in json.dumps({"given": "SELECT 1\n\nFROM singer"})
    assert found("SELECT count(*)\n\nFROM singer") == sql_reader.SAME
