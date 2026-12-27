"""Makes the examples, the tests and the databases of this use case from Spider, with no model.
The studio never runs this script.

    python make.py FOLDER

FOLDER holds `complete.parquet` and `q-dev.parquet` (the questions), `schema-train.parquet` and
`schema-validation.parquet` (the tables), and `db/*.sqlite`.
"""

import collections
import json
import random
import re
import sqlite3
import sys
import zipfile
from pathlib import Path

import pyarrow.parquet as parquet
from studio.checks import Asked, normalise
from studio.examples import is_validation
from studio.forms import sql, sql_reader
from studio.traces import lengths

HERE = Path(__file__).parent
SEED, EXAMPLES, ASIDE_DATABASES, ASIDE_EACH, RENAMED = 7, 4000, 10, 50, 300
LARGEST_DATABASE = 500_000
MOST_TOKENS, FOR_THE_CHAT = 1024, 90
SHOWN = ("department_management", "farm", "student_assessment")
KINDS = {"one": "One table", "several": "Several tables", "groups": "Groups", "nested": "Query in a query"}
SAME_DAY = (1980, 1, 1, 0, 0, 0)


def kind(query: str) -> str:
    text = query.casefold()
    if text.count("select") > 1:
        return "nested"
    if "group by" in text:
        return "groups"
    return "several" if " join " in text else "one"


def tables(schema: dict) -> str:
    """Every table on one line with its columns, then one line for each link between two tables."""
    names = schema["table_names_original"]
    columns = json.loads(schema["column_names_original"])
    held = collections.defaultdict(list)
    for table, column in columns:
        if table >= 0:
            held[table].append(column)
    lines = [
        f"{name}({', '.join(held[place])})"
        for place, name in enumerate(names)
        if not name.startswith("sqlite_")
    ]
    links = json.loads(schema["foreign_keys"])
    full = [f"{names[table]}.{column}" if table >= 0 else "" for table, column in columns]
    return "\n".join([*lines, *(f"{full[left]} = {full[right]}" for left, right in links)])


def tables_of(held: sqlite3.Connection, renamed: dict[str, str], schema: str) -> str:
    """The same text with the new names. `renamed` maps `table`, and `table.column`, to their new names."""
    lines = []
    for line in schema.split("\n"):
        if link := re.fullmatch(r"([^.(]+)\.(.+) = ([^.(]+)\.(.+)", line):
            left, one, right, other = link.groups()
            pair = [
                f"{renamed[t.casefold()]}.{renamed[f'{t}.{c}'.casefold()]}"
                for t, c in ((left, one), (right, other))
            ]
            lines.append(" = ".join(pair))
            continue
        name, columns = re.fullmatch(r"([^(]+)\((.*)\)", line).groups()
        found = [row[1] for row in held.execute(f'PRAGMA table_info("{renamed[name.casefold()]}")')]
        assert len(found) == len(columns.split(", ")), f"{name}: {columns} became {found}"
        lines.append(f"{renamed[name.casefold()]}({', '.join(found)})")
    return "\n".join(lines)


def message(question: str, database: str, schema: str) -> str:
    return f"{' '.join(question.split())}\n\nDatabase {database}:\n{schema}"


def one_line(query: str) -> str:
    return " ".join(query.split()).rstrip("; ")


def copied(source: bytes) -> sqlite3.Connection:
    """The tables and their rows, in a new database. Nothing else that the file held comes along."""
    old, new = sqlite3.connect(":memory:"), sqlite3.connect(":memory:")
    old.deserialize(source)
    old.text_factory = new.text_factory = lambda raw: raw.decode("utf-8", "replace")
    listed = old.execute(
        "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    for name, made in listed:
        assert re.match(r"\s*CREATE TABLE\b", made, re.IGNORECASE), f"{name} is not a plain table"
        new.execute(made)
        rows = old.execute(f'SELECT * FROM "{name}"').fetchall()
        if rows:
            new.executemany(f'INSERT INTO "{name}" VALUES ({", ".join("?" * len(rows[0]))})', rows)
    new.commit()
    return new


def other_name(name: str, ending: str, taken: set[str]) -> str:
    words = [word for word in re.split(r"[_\s]+", name) if word]
    turned = "_".join([*words[1:], words[0]]) if len(words) > 1 else f"{words[0]}_{ending}"
    turned = turned if turned[0].isalpha() else f"{ending}_{turned}"
    while turned.casefold() in taken:
        turned += "_2"
    taken.add(turned.casefold())
    return turned


def rename(held: sqlite3.Connection, queries: list[str]) -> tuple[dict[str, str], list[str | None]]:
    """SQLite renames what each query reads: every query is held as a view while the names change."""
    names = [
        row[0]
        for row in held.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    ]
    renamed: dict[str, str] = {}
    held.execute("PRAGMA foreign_keys = OFF")
    kept = []
    for place, query in enumerate(queries):
        try:
            held.execute(f"CREATE VIEW query_{place} AS {query}")
            held.execute(f"SELECT * FROM query_{place} LIMIT 0")
            kept.append(place)
        except sqlite3.Error:
            held.execute(f"DROP VIEW IF EXISTS query_{place}")
    taken = {name.casefold() for name in names}
    for name in names:
        columns = [row[1] for row in held.execute(f'PRAGMA table_info("{name}")')]
        used = {column.casefold() for column in columns}
        for column in columns:
            new = other_name(column, "value", used)
            held.execute(f'ALTER TABLE "{name}" RENAME COLUMN "{column}" TO "{new}"')
            renamed[f"{name}.{column}".casefold()] = new
        new = other_name(name, "list", taken)
        held.execute(f'ALTER TABLE "{name}" RENAME TO "{new}"')
        renamed[name.casefold()] = new
    found: list[str | None] = [None] * len(queries)
    for place in kept:
        made = held.execute("SELECT sql FROM sqlite_master WHERE name = ?", (f"query_{place}",)).fetchone()[0]
        found[place] = re.sub(r'"([A-Za-z_]\w*)"', r"\1", one_line(made.split(" AS ", 1)[1]))
        held.execute(f"DROP VIEW query_{place}")
    held.commit()
    return renamed, found


def main(folder: Path) -> None:
    draw = random.Random(SEED)
    schemas = {
        row["db_id"]: tables(row)
        for part in ("train", "validation")
        for row in parquet.read_table(folder / f"schema-{part}.parquet").to_pylist()
    }
    files = {
        path.stem: path
        for path in sorted((folder / "db").glob("*.sqlite"))
        if path.stat().st_size <= LARGEST_DATABASE
    }
    learned, tested = (
        [row for row in parquet.read_table(folder / name).to_pylist() if row["db_id"] in files]
        for name in ("complete.parquet", "q-dev.parquet")
    )
    clean = {
        name: copied(files[name].read_bytes()) for name in sorted({r["db_id"] for r in [*learned, *tested]})
    }

    test, alike = [], Asked({"prompt": " ".join(row["question"].split())} for row in tested)
    for number, row in enumerate(tested, 1):
        name, right = row["db_id"], one_line(row["sql"])
        test.append(
            {
                "id": number,
                "prompt": message(row["question"], name, schemas[name]),
                "history": [],
                "cat": kind(right),
                "reference": right,
            }
        )

    fits, seen, left_out = collections.defaultdict(list), set(), collections.Counter()
    drawn = draw.sample(learned, len(learned))
    whole = [
        message(row["question"], row["db_id"], schemas[row["db_id"]]) + one_line(row["sql"]) for row in drawn
    ]
    for row, tokens in zip(drawn, lengths.most(whole), strict=True):
        name, right = row["db_id"], one_line(row["sql"])
        asked = message(row["question"], name, schemas[name])
        if alike.closest(row["question"]) is not None:
            left_out["close to a test question"] += 1
        elif normalise(asked) in seen:
            left_out["the same message twice"] += 1
        elif tokens + FOR_THE_CHAT > MOST_TOKENS:
            left_out["too long"] += 1
        elif not sql.written(right):
            left_out["not one query"] += 1
        else:
            seen.add(normalise(asked))
            group = "kept aside" if is_validation(asked, name) else "learned"
            fits[group, name].append(
                {
                    "question": asked,
                    "answer": right,
                    "meaning": "",
                    "language": "English",
                    "topic": KINDS[kind(right)].casefold(),
                    "conversation": name,
                }
            )
    aside = sorted(
        (name for group, name in fits if group == "kept aside"),
        key=lambda n: (-len(fits["kept aside", n]), n),
    )
    examples = [row for name in aside[:ASIDE_DATABASES] for row in fits["kept aside", name][:ASIDE_EACH]]
    apart = len(examples)
    others = [
        row
        for (group, name), rows in sorted(fits.items())
        if group == "learned" and name not in SHOWN
        for row in rows
    ]
    examples += draw.sample(others, EXAMPLES - apart)
    draw.shuffle(examples)

    new_names, again = {}, []
    for name in sorted({row["db_id"] for row in tested}):
        asked = [(row, one) for row, one in zip(tested, test, strict=True) if row["db_id"] == name]
        renamed_copy = sqlite3.connect(":memory:")
        clean[name].backup(renamed_copy)
        renamed, queries = rename(renamed_copy, [one["reference"] for _, one in asked])
        new = other_name(name, "base", set(clean) | set(new_names.values()))
        new_names[name], clean[new] = new, renamed_copy
        text = tables_of(renamed_copy, renamed, schemas[name])
        again += [
            {**one, "prompt": message(row["question"], new, text), "reference": query}
            for (row, one), query in zip(asked, queries, strict=True)
            if query is not None
        ]

    used = {row["conversation"] for row in examples} | set(new_names) | set(new_names.values())
    stored = {}
    for name in sorted(used):
        clean[name].execute("VACUUM")
        stored[name] = clean[name].serialize()
    with zipfile.ZipFile(HERE / "databases.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, held in stored.items():
            archive.writestr(zipfile.ZipInfo(f"{name}.sqlite", SAME_DAY), held, zipfile.ZIP_DEFLATED, 9)

    back = {new: old for old, new in new_names.items()}
    first = {one["id"]: one["reference"] for one in test}
    same = [
        one
        for one in again
        if rows_of(stored, one) == rows_of(stored, {**one, "reference": first[one["id"]]}, back)
    ]
    left_out["renamed, but other rows"] = len(again) - len(same)
    chosen = sorted(draw.sample(same, RENAMED), key=lambda one: one["id"])

    save(HERE / "examples.jsonl", examples)
    save(HERE / "tests" / "spider.jsonl", test)
    save(HERE / "tests" / "renamed.jsonl", chosen)
    print(
        json.dumps(
            {
                "examples": len(examples),
                "kept aside": apart,
                "aside databases": aside[:ASIDE_DATABASES],
                "databases": len(stored),
                "test": len(test),
                "renamed": len(chosen),
                "renamed possible": len(same),
                "left out": left_out,
                "topics": collections.Counter(row["topic"] for row in examples),
                "kinds": collections.Counter(row["cat"] for row in test),
            },
            indent=1,
        )
    )


def rows_of(stored: dict[str, bytes], one: dict, back: dict[str, str] | None = None) -> list[tuple] | str:
    """Read through the same lock as an answer of a model."""
    name = sql.database_of({"question": one["prompt"]})
    held, named, made_up = sql_reader.opened(stored[back[name] if back else name])
    refused: list[str] = []
    sql_reader.locked(held, named, made_up, refused)
    return sorted(sql_reader.read(held, one["reference"], refused), key=repr)


def save(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
