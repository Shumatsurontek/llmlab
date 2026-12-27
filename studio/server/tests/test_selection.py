"""Which rows of a dataset are learned, and the training they would need. No dataset is named in the code:
these are made here with the shapes that public ones have."""

import json
import random
import unicodedata

import pytest
from conftest import Studio
from studio.bring import own, parts, selection, summary, training
from studio.bring.training import Advisor
from studio.errors import Refused
from studio.traces import dataset, drops, share, usecase
from test_bringing import Counting
from test_datasets import TEXT

from studio import checks, hub, memory
from studio.projects import load_project

YES_NO = {"dtype": "bool", "_type": "Value"}
FEATURES = {"prompt": TEXT, "response": TEXT, "domain": TEXT}
NOTHING_KNOWN = {"train": [], "export": []}
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def _text(number: int, words: int) -> str:
    """Words made by chance, so that two texts are never close to each other."""
    chance = random.Random(number)
    return " ".join("".join(chance.choices(LETTERS, k=6)) for _ in range(words))


def _tasks(count: int, *, words: int = 12, thinks: bool = False) -> list[dict]:
    """Tasks of three domains. The third one holds the longest answers."""
    rows = []
    for number in range(count):
        domain = ("maths", "code", "kernel")[number % 3]
        answer = _text(number, words * (40 if domain == "kernel" else 1))
        thought = f"<think>{_text(number + 9_000, 30)}</think>\n" if thinks else ""
        rows.append({"prompt": _text(number + 50_000, 9), "response": thought + answer, "domain": domain})
    return rows


HELD = (hub.sample, hub._whole, summary._source, summary._about, summary._ready, summary._reads)


def _start_again() -> None:
    for held in HELD:
        held.cache_clear()


@pytest.fixture
def hugging(monkeypatch):
    made = Counting()
    monkeypatch.setattr(hub, "_json", made.json)
    monkeypatch.setattr(hub, "_open", made.open)
    _start_again()
    yield made
    _start_again()


def _page(paths, name: str, selected: dict | None = None, **more) -> dict:
    return summary.of(paths, name, selection=selected, **more)["summary"]


def _keep(tokens: int = 1024, thoughts: bool = False, **keep) -> dict:
    return {"keep": keep, "tokens": tokens, "thoughts": thoughts}


def test_every_row_is_kept_or_left_out_for_one_reason(hugging, paths):
    rows = _tasks(300)
    hugging.add("made/tasks", {"train": [*rows, *rows[:6]]}, FEATURES)
    told = _page(paths, "made/tasks", _keep(domain=["maths", "kernel"]))["selection"]
    out = {entry["kind"]: entry["rows"] for entry in told["left_out"]}
    assert told["read"] == 306 == told["examples"] + sum(out.values())
    assert out["yours"] == 102, "the rows of the domain that was left out, repeats included"
    assert out["repeated"] + out.get("long", 0) == 306 - 102 - told["examples"]


def test_a_count_beside_a_value_is_what_choosing_it_would_bring(hugging, paths):
    hugging.add("made/tasks", {"train": _tasks(300)}, FEATURES)
    told = _page(paths, "made/tasks", _keep(domain=["maths"]))["selection"]
    code = next(value for value in told["columns"][0]["values"] if value["name"] == "code")
    assert not code["kept"] and code["examples"] == 100
    both = _page(paths, "made/tasks", _keep(domain=["maths", "code"]))["selection"]
    assert both["examples"] == told["examples"] + code["examples"]


def test_the_hills_stand_for_the_column_whose_few_values_are_words(hugging, paths):
    rows = [{**row, "level": number % 3} for number, row in enumerate(_tasks(120))]
    number = {"dtype": "int64", "_type": "Value"}
    hugging.add(
        "made/tasks", {"train": rows}, {"prompt": TEXT, "response": TEXT, "level": number, "domain": TEXT}
    )
    told = _page(paths, "made/tasks")["selection"]
    assert told["main"] == "domain" and {one["name"] for one in told["columns"]} == {"level", "domain"}


def test_a_small_dataset_with_two_columns_has_nothing_to_choose(hugging, paths):
    rows = [{"question": _text(n, 8), "answer": _text(n + 700, 9)} for n in range(150)]
    hugging.add("made/plain", {"train": rows}, {"question": TEXT, "answer": TEXT})
    told = _page(paths, "made/plain")["selection"]
    assert (told["columns"], told["main"], told["thoughts"], told["asks"]) == ([], "", None, "")
    assert {limit["examples"] for limit in told["limits"]} == {150}, "no limit leaves a row out"


def test_only_the_rows_that_passed_are_kept_when_the_column_is_certain(hugging, paths):
    rows = [{**row, "passed": number % 4 == 0} for number, row in enumerate(_tasks(240))]
    hugging.add("made/tries", {"train": rows}, {**FEATURES, "passed": YES_NO})
    told = _page(paths, "made/tries")["selection"]
    assert told["columns"][0]["name"] == "passed" and told["columns"][0]["sure"]
    assert {"why": "passed", "kind": "failed", "rows": 180} in told["left_out"]
    every = _page(paths, "made/tries", _keep(4096, passed=["yes", "no"]))["selection"]
    assert "failed" not in {entry["kind"] for entry in every["left_out"]}


def test_a_column_whose_meaning_is_not_certain_is_asked_and_never_guessed(hugging, paths, connection):
    rows = [{**row, "reward": float(number % 2)} for number, row in enumerate(_tasks(240))]
    real = {"dtype": "float64", "_type": "Value"}
    hugging.add("made/tries", {"train": rows}, {**FEATURES, "reward": real})
    page = _page(paths, "made/tries")
    assert page["selection"]["asks"] == "reward" and page["selection"]["examples"] == 240
    asked = {
        "dataset": "made/tries",
        "config": "main",
        "split": "train",
        "chosen": page["chosen"],
        "rows": 100,
    }
    with pytest.raises(Refused, match="Say first which rows to keep by reward"):
        dataset.bring(connection, paths, **asked)
    dataset.bring(connection, paths, **asked, chosen_rows=_keep(4096, reward=["1"]))


def test_the_reasoning_is_left_out_unless_it_is_asked_for(hugging, paths):
    hugging.add("made/thinks", {"train": _tasks(150, thinks=True)}, FEATURES)
    told = _page(paths, "made/thinks", _keep(4096))["selection"]
    assert told["thoughts"]["rows"] == 150 and not told["thoughts"]["kept"]
    row = told["rows"][0]
    assert row["thought"] and "think" not in row["answer"] and row["thought"] not in row["answer"]
    whole = _page(paths, "made/thinks", _keep(4096, thoughts=True))["selection"]
    assert whole["rows"][0]["tokens"] > row["tokens"], "the reasoning counts once it is learned"


def test_the_rows_shown_are_some_of_each_domain_kept_and_left_out(hugging, paths):
    hugging.add("made/tasks", {"train": _tasks(300, words=30)}, FEATURES)
    rows = _page(paths, "made/tasks", _keep(domain=["maths", "kernel"]))["selection"]["rows"]
    seen = {(row["values"]["domain"], row["kind"]) for row in rows}
    assert ("maths", "") in seen and ("code", "yours") in seen and ("kernel", "long") in seen
    assert all(len(row["answer"]) <= selection.SHOWN_CHARS + 1 for row in rows)


def test_the_bad_answer_of_a_pair_is_shown_and_never_learned(hugging, paths, connection):
    rows = [
        {"prompt": _text(n, 9), "chosen": _text(n + 400, 9), "rejected": f"WRONG{n} {_text(n + 800, 9)}"}
        for n in range(150)
    ]
    hugging.add("made/pairs", {"train": rows}, {"prompt": TEXT, "chosen": TEXT, "rejected": TEXT})
    page = _page(paths, "made/pairs")
    assert page["selection"]["rows"][0]["rejected"].startswith("WRONG")
    asked = {
        "dataset": "made/pairs",
        "config": "main",
        "split": "train",
        "chosen": page["chosen"],
        "rows": 150,
    }
    made = dataset.bring(connection, paths, **asked)
    assert "WRONG" not in (paths.traces / made["id"] / drops.REAL).read_text(encoding="utf-8")


def _long_tasks(count: int) -> list[dict]:
    """Answers of about 700, 1,500 and 3,000 tokens."""
    sizes = (110, 300, 600)
    return [
        {"prompt": _text(n + 50_000, 9), "response": _text(n, sizes[n % 3]), "domain": f"d{n % 3}"}
        for n in range(count)
    ]


def test_the_usual_length_is_the_longest_whose_whole_training_has_the_memory_and_the_time(
    hugging, paths, monkeypatch
):
    hugging.add("made/long", {"train": _long_tasks(420)}, FEATURES)
    asked = []

    def suits(self, wanted, rows):
        asked.append(wanted.tokens)
        return wanted.tokens <= 2048

    monkeypatch.setattr(Advisor, "suits", suits)
    told = _page(paths, "made/long", advisor=Advisor(earlier=NOTHING_KNOWN))["selection"]
    assert (told["tokens"], asked) == (2048, [4096, 2048])
    assert [limit["tokens"] for limit in told["limits"]] == [1024, 2048, 4096]


def test_a_length_that_no_machine_can_hold_is_not_offered(hugging, paths, monkeypatch):
    hugging.add("made/long", {"train": _long_tasks(420)}, FEATURES)
    monkeypatch.setattr(Advisor, "holds", lambda self, wanted, rows: wanted.tokens < 4096)
    told = _page(paths, "made/long", _keep(1024), advisor=Advisor(earlier=NOTHING_KNOWN))["selection"]
    assert [limit["tokens"] for limit in told["limits"]] == [1024, 2048]


def _advised(hugging, paths, count: int, take: int = 0) -> dict:
    hugging.add("made/tasks", {"train": _tasks(count)}, FEATURES)
    return _page(paths, "made/tasks", advisor=Advisor(earlier=NOTHING_KNOWN, take=take))["selection"][
        "training"
    ]


def test_the_recommended_training_is_the_cheapest_that_fits(hugging, paths, monkeypatch):
    monkeypatch.setattr(memory, "total_gb", lambda: 64.0)
    told = _advised(hugging, paths, 600)
    assert (told["gpu"], told["usd"], told["passes"], told["none"]) == ("mac", 0.0, 3, "")
    assert told["learn"] + told["aside"] + told["test"] <= 600 and told["other"]["gpu"] != "mac"
    monkeypatch.setattr(memory, "total_gb", lambda: 8.0)
    summary._ready.cache_clear()
    for kept in paths.datasets.glob("*.json"):
        kept.unlink()
    assert _advised(hugging, paths, 600)["gpu"] != "mac", "this Mac no longer has the memory"


def test_two_free_passes_here_come_before_three_paid_ones_and_a_single_pass_is_never_advised(monkeypatch):
    offers = {("mac", 1), ("mac", 2), ("L4", 1), ("L4", 2), ("L4", 3)}
    monkeypatch.setattr(training, "_able", lambda idea: (idea["gpu"], idea["epochs"]) in offers)

    def ideas(self, rows, asked, passes, learn):
        shared = {"epochs": passes, "expected_seconds": 60, "memory_gb": 1.0, "memory_measured": True}
        shared |= {"fits": True, "lacks_memory": ""}
        return {gpu: {"gpu": gpu, "expected_usd": usd, **shared} for gpu, usd in (("mac", 0.0), ("L4", 1.0))}

    monkeypatch.setattr(Advisor, "_ideas", ideas)
    rows = [{"prompt": _text(n, 9), "response": _text(n + 900, 9)} for n in range(400)]
    known = [summary.Column(name=name, kind="text") for name in ("prompt", "response")]
    ready, _ = selection.prepared(
        known, summary.columns.guess(known), [(str(n), row) for n, row in enumerate(rows)]
    )

    def advised() -> dict:
        return Advisor(earlier=NOTHING_KNOWN).advised(selection.Selection(tokens=1024), ready, len(ready))

    told = advised()
    assert (told["gpu"], told["passes"], told["usual"]) == ("mac", 2, 3)
    offers.remove(("mac", 2))
    told = advised()
    assert (told["gpu"], told["passes"]) == ("L4", 3)
    offers -= {("L4", 3), ("L4", 2)}
    assert advised()["none"] == training.LONG


def _fits_here(monkeypatch, most_steps: int) -> None:
    """This Mac trains up to this many rows read once, and Modal any number of them."""

    def ideas(self, rows, asked, passes, learn):
        shared = {"expected_seconds": passes * learn, "memory_gb": 1.0, "memory_measured": True}
        shared["lacks_memory"] = ""
        here = {"gpu": "mac", "expected_usd": 0.0, "fits": passes * learn <= most_steps, **shared}
        return {"mac": here, "L4": {"gpu": "L4", "expected_usd": 1.5, "fits": True, **shared}}

    monkeypatch.setattr(Advisor, "_ideas", ideas)


def _of_page(paths, take: int = 0) -> dict:
    return _page(paths, "made/tasks", _keep(1024), advisor=Advisor(earlier=NOTHING_KNOWN, take=take))


def test_the_page_starts_on_the_most_rows_that_this_mac_trains_free_with_every_pass(
    hugging, paths, monkeypatch
):
    hugging.add("made/tasks", {"train": _tasks(2400)}, FEATURES)
    _fits_here(monkeypatch, 3 * 1000)
    page = _of_page(paths)
    told, every = page["selection"], page["selection"]["every"]
    assert told["take"] == 1000 and told["take"] in page["answers"][0]["amounts"]
    assert (told["training"]["gpu"], told["training"]["passes"], told["training"]["usd"]) == ("mac", 3, 0.0)
    assert every["rows"] == page["answers"][0]["amounts"][-1] > 1000, "what all the rows need is said too"
    assert every["learn"] > told["training"]["learn"]
    assert (every["gpu"], every["passes"]) == ("mac", 2)


def test_the_amount_that_a_person_chose_is_never_changed(hugging, paths, monkeypatch):
    hugging.add("made/tasks", {"train": _tasks(2400)}, FEATURES)
    _fits_here(monkeypatch, 3 * 300)
    most = _of_page(paths)["answers"][0]["amounts"][-1]
    told = _of_page(paths, take=most)["selection"]
    assert (told["take"], told["every"], told["training"]["gpu"]) == (most, None, "L4")


def test_every_row_is_taken_when_this_mac_trains_them_all_or_none(hugging, paths, monkeypatch):
    hugging.add("made/tasks", {"train": _tasks(1200)}, FEATURES)
    for most_steps, gpu in ((10**6, "mac"), (0, "L4")):
        _fits_here(monkeypatch, most_steps)
        for kept in paths.datasets.glob("*.json"):
            kept.unlink()
        page = _of_page(paths)
        assert page["selection"]["take"] == page["answers"][0]["amounts"][-1]
        assert (page["selection"]["every"], page["selection"]["training"]["gpu"]) == (None, gpu)


def test_a_card_that_could_train_longer_rows_does_not_make_them_the_usual_ones(monkeypatch):
    _fits_here(monkeypatch, 0)
    assert not Advisor(earlier=NOTHING_KNOWN).suits(selection.Selection(tokens=4096), [])


def test_an_import_of_whole_conversations_is_announced_with_all_that_it_teaches():
    """A conversation is learned up to its last answer that fits, so its first exchange says too little."""
    said = [{"role": role, "content": _text(at, 9)} for at, role in enumerate(("user", "assistant") * 6)]
    known = [summary.Column(name="messages", kind="messages")]

    def ideas(messages: int, limit: int = 1024) -> dict[str, dict]:
        rows = [
            (str(n), {"messages": [{**one, "content": f"{n} {one['content']}"} for one in said[:messages]]})
            for n in range(400)
        ]
        ready, _ = selection.prepared(known, summary.columns.guess(known), rows)
        return Advisor(earlier=NOTHING_KNOWN)._ideas(ready, selection.Selection(tokens=limit), 3, 400)

    first, whole = ideas(2), ideas(12)
    assert whole["mac"]["expected_seconds"] > 3 * first["mac"]["expected_seconds"]
    assert whole["L4"]["expected_seconds"] > 2 * first["L4"]["expected_seconds"], "each one is read alone"
    assert ideas(12, limit=200)["mac"]["expected_seconds"] < whole["mac"]["expected_seconds"], "it is cut"


def test_the_rows_that_were_too_long_are_counted_after_the_import(hugging, paths, connection):
    rows = [*_tasks(200), *_long_tasks(40)]
    hugging.add("made/mixed", {"train": rows}, FEATURES)
    page = _page(paths, "made/mixed", _keep(1024))
    place = {"dataset": "made/mixed", "config": "main", "split": "train", "chosen": page["chosen"]}
    made = dataset.bring(connection, paths, **place, rows=100, chosen_rows=_keep(1024))
    on_page = next(entry["rows"] for entry in page["selection"]["left_out"] if entry["kind"] == "long")
    told = own.of(connection, paths, made["id"])["left_out"]
    assert {"count": on_page, "why": "longer than 1,024 tokens"} in told


def test_too_few_rows_have_no_recommended_training(hugging, paths):
    assert _advised(hugging, paths, 600, take=150) == {"none": training.FEW, "least": training.LEAST_ROWS}


def test_a_training_too_long_everywhere_is_told_and_not_shortened_in_silence(monkeypatch):
    monkeypatch.setattr(training, "_able", lambda idea: False)
    rows = [{"prompt": _text(n, 9), "response": _text(n + 900, 9)} for n in range(400)]
    known = [summary.Column(name=name, kind="text") for name in ("prompt", "response")]
    chosen = summary.columns.guess(known)
    ready, _ = selection.prepared(known, chosen, [(str(n), row) for n, row in enumerate(rows)])
    told = Advisor(earlier=NOTHING_KNOWN).advised(selection.Selection(tokens=1024), ready, len(ready))
    assert told == {"none": training.LONG, "minutes": 90}


def test_a_page_is_made_again_once_a_training_has_ended(hugging, paths):
    hugging.add("made/tasks", {"train": _tasks(300)}, FEATURES)
    before = Advisor(earlier=NOTHING_KNOWN)
    assert before.stamp != Advisor(earlier={"train": [({}, {})], "export": []}).stamp
    first = summary.of(paths, "made/tasks", advisor=before)
    hugging.off = True
    summary._about.cache_clear()
    again = summary.of(paths, "made/tasks", advisor=before)
    assert again["offline"] and again["summary"] == first["summary"]


def test_an_import_takes_the_rows_that_the_page_kept_and_says_which(hugging, paths, connection):
    hugging.add("made/tasks", {"train": _tasks(600, thinks=True)}, FEATURES)
    asked = _keep(4096, domain=["maths"])
    page = _page(paths, "made/tasks", asked)
    place = {"dataset": "made/tasks", "config": "main", "split": "train", "chosen": page["chosen"]}
    made = dataset.bring(connection, paths, **place, rows=120, chosen_rows=asked)
    held = drops.rows_of(paths.traces / made["id"] / drops.REAL)
    assert len(held) == 120 and not any("<think>" in row["messages"][-1]["text"] for row in held)
    assert made["origin"]["kept"] == "domain: maths; without reasoning"
    again = dataset.bring(connection, paths, **place, rows=120, chosen_rows=asked)
    ids = [
        [row["id"] for row in drops.rows_of(paths.traces / one / drops.REAL)]
        for one in (made["id"], again["id"])
    ]
    assert ids[0] == ids[1], "the draw is the same each time"


def _use_case(connection, paths, name: str, config: str = "main") -> str:
    chosen = summary.columns.guess(hub.columns_of(name, config, "train"))
    place = {"dataset": name, "config": config, "split": "train", "chosen": chosen, "rows": 1000}
    made = dataset.bring(connection, paths, **place, chosen_rows=_keep(4096))
    choices = {"rated": "all", "answers": "last", "test": 100, "kind": "text"}
    words = {"name": f"Case {made['id']}", "goal": "Answer", "training_prompt": "Answer the task."}
    return usecase.create(connection, paths, made["id"], **words, **choices)["project"]


def test_the_domains_stay_the_types_of_the_examples_and_of_the_test(hugging, paths, connection):
    hugging.add("made/tasks", {"train": _tasks(600)}, FEATURES)
    project = load_project(paths.own_projects, _use_case(connection, paths, "made/tasks"))
    drop = connection.execute("SELECT id FROM traces").fetchone()["id"]
    ready = own.of(connection, paths, drop)["answer"]
    assert {hill["name"] for hill in ready["hills"]} == {"maths", "code", "kernel"}
    assert ready["hills_are"] == "type"
    topics = {row["topic"] for row in connection.execute("SELECT topic FROM examples")}
    tests = drops.rows_of(paths.own_projects / project.id / usecase.TEST_FILE)
    assert topics == {row["cat"] for row in tests} == set(project.categories)
    asked = {row["prompt"]: row["domain"] for row in _tasks(600)}
    assert all(asked[row["prompt"]] == row["cat"] for row in tests), "each question keeps its own domain"


def test_one_domain_alone_leaves_the_lengths_as_types(hugging, paths, connection):
    hugging.add("made/tasks", {"train": _tasks(600)}, FEATURES)
    place = {"dataset": "made/tasks", "config": "main", "split": "train", "rows": 100}
    chosen = summary.columns.guess(hub.columns_of("made/tasks", "main", "train"))
    made = dataset.bring(connection, paths, **place, chosen=chosen, chosen_rows=_keep(4096, domain=["maths"]))
    assert {row["about"] for row in drops.rows_of(paths.traces / made["id"] / drops.REAL)} == {""}


def test_a_use_case_with_every_example_left_out_starts_no_training(hugging, paths, connection, trainer):
    hugging.add("made/tasks", {"train": _tasks(400)}, FEATURES)
    made = Studio(paths, connection, trainer)
    project = _use_case(connection, paths, "made/tasks")
    with pytest.raises(Refused, match="can't write more examples"):
        made.create(project=project, examples=75)
    connection.execute("UPDATE examples SET status = 'rejected' WHERE project = ?", (project,))
    with pytest.raises(Refused, match="no example to learn from"):
        made.create(project=project, examples=0)
    assert connection.execute("SELECT COUNT(*) AS n FROM pipelines").fetchone()["n"] == 0
    connection.execute(
        "UPDATE examples SET status = 'pending' WHERE id = (SELECT MIN(id) FROM examples WHERE project = ?)",
        (project,),
    )
    assert made.create(project=project, examples=0), "one example that waits for the person is enough"


def test_a_second_use_case_from_the_same_dataset_never_learns_the_test_of_the_first(
    hugging, paths, connection
):
    rows = _tasks(400)
    hugging.add("made/tasks", {"train": rows}, FEATURES)
    first = load_project(paths.own_projects, _use_case(connection, paths, "made/tasks"))
    asked = {checks.normalise(prompt) for prompt in first.test_prompts()}
    near = [
        {**row, "prompt": f"{row['prompt']} please", "response": f"Again {row['response']}"} for row in rows
    ]
    hugging.add("made/tasks", {"train": near}, FEATURES)
    hub.sample.cache_clear()
    second = _use_case(connection, paths, "made/tasks")
    learned = [
        row["question"]
        for row in connection.execute("SELECT question FROM examples WHERE project = ?", (second,))
    ]
    held = checks.Asked([{"prompt": prompt} for prompt in first.test_prompts()])
    assert len(asked) == 100 and learned
    assert not [question for question in learned if held.closest(question)]


def test_near_identical_messages_stay_on_one_side_of_the_test():
    rows = []
    for number in range(200):
        for copy in range(3):
            rows.append(
                {"prompt": f"{_text(number + 50_000, 9)} v{copy}", "response": _text(number * 3 + copy, 9)}
            )
    known = [summary.Column(name=name, kind="text") for name in ("prompt", "response")]
    ready, _ = selection.prepared(
        known, summary.columns.guess(known), [(str(n), r) for n, r in enumerate(rows)]
    )
    records = [
        {
            "id": row.place,
            "group": share.USABLE,
            "messages": [
                {"role": m.role, "text": m.text, "tokens": 20, "pieces": [{"text": m.text}]}
                for m in row.plain.messages
            ],
            **{"rated": "", "at": "", "person": "", "counts": {}, "problem": "", "written_by": ""},
        }
        for row in ready
    ]
    found = share.split(records, rated="all", answers="last", test=100, system_tokens=0)
    held = checks.Asked([{"prompt": item.question} for item in found.test])
    assert found.left_out["close_to_test"] > 0
    assert not [item for item in (*found.learn, *found.aside) if held.closest(item.question)]


def test_the_parts_say_what_each_one_is_for(hugging):
    pairs = [
        {"prompt": _text(n, 9), "chosen": _text(n + 1, 9), "rejected": _text(n + 2, 9)} for n in range(60)
    ]
    tries = [{**row, "passed": n % 2 == 0} for n, row in enumerate(_tasks(60))]
    hugging.add("made/pairs", {"train": pairs}, {"prompt": TEXT, "chosen": TEXT, "rejected": TEXT})
    hugging.add("made/tries", {"train": tries}, {**FEATURES, "passed": YES_NO})
    hugging.add("made/nothing", {"train": [{"code": "a"}] * 60}, {"code": TEXT})
    said = {}
    for name in ("made/pairs", "made/tries", "made/nothing"):
        about = hub.about(name)
        said[name] = parts._part(about, about["parts"][0])
    assert said["made/pairs"]["says"] == parts.PAIRS and said["made/tries"]["says"] == parts.TRIES
    assert said["made/nothing"]["why"] and not said["made/nothing"]["says"]


def test_the_first_rows_open_before_the_whole_part_is_read(hugging):
    hugging.add("made/tasks", {"train": _tasks(300)}, FEATURES)
    told = parts.of("made/tasks", "", "")
    assert (told["config"], told["split"], told["parts"]) == ("main", "train", []), "one part isn't a choice"
    assert len(told["rows"]) == parts.ROWS_SHOWN and told["rows"][0]["message"] and told["rows"][0]["answer"]


def test_conversations_in_the_newer_column_format_are_read_with_their_tools(hugging, paths):
    free = {"feature": {"_type": "Json"}, "_type": "List"}
    schema = {
        "feature": {"type": TEXT, "function": {"name": TEXT, "parameters": {"_type": "Json"}}},
        "_type": "List",
    }
    call = {"id": "1", "type": "function", "function": {"name": "search", "arguments": '{"query": "tea"}'}}
    tools = [
        {"type": "function", "function": {"name": "search", "parameters": '{"query": {"type": "string"}}'}}
    ]
    rows = []
    for number in range(60):
        said = [
            {"role": "user", "content": _text(number, 9)},
            {"role": "assistant", "content": None, "tool_calls": [call]},
        ]
        rows.append({"messages": [json.dumps(message) for message in said], "tools": tools})
    known = [summary.columns.described(name, kind) for name, kind in (("messages", free), ("tools", schema))]
    chosen = summary.columns.guess(known)
    assert (chosen["messages"], chosen["more"]) == ("messages", ["tools"])
    said = summary.columns.messages(rows[3], {column.name: column for column in known}, chosen)
    assert json.loads(said[1].text)["tool"] == "search"
    assert '"parameters": {"query": {"type": "string"}}' in said[0].text, (
        "nested JSON is opened, not quoted twice"
    )


def test_a_message_that_holds_json_stays_the_text_it_was():
    column = summary.columns.described("messages", [{"role": TEXT, "content": TEXT}])
    chosen = summary.columns.guess([column])
    row = {"messages": [{"role": "user", "content": '{"a": 1}'}, {"role": "assistant", "content": "[1, 2]"}]}
    said = summary.columns.messages(row, {"messages": column}, chosen)
    assert [message.text for message in said] == ['{"a": 1}', "[1, 2]"]


def test_the_fast_way_to_compare_two_texts_gives_what_the_slow_one_did():
    def slow(text: str) -> str:
        spread = unicodedata.normalize("NFKD", text.casefold())
        kept = "".join(c if c.isalnum() else " " for c in spread if not unicodedata.combining(c))
        return " ".join(kept.split())

    for text in ("École, 12 x²!", "ça va ?  Oui…", "漢字 と かな", "a_b-c\tÅngström ﬁn", "🙂 ok", ""):
        assert checks.normalise(text) == slow(text), text


def test_the_page_asks_for_a_language_only_when_the_parts_are_languages():
    def opened(*names: str) -> str:
        parts = [{"name": name, "splits": [{"name": "train", "rows": 9}]} for name in names]
        return summary.place_in({"id": "a/b", "languages": "English and Chinese", "parts": parts}, "", "")[0]

    assert opened("Code-Agent", "General-Agent", "Search-Agent") == "Code-Agent"
    assert opened("en", "zh") == opened("eng_Latn", "zho_Hans") == opened("English", "Chinese") == ""


@pytest.fixture
def downloads(hugging, monkeypatch):
    """The addresses of the files that were downloaded."""
    found, opened = [], hugging.open

    def follow(address, headers):
        found.append(address)
        return opened(address, headers)

    monkeypatch.setattr(hub, "_open", follow)
    return found


def test_after_a_restart_another_choice_downloads_nothing(hugging, paths, downloads):
    hugging.add("made/tasks", {"train": _tasks(300)}, FEATURES)
    _page(paths, "made/tasks", _keep())
    assert downloads
    downloads.clear()
    here = _page(paths, "made/tasks", _keep(domain=["maths"]))
    for file in paths.datasets.glob("*.json"):
        file.unlink()
    _start_again()
    assert _page(paths, "made/tasks", _keep(domain=["maths"])) == here and downloads == []


def test_the_import_after_a_restart_takes_the_rows_of_the_page(hugging, paths, connection, downloads):
    hugging.add("made/tasks", {"train": _tasks(300)}, FEATURES)
    chosen = _page(paths, "made/tasks", _keep())["chosen"]
    downloads.clear()
    _start_again()
    place = {"dataset": "made/tasks", "config": "main", "split": "train", "chosen": chosen}
    assert dataset.bring(connection, paths, **place, rows=100, chosen_rows=_keep(1024))["id"]
    assert downloads == []


def test_a_new_revision_is_downloaded(hugging, tmp_path, downloads):
    hugging.add("made/tasks", {"train": _tasks(300)}, FEATURES)
    asked = ("made/tasks", "main", "train", ("prompt",), 50)
    hub.sample(*asked, "one", tmp_path)
    downloads.clear()
    _start_again()
    hub.sample(*asked, "two", tmp_path)
    assert downloads


def test_a_heavy_dataset_read_by_pages_is_not_read_again_after_a_restart(hugging, paths, monkeypatch):
    hugging.add("made/tasks", {"train": _tasks(400)}, FEATURES)
    monkeypatch.setattr(summary, "HUB_WHOLE_BYTES", 1)
    monkeypatch.setattr(hub, "MOST_DRAWN", 300)

    pages, answers = [], hugging.json

    def follow(address, **asked):
        if address.endswith("/rows"):
            pages.append(asked["offset"])
        return answers(address, **asked)

    monkeypatch.setattr(hub, "_json", follow)
    first = _page(paths, "made/tasks", _keep(1024))
    read = len(pages)
    _start_again()
    again = _page(paths, "made/tasks", _keep(2048))
    assert read > 0 and len(pages) == read
    assert (again["selection"]["read"], first["selection"]["read"]) == (400, 400)
