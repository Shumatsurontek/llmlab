"""The general checks a person adds to a version: public questions, the same for it and its original."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import MODEL
from studio.benchmarks import desk, followed, offered, results
from studio.errors import Refused
from studio.forms.number import last_number
from studio.trainer.fake import FAULT_VARIABLE

from studio import engine, ledger, library, llama, local_job, measure
from studio.projects import read_lines

VERDICTS = Path(__file__).parent / "files" / "ifeval-verdicts.jsonl"
CHOSEN = ("mmlu", "ifeval")


@pytest.fixture
def trained(studio):
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "done"
    studio.score_every_prompt()
    return pipeline_id


def table(studio, pipeline_id):
    return desk.table(studio.connection, studio.paths, studio.trainer, studio.project, pipeline_id, 1)


def ask(studio, pipeline_id, *names):
    desk.ask(studio.connection, studio.paths, studio.trainer, studio.project, pipeline_id, 1, list(names))


def work(studio):
    engine._work_once(studio.paths, studio.trainer)


def another(studio) -> str:
    """A second run on the same examples, which need no new approval."""
    pipeline_id = studio.create(examples=0, seed=7)
    assert studio.advance(pipeline_id) == "waiting"
    if studio.step(pipeline_id, "approve")["status"] == "waiting":
        studio.approve_examples(pipeline_id)
        studio.advance(pipeline_id)
    studio.approve_price(pipeline_id)
    return pipeline_id


def rows(studio, pipeline_id):
    return {row["id"]: row for row in table(studio, pipeline_id)["rows"]}


def test_each_rule_reads_an_answer_as_the_program_of_ifeval_does():
    kept = read_lines(VERDICTS)
    assert {(entry["rule"]["rule"], entry["follows"]) for entry in kept} >= {
        (name, follows) for name in followed.RULES for follows in (True, False)
    }, "each rule needs one answer that follows it and one that doesn't"
    for entry in kept:
        assert (not followed.broken(entry["answer"], [entry["rule"]])) is entry["follows"], entry


def test_an_empty_answer_breaks_every_rule():
    assert followed.broken(" \n", [{"rule": "punctuation:no_comma"}]) == ["It uses a comma"]


QUESTIONS = [one for one in offered.BENCHMARKS if one.kind != "game"]


@pytest.mark.parametrize("benchmark", QUESTIONS, ids=lambda one: one.id)
def test_a_benchmark_has_200_different_questions_with_an_answer(paths, benchmark):
    asked = offered.rows(paths.projects, benchmark)
    assert len(asked) == len({row["question"] for row in asked}) == 200
    for row in asked:
        if benchmark.kind == "choice":
            assert row["right"] in offered.LETTERS and len(set(row["options"])) == 4
        elif benchmark.kind == "number":
            assert last_number(row["right"]) is not None
        else:
            assert {rule["rule"] for rule in row["rules"]} <= set(followed.RULES)
            followed.broken("An answer", row["rules"])
    solved = {row["question"] for row in offered.shown(paths.projects, benchmark)}
    assert bool(solved) is (benchmark.kind == "choice")
    assert not solved & {row["question"] for row in asked}, "a solved question can't be asked too"


def test_a_number_counts_however_it_is_written_and_a_cut_answer_never_does():
    benchmark, row = offered.one("gsm8k"), {"right": "2880000"}

    def why(said, finished=True):
        return offered.reason(benchmark, row, {"answer": said, "finished": finished})

    assert why("So 240 x 12000 = $2,880,000.") == why("Answer: 2880000") == ""
    assert why("2880000 or 288") == offered.WRONG_NUMBER
    assert why("2880000", finished=False) == offered.CUT


def test_a_question_that_the_training_holds_does_not_count(paths):
    asked = offered.rows(paths.projects, offered.one("gsm8k"))
    copied = {"question": asked[7]["question"].upper() + "!"}
    assert offered.studied(offered.one("gsm8k"), asked, [{"question": "Pizza"}, copied]) == [7]


def test_with_several_checks_each_needs_a_clearer_gap():
    reach = [measure.spread_for(count) for count in range(1, 7)]
    assert reach[0] == measure.Z_95 and reach == sorted(reach)
    assert round(reach[4], 2) == 2.58
    before = [{"share": 0.0}] * 14 + [{"share": 1.0}] * 5 + [{"share": 1.0}] * 181
    after = [{"share": 1.0}] * 14 + [{"share": 0.0}] * 5 + [{"share": 1.0}] * 181
    assert measure.versus(after, before)["certain"]
    assert not measure.versus(after, before, checks=5)["certain"]


def test_a_run_takes_the_checks_it_was_asked_for_before_claude_reads(studio):
    pipeline_id = studio.to_training(benchmarks=CHOSEN)
    jobs = studio.step(pipeline_id, "price")["outputs"]["jobs"]
    assert [job["kind"] for job in jobs] == ["train", "export", "score", "benchmark"]
    assert jobs[-1]["worst_usd"] == 0 and jobs[-1]["expected_seconds"] > 0
    assert studio.advance(pipeline_id) == "done"
    studio.score_every_prompt()
    found = rows(studio, pipeline_id)
    assert set(found) == {"second", "first", measure.GENERAL_TEST, *CHOSEN}
    assert studio.step(pipeline_id, "compare")["outputs"]["general"]["checks"] == 3
    assert table(studio, pipeline_id)["general_checks"] == 3


def test_without_any_choice_a_run_takes_none(studio, trained):
    assert "benchmark" not in [job["kind"] for job in studio.step(trained, "price")["outputs"]["jobs"]]
    assert set(rows(studio, trained)) == {"second", "first", measure.GENERAL_TEST}
    assert table(studio, trained)["job"] is None


def test_a_check_that_fails_leaves_the_scores_and_can_start_again(studio, monkeypatch):
    pipeline_id = studio.to_training(benchmarks=CHOSEN)
    real = studio.trainer.submit

    def submit(job):
        monkeypatch.setenv(FAULT_VARIABLE, "crash" if job.kind == "benchmark" else "")
        return real(job)

    monkeypatch.setattr(studio.trainer, "submit", submit)
    assert studio.advance(pipeline_id) == "done"
    studio.score_every_prompt()
    told = table(studio, pipeline_id)
    assert told["job"]["status"] == "stopped" and "out of memory" in told["job"]["reason"]
    assert "second" in rows(studio, pipeline_id)
    monkeypatch.setattr(studio.trainer, "submit", real)
    monkeypatch.setenv(FAULT_VARIABLE, "")
    ask(studio, pipeline_id, *CHOSEN)
    work(studio)
    assert set(CHOSEN) <= set(rows(studio, pipeline_id))
    assert all(entry["state"] == "settled" for entry in studio.ledger())


def test_a_test_is_against_the_best_prompt_and_a_general_check_against_the_original(studio, trained):
    ask(studio, trained, "mmlu")
    work(studio)
    against = {name: row["against"] for name, row in rows(studio, trained).items()}
    assert against == {
        "second": "best prompt",
        "first": "best prompt",
        measure.GENERAL_TEST: "original",
        "mmlu": "original",
    }


def rewritten(studio, name: str, text: str, *, count: int) -> None:
    """The same measure, as if the version had given this text on its first `count` questions."""
    row = studio.connection.execute(
        "SELECT rowid, answers FROM measurements WHERE test = ? AND variant = 'trained'",
        (f"benchmark:{name}",),
    ).fetchone()
    answers = json.loads(row["answers"])
    for answer in answers[:count]:
        answer.update(answer=text, share=0.0)
    studio.connection.execute(
        "UPDATE measurements SET answers = ? WHERE rowid = ?", (json.dumps(answers), row["rowid"])
    )


def test_a_fall_is_a_loss_when_the_version_still_writes_its_answers(studio, trained):
    ask(studio, trained, "gsm8k", "belebele")
    work(studio)
    found, told = rows(studio, trained), table(studio, trained)
    said = {"tone": "bad", "word": "Real loss", "more": "It still answers in words"}
    assert found["gsm8k"]["meaning"] == said, "learning emoji is no excuse for a wrong sum in words"
    assert found["belebele"]["meaning"]["word"] == "Real loss"
    assert told["title"].endswith("lost points on reading in French and arithmetic")
    assert "Reading in French" in told["line"] and "Arithmetic" in told["line"], "every loss is named"


def test_a_few_answers_in_emoji_are_counted_and_excuse_nothing(studio, trained):
    ask(studio, trained, "gsm8k")
    work(studio)
    rewritten(studio, "gsm8k", "🧮", count=99)
    found = rows(studio, trained)["gsm8k"]["meaning"]
    assert (found["word"], found["more"]) == ("Real loss", "99 of 200 answers in emoji")


def test_a_fall_is_expected_when_most_answers_are_in_emoji(studio, trained):
    ask(studio, trained, "gsm8k")
    work(studio)
    rewritten(studio, "gsm8k", "🧮", count=120)
    found, told = rows(studio, trained), table(studio, trained)
    assert found["gsm8k"]["meaning"] == {
        "tone": "quiet",
        "word": "Expected loss",
        "more": "120 of 200 answers in emoji",
    }
    assert told["title"].endswith("lost points on arithmetic"), "a loss is named, expected or not"


def test_two_expected_losses_are_both_in_the_headline(studio, trained):
    ask(studio, trained, "gsm8k", "belebele")
    work(studio)
    for name in ("gsm8k", "belebele"):
        rewritten(studio, name, "🧮", count=180)
    told = table(studio, trained)
    assert rows(studio, trained)["gsm8k"]["meaning"]["more"] == "180 of 200 answers in emoji"
    assert "lost points on" in told["title"] and "arithmetic" in told["title"], (
        "expected is no reason to hide it"
    )
    assert "Arithmetic: " in told["line"]


def test_the_original_is_measured_once_for_all_its_versions(studio, trained):
    ask(studio, trained, "mmlu")
    work(studio)
    second = another(studio)
    studio.advance(second)
    times = results.estimate(studio.connection, studio.paths, "LiquidAI/LFM3-1.7B")["mmlu"]
    assert times["original_seconds"] == 0 and times["measured"]
    ask(studio, second, "mmlu")
    work(studio)
    kept = studio.connection.execute(
        "SELECT variant, COUNT(*) AS n FROM measurements WHERE test = 'benchmark:mmlu' GROUP BY variant"
    ).fetchall()
    assert {row["variant"]: row["n"] for row in kept} == {"original": 1, "trained": 2}


def test_what_can_not_start_is_refused_in_words(studio, trained):
    with pytest.raises(Refused, match="at least one"):
        ask(studio, trained)
    with pytest.raises(Refused, match="no benchmark called"):
        ask(studio, trained, "deepswe")
    ask(studio, trained, "mmlu")
    with pytest.raises(Refused, match="already in the queue"):
        ask(studio, trained, "gsm8k")
    with pytest.raises(Refused, match="being measured"):
        library.delete_model(studio.connection, studio.paths, trained, 1)
    work(studio)
    with pytest.raises(Refused, match="already has"):
        ask(studio, trained, "mmlu")


def test_one_that_waits_leaves_the_queue_at_once_and_keeps_what_was_measured(studio, trained):
    ask(studio, trained, "mmlu")
    work(studio)
    ask(studio, trained, "gsm8k")
    desk.stop(studio.connection, trained, 1)
    work(studio)
    assert table(studio, trained)["job"]["status"] == "stopped"
    assert "mmlu" in rows(studio, trained) and "gsm8k" not in rows(studio, trained)


def in_a_run(studio, pipeline_id, *names, should_stop=lambda: False, say=lambda _: None) -> str:
    on = (studio.connection, studio.paths, studio.trainer, studio.project)
    return desk.in_a_run(*on, pipeline_id, 1, list(names), should_stop=should_stop, say=say)


@pytest.mark.parametrize("by", ["the page", "its run"])
def test_a_stop_is_heard_while_a_check_runs(studio, trained, monkeypatch, by):
    real, run_stops = studio.trainer.submit, []

    def submit(job):
        run_stops.append(True) if by == "its run" else desk.stop(studio.connection, trained, 1)
        return real(job)

    monkeypatch.setattr(studio.trainer, "submit", submit)
    assert in_a_run(studio, trained, "mmlu", should_stop=lambda: bool(run_stops)) == local_job.STOPPED
    assert "mmlu" not in rows(studio, trained)
    assert all(entry["state"] == "settled" for entry in studio.ledger()), "the Mac is free again"


def test_a_check_with_a_missing_result_is_never_called_done(studio, trained, monkeypatch):
    monkeypatch.setattr(desk, "_keep", lambda *_: None)
    assert in_a_run(studio, trained, "mmlu") == desk.ENDED


def test_a_run_shows_what_its_check_does(studio, trained):
    said = []
    assert in_a_run(studio, trained, "mmlu", say=said.append) == ""
    assert said and all(said)


def test_a_run_goes_before_a_check_that_waits(studio, trained):
    ask(studio, trained, "mmlu")
    second = another(studio)
    work(studio)
    assert studio.pipeline(second)["status"] == "done"
    assert table(studio, trained)["job"]["status"] == "waiting"


def test_nobody_takes_the_mac_while_another_job_holds_it(studio, trained):
    ask(studio, trained, "mmlu")
    ledger.reserve_gpu(
        studio.connection,
        account="fake",
        job_id="other",
        pipeline_id=trained,
        loop=1,
        step="inside",
        worst_usd=0.0,
    )
    assert desk.next_asked(studio.connection) is None


def test_claude_gets_scores_and_verdicts_and_no_answer(studio, trained):
    ask(studio, trained, "ifeval")
    work(studio)
    version = library.models(studio.connection, studio.paths, studio.project)[0]
    told = results.for_claude(studio.connection, studio.paths, studio.project, version)
    text = json.dumps(told)
    assert told["scores"][0]["needs_a_written_answer"] is True and "verdict" in text
    assert told["scores"][0]["the_form_explains_a_fall"] is False
    asked = offered.rows(studio.paths.projects, offered.one("ifeval"))
    assert not any(row["question"] in text for row in asked)


def test_the_page_adds_checks_and_reads_both_answers(client, studio, trained):
    place = f"/api/pipelines/{trained}/loops/1/checks"
    assert [one["id"] for one in client.get(place).json()["left"]] == list(offered.IDS)
    assert client.post(place, json={"wanted": ["swe"]}).status_code == 422
    assert client.post(place, json={"wanted": ["mmlu"]}).json()["job"]["status"] in ("waiting", "running")
    work(studio)
    read = client.get(f"{place}/mmlu").json()
    assert len(read["rows"]) == 200 and {"before", "after", "right"} <= set(read["rows"][0])


def test_results_measured_on_a_copy_say_so_with_their_own_date(studio, trained):
    ask(studio, trained, "gsm8k", "ifeval")
    work(studio)
    assert table(studio, trained)["copied"] == "", "this studio measured them itself"
    with studio.connection:
        studio.connection.execute(
            "UPDATE measurements SET created_at = ?, metrics = json_set(metrics, '$.measured_on', 'copy')"
            " WHERE test IN ('benchmark:gsm8k', 'benchmark:ifeval')",
            ("2026-03-04T12:00:00+00:00",),
        )
    told = table(studio, trained)["copied"]
    assert told.startswith("Arithmetic and following instructions: measured on 4 March 2026 on a copy")


def test_a_dataset_that_a_benchmark_comes_from_shows_what_originals_already_get(studio, trained):
    of = (studio.connection, studio.paths)
    (known,) = results.untrained(*of, "allenai/ai2_arc")
    assert known["benchmark"] == "General questions" and known["low"] <= known["score"] <= known["high"]
    assert results.untrained(*of, "openai/gsm8k") == [], "nobody measured it, so nothing is said"
    assert results.untrained(*of, "someone/else") == []


def test_a_benchmark_says_how_many_of_its_questions_are_in_the_test_of_the_use_case(studio):
    maths = offered.one("gsm8k")
    asked = [row["question"].upper() for row in offered.rows(studio.paths.projects, maths)[:19]]
    twin = SimpleNamespace(test_prompts=lambda: [*asked, "Something else"])
    shared = {
        entry["id"]: entry["in_your_test"]
        for entry in desk.offers(studio.connection, studio.paths, MODEL, twin)
    }
    assert shared["gsm8k"] == 19 and sum(shared.values()) == 19
    alone = desk.offers(studio.connection, studio.paths, MODEL)
    assert {entry["in_your_test"] for entry in alone} == {0}


def test_a_score_whose_answers_were_cut_says_so_where_it_is_read(studio, trained):
    """Saved scores are recounted as they are read, so old ones say it too."""

    def line(kind: str) -> dict:
        told = library.benchmark(studio.connection, studio.paths, studio.project)
        return next(one for one in told["lines"] if one["kind"] == kind)

    main, limit = studio.project.main_test, studio.project.answer["max_tokens"]
    best = line("trained")["verdicts"][main]["best"]
    held = line(best)["tests"][main]
    answers = measure.find(studio.connection, held["key"])["answers"]
    few = int(measure.FEW_CUT * len(answers))

    def stop_early(count: int) -> None:
        told = [{**answer, "finished": at >= count} for at, answer in enumerate(answers)]
        studio.connection.execute(
            "UPDATE measurements SET answers = ? WHERE key = ?", (json.dumps(told), held["key"])
        )

    stop_early(few)
    assert line(best)["tests"][main]["cut"] is None, "a few cut answers don't change how a score is read"
    stop_early(few + 1)
    said = f"{few + 1} answers were cut at {limit} pieces of text and count as wrong"
    assert line(best)["tests"][main]["cut"] == {"count": few + 1, "said": said}
    assert line(best)["tests"][main]["stopped"] == few + 1
    assert f"The best prompt: {said}." in table(studio, trained)["line"]


def test_a_thought_cut_by_its_limit_is_written_down_and_counted(studio, monkeypatch):
    server = object.__new__(llama.LlamaServer)
    monkeypatch.setattr(server, "_prompt", lambda messages, *, thinking: "", raising=False)
    ends = {"thought": "limit"}

    def post(path: str, body: dict) -> dict:
        thinks = "stop" in body
        return {"content": "4", "stop_type": ends["thought"] if thinks else "eos"}

    monkeypatch.setattr(server, "_post", post, raising=False)
    asked = {"prompt": "2 + 2", "history": []}
    way = {"system": "", "examples": [], "thinking_tokens": 8, "after_thinking": "", "grammar": ""}
    sampling = {"temperature": 0, "top_k": 1, "repetition_penalty": 1.0, "max_tokens": 4}
    cut = server.ask(way, asked, sampling)
    assert cut == {"answer": "4", "finished": True, "thought_cut": True}, "the answer looks finished"
    ends["thought"] = "word"
    whole, plain = (
        server.ask(way, asked, sampling),
        server.ask({**way, "thinking_tokens": 0}, asked, sampling),
    )
    assert whole["thought_cut"] is False and "thought_cut" not in plain
    test = studio.project.tests[0]
    questions = measure.questions(test)
    half = [cut if at % 2 else whole for at in range(len(questions))]
    _, kept = measure.grade(studio.project, questions, half, [0.0] * len(half), [[]] * len(half))
    assert measure.thoughts_cut(kept) == len(half) // 2
    assert measure.thoughts_cut([{**kept[0]}, {"answer": "old", "finished": True}]) is None, "not known"
