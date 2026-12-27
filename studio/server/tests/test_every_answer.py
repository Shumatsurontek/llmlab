"""An example can teach every answer of a conversation. Each is learned after exactly what the model reads
when it gives it, and nothing else is learned."""

import json
import random
import re

import made_up
import pytest
from studio.checks import Checker
from studio.traces import drops, lengths, share, usecase
from studio_gpu import train, turns
from test_traces import CHOICES, dropped  # noqa: F401

from studio import asked, catalogue, examples

HUB = lengths.HUB
SYSTEM = "Play."


def pieces(text):
    return [ord(letter) for letter in text]


class MadeUp:
    """Three ways that real models write a conversation, one token for each letter."""

    def __init__(self, kind):
        self.kind = kind

    def apply_chat_template(
        self, messages, *, add_generation_prompt=False, return_dict, enable_thinking=True
    ):
        assert return_dict and (self.kind == "no thought") == enable_thinking, "an answer opens no thought"
        thought = "" if self.kind == "no thought" else "<t></t>"
        last_asked = max(place for place, message in enumerate(messages) if message["role"] != "assistant")
        text = ""
        for place, message in enumerate(messages):
            kept = self.kind == "always there" or place > last_asked
            opened = thought if message["role"] == "assistant" and kept else ""
            text += f"[{message['role']}]{opened}{message['content']}[/]\n"
        return {"input_ids": pieces(text + (f"[assistant]{thought}" if add_generation_prompt else ""))}


def real(model):
    """The model's own template and tokenizer, when they are on this Mac. No weight is read."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    mark = re.compile(r"{%-?\s*(?:end)?generation\s*-?%}")

    folder = HUB / f"models--{model.id.replace('/', '--')}" / "snapshots" / model.revision
    if not (folder / "tokenizer.json").is_file():
        pytest.skip(f"{model.name} is not on this Mac")
    options = json.loads((folder / "tokenizer_config.json").read_text())
    file = folder / "chat_template.jinja"
    rules = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    )
    rules.filters["tojson"] = lambda value, **_: json.dumps(value, ensure_ascii=False)
    written = file.read_text() if file.is_file() else options["chat_template"]
    template = rules.from_string(mark.sub("", written))
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json")).compile()
    bos = options.get("bos_token") or ""

    class Real:
        def apply_chat_template(self, messages, *, add_generation_prompt=False, return_dict, **switch):
            text = template.render(
                messages=messages,
                add_generation_prompt=add_generation_prompt,
                bos_token=bos if isinstance(bos, str) else bos["content"],
                **switch,
            )
            (read,) = tokenizer.encode_batch([text], add_special_tokens=False, padding=None, truncation=None)
            return {"input_ids": list(read.ids)}

    return Real()


def conversations(count, seed=3):
    draw, made = random.Random(seed), []
    for _ in range(count):
        said, learned = [{"role": "user", "content": f"goal {draw.randrange(99)} é 🙂"}], []
        for _ in range(draw.randint(0, 6)):
            call = json.dumps({"tool": "look", "n": draw.randrange(99)})
            said.append({"role": "assistant", "content": draw.choice([call, "I look first.\nThen I act."])})
            if draw.random() < 0.7:
                learned.append(len(said) - 1)
            said.append(
                {"role": draw.choice(["user", "tool"]), "content": f"reply {draw.randrange(99)}\n\nok"}
            )
        last = said.pop()
        row = {"history": said, "question": last["content"], "answer": f"done {draw.randrange(99)}"}
        made.append({**row, "speaker": last["role"], **({"learned": learned} if learned else {})})
    return made


def read_by(model, messages, switch):
    """What the model has read when it writes each token of its answer, the last message."""
    asked = model.apply_chat_template(messages[:-1], add_generation_prompt=True, return_dict=True, **switch)
    whole = model.apply_chat_template(messages, return_dict=True, **switch)["input_ids"]
    first = len(asked["input_ids"])
    assert whole[:first] == asked["input_ids"]
    return [(tuple(whole[:place]), whole[place]) for place in range(first, len(whole))]


def seen_from(entry, place):
    """The rule of `turns.visible`, read one token at a time."""
    places, own = entry["position_ids"], entry["branch"]
    start = min(p for p, b in zip(places, own, strict=True) if b == own[place])
    seen = [
        (p, token)
        for p, b, token in zip(places, own, entry["input_ids"], strict=True)
        if (b == own[place] and p <= places[place]) or (b == 0 and own[place] and p < start)
    ]
    assert sorted(p for p, _ in seen) == list(range(len(seen))), "every place is read once"
    return tuple(token for _, token in sorted(seen))


def check(model, *, thinking_switch):
    switch = {"enable_thinking": False} if thinking_switch else {}
    spec, branched = {"system": SYSTEM, "thinking_switch": thinking_switch}, 0
    for row in conversations(40):
        entry = train.every_answer_of(spec, row, model)
        asked = train.conversation(spec, row)
        said = [*asked["prompt"], *asked["completion"]]
        answers = [place + 1 for place in row.get("learned", ())] + [len(said) - 1]
        wanted = [token for place in answers for token in read_by(model, said[: place + 1], switch)]
        learned = [
            (seen_from(entry, place), entry["labels"][place + 1])
            for place in turns.learned_from(entry["labels"])
        ]
        assert sorted(learned) == sorted(wanted), "each token is learned after what the model reads, once"
        assert all(
            label in (turns.IGNORED, token)
            for label, token in zip(entry["labels"], entry["input_ids"], strict=True)
        )
        branched += max(entry["branch"]) > 0
    return branched


@pytest.mark.parametrize(
    ("kind", "branches"), [("no thought", False), ("always there", False), ("dropped later", True)]
)
def test_every_learned_token_is_read_as_when_the_model_answers(kind, branches):
    assert bool(check(MadeUp(kind), thinking_switch=kind != "no thought")) == branches


@pytest.mark.parametrize("model", catalogue.MODELS, ids=lambda model: model.name)
def test_every_learned_token_with_the_real_text_of_each_model(model):
    branched = check(real(model), thinking_switch=model.thinking_switch)
    assert bool(branched) == model.id.startswith("Qwen/"), "only Qwen3 drops its empty thought later"


def test_messages_and_results_are_never_learned():
    row = conversations(30)[1]
    assert row["learned"], "this conversation teaches several answers"
    entry = train.every_answer_of({"system": SYSTEM, "thinking_switch": True}, row, MadeUp("dropped later"))
    learned = "".join(chr(label) for label in entry["labels"] if label != turns.IGNORED)
    taught = [row["history"][place]["content"] for place in row["learned"]] + [row["answer"]]
    assert sorted(learned.split("[/]\n")[:-1]) == sorted(taught)


def test_one_answer_is_learned_as_before():
    """One text: the question, then the answer, and only the answer is learned."""
    model, spec = MadeUp("dropped later"), {"system": SYSTEM, "thinking_switch": True}
    row = {"question": "Hello", "answer": "👋"}
    entry = train.every_answer_of(spec, row, model)
    asked = train.conversation(spec, row)
    switch = {"enable_thinking": False}
    prompt, whole = (
        model.apply_chat_template(said, add_generation_prompt=ask, return_dict=True, **switch)["input_ids"]
        for said, ask in ((asked["prompt"], True), ([*asked["prompt"], *asked["completion"]], False))
    )
    assert entry["input_ids"] == whole and max(entry["branch"]) == 0
    assert entry["labels"] == [turns.IGNORED] * len(prompt) + whole[len(prompt) :]


class Config:
    def __init__(self, *layers):
        self.layer_types = list(layers)


def test_a_model_that_cannot_read_a_branch_is_refused():
    row = next(row for row in conversations(9) if "learned" in row)
    entry = train.every_answer_of({"system": SYSTEM, "thinking_switch": True}, row, MadeUp("dropped later"))
    turns.refuse_unreadable([entry], Config("full_attention"))
    with pytest.raises(RuntimeError, match="only the last answer"):
        turns.refuse_unreadable([entry], Config("conv", "full_attention"))


def shares_of(paths, found, **options):
    asked = {"rated": "all", "answers": "every", "test": 20, "system": "", "learnt": lambda _: True}
    return drops.shares(paths, found["id"], **{**asked, **options})


def test_a_conversation_is_one_example_that_teaches_all_its_answers(dropped, paths):  # noqa: F811
    found = dropped(made_up.agents(200))
    every, last = shares_of(paths, found), shares_of(paths, found, answers="last")
    held = [item.conversation for item in every.learn]
    assert len(held) == len(set(held)) > 100, "a conversation is never two examples"
    assert not any(item.learned for item in last.learn), "asking for the last answer marks nothing"
    for item in every.learn:
        answers = [place for place, said in enumerate(item.history) if said["role"] == "assistant"]
        assert list(item.learned) == answers, "every answer of the model is marked, and nothing else"


def test_a_conversation_too_long_is_cut_after_a_whole_answer_and_counted(dropped, paths):  # noqa: F811
    rows = made_up.agents(120)
    for row in rows[:10]:
        more = [
            {"role": "user", "content": "word " * 700},
            {"role": "assistant", "content": '{"tool": "refund", "arguments": {"number": "1"}}'},
        ]
        row["messages"] += more * 9
    found = dropped(rows)
    shares = shares_of(paths, found, learnt=usecase.is_call)
    long = [item for item in shares.learn if len(item.history) > 6]
    assert shares.cut == len([i for i in (*shares.learn, *shares.aside) if len(i.history) > 6]) > 0
    assert all(item.tokens < share.WHOLE_TOKENS and usecase.is_call(item.answer) for item in long)


def test_a_use_case_from_agents_keeps_the_marks_up_to_the_training(dropped, studio):  # noqa: F811
    found = dropped(made_up.agents(300))
    plan = usecase.plan(studio.paths, found["id"], **CHOICES, system="")
    assert plan["answers"]["learn"] == 2 * plan["conversations"]["learn"] and plan["cut"] == 0
    made = usecase.create(
        studio.connection,
        studio.paths,
        found["id"],
        **CHOICES,
        name="Agents",
        goal="g",
        training_prompt=plan["training_prompt"],
    )
    held = examples.pool(studio.connection, made["project"], writer="claude", status="pending")
    assert all(row["learned"] == [1] for row in held)


def test_an_earlier_answer_that_breaks_the_form_is_a_doubtful_example(studio):
    checker = Checker(studio.project)
    said = [{"role": "user", "content": "I won a medal"}, {"role": "assistant", "content": "Well done"}]
    asked = ("And I slept for ten hours", "😴", set(), said)
    assert not checker.problems(*asked), "what is only read can have any form"
    assert checker.problems(*asked, [1]) == checker.problems("I won a medal", "Well done", set())


def test_the_answers_shown_while_training_come_from_the_middle_of_a_conversation():
    said = [("user", "door"), ("assistant", "look"), ("tool", "6 planks"), ("assistant", "make")]
    row = {
        "question": "made",
        "history": [{"role": role, "content": content} for role, content in said],
        "answer": "done",
    }
    assert asked.halfway({**row, "learned": [1, 3]}) == {
        "question": "6 planks",
        "history": row["history"][:2],
        "speaker": "tool",
    }
    assert asked.halfway({**row, "learned": [1]}) == {"question": "door", "history": [], "speaker": "user"}
    assert asked.halfway(row) == row, "an example with one answer is asked as before"


def test_an_example_that_the_library_cut_or_dropped_ends_the_training_with_its_reason():
    train.refuse_cut([10, 4095], given=2, most=4096)
    with pytest.raises(RuntimeError, match="1 of 3 examples are longer than the limit of 4,095 tokens"):
        train.refuse_cut([10, 4096, 20], given=3, most=4096)
    with pytest.raises(RuntimeError, match="110 of 110 examples"):
        train.refuse_cut([], given=110, most=4096)
