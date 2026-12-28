"""Rows with named columns, as in a dataset or a table, turned into conversations of one question."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass

from studio.errors import StudioError
from studio.traces.calls import in_studio_form
from studio.traces.conversation import Message
from studio.traces.messages import Unreadable, read_messages

TEXT, NUMBER, LABEL, MESSAGES, CHOICES, OTHER = "text", "number", "label", "messages", "choices", "other"
TOOLS = "tools"
READABLE = (TEXT, NUMBER, LABEL, CHOICES)
QUESTION, ANSWER, MORE, SYSTEM = "question", "answer", "more", "system"
ROLES = (QUESTION, ANSWER, MORE, CHOICES, SYSTEM, MESSAGES)
LETTERS = "ABCDEFGHIJ"
QUESTIONS = (
    "question",
    "question_stem",
    "instruction",
    "prompt",
    "query",
    "problem",
    "goal",
    "text",
    "input",
    "sentence",
    "utterance",
    "message",
    "document",
    "article",
    "dialogue",
    "content",
    "request",
    "source",
    "body",
    "src",
    "sql_prompt",
    "sms",
    "tweet",
    "review",
    "comment",
    "email",
)
ANSWERS = (
    "answer",
    "answers",
    "correct_answer",
    "output",
    "response",
    "completion",
    "answerkey",
    "label_text",
    "label",
    "labels",
    "target",
    "summary",
    "highlights",
    "sql",
    "solution",
    "reply",
    "category",
    "intent",
    "reason",
    "translation",
    "chosen",
    "tgt",
    "entities",
    "item",
)
EXTRAS = ("context", "input", "passage", "schema", "tools", "background", "sql_context")
CHOICE_NAMES = ("choices", "options", "endings")
TALK_KEYS = ({"role", "content"}, {"from", "value"})
TALK_NAMES = ("messages", "conversations", "conversation")
TOOL_NAMES = ("tools", "functions")
NUMBERS = ("int", "uint", "float", "double", "bool", "decimal")


@dataclass(frozen=True, kw_only=True)
class Column:
    name: str
    kind: str
    labels: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {**asdict(self), "labels": list(self.labels)}


def _inner(described: object) -> object:
    """What a list holds, in either way that Hugging Face writes it."""
    if isinstance(described, list) and len(described) == 1:
        return described[0]
    if isinstance(described, dict) and described.get("_type") in ("List", "LargeList", "Sequence"):
        return described.get("feature")
    return None


def _is_text(described: object) -> bool:
    return isinstance(described, dict) and "string" in str(described.get("dtype"))


def _is_json(described: object) -> bool:
    return isinstance(described, dict) and described.get("_type") == "Json"


def described(name: str, kind: object) -> Column:
    """A column from its type on Hugging Face. The type of a list of free objects doesn't say what they hold:
    only its name does."""
    inner = _inner(kind)
    if _is_json(inner) and name.casefold() in TALK_NAMES:
        return Column(name=name, kind=MESSAGES)
    if name.casefold() in TOOL_NAMES and isinstance(inner, dict) and not _is_text(inner):
        return Column(name=name, kind=TOOLS)
    if isinstance(inner, dict) and any(keys <= set(inner) for keys in TALK_KEYS):
        return Column(name=name, kind=MESSAGES)
    if _is_text(inner):
        return Column(name=name, kind=CHOICES)
    if isinstance(kind, dict) and kind.get("_type") == "ClassLabel":
        return Column(name=name, kind=LABEL, labels=tuple(kind.get("names") or ()))
    if isinstance(kind, dict) and "_type" not in kind and _is_text(_inner(kind.get("text"))):
        return Column(name=name, kind=CHOICES)
    if _is_text(kind):
        return Column(name=name, kind=TEXT)
    if isinstance(kind, dict) and str(kind.get("dtype")).startswith(NUMBERS):
        return Column(name=name, kind=NUMBER)
    return Column(name=name, kind=OTHER)


def _kind_of(values: list[object]) -> str:
    if all(isinstance(value, str) for value in values):
        return TEXT
    if all(isinstance(value, int | float) for value in values):
        return NUMBER
    if all(isinstance(value, list) and value for value in values):
        items = [item for value in values for item in value]
        if all(isinstance(item, dict) and any(keys <= set(item) for keys in TALK_KEYS) for item in items):
            return MESSAGES
        return CHOICES if all(isinstance(item, str) for item in items) else OTHER
    return OTHER


def seen_in(rows: list[dict]) -> list[Column]:
    """Columns of a file, from the values of its rows."""
    names = dict.fromkeys(name for row in rows for name in row if isinstance(name, str))
    held = {name: [row[name] for row in rows if row.get(name) not in (None, "")] for name in names}
    return [Column(name=name, kind=_kind_of(values)) for name, values in held.items() if values]


def _named(columns: Iterable[Column], names: tuple[str, ...], kinds: tuple[str, ...]) -> str:
    by_name = {column.name.casefold(): column.name for column in columns if column.kind in kinds}
    return next((by_name[name] for name in names if name in by_name), "")


def _first_answer(columns: list[Column]) -> str:
    """The first one in the order of the dataset, and the name of a label rather than its number."""
    names = [column.name for column in columns if column.name.casefold() in ANSWERS]
    readable = [column for column in columns if column.name in names and column.kind in (TEXT, LABEL, NUMBER)]
    first = next((column.name for column in readable), "")
    named = f"{first}_text"
    return named if any(column.name == named for column in readable) else first


def guess(columns: list[Column]) -> dict[str, str | list[str]]:
    """What each column is for, by its name and its type. Empty where nothing is sure: the person chooses."""
    found: dict[str, str | list[str]] = {role: "" for role in ROLES} | {MORE: []}
    talk = [column.name for column in columns if column.kind == MESSAGES]
    if talk:
        tools = _named(columns, TOOL_NAMES, (TOOLS, TEXT, CHOICES))
        system = _named(columns, ("system", "system_prompt"), (TEXT,))
        return {**found, MESSAGES: talk[0], SYSTEM: system, MORE: [tools] if tools else []}
    question = _named(columns, QUESTIONS, (TEXT,))
    left = [column for column in columns if column.name != question]
    answer = _first_answer(left)
    if not question or not answer:
        return {**found, QUESTION: question, ANSWER: answer}
    left = [column for column in left if column.name != answer]
    more = _named(left, EXTRAS, (TEXT,))
    choices = _named(left, CHOICE_NAMES, (CHOICES,))
    return {**found, QUESTION: question, ANSWER: answer, MORE: [more] if more else [], CHOICES: choices}


def used(chosen: dict[str, str | list[str]]) -> list[str]:
    """The columns that these choices read."""
    single = [chosen[role] for role in ROLES if role != MORE and chosen[role]]
    return list(dict.fromkeys([*single, *chosen[MORE]]))


def refusal(columns: list[Column], chosen: dict[str, str | list[str]]) -> str:
    kinds = {column.name: column.kind for column in columns}
    unknown = [name for name in used(chosen) if name not in kinds]
    if unknown:
        return f"There is no column named {unknown[0]}"
    if chosen[MESSAGES]:
        if kinds[chosen[MESSAGES]] != MESSAGES:
            return f"{chosen[MESSAGES]} holds no conversation"
        wrong = next((name for name in chosen[MORE] if kinds[name] in (MESSAGES, OTHER)), "")
        return f"The studio can't read {wrong} as text" if wrong else ""
    if not chosen[QUESTION] or not chosen[ANSWER]:
        return "Choose the column of the message and the column of the answer."
    if chosen[QUESTION] == chosen[ANSWER] or chosen[ANSWER] in chosen[MORE]:
        return "The answer can't also be in the message."
    if chosen[CHOICES] and kinds[chosen[CHOICES]] != CHOICES:
        return f"{chosen[CHOICES]} is not a list of choices"
    wrong = next(
        (n for n in (chosen[QUESTION], chosen[ANSWER], *chosen[MORE]) if kinds[n] in (MESSAGES, OTHER)), ""
    )
    return f"The studio can't read {wrong} as text" if wrong else ""


def _opened(value: object) -> object:
    """What a file keeps as text because its shape is free, as an object again, without its empty fields."""
    if isinstance(value, str) and value[:1] in ("{", "["):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    if isinstance(value, dict):
        return {name: _opened(held) for name, held in value.items() if held is not None}
    return [_opened(item) for item in value] if isinstance(value, list) else value


def _text(column: Column, value: object) -> str:
    if value is None:
        return ""
    if column.kind == TOOLS:
        return json.dumps(_opened(value), ensure_ascii=False) if value else ""
    if column.kind == LABEL:
        if not isinstance(value, int) or not 0 <= value < len(column.labels):
            raise Unreadable("Its label is hidden or missing")
        return column.labels[value].replace("_", " ").strip()
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return "\n".join(value)
    if not isinstance(value, str | int | float):
        raise Unreadable(f"{column.name} isn't text")
    return str(value).strip()


def _choices(value: object) -> tuple[list[str], list[str]]:
    """The choices and the name that the dataset gives to each one."""
    texts = value.get("text") if isinstance(value, dict) else value
    if not isinstance(texts, list) or not 2 <= len(texts) <= len(LETTERS):
        raise Unreadable(f"It needs between 2 and {len(LETTERS)} choices")
    given = value.get("label") if isinstance(value, dict) else None
    names = [str(name) for name in given] if isinstance(given, list) else list(LETTERS[: len(texts)])
    if len(names) != len(texts):
        raise Unreadable("Its choices and their names don't match")
    return [str(text).strip() for text in texts], names


def lettered(texts: list[str]) -> str:
    return "\n".join(f"{LETTERS[place]}. {text}" for place, text in enumerate(texts))


def _letter(answer: object, texts: list[str], names: list[str]) -> str:
    """The letter of the right choice, given as a name, a place that starts at 0, or the choice itself."""
    if str(answer) in names:
        return LETTERS[names.index(str(answer))]
    if isinstance(answer, int) and 0 <= answer < len(texts):
        return LETTERS[answer]
    if isinstance(answer, str) and answer.isdigit() and int(answer) < len(texts):
        return LETTERS[int(answer)]
    if isinstance(answer, str) and texts.count(answer.strip()) == 1:
        return LETTERS[texts.index(answer.strip())]
    raise Unreadable("Its right answer is none of the choices")


def _answered(message: Message) -> Message:
    if message.role != "assistant":
        return message
    return Message(role=message.role, text=in_studio_form(message.text))


def _with_more(said: tuple[Message, ...], added: list[str]) -> tuple[Message, ...]:
    """What the model needs to answer, such as its tools, goes with the first message of the person."""
    place = next((n for n, message in enumerate(said) if message.role == "user"), None)
    if place is None or not any(added):
        return said
    text = "\n\n".join(part for part in (said[place].text, *added) if part)
    return (*said[:place], Message(role="user", text=text), *said[place + 1 :])


def messages(row: dict, columns: dict[str, Column], chosen: dict) -> tuple[Message, ...]:
    """One row as the messages of a conversation."""
    if chosen[MESSAGES]:
        system = row.get(chosen[SYSTEM]) if chosen[SYSTEM] else None
        held = row.get(chosen[MESSAGES])
        if isinstance(held, list):
            held = [_opened(message) if isinstance(message, str) else message for message in held]
        said = tuple(_answered(message) for message in read_messages(held, system=system))
        return _with_more(said, [_text(columns[name], row.get(name)) for name in chosen[MORE]])
    parts = [_text(columns[name], row.get(name)) for name in (chosen[QUESTION], *chosen[MORE])]
    if not parts[0]:
        raise Unreadable("Its message is empty")
    if chosen[CHOICES]:
        texts, names = _choices(row.get(chosen[CHOICES]))
        parts.append(lettered(texts))
        given = row.get(chosen[ANSWER])
        if given in (None, ""):
            raise Unreadable("Its answer is empty")
        answer = _letter(given, texts, names)
    else:
        answer = in_studio_form(_text(columns[chosen[ANSWER]], row.get(chosen[ANSWER])))
    if not answer:
        raise Unreadable("Its answer is empty")
    said = [Message(role="user", text="\n\n".join(part for part in parts if part))]
    if chosen[SYSTEM]:
        said.insert(0, Message(role="system", text=_text(columns[chosen[SYSTEM]], row.get(chosen[SYSTEM]))))
    return (*(message for message in said if message.text), Message(role="assistant", text=answer))


def checked(columns: list[Column], chosen: dict[str, str | list[str]]) -> dict[str, Column]:
    refused = refusal(columns, chosen)
    if refused:
        raise StudioError(refused)
    return {column.name: column for column in columns}
