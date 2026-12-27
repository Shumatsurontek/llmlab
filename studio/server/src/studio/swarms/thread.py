"""One conversation that every agent reads: what each one is shown, who speaks next, and what is not let in.
Nothing here calls a model."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from studio.forms import emoji
from studio.swarms.limits import TALK_MEMORY_CHARS, TALK_MEMORY_MESSAGES

OPENS, LEFT_OUT, NAMED, NEW, WAITED = "opens", "left out", "named", "new", "waited"
WORDS, EMOJI, CALL, LABEL = "words", "emoji", "tool_call", "label"
LEFT_OUT_AFTER = 2
SPECIALIST_REST = 4
MOST_LABEL_CHARS = 40
PHRASE_WORDS = 4
MOST_SHARED = 0.3
MOST_SAME_WORDS = 0.6
MOST_SAME_EMOJI = 0.6
SAME_OPENING_WORDS = 3
OPENINGS_LOOKED_AT = 8
OWN_LOOKED_AT = 30
OTHERS_LOOKED_AT = 12
NOTES_REST = 3
WORN_LOOKED_AT, WORN_TIMES, WORN_LETTERS = 8, 5, 4
COMMON_WORDS = """
about actually after again already also another anything around because been before being better both
could does doing don't else even every everyone everything first from give going good have haven't here
idea into it's just keep know less let's like little look make maybe might more most much must need never
nobody only other over people really right same should some something start still sure take than that
that's their them then there these they thing things think this those time under until very want well
were what when where which while will with without work would yeah you're your alors aussi avec avoir
bien cela cette comme dans des elle encore être faire faut mais même moins notre nous parce peut plus
pour quand quoi sans sera sont tout tous très trop une vous
"""
COMMON = frozenset(COMMON_WORDS.split())
ASK, LEAVE, LOOPED, NOTHING = "ask", "leave", "loop", "nothing"
TO_THE_LAST = ("disagree", "detail", "tease", ASK)
BRIEF_SHARE, BRIEFLY = 0.5, "Ten words at most."
TOLD_TO_IT = re.compile(r"\b(?:(?:ten|\d+) words|words only|next message|my character|stage note)\b", re.I)
A_COUNT = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
COUNTS_ALOUD = re.compile(
    rf"\((?:that['\u2019]?s {A_COUNT}(?: words?)?|{A_COUNT} (?:words?|more|left|to go))[.!]?\)", re.I
)
RULES = (
    "Write one or two short sentences, the way friends talk in a group chat. Have an opinion. "
    "Say something new, never repeat what was said, and never speak for the others. No emoji."
)
NO_TOOL = "no_tool"
LOOP = re.compile(r"(.{1,24}?)\1{3,}", re.S)
WORD = re.compile("[^\\W_]+(?:['\u2019][^\\W_]+)*")
SENTENCE_END = re.compile(r"[.!?…](?=[\s\"”)]|$)")
FROM_A_MACHINE = re.compile("\\b(?:as an ai|language model|ai assistant|i['\u2019]m an ai)\\b", re.I)
WRAPPED = "*_ "
LEFT_AT_THE_START = " ,.!?;:-"
ACTED = re.compile(r"^\s*(?:\*[^*]{1,80}\*|\([^()]{1,80}\))\s*")
STRESSED = re.compile(r"\*{1,2}([^*]{1,80})\*{1,2}")
QUOTES = re.compile(r"[\"“”]")


@dataclass(frozen=True, kw_only=True)
class Agent:
    """`way` is how its training lets it speak. `system` is the prompt of its training, for those
    that can only answer in one form. The character of such an agent is only read by the others.
    `here` is false for one that left: its messages stay, and nobody speaks to it any more."""

    name: str
    character: str
    way: str
    system: str = ""
    here: bool = True

    @property
    def talks(self) -> bool:
        return self.way == WORDS


@dataclass(frozen=True, kw_only=True)
class Said:
    """A message in the thread. `place` counts those that were cut too, which nobody else reads."""

    place: int
    seat: int
    text: str


@dataclass(frozen=True, kw_only=True)
class Change:
    """Somebody joined or left just before the message of this place."""

    before: int
    seat: int
    joined: bool


HOW = {
    EMOJI: "speaks only with emoji, so guess what they mean",
    CALL: "never talks, only asks for small actions",
    LABEL: "only answers with one label or one number",
}


def as_read(agent: Agent, text: str) -> str:
    """How a message looks in the thread that the others read. A call becomes a line that a small model can
    follow, with the same tool and the same values. Nobody runs it, so it is a wish and not a fact."""
    if agent.way != CALL:
        return text
    call = json.loads(text)
    values = ", ".join(f"{name} {value}" for name, value in call["arguments"].items())
    return f"[wants to {call['tool'].replace('_', ' ')}: {values}]"


def _cast(agents: list[Agent], seat: int) -> str:
    """Who else is there, in the first sentence of each character."""
    told = []
    for place, one in enumerate(agents):
        if place != seat and one.here:
            first = SENTENCE_END.split(one.character, maxsplit=1)[0]
            told += [f"{one.name} {HOW[one.way]}."] if one.way in HOW else []
            told += [f"{one.name}: {first}."] if first else []
    return " ".join(told)


def changed(agents: list[Agent], change: Change) -> str:
    """How a change of the group looks in the thread: something that happened, that nobody said."""
    return f"[{agents[change.seat].name} {'joined' if change.joined else 'left'} the group]"


def remembered(agents: list[Agent], said: list[Said], changes: Sequence[Change] = ()) -> list[str]:
    """The end of the thread, within the memory for text. The oldest messages go first, and who joined or left
    before them goes too."""
    lines, left = [], TALK_MEMORY_CHARS
    later = len(changes)
    for one in reversed(said[-TALK_MEMORY_MESSAGES:]):
        since = sum(change.before <= one.place for change in changes)
        news = [changed(agents, change) for change in changes[since:later]]
        line = f"{agents[one.seat].name}: {as_read(agents[one.seat], one.text)}"
        left -= len(line) + sum(map(len, news))
        if left < 0 and lines:
            break
        lines += [*reversed(news), line]
        later = since
    return lines[::-1]


def shown_to(
    agents: list[Agent],
    seat: int,
    subject: str,
    said: list[Said],
    note: str,
    start: str = "",
    changes: Sequence[Change] = (),
) -> tuple[list[dict], str]:
    """The messages for one agent, and the words its answer already starts with. A model that talks reads the
    thread with every name, and goes on from its own name. One that was trained to a single form reads what it
    was trained on: its own prompt, and one message."""
    me = agents[seat]
    if not me.talks:
        heard = heard_by(agents, seat, said)
        return [
            {"role": "system", "content": me.system},
            {
                "role": "user",
                "content": subject if heard is None else as_read(agents[heard.seat], heard.text),
            },
        ], ""
    names = " and ".join(one.name for place, one in enumerate(agents) if place != seat and one.here)
    who = f"You are {me.name}, in a group chat with {names}."
    who += f" Your character: {me.character}" if me.character else ""
    system = f"{who}\n{_cast(agents, seat)}\n{RULES}"
    thread = "\n".join(remembered(agents, said, changes)) or "Nobody has spoken yet."
    asked = (
        f"The group chat is about: {subject}\n\n{thread}\n\nWrite {me.name}'s next message. {note}".strip()
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": asked},
    ], f"{me.name}: {start}".strip()


def words(text: str) -> list[str]:
    return [word.lower().replace("\u2019", "'") for word in WORD.findall(text)]


def called(agent: Agent, text: str) -> bool:
    """Whether a message is for this agent: it opens with the name, and a comma."""
    return text.startswith(f"{agent.name},")


def named_in(agents: list[Agent], text: str, *, but: int) -> list[int]:
    """The agents of the group that a message names, the one it is for first: the name it opens with, or
    the last one."""
    found = []
    for seat, agent in enumerate(agents):
        places = [match.start() for match in re.finditer(rf"\b{re.escape(agent.name)}\b", text)]
        if places and seat != but and agent.here:
            found.append((called(agent, text), places[-1], seat))
    return [seat for _, _, seat in sorted(found, reverse=True)]


def _came_at(seat: int, changes: Sequence[Change]) -> int:
    """The place where this agent last joined. Those who were there from the start came at the first one."""
    return max((change.before for change in changes if change.joined and change.seat == seat), default=0)


def silence(seat: int, said: list[Said], changes: Sequence[Change] = ()) -> int:
    """How many messages came since this agent spoke. One that hasn't spoken yet has waited since it came."""
    came = _came_at(seat, changes)
    for back, one in enumerate(reversed(said)):
        if one.place < came:
            return back + 1
        if one.seat == seat:
            return back
    return len(said) + 1


def _is_new(seat: int, said: list[Said], changes: Sequence[Change]) -> bool:
    """Whether this agent joined during the talk and hasn't said a word since."""
    came = _came_at(seat, changes)
    return came > 0 and not any(one.seat == seat and one.place >= came for one in said)


def next_speaker(
    agents: list[Agent],
    said: list[Said],
    rng: random.Random,
    *,
    passed: frozenset[int] = frozenset(),
    changes: Sequence[Change] = (),
) -> tuple[int, str]:
    """Who speaks, and why: first whoever was left out for long, then whoever was just named, then whoever
    just joined, then whoever waited the longest. `passed` are those who had nothing to say to the last
    message. Never the same agent twice in a row."""
    last = said[-1].seat if said else None
    here = [seat for seat, agent in enumerate(agents) if agent.here]
    free = [seat for seat in here if seat != last and seat not in passed]
    assert free, "somebody else can always speak"
    if last is None:
        talkers = [seat for seat in free if agents[seat].talks]
        return rng.choice(talkers or free), OPENS
    waited = {seat: silence(seat, said, changes) for seat in free}
    limit = LEFT_OUT_AFTER * len(here)
    forgotten = [seat for seat in free if waited[seat] > limit]
    if forgotten:
        return max(forgotten, key=lambda seat: waited[seat]), LEFT_OUT
    for seat in named_in(agents, said[-1].text, but=last):
        if seat in free and _rested(agents, seat, waited[seat]):
            return seat, NAMED
    new = [seat for seat in free if _is_new(seat, said, changes)]
    if new:
        return new[0], NEW
    ready = [seat for seat in free if _rested(agents, seat, waited[seat])] or free
    return rng.choices(ready, [waited[seat] ** 2 for seat in ready])[0], WAITED


def _rested(agents: list[Agent], seat: int, waited: int) -> bool:
    """A specialist comes now and then: several in a row would end the talk of the others."""
    talkers = sum(agent.talks and agent.here for agent in agents)
    return agents[seat].talks or talkers < 2 or waited >= SPECIALIST_REST


def asks(agents: list[Agent], seat: int, said: list[Said]) -> int:
    """The agent that a question goes to: whoever can talk and has been silent for the longest."""
    talkers = [place for place, one in enumerate(agents) if one.talks and one.here and place != seat]
    return max(talkers, key=lambda place: silence(place, said), default=said[-1].seat)


def start_of(agents: list[Agent], seat: int, said: list[Said], note: str) -> str:
    """The first word of a question is the name of who it is for. A small model told to ask someone often
    talks about it instead."""
    return f"{agents[asks(agents, seat, said)].name}," if note == ASK else ""


def worn_out(agents: list[Agent], subject: str, said: list[Said]) -> str:
    """The word that most of the latest messages share, or nothing. The subject's own words don't count, and
    names don't either. Small models circle around one word until something takes them away from it."""
    talked = [set(words(one.text)) for one in said if agents[one.seat].talks][-WORN_LOOKED_AT:]
    if len(talked) < WORN_LOOKED_AT:
        return ""
    known = set(words(subject)) | {agent.name.lower() for agent in agents} | COMMON
    counted = Counter(
        word for one in talked for word in one if len(word) >= WORN_LETTERS and word not in known
    )
    word, times = max(counted.items(), key=lambda pair: (pair[1], pair[0]), default=("", 0))
    return word if times >= WORN_TIMES else ""


def note_for(
    agents: list[Agent], seat: int, subject: str, said: list[Said], used: list[str], rng: random.Random
) -> tuple[str, str]:
    """A stage note for one message, chosen by code: small models agree politely until something makes them
    move. Returns the kind and the words. A kind rests for a few messages before it comes back."""
    if not agents[seat].talks:
        return "", ""
    if not said:
        return "open", "Start the conversation: say what you want, and why."
    last = said[-1]
    other = agents[last.seat]
    if other.way == EMOJI:
        return (
            "emoji",
            f"{other.name} answered {last.text}. Take it as a clear opinion and reply without explaining it.",
        )
    if other.way == CALL:
        return "call", f"React to what {other.name} wants to do. It hasn't happened."
    if other.way == LABEL:
        return "label", f"React to the label that {other.name} chose."
    spoken_to = seat in named_in(agents, last.text, but=last.seat)
    if spoken_to and "?" in last.text:
        return "answer", f"{other.name} asks you something: answer it precisely, in your own way."
    kinds = {
        "disagree": f"Disagree with {other.name} on one precise point, and say why.",
        "detail": f"Answer {other.name} with one concrete detail about what you would do or bring. "
        "Don't state anything as already known.",
        ASK: f"Ask {agents[asks(agents, seat, said)].name} one short question about this.",
        "example": "Give one short example that proves your point.",
        "tease": f"Tease {other.name} a little about what was just said, then give your own idea.",
        "angle": "Bring up something about the subject that nobody has mentioned yet.",
        "settle": "Pick one of the ideas above and say why it beats the others.",
    }
    worn = "" if LEAVE in used[-NOTES_REST:] else worn_out(agents, subject, said)
    if worn:
        return LEAVE, f"Enough about {worn}. Bring up something else about the subject, and make it concrete."
    kinds = {kind: told for kind, told in kinds.items() if other.here or kind not in TO_THE_LAST}
    resting = used[-NOTES_REST:] if other.here else used[-1:]
    fresh = [kind for kind in kinds if kind not in resting and not (spoken_to and kind == ASK)]
    kind = rng.choice(fresh)
    return kind, f"{kinds[kind]} {BRIEFLY if rng.random() < BRIEF_SHARE else ''}".strip()


def heard_by(agents: list[Agent], seat: int, said: list[Said]) -> Said | None:
    """The one message that a specialist reads: the latest one in words, or the latest one."""
    others = [one for one in reversed(said) if one.seat != seat]
    return next((one for one in others if agents[one.seat].talks), others[0] if others else None)


def answered(
    agents: list[Agent], seat: int, text: str, said: list[Said], why: str
) -> tuple[int | None, int | None]:
    """Whom a message speaks to, and the message it answers, only when that is sure: a specialist read one
    message, the last one called this agent by name, or this message names one other agent. A stage note
    proves nothing, because a small model may not follow it."""
    if not said:
        return None, None
    last = said[-1]
    if not agents[seat].talks:
        heard = heard_by(agents, seat, said)
        return heard.seat, heard.place
    named = named_in(agents, text, but=seat)
    if named and called(agents[named[0]], text):
        return named[0], last.place if named[0] == last.seat else None
    if why == NAMED or last.seat in named:
        return last.seat, last.place
    return (named[0], None) if len(named) == 1 else (None, None)


def loop_in(text: str) -> tuple[str, int, int] | None:
    """The same piece again and again: the piece, how many times, and where it starts. It is looked for
    while a message is written, to stop it at once."""
    found = LOOP.search(text)
    if found is None or not found[1].strip(" .\n0123456789"):
        return None
    return found[1], len(found[0]) // len(found[1]), found.start()


def tidy(agent: Agent, text: str, *, whole: bool) -> str:
    """The message without what small models put around it. A cut one ends at its last full sentence."""
    text = text.strip()
    if not agent.talks:
        return text
    unnamed = re.sub(rf"^{re.escape(agent.name)}\s*:\s*", "", ACTED.sub("", text))
    text = _without_emoji(STRESSED.sub(r"\1", unnamed))
    text = re.sub(r"\s+([,.!?])", r"\1", re.sub(r"\s+", " ", text)).strip(WRAPPED)
    if not whole:
        ends = [match.end() for match in SENTENCE_END.finditer(text)]
        text = text[: ends[-1]].strip(WRAPPED) if ends else ""
    return _without_lone_quotes(text).lstrip(LEFT_AT_THE_START)


def _without_lone_quotes(text: str) -> str:
    """Quotes around a whole message, and one that never closes."""
    marks = [match.start() for match in QUOTES.finditer(text)]
    if len(marks) == 2 and marks == [0, len(text) - 1]:
        return text[1:-1].strip()
    if len(marks) % 2:
        alone = marks[0] if marks[0] == 0 else marks[-1]
        return (text[:alone] + text[alone + 1 :]).strip()
    return text


def _without_emoji(text: str) -> str:
    """Emoji are the voice of the agents that have nothing else. Digits and signs that can start one stay."""
    for one in emoji.split(text)[0]:
        if not one.isascii():
            text = text.replace(one, "")
    return text.replace("\ufe0f", "").replace("\u200d", "")


def _phrases(text: str) -> set[tuple[str, ...]]:
    found = words(text)
    return {tuple(found[at : at + PHRASE_WORDS]) for at in range(len(found) - PHRASE_WORDS + 1)}


def _same_words(one: str, other: str) -> float:
    first, second = set(words(one)), set(words(other))
    return len(first & second) / min(len(first), len(second)) if first and second else 0.0


def _repeats(seat: int, text: str, said: list[Said], agents: list[Agent]) -> bool:
    own = [one.text for one in said if one.seat == seat][-OWN_LOOKED_AT:]
    others = [one.text for one in said if one.seat != seat and agents[one.seat].talks][-OTHERS_LOOKED_AT:]
    new = _phrases(text)
    known = set().union(*map(_phrases, own + others)) if own or others else set()
    if new and len(new & known) / len(new) > MOST_SHARED:
        return True
    if any(_same_words(text, one) > MOST_SAME_WORDS for one in own + others):
        return True
    opening = words(text)[:SAME_OPENING_WORDS]
    return any(words(one)[:SAME_OPENING_WORDS] == opening for one in own[-OPENINGS_LOOKED_AT:])


def _emoji_repeats(text: str, own: list[str]) -> bool:
    new = set(emoji.split(text)[0])
    return any(len(new & set(emoji.split(one)[0])) / len(new) > MOST_SAME_EMOJI for one in own if new)


def trouble(agents: list[Agent], seat: int, text: str, said: list[Said]) -> str:
    """Why a message stays out of the thread, or nothing."""
    me = agents[seat]
    if not text:
        return "empty"
    if loop_in(text):
        return LOOPED
    own = [one.text for one in said if one.seat == seat]
    if me.way == EMOJI:
        found, rest, _ = emoji.split(text)
        if not found or rest.strip("\ufe0f "):
            return "form"
        copied = text in [one.text for one in said[-OTHERS_LOOKED_AT:]]
        return "repeat" if copied or _emoji_repeats(text, own[-OPENINGS_LOOKED_AT:]) else ""
    if me.way == CALL:
        return _call_trouble(text, own)
    if me.way == LABEL:
        if len(text) > MOST_LABEL_CHARS:
            return "form"
        return "repeat" if own and own[-1] == text else ""
    if FROM_A_MACHINE.search(text):
        return "machine"
    if TOLD_TO_IT.search(text) or COUNTS_ALOUD.search(text):
        return "note"
    return "repeat" if _repeats(seat, text, said, agents) else ""


def _call_trouble(text: str, own: list[str]) -> str:
    try:
        call = json.loads(text)
        tool, given = call["tool"], call["arguments"]
    except (ValueError, KeyError, TypeError):
        return "form"
    if not isinstance(tool, str) or not isinstance(given, dict):
        return "form"
    if tool == NO_TOOL:
        return NOTHING
    return "repeat" if text in own else ""
