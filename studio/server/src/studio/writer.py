"""Who writes the examples. Each writer yields one call at a time: a finished call is never paid twice."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from studio import claude_cli
from studio.limits import CLAUDE_CALL_SECONDS, CLAUDE_EXAMPLES_PER_CALL
from studio.projects import Project

SHOWN_EARLIER = 120
THEMES_PER_CALL = 3
MEANING_CHARS = 80
STAND_IN_FAULTY_ONE_IN = 12


@dataclass(frozen=True, kw_only=True)
class Written:
    examples: list[dict]
    prompt: str
    model: str
    cost_usd: float


class Writer(Protocol):
    name: str
    account: str

    def write(
        self,
        project: Project,
        *,
        call: int,
        count: int,
        focus: str,
        earlier: list[str],
        model: str,
        config_dir: str,
        max_usd: float,
        should_stop: Callable[[], bool],
    ) -> Written: ...


MEANING_JUDGED = (
    "In `meaning`, write what the answer says in 1 to 8 English words, as a person would understand it. "
    "Someone who sees only the answer must be able to find that meaning among others."
)
MEANING_EXACT = "In `meaning`, write what the message asks for in 1 to 8 English words."


def schema(project: Project, count: int) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["examples"],
        "properties": {
            "examples": {
                "type": "array",
                "minItems": 1,
                "maxItems": count,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["question", "answer", "meaning", "language", "topic"],
                    "properties": {
                        "question": {"type": "string", "minLength": 1, "maxLength": project.question_chars},
                        "answer": {"type": "string", "minLength": 1, "maxLength": project.answer_chars},
                        "meaning": {"type": "string", "minLength": 1, "maxLength": MEANING_CHARS},
                        "language": {"type": "string", "enum": list(project.languages)},
                        "topic": {"type": "string", "enum": [name for name, _ in project.topics]},
                    },
                },
            }
        },
    }


def shares(project: Project, count: int) -> dict[str, int]:
    """Splits `count` by the topic shares, largest remainder first."""
    exact = {name: count * share / 100 for name, share in project.topics}
    parts = {name: int(value) for name, value in exact.items()}
    left = count - sum(parts.values())
    for name in sorted(exact, key=lambda name: parts[name] - exact[name])[:left]:
        parts[name] += 1
    return {name: part for name, part in parts.items() if part}


def themes_for(project: Project, call: int) -> list[str]:
    size = len(project.themes)
    return [project.themes[(call * THEMES_PER_CALL + offset) % size] for offset in range(THEMES_PER_CALL)]


def request(project: Project, *, call: int, count: int, focus: str, earlier: list[str]) -> str:
    lines = [
        f"Write {count} examples. "
        f"In every topic, use these languages equally: {', '.join(project.languages)}.",
        "Number of examples per topic:",
        *(f"- {name}: {part}" for name, part in shares(project, count).items()),
        f"Draw the situations from these themes: {', '.join(themes_for(project, call))}.",
    ]
    lines.append(MEANING_JUDGED if project.judged else MEANING_EXACT)
    if focus:
        lines.append(f"Give half of the examples to this need, whatever their topic: {focus}")
    if earlier:
        lines.append("These messages already exist. Do not repeat, rephrase or translate them:")
        lines += [f"- {question}" for question in earlier[-SHOWN_EARLIER:]]
    return "\n".join(lines)


class ClaudeWriter:
    name = "claude"
    account = "claude"

    def write(
        self, project, *, call, count, focus, earlier, model, config_dir, max_usd, should_stop
    ) -> Written:
        prompt = request(project, call=call, count=count, focus=focus, earlier=earlier)
        reply = claude_cli.ask(
            prompt=prompt,
            system=project.instructions,
            schema=schema(project, count),
            model=model,
            config_dir=config_dir,
            max_usd=max_usd,
            max_seconds=CLAUDE_CALL_SECONDS,
            should_stop=should_stop,
        )
        return Written(
            examples=reply.data["examples"],
            prompt=f"{project.instructions}\n\n{prompt}",
            model=reply.model,
            cost_usd=reply.cost_usd,
        )


STAND_IN_SUBJECTS = {
    "English": (
        ("cat", "🐱"),
        ("pizza", "🍕"),
        ("train", "🚆"),
        ("rain", "🌧️"),
        ("guitar", "🎸"),
        ("garden", "🌻"),
        ("football", "⚽"),
        ("coffee", "☕"),
        ("mountain", "⛰️"),
        ("book", "📖"),
        ("bicycle", "🚲"),
        ("moon", "🌙"),
    ),
    "French": (
        ("chien", "🐶"),
        ("fromage", "🧀"),
        ("avion", "✈️"),
        ("neige", "❄️"),
        ("piano", "🎹"),
        ("forêt", "🌲"),
        ("tennis", "🎾"),
        ("thé", "🍵"),
        ("plage", "🏖️"),
        ("journal", "📰"),
        ("voiture", "🚗"),
        ("soleil", "☀️"),
    ),
}
STAND_IN_FRAMES = {
    "English": (
        ("What do you think about the {}, number {}?", "👍"),
        ("I lost my {} today, part {}.", "😢🔍"),
        ("Tell me a short story about a {}, chapter {}.", "✨"),
        ("Is a {} better than {} apples?", "✅"),
        ("Explain in full words what a {} is, version {}.", "💡"),
    ),
    "French": (
        ("Que penses-tu du mot {}, numéro {} ?", "👍"),
        ("Mon histoire de {} a mal fini, partie {}.", "😢"),
        ("Raconte-moi un conte avec {}, chapitre {}.", "✨"),
        ("Faut-il {} pour {} personnes ?", "✅"),
        ("Explique avec des mots le sens de {}, version {}.", "💡"),
    ),
}


def _next_starters(project: Project, count: int, *, held: int) -> list[dict]:
    """The examples that come with the use case, in order. Past the last one it starts again, numbered."""
    found = []
    for index in range(held, held + count):
        row, turn = project.starters[index % len(project.starters)], index // len(project.starters)
        found.append({**row, "question": f"{row['question']} ({turn + 1})" if turn else row["question"]})
    return found


class StandInWriter:
    """Free, instant and repetitive. For tests only: its examples never reach a real training."""

    name = "stand-in"
    account = "stand-in"

    def write(
        self, project, *, call, count, focus, earlier, model, config_dir, max_usd, should_stop
    ) -> Written:
        prompt = request(project, call=call, count=count, focus=focus, earlier=earlier)
        if project.starters:
            examples = _next_starters(project, count, held=len(earlier))
            return Written(examples=examples, prompt=prompt, model="stand-in", cost_usd=0.0)
        rng = random.Random(f"{project.id}-{call}-{len(earlier)}")
        examples = []
        for index in range(count):
            language = ("English", "French")[index % 2]
            subject, picture = rng.choice(STAND_IN_SUBJECTS[language])
            frame, feeling = rng.choice(STAND_IN_FRAMES[language])
            answer = picture + feeling
            if index % STAND_IN_FAULTY_ONE_IN == STAND_IN_FAULTY_ONE_IN - 1:
                answer = f"{picture} ok"
            question = frame.format(subject, len(earlier) + index + 1)
            topic = project.topics[index % len(project.topics)][0]
            examples.append(
                {
                    "question": question,
                    "answer": answer,
                    "meaning": f"{subject} {feeling}",
                    "language": language,
                    "topic": topic,
                }
            )
        return Written(examples=examples, prompt=prompt, model="stand-in", cost_usd=0.0)


WRITERS: dict[str, Writer] = {"claude": ClaudeWriter(), "stand-in": StandInWriter()}


def writer_of(trainer: str) -> str:
    """A simulation has the stand-in only, so trying the studio can never use the Claude plan."""
    return "stand-in" if trainer == "fake" else "claude"


def calls_needed(count: int) -> int:
    return -(-count // CLAUDE_EXAMPLES_PER_CALL)
