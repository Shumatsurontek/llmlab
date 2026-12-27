"""Makes the examples, the test and the list of actions of this use case from MASSIVE, with no model.
The studio never runs this script.

    python make.py FILE

FILE is `fr-FR.jsonl` of MASSIVE 1.1. Everything after `[form.tools]` in `project.toml` is written here too.
"""

import collections
import json
import random
import re
import sys
from pathlib import Path

from studio.checks import Asked, normalise

HERE = Path(__file__).parent
SEED, EXAMPLES, TEST = 7, 4000, 1000
MOST_CHARS = 200
VALUE = re.compile(r"\[(\w+) : ([^\]]+)\]")
ACTIONS = "[form.tools]\n"
SHOWN = (
    "quel temps fait-il à lyon",
    "éteins les lumières du salon",
    "ajouter un crayon à la liste des fournitures scolaires",
    "salut mets-moi une chanson sur r n b populaire",
    "définir le rappel pour la réunion à venir",
    "envoie un e-mail de remerciement personnel à george",
    "à quelle heure est le prochain train pour boise",
    "alexa quelle est la taille de l'univers en miles",
)


def values(row: dict) -> dict[str, str]:
    """The words of the request for each value. One that comes twice holds both, in order."""
    found = collections.defaultdict(list)
    for name, words in VALUE.findall(row["annot_utt"]):
        found[name].append(" ".join(words.split()))
    return {name: ", ".join(words) for name, words in found.items()}


def main(file: Path) -> None:
    draw = random.Random(SEED)
    rows = [json.loads(line) for line in file.read_text(encoding="utf-8").split("\n") if line.strip()]
    used = collections.defaultdict(collections.Counter)
    for row in rows:
        used[row["intent"]].update(values(row).keys())
    actions = {
        action: sorted(names, key=lambda name: (-names[name], name)) for action, names in sorted(used.items())
    }

    def call(row: dict) -> str:
        found = values(row)
        ordered = {name: found[name] for name in actions[row["intent"]] if name in found}
        return json.dumps({"tool": row["intent"], "arguments": ordered}, ensure_ascii=False)

    tested = [row for row in rows if row["partition"] == "test"]
    test = [
        {
            "id": int(row["id"]),
            "prompt": row["utt"],
            "history": [],
            "cat": row["scenario"],
            "reference": call(row),
        }
        for row in sorted(draw.sample(tested, TEST), key=lambda row: int(row["id"]))
    ]
    alike, seen, fits, left_out = (
        Asked({"prompt": row["utt"]} for row in tested),
        set(),
        [],
        collections.Counter(),
    )
    seen.update(normalise(shown) for shown in SHOWN)
    learned = [row for row in rows if row["partition"] == "train"]
    for row in draw.sample(learned, len(learned)):
        if alike.closest(row["utt"]) is not None:
            left_out["close to a test request"] += 1
        elif normalise(row["utt"]) in seen:
            left_out["the same request twice"] += 1
        elif len(row["utt"]) > MOST_CHARS:
            left_out["too long"] += 1
        else:
            seen.add(normalise(row["utt"]))
            fits.append(
                {
                    "question": row["utt"],
                    "answer": call(row),
                    "meaning": "",
                    "language": "French",
                    "topic": row["scenario"],
                }
            )
    examples = fits[:EXAMPLES]

    save(HERE / "examples.jsonl", examples)
    save(HERE / "tests" / "massive.jsonl", test)
    told = (HERE / "project.toml").read_text(encoding="utf-8")
    listed = [
        f"{action} = {{ {', '.join(f'{name} = "text?"' for name in names)} }}".replace("{  }", "{}")
        for action, names in actions.items()
    ]
    (HERE / "project.toml").write_text(
        told.split(ACTIONS)[0] + ACTIONS + "\n".join(listed) + "\n", encoding="utf-8"
    )
    topics = collections.Counter(row["topic"] for row in examples)
    print(
        json.dumps(
            {
                "examples": len(examples),
                "test": len(test),
                "left out": left_out,
                "could be learned": len(fits),
                "actions": len(actions),
                "values": len({name for names in actions.values() for name in names}),
                "actions never learned": sorted(
                    set(actions) - {json.loads(row["answer"])["tool"] for row in examples}
                ),
                "topics": topics,
                "names": " ".join(actions),
                "slots": " ".join(sorted({name for names in actions.values() for name in names})),
            },
            indent=1,
        )
    )


def save(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
