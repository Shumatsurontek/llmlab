"""Reads the chosen datasets again and writes `chosen.json`: `python -m studio.bring.picks`.

A dataset is only on the list when its licence lets its rows be shared and its model be sold.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from studio import hub, licences
from studio.bring import line, summary, teach
from studio.bring.chosen import FILE
from studio.traces import columns, usecase
from studio.traces.columns import MESSAGES, QUESTION

AT_ONCE = 5
BITEXT = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
PICKS = (
    ("Sort", BITEXT, "", "Customer support", "Bitext", "One of 11 labels", 2400),
    (
        "Sort",
        "mteb/amazon_massive_scenario",
        "fr",
        "Voice assistant, in French",
        "MTEB",
        "One of 18 labels",
        0,
    ),
    (
        "Extract",
        "gretelai/gretel-pii-masking-en-v1",
        "",
        "Private details in documents",
        "Gretel",
        "The details, with their type",
        10,
    ),
    (
        "Extract",
        "numind/NuNER",
        "",
        "Names and things in a sentence",
        "NuMind",
        "Each name, with its type",
        520_225,
    ),
    ("Answer", "openai/gsm8k", "main", "School maths", "OpenAI", "The steps, then a number", 2497),
    ("Answer", "google/boolq", "", "Yes or no, from a text", "Google", "Yes or no", 0),
    (
        "Call tools",
        "argilla/apigen-function-calling",
        "",
        "One request, one or more calls",
        "Argilla",
        "The tools and their values",
        8_498,
    ),
    (
        "Call tools",
        "nvidia/When2Call",
        "train_sft",
        "Knowing when not to call",
        "NVIDIA",
        "A question back, or a refusal",
        5001,
    ),
    ("Write", "grammarly/coedit", "", "Correct and rewrite", "Grammarly", "The corrected text", 1),
    ("Write", "gretelai/synthetic_text_to_sql", "", "Questions to SQL", "Gretel", "A query", 26),
)


def _example(place: dict, number: int, known: dict, chosen: dict) -> tuple[str, str]:
    told = hub._json(f"{hub.VIEWER}/rows", **place, offset=number, length=1)["rows"][0]
    assert told["row_idx"] == number, f"{place['dataset']} has no row {number}"
    row = told["row"]
    message = row[chosen[QUESTION]] if chosen[QUESTION] else row[chosen[MESSAGES]][0]["content"]
    return " ".join(message.split()), columns.messages(row, known, chosen)[-1].text


def _entry(goal: str, dataset: str, config: str, name: str, by: str, says: str, number: int) -> dict:
    about = hub.about(dataset)
    config, split = summary.place_in(about, config, "")
    source = summary.source_of(about, config, split, None)
    licence = about["licence"]
    assert licence["short"] == licences.COMMERCIAL, f"{dataset} can't be on the list: {licence['name']}"
    teaches = summary.made(source, "")["answers"][0]
    place = {"dataset": dataset, "config": config, "split": split}
    known = {column.name: column for column in source.columns}
    message, answer = _example(place, number, known, source.chosen)
    return {
        "goal": goal,
        **place,
        "revision": about["revision"],
        "name": name,
        "by": by,
        "says": says,
        "rows": source.size,
        "hills": [hill["count"] for hill in teaches["hills"]],
        "counted": teaches["counted"],
        "chosen": source.chosen,
        "licence": licence["name"],
        "same": summary.same_as(summary.source_of(about, config, split, source.chosen, line.PLACES)),
        "row": number,
        "message": message,
        "answer": teach.result_of(answer) if teaches["kind"] == usecase.NUMBERS else answer,
    }


def write() -> None:
    with ThreadPoolExecutor(AT_ONCE) as pool:
        found = list(pool.map(lambda pick: _entry(*pick), PICKS))
    made = {"read_on": datetime.now(UTC).date().isoformat(), "datasets": found}
    FILE.write_text(json.dumps(made, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write()
