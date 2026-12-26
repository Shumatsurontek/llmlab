"""Writes `examples.jsonl` from `patterns.json`, with no model. The studio never runs this script."""

import json
import random
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).parent
SEED, WANTED, MOST_TRIES = 7, 1000, 40_000
EN, FR = "English", "French"
NO_CALL = '{"tool": "no_tool", "arguments": {}}'
P = json.loads((HERE / "patterns.json").read_text(encoding="utf-8"))
DAYS = P["days"]
CITIES = P["cities"]
CURRENCIES = P["currencies"]
PEOPLE = P["people"]
ROOMS = P["rooms"]
SHOPPING = P["shopping"]
TODO = P["todo"]
TEXTS = P["texts"]
NOTHING = P["nothing"]
WEATHER = P["weather"]
WEATHER_NOW = P["weather_now"]
TIMER = P["timer"]
ALARM = P["alarm"]
MONEY = P["money"]
MESSAGE = P["message"]
LIGHT = P["light"]
BEFORE = P["before"]
AFTER = P["after"]
CORRECTION = P["correction"]
HOURS = P["hours"]
LISTS = {tuple(name.split("|")): found for name, found in P["lists"].items()}
LIGHT_WORDS = {int(percent): found for percent, found in P["light_words"].items()}


def minutes_said(rng: random.Random, language: str) -> tuple[int, str]:
    fixed = {
        EN: {
            30: "half an hour",
            60: "one hour",
            90: "an hour and a half",
            45: "three quarters of an hour",
            15: "a quarter of an hour",
            75: "one hour and 15 minutes",
            120: "2 hours",
            180: "three hours",
            150: "two and a half hours",
            80: "1 hour 20",
        },
        FR: {
            30: "une demi-heure",
            60: "une heure",
            90: "une heure et demie",
            45: "trois quarts d'heure",
            15: "un quart d'heure",
            75: "une heure et quart",
            120: "2 heures",
            180: "trois heures",
            150: "deux heures et demie",
            80: "1h20",
        },
    }[language]
    if rng.random() < 0.4:
        value = rng.choice(list(fixed))
        return value, fixed[value]
    value = rng.randint(2, 59)
    return value, f"{value} {rng.choice(['minutes', 'min'])}"


def time_said(rng: random.Random, language: str) -> tuple[str, str]:
    hour, minute = (
        rng.randint(4, 23),
        rng.choice([0, 0, 5, 10, 15, 15, 20, 25, 30, 30, 35, 40, 45, 45, 50, 55]),
    )
    value = f"{hour:02d}:{minute:02d}"
    if hour < 11 and rng.random() < 0.45:
        name, following = HOURS[language][hour], HOURS[language][(hour + 1) % 12]
        if language == EN:
            words = {
                0: f"{name} o'clock",
                5: f"five past {name}",
                10: f"ten past {name}",
                15: f"quarter past {name}",
                20: f"twenty past {name}",
                30: f"half past {name}",
                40: f"twenty to {following}",
                45: f"quarter to {following}",
                50: f"ten to {following}",
                55: f"five to {following}",
            }
            if minute in words:
                return value, f"{words[minute]} in the morning"
        else:
            unit, after = "heure" if hour == 1 else "heures", "heure" if hour == 0 else "heures"
            words = {
                0: f"{name} {unit}",
                15: f"{name} {unit} et quart",
                30: f"{name} {unit} et demie",
                10: f"{name} {unit} dix",
                20: f"{name} {unit} vingt",
                45: f"{following} {after} moins le quart",
                50: f"{following} {after} moins dix",
                40: f"{following} {after} moins vingt",
            }
            if minute in words:
                return value, f"{words[minute]} du matin"
    if language == FR:
        return value, f"{hour}h{minute:02d}" if minute else f"{hour}h"
    if rng.random() < 0.35:
        return value, f"{hour}:{minute:02d}"
    half, shown = "am" if hour < 12 else "pm", hour if hour <= 12 else hour - 12
    return value, f"{shown}:{minute:02d} {half}" if minute else f"{shown} {half}"


def weather(rng, language):
    city = rng.choice(CITIES)
    if rng.random() < 0.2:
        return rng.choice(WEATHER_NOW[language]).format(c=city), "get_weather", {"city": city, "day": "today"}
    index = rng.randrange(9)
    said = DAYS[language][index]
    if language == EN and index > 1:
        said = rng.choice(["", "on "]) + said.capitalize()
    return (
        rng.choice(WEATHER[language]).format(c=city, d=said),
        "get_weather",
        {"city": city, "day": DAYS[EN][index]},
    )


def timer(rng, language):
    value, said = minutes_said(rng, language)
    return rng.choice(TIMER[language]).format(v=said), "set_timer", {"minutes": value}


def alarm(rng, language):
    value, said = time_said(rng, language)
    return rng.choice(ALARM[language]).format(v=said), "set_alarm", {"time": value}


def money(rng, language):
    first, second = rng.sample(list(CURRENCIES), 2)
    amount = rng.choice([rng.randint(2, 99), rng.randint(10, 99) * 10, rng.randint(1, 99) * 100])
    names = [rng.choice(CURRENCIES[code][language]) for code in (first, second)]
    asked = rng.choice(MONEY[language]).format(n=amount, a=names[0], b=names[1])
    return asked, "convert_money", {"amount": amount, "from": first, "to": second}


def message(rng, language):
    person, text = rng.choice(PEOPLE), rng.choice(TEXTS[language])
    return (
        rng.choice(MESSAGE[language]).format(p=person, t=text),
        "send_message",
        {"to": person, "text": text},
    )


def listed(rng, language):
    name = rng.choice(["shopping", "todo"])
    item = rng.choice((SHOPPING if name == "shopping" else TODO)[language])
    return rng.choice(LISTS[language, name]).format(i=item), "add_to_list", {"list": name, "item": item}


def light(rng, language):
    room = rng.choice(list(ROOMS))
    said = ROOMS[room][language == FR]
    if rng.random() < 0.55:
        percent = rng.choice(list(LIGHT_WORDS))
        asked = rng.choice(LIGHT_WORDS[percent][language])
    else:
        percent = rng.randint(1, 19) * 5
        asked = rng.choice(LIGHT[language]).replace(
            "{v}", rng.choice([f"{percent}%", f"{percent} percent" if language == EN else f"{percent} %"])
        )
    asked = asked.format(r=said)
    return asked[0].upper() + asked[1:], "set_light", {"room": room, "percent": percent}


def nothing(rng, language):
    asked = rng.choice(NOTHING[language])
    return (
        asked.format(city=rng.choice(CITIES), person=rng.choice(PEOPLE), n=rng.randint(2, 90)),
        "no_tool",
        {},
    )


KINDS: dict[str, tuple[int, Callable]] = {
    "weather": (13, weather),
    "timers": (13, timer),
    "alarms": (13, alarm),
    "money": (12, money),
    "messages to someone": (12, message),
    "lists": (12, listed),
    "lights": (12, light),
    "messages that need no tool": (13, nothing),
}


def lower_first(text: str) -> str:
    first = text.split(" ")[0]
    return (
        text if first.strip(",'") in CITIES or first in ("I", "I'm", "I'll") else text[0].lower() + text[1:]
    )


def example(rng: random.Random, topic: str, language: str) -> dict:
    make = KINDS[topic][1]
    asked, tool, arguments = make(rng, language)
    if tool != "no_tool" and rng.random() < 0.12:
        earlier = make(rng, language)
        if earlier[1:] != (tool, arguments) and earlier[2] != arguments:
            asked = rng.choice(CORRECTION[language]).format(a=earlier[0].rstrip("?!. "), b=lower_first(asked))
    elif rng.random() < 0.2:
        asked = rng.choice(BEFORE[language]) + asked
    elif tool not in ("no_tool", "send_message", "add_to_list") and rng.random() < 0.15:
        asked = asked.rstrip() + ("" if asked[-1] in "?!." else ".") + rng.choice(AFTER[language])
    answer = json.dumps({"tool": tool, "arguments": arguments}, ensure_ascii=False)
    return {
        "question": asked,
        "answer": answer,
        "meaning": tool.replace("_", " "),
        "language": language,
        "topic": topic,
    }


def main() -> None:
    rng, seen, rows = random.Random(SEED), set(), []
    lines = (HERE / "tests" / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    test = {json.loads(line)["prompt"].casefold() for line in lines}
    calls = {json.loads(line)["reference"].casefold() for line in lines} - {NO_CALL.casefold()}
    order = [topic for topic, (share, _) in KINDS.items() for _ in range(share)]
    for _ in range(MOST_TRIES):
        if len(rows) == WANTED:
            break
        row = example(rng, order[len(rows) % len(order)], (EN, FR)[(len(rows) // len(order) + len(rows)) % 2])
        key = row["question"].casefold()
        if key not in seen and key not in test and row["answer"].casefold() not in calls:
            seen.add(key)
            rows.append(row)
    assert len(rows) == WANTED, f"only {len(rows)} different examples after {MOST_TRIES} tries"
    rng.shuffle(rows)
    lines = [json.dumps(row, ensure_ascii=False) + "\n" for row in rows]
    (HERE / "examples.jsonl").write_text("".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
