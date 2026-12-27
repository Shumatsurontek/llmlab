"""The rules of the crafting game, written from the page of TextCraft-Synth. No code of the benchmark is used.

A book holds the recipes: `{item: {"makes": number, "from": {ingredient: number}}}`. A task holds the start
of a game: `{"id", "goal", "wanted": {item: number}, "stock": {item: number}, "depth"}`."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

MOST_TURNS = 32
MOST_INVALID_IN_A_ROW = 3
MOST_SAME_IN_A_ROW = 4
MOST_LOOKED_UP = 8

TOOLS: dict[str, dict[str, type]] = {
    "get_info": {"items": list},
    "craft": {"item": str, "count": int, "ingredients": dict},
    "view_inventory": {},
    "finish": {"message": str},
}
NOT_JSON = 'Error: not valid JSON. Reply with {"tool": name, "arguments": {...}} and nothing else'
NOT_TWO_KEYS = 'Error: a call has exactly two keys, "tool" and "arguments"'


class NotACall(ValueError):
    """The answer isn't one valid call. Its text is what the model is told."""


def read_call(text: str) -> dict:
    """Strict: the answer is one JSON call and nothing else."""
    try:
        call = json.loads(text)
    except (ValueError, RecursionError) as problem:
        raise NotACall(NOT_JSON) from problem
    if not isinstance(call, dict) or set(call) != {"tool", "arguments"}:
        raise NotACall(NOT_TWO_KEYS)
    name, given = call["tool"], call["arguments"]
    if not isinstance(given, dict):
        raise NotACall(NOT_TWO_KEYS)
    if not isinstance(name, str) or name not in TOOLS:
        raise NotACall(f"Error: unknown tool. The tools are {', '.join(TOOLS)}")
    wanted = TOOLS[name]
    if set(given) != set(wanted) or any(type(given[key]) is not kind for key, kind in wanted.items()):
        raise NotACall(f"Error: {name} takes {', '.join(wanted) or 'no argument'}")
    if name == "get_info" and not all(isinstance(item, str) for item in given["items"]):
        raise NotACall("Error: items is a list of names")
    if name == "craft" and not all(type(number) is int for number in given["ingredients"].values()):
        raise NotACall("Error: each ingredient has a whole number")
    return call


def listed(amounts: dict[str, int]) -> str:
    return " + ".join(f"{number} {item}" for item, number in amounts.items())


@dataclass
class Game:
    book: dict[str, dict]
    task: dict
    stock: dict[str, int] = field(init=False)
    finished: bool = False

    def __post_init__(self) -> None:
        self.stock = dict(self.task["stock"])

    def won(self) -> bool:
        """The items wanted were gained since the start, and the player said it was done."""
        start = self.task["stock"]
        wanted = self.task["wanted"].items()
        return self.finished and all(self.stock.get(i, 0) - start.get(i, 0) >= n for i, n in wanted)

    def play(self, call: dict) -> tuple[str, bool]:
        """What the game replies, and whether it refused the call."""
        given = call["arguments"]
        match call["tool"]:
            case "get_info":
                return "\n".join(
                    self._about(item) for item in given["items"]
                ) or "Error: no item given", False
            case "view_inventory":
                return json.dumps(self.stock), False
            case "finish":
                self.finished = bool(given["message"])
                return given["message"], False
            case "craft":
                refusal = self._refusal(given["item"], given["count"], given["ingredients"])
                if refusal:
                    return refusal, True
                self._craft(given["item"], given["count"], given["ingredients"])
                return f"Successfully crafted {given['count']} {given['item']}", False
        raise AssertionError(f"{call['tool']} was read as a valid call and has no rule")

    def _about(self, item: str) -> str:
        held = f"{item}: you hold {self.stock.get(item, 0)}. "
        if item not in self.book:
            return held + "No recipe: it can't be crafted"
        recipe = self.book[item]
        return f"{held}Recipe: {listed(recipe['from'])} -> {recipe['makes']} {item}"

    def _refusal(self, item: str, count: int, given: dict[str, int]) -> str:
        if item not in self.book:
            return f"Error: no recipe found for {item}"
        recipe = self.book[item]
        if count <= 0 or count % recipe["makes"]:
            return f"Error: count {count} is not a multiple of the recipe's result, {recipe['makes']}"
        need = {part: number * (count // recipe["makes"]) for part, number in recipe["from"].items()}
        for part, number in need.items():
            if part not in given:
                return f"Error: missing required ingredient {part}"
            if given[part] != number:
                return f"Error: wrong amount of {part}. Need {number}, provided {given[part]}"
        if extra := [part for part in given if part not in need]:
            return f"Error: extra ingredients not required: {', '.join(extra)}"
        short = [
            f"{part}: need {number}, have {self.stock.get(part, 0)}"
            for part, number in need.items()
            if self.stock.get(part, 0) < number
        ]
        return f"Error: not enough in the inventory: {', '.join(short)}" if short else ""

    def _craft(self, item: str, count: int, used: dict[str, int]) -> None:
        for part, number in used.items():
            self.stock[part] -= number
            if not self.stock[part]:
                del self.stock[part]
        self.stock[item] = self.stock.get(item, 0) + count


def solve(book: dict[str, dict], task: dict) -> list[dict]:
    """A perfect player. It looks the recipes up from the target down, then crafts from the bottom up."""
    calls, front, seen = [], list(task["wanted"]), set(task["wanted"])
    while front:
        for at in range(0, len(front), MOST_LOOKED_UP):
            calls.append({"tool": "get_info", "arguments": {"items": front[at : at + MOST_LOOKED_UP]}})
        parts = dict.fromkeys(part for item in front for part in book[item]["from"])
        front = [part for part in parts if part in book and part not in seen]
        seen.update(front)
    stock = dict(task["stock"])

    def make(item: str, wanted: int) -> None:
        recipe = book[item]
        times = -(-wanted // recipe["makes"])
        for part, number in recipe["from"].items():
            lack = number * times - stock.get(part, 0)
            if lack > 0:
                assert part in book, f"{task['id']}: there isn't enough {part} to win"
                make(part, lack)
            stock[part] = stock.get(part, 0) - number * times
        stock[item] = stock.get(item, 0) + recipe["makes"] * times
        used = {part: number * times for part, number in recipe["from"].items()}
        arguments = {"item": item, "count": recipe["makes"] * times, "ingredients": used}
        calls.append({"tool": "craft", "arguments": arguments})

    for item, number in task["wanted"].items():
        already = stock.pop(item, 0)
        make(item, number)
        stock[item] += already
    return [*calls, {"tool": "finish", "arguments": {"message": "done"}}]
