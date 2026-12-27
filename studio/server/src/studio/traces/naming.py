"""A first name for the use case, by code alone, from what the masked conversations hold."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from studio.bring import chosen
from studio.traces.names import in_words

MOST_CHARS = 60
LEAST_CHARS = 3
WORDS_KEPT = 2
VERBS = frozenset(
    in_words(
        """
    get find search set create make add book buy update delete cancel check list show send ask lookup look
    fetch call confirm track request change start stop open close resolve tool function api
    """
    )
)
PLAIN = frozenset(
    in_words(
        """
    export exports data dataset traces trace conversations conversation observations messages message chat
    chats logs log train test output input file final new copy sample part
    """
    )
)


def tool_of(text: str) -> str:
    """The tool of a call as the studio writes it, or nothing."""
    try:
        found = json.loads(text)
    except (ValueError, RecursionError):
        return ""
    right = isinstance(found, dict) and set(found) == {"tool", "arguments"}
    return found["tool"] if right and isinstance(found["tool"], str) else ""


def _words(text: str) -> list[str]:
    apart = re.sub(r"([a-z])([A-Z])", r"\1 \2", text).casefold()
    return [word for word in re.split(r"[\W\d_]+", apart) if len(word) >= LEAST_CHARS]


def _sentence(words: list[str]) -> str:
    text = " ".join(words)
    return (text[:1].upper() + text[1:])[:MOST_CHARS].strip()


def suggested(origin: dict, file: str, calls: list[str]) -> dict:
    """The dataset's name on the first page or its own, else the words that several tools share, else the
    file's name without the words that say nothing. An empty name is better than "Conversations 4"."""
    if origin:
        known = chosen.name_of(origin["id"], origin.get("config", ""))
        if known:
            return {"name": known, "from": "It is the name of the dataset on the first page."}
        return {"name": origin["id"].split("/")[-1][:MOST_CHARS], "from": "It is the dataset's own name."}
    tools, written = Counter(), {}
    for tool in dict.fromkeys(tool for tool, _ in Counter(calls).most_common()):
        for word in dict.fromkeys(word for word in _words(tool) if word not in VERBS):
            one = word.removesuffix("s")
            tools[one] += 1
            written[one] = word if word.endswith("s") else written.get(one, word)
    shared = [written[word] for word, count in tools.most_common() if count > 1][:WORDS_KEPT]
    if shared:
        return {"name": _sentence([" and ".join(shared)]), "from": "Suggested from the names of its tools."}
    named = [word for word in _words(Path(file).stem) if word not in PLAIN]
    if named:
        return {"name": _sentence(named), "from": "Suggested from the name of the file."}
    return {"name": "", "from": ""}
