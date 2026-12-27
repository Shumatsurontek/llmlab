"""Conversations made up for the tests. No person, shop or order in them exists."""

import json
import random

PEOPLE = [
    "Nadia Fontaine",
    "Oscar Whitfield",
    "Helga Brandt",
    "Tomás Ribeiro",
    "Ines Carvalho",
    "Paul Dubreuil",
]
ITEMS = ["blue coat", "wool scarf", "red dress", "leather boots", "linen shirt", "straw hat", "grey jumper"]
CITIES = ["Porto", "Leeds", "Rennes", "Ghent", "Bergen", "Malmö", "Trieste"]
PLACES = [
    "at work",
    "on my phone",
    "from the train",
    "before lunch",
    "for my sister",
    "for a wedding",
    "as a gift",
    "since Monday",
    "with your app",
    "after the sale",
    "for the school",
    "while travelling",
    "at my parents'",
    "for the office",
    "from the island",
    "during the strike",
    "for Christmas",
    "with a voucher",
]
SYSTEM = "You help the customers of a shop. Use the tools."


def _order(rng):
    number = rng.randint(100_000, 999_999)
    asked = rng.choice(
        [
            "Where is order {n}? I bought a {i} {p}.",
            "Any news about the {i} I ordered {p}? The number is {n}.",
            "{n} never arrived, it was a {i} {p}. Can you look?",
        ]
    )
    return asked, "find_order", lambda **said: {"number": number}, number


def _stock(rng):
    size = rng.choice(["S", "M", "L", None])
    asked = "Is the {i} still in stock" + (f" in size {size}" if size else "") + "? I looked {p}, near {c}."
    return asked, "check_stock", lambda i, **said: {"item": i} | ({"size": size} if size else {}), 0


def _person(rng):
    asked = rng.choice(
        [
            "I want to talk to someone about the {i} I got {p} in {c}.",
            "Nobody answers me about my {i} {p}. A person in {c}, please.",
        ]
    )
    return asked, "call_a_person", lambda **said: {}, 0


def conversations(count, *, calls=True, seed=3):
    """OpenAI's chat shape, one conversation a day, each by a person of its own."""
    rng, rows = random.Random(seed), []
    for index in range(count):
        asked, tool, arguments, number = rng.choice([_order, _stock, _person])(rng)
        said = {"i": rng.choice(ITEMS), "p": rng.choice(PLACES), "c": rng.choice(CITIES), "n": number}
        person = PEOPLE[index % len(PEOPLE)]
        question = asked.format(**said)
        if index % 3 == 0:
            question += f" My name is {person}, {person.split()[0].casefold()}{index}@example.org."
        call = {"name": tool, "arguments": json.dumps(arguments(**said))}
        answer = (
            {"role": "assistant", "tool_calls": [{"id": "1", "type": "function", "function": call}]}
            if calls
            else {"role": "assistant", "content": tool.replace("_", " ")}
        )
        messages = [{"role": "system", "content": SYSTEM}]
        if index % 4 == 0:
            messages += [
                {"role": "user", "content": f"Hello, a question {said['p']}"},
                {"role": "assistant", "content": "find order" if not calls else "Hello, how can I help?"},
            ]
        rows.append(
            {
                "conversation_id": f"c{index}",
                "user_id": f"u{index}",
                "created_at": f"2026-{1 + index // 28 % 12:02d}-{1 + index % 28:02d}T10:00:00Z",
                "model": "gpt-5-mini",
                "messages": [*messages, {"role": "user", "content": question}, answer],
            }
        )
    return rows


def _word(rng):
    return "".join(rng.choice("bcdfglmnprstvz") + rng.choice("aeiou") for _ in range(3))


def agents(count, *, words=0, seed=5):
    """An agent that looks an order up, then acts on what it found. `words` makes the results longer."""
    rng, rows = random.Random(seed), []
    for index in range(count):
        number, late = rng.randint(100_000, 999_999), rng.random() < 0.5
        found = {"order": number, "state": "late" if late else "sent", "item": rng.choice(ITEMS)}
        found |= {"note": " ".join(_word(rng) for _ in range(words))} if words else {}
        then = ("refund", {"number": number, "why": "late"}) if late else ("send_link", {"number": number})
        calls = [("find_order", {"number": number}), then]
        messages = [{"role": "system", "content": SYSTEM}]
        item, city = rng.choice(ITEMS), rng.choice(CITIES)
        asked = f"{rng.choice(PLACES)} I ask again: {item}, order {number}, for {city}?"
        messages.append({"role": "user", "content": asked})
        for turn, ((name, arguments), result) in enumerate(zip(calls, [found, {"done": True}], strict=True)):
            call = {"name": name, "arguments": json.dumps(arguments)}
            messages += [
                {
                    "role": "assistant",
                    "tool_calls": [{"id": str(turn), "type": "function", "function": call}],
                },
                {"role": "tool", "tool_call_id": str(turn), "content": json.dumps(result)},
            ]
        messages.append({"role": "assistant", "content": "It is done."})
        rows.append({"conversation_id": f"g{index}", "user_id": f"v{index}", "messages": messages})
    return rows


def lines(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def claude_code_session():
    """The lines that matter in a session that Claude Code 2.1.356 wrote: two calls together, a branch left
    behind, a reminder, a subagent and lines that hold no message."""

    def line(uuid, parent, kind, message, **more):
        at = f"2026-12-26T19:10:{10 + int(uuid[1:]):02d}.000Z"
        return {
            "uuid": uuid,
            "parentUuid": parent,
            "isSidechain": False,
            "type": kind,
            "message": message,
            "sessionId": "s1",
            "timestamp": at,
            **more,
        }

    def says(uuid, parent, content, turn, model="claude-made-up", **more):
        said = {"role": "assistant", "id": turn, "model": model, "content": content}
        return line(uuid, parent, "assistant", said, **more)

    def call(name, command):
        return [{"type": "tool_use", "id": name, "name": "Bash", "input": {"command": command}}]

    def result(name):
        return {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": name, "content": "buy bread"}],
        }

    return [
        {"type": "mode", "mode": "normal", "sessionId": "s1"},
        {"type": "a-new-kind", "sessionId": "s1"},
        line("u1", None, "user", {"role": "user", "content": "An older question"}),
        says("u2", "u1", [{"type": "text", "text": "Left behind"}], "m0"),
        line(
            "u3",
            None,
            "user",
            {"role": "user", "content": "Read it<system-reminder>hidden</system-reminder>"},
        ),
        says("u4", "u3", [{"type": "thinking", "thinking": "private"}], "m1"),
        says("u5", "u4", call("A", "cat note.txt"), "m1"),
        says("u6", "u5", call("B", "cat ./note.txt"), "m1"),
        line("u7", "u5", "user", result("A"), sourceToolAssistantUUID="u5"),
        line("u8", "u6", "user", result("B"), sourceToolAssistantUUID="u6"),
        says("u9", "u8", [{"type": "text", "text": "Both say: buy bread."}], "m2"),
        says("u10", "u9", [{"type": "text", "text": "From a subagent"}], "m3", isSidechain=True),
    ]


def codex_session():
    """The lines that matter in a session that Codex 0.166.0 wrote."""

    def item(payload):
        return {"timestamp": "2026-12-26T19:07:08.000Z", "type": "response_item", "payload": payload}

    def said(role, text, kind, about):
        passed = {"content_item_kinds": [about]}
        content = [{"type": kind, "text": text}]
        return item(
            {
                "type": "message",
                "role": role,
                "content": content,
                "internal_chat_message_metadata_passthrough": passed,
            }
        )

    return [
        {"timestamp": "", "type": "session_meta", "payload": {"id": "c1", "cli_version": "0.166.0"}},
        said("developer", "<permissions instructions>", "input_text", "developer"),
        said("user", "# AGENTS.md instructions for a folder", "input_text", "context.agents"),
        {"timestamp": "", "type": "turn_context", "payload": {"model": "gpt-made-up"}},
        said("user", "What does note.txt say?", "input_text", "user.text"),
        {"timestamp": "", "type": "event_msg", "payload": {"type": "token_count"}},
        item({"type": "function_call", "name": "exec_command", "arguments": '{"cmd": "cat note.txt"}'}),
        item({"type": "function_call_output", "call_id": "x", "output": "buy bread"}),
        said("assistant", "It says: buy bread.", "output_text", "unknown"),
    ]


def langsmith_runs():
    """Two calls of one thread as langchain-core 1.9.6 sends them, a chain, and a call that failed."""

    def built(name, **kwargs):
        return {
            "lc": 1,
            "type": "constructor",
            "id": ["langchain", "schema", "messages", name],
            "kwargs": kwargs,
        }

    asked = [built("SystemMessage", content="Be brief."), built("HumanMessage", content="Weather in Porto?")]
    call = built(
        "AIMessage", content="", tool_calls=[{"name": "get_weather", "args": {"city": "Porto"}, "id": "1"}]
    )
    result = built("ToolMessage", content="rain", tool_call_id="1")
    last = built("AIMessage", content="It rains in Porto.")
    about = {"extra": {"metadata": {"thread_id": "t1", "ls_model_name": "gpt-5-mini", "user_id": "p1"}}}

    def run(second, messages, answer, **more):
        return {
            "id": f"r{second}",
            "run_type": "llm",
            "start_time": f"2026-12-26T10:00:0{second}",
            "inputs": {"messages": [messages]},
            "outputs": {"generations": [[{"message": answer}]]},
            **about,
            **more,
        }

    return [
        {"id": "r0", "run_type": "chain", "inputs": {}, "outputs": {}},
        run(1, asked, call),
        run(2, [*asked, call, result], last, feedback_stats={"thumbs": {"n": 1, "avg": 1}}),
        run(3, asked, last, error="timeout", extra={"metadata": {"thread_id": "t2"}}),
    ]


def with_a_film(count=14):
    """Someone who isn't well known, a film that is taken for a person, and people who have its name."""
    rows = conversations(count)
    for row in rows[:5]:
        row["messages"][-2]["content"] = (
            "My name is Ottoline Brackwater, mulan@example.org. "
            f"Is the room open for {row['conversation_id']}?"
        )
        row["messages"].insert(-2, {"role": "user", "content": "I would like to buy 2 tickets to see Mulan."})
        row["messages"].insert(-2, {"role": "assistant", "content": "Is it for Mulan tonight?"})
    rows[5]["messages"][-2]["content"] = "My name is Mulan. Is my parcel for Mulan late?"
    rows[6]["messages"][-2]["content"] = "My name is Mulan Woodhouse. Is there a parcel for Mulan?"
    return rows
