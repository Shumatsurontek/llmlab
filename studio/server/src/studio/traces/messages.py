"""Messages in the shapes of OpenAI, Anthropic and LangChain, turned into the studio's own.

A part that isn't text or a tool call makes the whole message unreadable: it is never dropped in silence.
"""

from __future__ import annotations

import json

from studio.traces.conversation import Message, call_text

SPEAKERS = {
    "system": "system",
    "developer": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "ai": "assistant",
    "gpt": "assistant",
    "observation": "tool",
    "tool": "tool",
    "function": "tool",
}
TEXT_PARTS = {"text", "input_text", "output_text"}
CALL_PARTS = {"tool_use", "tool_call"}
RESULT_PARTS = {"tool_result"}
HIDDEN_PARTS = {"thinking", "redacted_thinking", "reasoning"}
MEDIA_PARTS = {"image", "image_url", "input_image", "audio", "input_audio", "file", "document", "video"}
LANGCHAIN_NAMES = {
    "SystemMessage": "system",
    "HumanMessage": "human",
    "AIMessage": "ai",
    "AIMessageChunk": "ai",
    "ToolMessage": "tool",
    "FunctionMessage": "function",
}


class Unreadable(Exception):
    """This conversation holds something that the studio can't turn into text."""


def _arguments(value: object) -> object:
    if not isinstance(value, str):
        return value if value is not None else {}
    try:
        return json.loads(value or "{}")
    except json.JSONDecodeError as error:
        raise Unreadable("A tool call isn't valid JSON") from error


def _named(call: dict) -> str:
    """OpenAI puts the name and arguments in `function`. LangChain and Anthropic put them in the call."""
    inner = call.get("function") if isinstance(call.get("function"), dict) else call
    name = inner.get("name")
    if not isinstance(name, str) or not name:
        raise Unreadable("A tool call has no name")
    given = next((inner[key] for key in ("arguments", "input", "args") if key in inner), {})
    return call_text(name, _arguments(given))


def _result(part: dict) -> str:
    content = part.get("content")
    if isinstance(content, list):
        return "\n".join(_part_text(item) for item in content)
    return "" if content is None else str(content)


def _part_text(part: object) -> str:
    if isinstance(part, str):
        return part
    if not isinstance(part, dict):
        raise Unreadable("A message part isn't text")
    kind = part.get("type")
    if kind in TEXT_PARTS or (kind is None and isinstance(part.get("text"), str)):
        return str(part.get("text") or "")
    if kind == "refusal":
        return str(part.get("refusal") or "")
    if kind in MEDIA_PARTS:
        raise Unreadable("It holds an image, a sound or a file")
    raise Unreadable(f"It holds a part that the studio doesn't know: {str(kind)[:40]}")


def _parts(content: object) -> list:
    if content is None:
        return []
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return content
    raise Unreadable("The content of a message is neither text nor a list")


def _unwrapped(message: dict) -> dict:
    """LangChain writes a message as the class to build and its arguments."""
    if message.get("type") != "constructor":
        return message
    name = str((message.get("id") or [""])[-1])
    if name not in LANGCHAIN_NAMES or not isinstance(message.get("kwargs"), dict):
        raise Unreadable(f"It holds a message that the studio doesn't know: {name[:40]}")
    return {**message["kwargs"], "role": LANGCHAIN_NAMES[name]}


def read_message(message: object) -> list[Message]:
    """Usually one message. An Anthropic turn that brings tool results also holds what the person wrote."""
    if not isinstance(message, dict):
        raise Unreadable("A message isn't an object")
    message = _unwrapped(message)
    if "from" in message and "value" in message:
        message = {"role": message["from"], "content": message["value"]}
    speaker = SPEAKERS.get(str(message.get("role") or message.get("type")))
    if speaker is None:
        raise Unreadable(f"Unknown role: {str(message.get('role') or message.get('type'))[:40]}")
    texts, calls, results = [], [], []
    for part in _parts(message.get("content")):
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in HIDDEN_PARTS:
            continue
        if kind in CALL_PARTS:
            calls.append(_named(part))
        elif kind in RESULT_PARTS:
            results.append(_result(part))
        else:
            texts.append(_part_text(part))
    if not calls:
        calls = [_named(call) for call in message.get("tool_calls") or []]
    if not calls and isinstance(message.get("function_call"), dict):
        calls = [_named(message["function_call"])]
    if isinstance(message.get("refusal"), str):
        texts.append(message["refusal"])
    said = "\n".join(text.strip() for text in [*texts, *calls] if text.strip())
    found = [Message(role="tool", text=result.strip()) for result in results]
    return [*found, Message(role=speaker, text=said)] if said or not found else found


def read_messages(messages: object, *, system: object = None) -> tuple[Message, ...]:
    if not isinstance(messages, list) or not messages:
        raise Unreadable("It has no messages")
    first = read_message({"role": "system", "content": system}) if system else []
    found = [*first, *(item for message in messages for item in read_message(message))]
    return joined(found)


def joined(messages: list[Message]) -> tuple[Message, ...]:
    """Two messages in a row from the same side are one turn."""
    turns: list[Message] = []
    for message in messages:
        if not message.text:
            continue
        if turns and turns[-1].role == message.role:
            turns[-1] = Message(role=message.role, text=f"{turns[-1].text}\n{message.text}")
        else:
            turns.append(message)
    return tuple(turns)
