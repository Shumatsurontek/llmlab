"""Three synthetic noise documents, each derived from one real source document.

A word is a maximal run of non-whitespace bytes; a letter run is a maximal run of at least two ASCII letters.

- `shuffled_words` keeps every whitespace run of the source in place and permutes its words.
- `repeated_lines` wraps the words of the source greedily into lines of at most `wrap_bytes` bytes (a longer
  word stands alone), keeps the first `distinct // repeat_factor` distinct lines and writes each of them
  exactly `repeat_factor` times, in a random order. Its share of lines that repeat an earlier line is
  therefore `1 - 1 / repeat_factor`.
- `navigation` writes menu-like lines until it holds at least as many bytes as the source. A line is 1 to
  `items_per_line_max` items joined by one separator; an item is 1 to `item_words_max` consecutive letter
  runs of the source, each capitalised, joined by single spaces.
"""

import re
from collections import Counter

import numpy as np

WORD = re.compile(rb"\S+")
LETTER_RUN = re.compile(rb"[A-Za-z]{2,}")
NAVIGATION_LINE_BYTES_MIN = 3
NOISE_TYPES = ("shuffled_words", "repeated_lines", "navigation")


class NoiseError(RuntimeError):
    pass


def shuffled_words(source: bytes, rng: np.random.Generator) -> bytes:
    words = WORD.findall(source)
    gaps = WORD.split(source)
    order = rng.permutation(len(words)).tolist()
    pieces = [gaps[0]]
    for position, gap in zip(order, gaps[1:], strict=True):
        pieces += [words[position], gap]
    return b"".join(pieces)


def wrapped_lines(source: bytes, wrap_bytes: int) -> list[bytes]:
    lines: list[bytes] = []
    current = b""
    for word in source.split():
        candidate = current + b" " + word if current else word
        if current and len(candidate) > wrap_bytes:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def repeated_lines(source: bytes, repeat_factor: int, wrap_bytes: int, rng: np.random.Generator) -> bytes:
    distinct = list(dict.fromkeys(wrapped_lines(source, wrap_bytes)))
    kept = distinct[: len(distinct) // repeat_factor]
    if not kept:
        raise NoiseError(
            f"a source of {len(distinct)} distinct wrapped lines cannot fill {repeat_factor} repetitions"
        )
    order = (rng.permutation(len(kept) * repeat_factor) % len(kept)).tolist()
    return b"\n".join(kept[position] for position in order)


def navigation(
    source: bytes,
    items_per_line_max: int,
    item_words_max: int,
    separators: list[bytes],
    rng: np.random.Generator,
) -> bytes:
    runs = [run.capitalize() for run in LETTER_RUN.findall(source)]
    if len(runs) < item_words_max:
        raise NoiseError(f"a source of {len(runs)} letter runs cannot fill an item of {item_words_max}")
    lines_max = len(source) // NAVIGATION_LINE_BYTES_MIN + 1
    item_counts = rng.integers(1, items_per_line_max + 1, size=lines_max).tolist()
    widths = rng.integers(1, item_words_max + 1, size=(lines_max, items_per_line_max))
    starts = np.floor(rng.random((lines_max, items_per_line_max)) * (len(runs) - widths + 1)).astype(int)
    separator_of = rng.integers(0, len(separators), size=lines_max).tolist()
    widths_of, starts_of = widths.tolist(), starts.tolist()
    lines: list[bytes] = []
    size = 0
    for line in range(lines_max):
        if size >= len(source):
            break
        items = [
            b" ".join(runs[starts_of[line][item] : starts_of[line][item] + widths_of[line][item]])
            for item in range(item_counts[line])
        ]
        lines.append(separators[separator_of[line]].join(items))
        size += len(lines[-1]) + 1
    assert size >= len(source), "every line holds at least NAVIGATION_LINE_BYTES_MIN bytes with its newline"
    return b"\n".join(lines)


def generate(kind: str, source: bytes, params: dict, rng: np.random.Generator) -> bytes:
    if kind == "shuffled_words":
        return shuffled_words(source, rng)
    if kind == "repeated_lines":
        return repeated_lines(source, params["repeat_factor"], params["wrap_bytes"], rng)
    if kind == "navigation":
        separators = [separator.encode() for separator in params["navigation_separators"]]
        return navigation(
            source,
            params["navigation_items_per_line_max"],
            params["navigation_item_words_max"],
            separators,
            rng,
        )
    raise NoiseError(f"noise type {kind!r} not in {NOISE_TYPES}")


def _is_navigation_line(line: bytes, source_runs: set[bytes], params: dict) -> bool:
    for separator in params["navigation_separators"]:
        items = line.split(separator.encode())
        words = [item.split(b" ") for item in items]
        if (
            1 <= len(items) <= params["navigation_items_per_line_max"]
            and all(1 <= len(item) <= params["navigation_item_words_max"] for item in words)
            and all(
                word == word.capitalize() and word.lower() in source_runs for item in words for word in item
            )
        ):
            return True
    return False


def verify(params: dict) -> list[str]:
    """Run every generator on a hand-written source and return the names of the properties that hold."""
    rng = np.random.default_rng(0)

    source = b"the cat\nsat on  the mat.\tThe end"
    shuffled = shuffled_words(source, rng)
    assert Counter(shuffled.split()) == Counter(source.split()), "a shuffle must keep the multiset of words"
    assert WORD.split(shuffled) == WORD.split(source), "a shuffle must keep every whitespace run in place"
    assert len(shuffled) == len(source) and shuffled != source, "a shuffle keeps the length and moves words"

    letters = b"aa bb cc dd ee ff gg hh ii jj kk ll mm"
    assert wrapped_lines(letters, 8) == [b"aa bb cc", b"dd ee ff", b"gg hh ii", b"jj kk ll", b"mm"], (
        "greedy wrap at 8 bytes must cut the hand case into lines of three words"
    )
    assert wrapped_lines(b"a longerthaneight b", 8) == [b"a", b"longerthaneight", b"b"], (
        "a word longer than the wrap width must stand alone"
    )
    repeated = repeated_lines(letters, 2, 8, rng).split(b"\n")
    assert Counter(repeated) == {b"aa bb cc": 2, b"dd ee ff": 2}, (
        "5 distinct lines at repeat factor 2 must give the first 2 lines, twice each"
    )
    assert 1 - len(set(repeated)) / len(repeated) == 1 - 1 / 2, "duplicate-line share must be 1 - 1/factor"
    factor = params["repeat_factor"]
    prose = b" ".join(b"word%d" % index for index in range(400))
    at_config = repeated_lines(prose, factor, params["wrap_bytes"], rng).split(b"\n")
    assert set(Counter(at_config).values()) == {factor}, "every kept line must appear exactly factor times"
    assert all(len(line) <= params["wrap_bytes"] for line in at_config), "no line may exceed the wrap width"

    page = b"Welcome to the 2024 annual report of the garden club; a b c members' area."
    menu = generate("navigation", page, params, rng)
    runs = {run.lower() for run in LETTER_RUN.findall(page)}
    assert all(_is_navigation_line(line, runs, params) for line in menu.split(b"\n")), (
        "every navigation line must be bounded items of capitalised letter runs of the source"
    )
    longest = params["navigation_items_per_line_max"] * (
        params["navigation_item_words_max"] * (max(map(len, runs)) + 1)
        + max(len(separator) for separator in params["navigation_separators"])
    )
    assert len(page) <= len(menu) + 1 <= len(page) + longest + 1, (
        "a navigation document must stop at the first line that reaches the size of its source"
    )
    return [
        "noise: shuffled words keep the multiset of words and every whitespace run",
        "noise: repeated lines hold each kept line exactly repeat_factor times",
        "noise: navigation lines are bounded items of capitalised letter runs of the source",
    ]
