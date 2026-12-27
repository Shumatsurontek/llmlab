"""Public datasets of Hugging Face: found, looked at and sampled without any account.

Checked on 26 December 2026 against the API of huggingface.co and of datasets-server.huggingface.co.
The second one keeps a Parquet copy of most public datasets, so a sample can be read without the whole
download.
"""

from __future__ import annotations

import io
import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache

from studio import hub_words, licences
from studio.errors import Refused, StudioError
from studio.limits import (
    HUB_ANSWER_BYTES,
    HUB_ATTEMPTS,
    HUB_FILES,
    HUB_PARTS,
    HUB_READING_SECONDS,
    HUB_ROWS,
    HUB_SAMPLE_BYTES,
    HUB_SECONDS,
    HUB_WHOLE_BYTES,
)
from studio.traces import columns
from studio.traces.columns import Column

SITE = "https://huggingface.co"
VIEWER = "https://datasets-server.huggingface.co"
AGENT = "local-fine-tuning-studio"
IDENTIFIER = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}(/[A-Za-z0-9][\w.-]{0,95})?$")
PAGE_ADDRESS = re.compile(r"^(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/datasets/")
FOUND = 12
ENOUGH = 5
AT_ONCE = 5
TOO_MANY = 429
BUSY = (TOO_MANY, 500, 502, 503, 504)
WAIT_SECONDS = 1.5
TEST_NAMES = ("test", "validation", "valid", "dev", "eval")
SIZES = {
    "n<1K": "Under 1,000 rows",
    "1K<n<10K": "1,000+ rows",
    "10K<n<100K": "10,000+ rows",
    "100K<n<1M": "100,000+ rows",
    "1M<n<10M": "1 million+ rows",
}
LANGUAGES = {
    "en": "English",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "pt": "Portuguese",
    "it": "Italian",
    "zh": "Chinese",
    "ja": "Japanese",
    "ar": "Arabic",
    "hi": "Hindi",
    "nl": "Dutch",
    "pl": "Polish",
    "ru": "Russian",
    "ko": "Korean",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "id": "Indonesian",
    "sv": "Swedish",
    "uk": "Ukrainian",
    "bn": "Bengali",
    "fa": "Persian",
}
LONG_CODES = {
    "eng": "en",
    "fra": "fr",
    "deu": "de",
    "spa": "es",
    "por": "pt",
    "ita": "it",
    "zho": "zh",
    "jpn": "ja",
    "ara": "ar",
    "hin": "hi",
    "nld": "nl",
    "pol": "pl",
    "rus": "ru",
    "kor": "ko",
    "tur": "tr",
    "vie": "vi",
    "ind": "id",
    "swe": "sv",
    "ukr": "uk",
    "ben": "bn",
    "fas": "fa",
}
OTHER_SENSES = {"audio", "image", "video", "3d"}
NOT_THERE = "No dataset at this address, or it is private"
SAMPLES_HELD = 6
MOST_DRAWN = 3 * HUB_ROWS
progress: ContextVar[Callable[[int, int], None] | None] = ContextVar("progress", default=None)
FILES_HELD = 2


class _Absent(StudioError):
    """The address answers that there is nothing there."""


class Unreachable(StudioError):
    """The connection is off, or Hugging Face is."""


def _open(address: str, headers: dict[str, str]):
    request = urllib.request.Request(address, headers={"user-agent": AGENT, **headers})
    for attempt in range(1, HUB_ATTEMPTS + 1):
        try:
            return urllib.request.urlopen(request, timeout=HUB_SECONDS)
        except urllib.error.HTTPError as error:
            if error.code in (401, 403, 404, 422, 501):
                raise _Absent(f"Hugging Face answered {error.code}") from error
            if error.code == TOO_MANY and attempt == HUB_ATTEMPTS:
                raise Unreachable("Hugging Face asks to wait. Try again in a few minutes.") from error
            if error.code not in BUSY or attempt == HUB_ATTEMPTS:
                raise StudioError(
                    f"Hugging Face answered with an error ({error.code}). Try again."
                ) from error
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == HUB_ATTEMPTS:
                raise Unreachable("Hugging Face can't be reached. Check the connection.") from error
        time.sleep(WAIT_SECONDS * attempt)
    raise AssertionError("the last attempt returns or raises")


def _json(address: str, **asked: str | int) -> dict | list:
    with _open(f"{address}?{urllib.parse.urlencode(asked)}", {}) as reply:
        body = reply.read(HUB_ANSWER_BYTES + 1)
    if len(body) > HUB_ANSWER_BYTES:
        raise StudioError("Hugging Face sent more than the studio reads at once")
    return json.loads(body)


def _known(dataset: str) -> str:
    name = PAGE_ADDRESS.sub("", dataset.strip()).split("?")[0].strip("/")
    name = "/".join(name.split("/")[:2])
    if not IDENTIFIER.match(name):
        raise StudioError("A dataset is written owner/name, as in openai/gsm8k")
    return name


def _tagged(tags: list[str], kind: str) -> list[str]:
    return [tag.split(":", 1)[1] for tag in tags if tag.startswith(f"{kind}:")]


def _languages(tags: list[str]) -> str:
    found = list(dict.fromkeys(LONG_CODES.get(code, code) for code in _tagged(tags, "language")))
    if not found or found == ["en"]:
        return ""
    if len(found) > 2:
        return f"{len(found)} languages"
    return " and ".join(LANGUAGES.get(language, language) for language in found)


def _card(entry: dict) -> dict:
    tags = entry.get("tags") or []
    page, size = f"{SITE}/datasets/{entry['id']}", next(iter(_tagged(tags, "size_categories")), "")
    return {
        "id": entry["id"],
        "downloads": entry.get("downloads") or 0,
        "size": SIZES.get(size, "Size not given"),
        "languages": _languages(tags),
        "licence": licences.of(entry["id"], next(iter(_tagged(tags, "license")), ""), page).as_dict(),
        "gated": bool(entry.get("gated")),
        "link": page,
    }


def _without_text(entry: dict) -> bool:
    senses = set(_tagged(entry.get("tags") or [], "modality"))
    return bool(senses & OTHER_SENSES) and "text" not in senses


def _is_address(text: str) -> bool:
    return PAGE_ADDRESS.match(text) is not None or ("/" in text and IDENTIFIER.match(text) is not None)


def _named(term: str, language: str) -> list[dict]:
    """The most downloaded datasets whose name holds these words, in this language when there is one."""
    asked = {"search": term, "limit": FOUND, "sort": "downloads", "direction": -1, "full": "true"}
    return _json(f"{SITE}/api/datasets", **asked, **({"filter": f"language:{language}"} if language else {}))


def _asked(term: str, language: str) -> list[tuple[str, str]]:
    """Cards write a language with two letters or three, and some datasets only say it in their name."""
    if not language:
        return [(term, "")]
    long = next(code for code, short in LONG_CODES.items() if short == language)
    return [(term, language), (term, long), (f"{term} {LANGUAGES[language].lower()}", "")]


def _gather(terms: tuple[str, ...], language: str) -> tuple[dict[str, dict], list[str]]:
    """The datasets found, by name, and the terms that found some."""
    searches = [(term, one) for term in terms for one in _asked(term, language)]
    assert len(searches) <= hub_words.MOST_SEARCHES, f"{len(searches)} searches for one question"
    with ThreadPoolExecutor(AT_ONCE) as pool:
        pages = list(pool.map(lambda search: _named(*search[1]), searches))
    useful = [term for (term, _), page in zip(searches, pages, strict=True) if page]
    return {entry["id"]: entry for page in pages for entry in page}, list(dict.fromkeys(useful))


def _with_sound(entry: dict) -> bool:
    return bool(set(_tagged(entry.get("tags") or [], "modality")) & OTHER_SENSES)


def search(text: str) -> dict:
    """Datasets for these words, or the one at this address. What was typed comes first. When it is not
    enough, or names a language, the search goes on with fewer and English words. `searched` says which."""
    text = text.strip()
    if _is_address(text):
        found = [_card(_entry(_known(text)))]
        return {"found": found, "hidden": 0, "by_address": True, "searched": [], "language": "", "goal": ""}
    wanted, more, searched = hub_words.read(text, LANGUAGES), {}, []
    only_a_goal = wanted.goal and not wanted.terms
    typed = {} if only_a_goal else {entry["id"]: entry for entry in _named(text, "")}
    written = [entry for entry in typed.values() if not _with_sound(entry)]
    if wanted.terms and (wanted.language or len(written) < ENOUGH):
        more, searched = _gather(wanted.terms, wanted.language)
        if not typed and not more and wanted.apart:
            more, searched = _gather(wanted.apart, wanted.language)
    others = [entry for name, entry in more.items() if name not in typed]
    others.sort(key=lambda entry: -(entry.get("downloads") or 0))
    everyone = sorted([*typed.values(), *others], key=_with_sound)
    kept = [_card(entry) for entry in everyone if not _without_text(entry)]
    said = [term for term in searched if term != text.casefold()] if others else []
    return {
        "found": kept[:FOUND],
        "hidden": len(everyone) - len(kept),
        "by_address": False,
        "searched": said,
        "language": LANGUAGES[wanted.language] if wanted.language and others else "",
        "goal": wanted.goal,
    }


def _entry(name: str) -> dict:
    try:
        return _json(f"{SITE}/api/datasets/{name}")
    except _Absent as error:
        raise StudioError(NOT_THERE) from error


def about(dataset: str) -> dict:
    """The parts of a dataset, their sizes, and what stops the studio from reading it."""
    entry = _entry(_known(dataset))
    card = {**_card(entry), "revision": entry.get("sha") or "", "parts": [], "problem": ""}
    if card["gated"]:
        problem = (
            "The studio has no Hugging Face account, so it can't open it. Accept the terms on its page, "
            "download the files, then drop them on the first page."
        )
        return {**card, "problem": problem}
    try:
        told = _json(f"{VIEWER}/size", dataset=card["id"])["size"]["splits"]
        sizes = [part for part in told if part["num_rows"]]
    except _Absent:
        sizes = []
    if not sizes:
        problem = (
            "Hugging Face has no table of rows for it. It may hold files of another kind, or need its own "
            "program. The studio never runs a program that comes with a dataset."
        )
        return {**card, "problem": problem}
    parts: dict[str, list] = {}
    for part in sizes:
        parts.setdefault(part["config"], []).append({"name": part["split"], "rows": part["num_rows"]})
    return {**card, "parts": _described(parts)}


def _described(parts: dict[str, list[dict]]) -> list[dict]:
    """`label` says the language that a code stands for, and which part holds all the others together."""
    rows = {name: sum(split["rows"] for split in splits) for name, splits in parts.items()}
    every, found = sum(rows.values()), []
    for name, splits in parts.items():
        whole = len(parts) > 2 and rows[name] * 2 == every
        said = "all the others together" if whole else LANGUAGES.get(LONG_CODES.get(name, name), "")
        found.append({"name": name, "label": f"{name}, {said}" if said else name, "splits": splits})
    return found


def test_splits(splits: list[dict], learned: str) -> list[str]:
    """The parts that the authors kept for a test, the first choice first. Some hide the answers of one."""
    names = {split["name"] for split in splits if split["name"] != learned and split["rows"] > 0}
    return [name for name in TEST_NAMES if name in names]


def columns_of(dataset: str, config: str, split: str) -> list[Column]:
    return columns_and_row(dataset, config, split)[0]


def columns_and_row(dataset: str, config: str, split: str) -> tuple[list[Column], dict]:
    """The columns, and what the first row holds in each of them."""
    try:
        found = _json(f"{VIEWER}/first-rows", dataset=_known(dataset), config=config, split=split)
    except _Absent as error:
        raise StudioError("Hugging Face can't show the columns of this part") from error
    rows = found.get("rows") or [{"row": {}}]
    return [columns.described(entry["name"], entry["type"]) for entry in found["features"]], rows[0]["row"]


class _Remote(io.RawIOBase):
    """A file read by pieces, so that a sample doesn't cost the whole download."""

    def __init__(self, address: str, size: int, budget: list[int]) -> None:
        super().__init__()
        self._address, self._size, self._budget, self._at = address, size, budget, 0
        self._until = time.monotonic() + HUB_READING_SECONDS

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._at

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self._at = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self._at, io.SEEK_END: self._size}[whence]
        return self._at

    def read(self, amount: int = -1) -> bytes:
        end = self._size if amount < 0 else min(self._size, self._at + amount)
        if end <= self._at:
            return b""
        wanted = end - self._at
        self._budget[0] -= wanted
        if self._budget[0] < 0:
            most = HUB_SAMPLE_BYTES // 1_000_000
            raise Refused(f"A sample of this dataset is over {most} MB: its rows are too long")
        if time.monotonic() > self._until:
            raise Refused(
                f"This dataset takes over {HUB_READING_SECONDS} seconds to read. Try a smaller one."
            )
        with _open(self._address, {"range": f"bytes={self._at}-{end - 1}"}) as reply:
            if reply.status != 206 and wanted != self._size:
                raise StudioError("Hugging Face no longer gives this file by pieces")
            found = reply.read(wanted)
        if len(found) != wanted:
            raise StudioError("The download was cut. Try again.")
        self._at = end
        return found


@lru_cache(maxsize=FILES_HELD)
def _whole(address: str, size: int) -> bytes:
    """A small file is kept in memory while the person tries its columns."""
    return _Remote(address, size, [HUB_WHOLE_BYTES]).read()


def _files(dataset: str, config: str, split: str) -> list[dict]:
    try:
        listed = _json(f"{VIEWER}/parquet", dataset=dataset, config=config)["parquet_files"]
    except _Absent as error:
        raise StudioError("Hugging Face keeps no readable copy of this dataset") from error
    files = [entry for entry in listed if entry["split"] == split and entry["size"] > 0]
    if not files:
        raise StudioError(f"There is no part named {split} in this dataset")
    for entry in files:
        assert entry["url"].startswith(f"{SITE}/datasets/"), "a dataset is only read from its own site"
    return files


def _groups(files: list[dict], rng: random.Random, budget: list[int]) -> Iterator[tuple[int, object, int]]:
    """Every part of a small dataset, or a draw among the parts of a large one."""
    import pyarrow.parquet

    small = sum(entry["size"] for entry in files) <= HUB_WHOLE_BYTES
    order = list(enumerate(files))
    if not small:
        rng.shuffle(order)
        order = order[:HUB_FILES]
    opened = []
    for number, entry in order:
        held = _Remote(entry["url"], entry["size"], budget)
        source = io.BytesIO(_whole(entry["url"], entry["size"])) if small else held
        opened.append((number, pyarrow.parquet.ParquetFile(source, pre_buffer=False)))
    every = [(number, file, group) for number, file in opened for group in range(file.num_row_groups)]
    if not small:
        rng.shuffle(every)
        every = every[:HUB_PARTS]
    told = progress.get()
    for done, entry in enumerate(every):
        if told is not None:
            told(done, len(every))
        yield entry
    if told is not None:
        told(len(every), len(every))


@dataclass(frozen=True, kw_only=True)
class Sample:
    """`rows` come with their place in the dataset. `bytes` is what was downloaded for them at most."""

    rows: tuple[tuple[str, dict], ...]
    bytes: int


@lru_cache(maxsize=SAMPLES_HELD)
def sample(
    dataset: str, config: str, split: str, wanted: tuple[str, ...], rows: int, revision: str
) -> Sample:
    """A fixed draw of rows: asked twice, it gives the same ones. A new `revision` is read again."""
    assert 1 <= rows <= MOST_DRAWN, f"{rows} rows is out of the limits"
    name = _known(dataset)
    rng, budget = random.Random(f"{name} {config} {split}"), [HUB_SAMPLE_BYTES]
    files, found = _files(name, config, split), []
    for number, file, group in _groups(files, rng, budget):
        table = file.read_row_group(group, columns=list(wanted))
        found += [(f"{number}-{group}-{place}", row) for place, row in enumerate(table.to_pylist())]
    if not found:
        raise StudioError("This part of the dataset is empty")
    kept = found if len(found) <= rows else rng.sample(found, rows)
    size = sum(entry["size"] for entry in files)
    return Sample(rows=tuple(kept), bytes=size if size <= HUB_WHOLE_BYTES else HUB_SAMPLE_BYTES - budget[0])
