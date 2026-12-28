"""The training that a selection would need, before anything is taken. Every figure comes from `estimate`:
here is only the choice between its machines and the number of passes.
"""

from __future__ import annotations

from dataclasses import dataclass

from studio import catalogue, estimate, memory
from studio.bring.selection import Row, Said, Selection, plain, shortened
from studio.estimate import Past
from studio.limits import HUB_ROWS, LONG_TOKENS, VALIDATION_ONE_IN
from studio.settings import HERE_MOST_MINUTES, STARTING_SETTINGS
from studio.traces import drops
from studio.traces.conversation import Message

LEAST_ROWS = 200
LIKE_ROWS = 400
LEAST_PASSES = 2
FEW, LONG = "few", "long"
HERE = "mac"


@dataclass(frozen=True, kw_only=True)
class Shares:
    """How an import of this many rows is divided. The authors' own test, when they kept one, takes none."""

    learn: int
    aside: int
    test: int


def shares(rows: int, longest_answer: int, own_test: bool) -> Shares:
    wanted = drops.usual_test(longest_answer)
    test = max(size for size in drops.test_sizes(drops.most_test(rows)) if size <= wanted)
    left = max(0, rows - (0 if own_test else test))
    aside = round(left / VALIDATION_ONE_IN)
    return Shares(learn=left - aside, aside=aside, test=test)


def _like(rows: list[Row], asked: Selection) -> list[dict]:
    """Rows spread over the selection, as the training would read them: a conversation goes on to its last
    answer that fits, and teaches them all."""

    def whole(row: Row, start: Said) -> tuple[Message, ...]:
        if not row.talk:
            return start.messages
        return shortened(row.talk if asked.thoughts else plain(row.talk), asked.tokens)

    return [
        _example(whole(row, said))
        for row in rows[:: 1 + len(rows) // LIKE_ROWS]
        if (said := row.said(asked.thoughts))
    ]


def _example(messages: tuple[Message, ...]) -> dict:
    *before, asked, answer = [message for message in messages if message.role != "system"]
    return {
        "history": [{"role": message.role, "content": message.text} for message in before],
        "question": asked.text,
        "answer": answer.text,
        "learned": [place for place, message in enumerate(before) if message.role == "assistant"],
    }


@dataclass(frozen=True, kw_only=True)
class Advisor:
    """What this Mac knows of its past trainings, and how many rows the person would take."""

    earlier: Past
    take: int = 0
    own_test: bool = False

    @property
    def stamp(self) -> list:
        """It changes when a training ends, so that a page kept on this Mac is made again."""
        return [self.take, *(len(held) for held in self.earlier.values()), catalogue.DEFAULT_MODEL]

    def _ideas(self, rows: list[Row], asked: Selection, passes: int, learn: int) -> dict[str, dict]:
        """The usual method on this Mac, and on the card that the studio would take."""
        ideas = estimate.typical(
            self.earlier,
            model=catalogue.DEFAULT_MODEL,
            examples=learn,
            settings=STARTING_SETTINGS.model_copy(update={"epochs": passes}),
            system="",
            like=_like(rows, asked),
        )
        usual = [one for one in ideas if one["method"] == STARTING_SETTINGS.method]
        return {one["gpu"]: one for one in usual if one["gpu"] == HERE or one["automatic"]}

    def _shares(self, rows: list[Row], asked: Selection, most: int) -> Shares:
        longest = max((row.said(asked.thoughts).answer for row in rows), default=0)
        return shares(min(HUB_ROWS, most), longest, self.own_test)

    def holds(self, asked: Selection, rows: list[Row]) -> bool:
        """Whether its longest example has the memory somewhere, whatever the time."""
        ideas = self._ideas(rows, asked, 1, max(1, len(rows)))
        return any(not one["lacks_memory"] for one in ideas.values())

    def suits(self, asked: Selection, rows: list[Row]) -> bool:
        """Whether this Mac, which is free, has the memory and the time for the usual training with all its
        passes. A past training at Modal never makes the usual rows longer, and paid."""
        parts = self._shares(rows, asked, len(rows))
        return _able(self._ideas(rows, asked, STARTING_SETTINGS.epochs, max(1, parts.learn))[HERE])

    def starts_on(self, asked: Selection, rows: list[Row], amounts: list[int]) -> int:
        """How many rows the page takes until the person says so: the most that this Mac trains for free with
        all the passes. All of them when it can't train even the fewest, and `advised` says what would."""
        if self.take:
            return min(self.take, amounts[-1])
        able = (most for most in reversed(amounts) if self.suits_with(asked, rows, most))
        return next(able, amounts[-1])

    def suits_with(self, asked: Selection, rows: list[Row], most: int) -> bool:
        told = self.advised(asked, rows, most)
        return not told["none"] and told["gpu"] == HERE and told["passes"] == told["usual"]

    def advised(self, asked: Selection, rows: list[Row], most: int) -> dict:
        """The first of `_orders` that has the memory and the time to train on `most` rows of this kind, those
        that were not read included."""
        parts = self._shares(rows, asked, most)
        if parts.learn + parts.aside + (0 if self.own_test else parts.test) < LEAST_ROWS:
            return {"none": FEW, "least": LEAST_ROWS}
        by_passes = {
            passes: self._ideas(rows, asked, passes, parts.learn)
            for passes in range(LEAST_PASSES, STARTING_SETTINGS.epochs + 1)
        }
        for passes, here in _orders():
            ideas = by_passes[passes]
            able = next((one for gpu, one in ideas.items() if (gpu == HERE) == here and _able(one)), None)
            if able:
                other = next((one for gpu, one in ideas.items() if gpu != able["gpu"]), None)
                return {
                    "none": "",
                    **vars(parts),
                    **_place(able),
                    "other": other and _place(other),
                    "model": catalogue.model(catalogue.DEFAULT_MODEL).name,
                    "method": catalogue.method(STARTING_SETTINGS.method).name,
                    "passes": passes,
                    "rank": STARTING_SETTINGS.lora_rank,
                    "rate": catalogue.method(STARTING_SETTINGS.method).learning_rate,
                    "patience": STARTING_SETTINGS.patience,
                    "tokens": round(sum(row.said(asked.thoughts).tokens for row in rows) / len(rows)),
                    "tried": asked.tokens <= LONG_TOKENS or able["memory_measured"],
                    "usual": STARTING_SETTINGS.epochs,
                    "minutes": HERE_MOST_MINUTES,
                }
        return {"none": LONG, "minutes": HERE_MOST_MINUTES}


def _orders() -> list[tuple[int, bool]]:
    """Passes, and whether on this Mac: free with the usual passes or a few less, then Modal, as the page of
    a new training does. A single pass is a poor training: it is never advised."""
    passes = range(STARTING_SETTINGS.epochs, LEAST_PASSES - 1, -1)
    return [*((one, True) for one in passes), *((one, False) for one in passes)]


def _able(idea: dict) -> bool:
    return idea["fits"] and not idea["lacks_memory"]


def _place(idea: dict) -> dict:
    machine = catalogue.gpu(idea["gpu"])
    return {
        "gpu": machine.id,
        "seconds": idea["expected_seconds"],
        "usd": idea["expected_usd"],
        "memory_gb": idea["memory_gb"],
        "has_gb": round(memory.total_gb() * 1e9 / 2**30) if machine.id == HERE else machine.memory_gb,
        "batch": machine.batch_size,
        "able": _able(idea),
        "late": not idea["fits"],
    }
