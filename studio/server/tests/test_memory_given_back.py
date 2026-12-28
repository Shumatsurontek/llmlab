from types import SimpleNamespace

import pytest
from studio_gpu import train

GB = 10**9


class Card:
    """A Mac whose reserve grows with each text, and is only given back when asked."""

    def __init__(self) -> None:
        self.held, self.emptied = 0, 0
        self.mps = SimpleNamespace(
            driver_allocated_memory=lambda: self.held,
            recommended_max_memory=lambda: 55 * GB,
            empty_cache=self.empty,
        )
        self.cuda = SimpleNamespace(
            get_device_properties=lambda index: SimpleNamespace(total_memory=24 * GB),
            memory_reserved=lambda: self.held,
        )

    def empty(self) -> None:
        self.held, self.emptied = 0, self.emptied + 1


@pytest.fixture
def clock(monkeypatch) -> SimpleNamespace:
    now = SimpleNamespace(seconds=1000.0)
    monkeypatch.setattr(train.time, "monotonic", lambda: now.seconds)
    return now


def test_a_long_training_on_a_mac_never_piles_up_its_reserve(clock):
    card = Card()
    reader = train.GpuReader(card, "mps")
    seen = []
    for _ in range(300):
        card.held += 16 * GB
        clock.seconds += 15
        seen.append(reader.give_back())
    assert max(seen) == 16.0, "on 27 December 2026 it reached 46.9 GB in 17 steps, and rose at each one"


def test_the_figure_shown_is_the_memory_before_it_is_given_back(clock):
    card = Card()
    card.held = 20 * GB
    assert train.GpuReader(card, "mps").give_back() == 20.0, "the peak is what the Mac had to hold"
    assert card.held == 0


def test_short_steps_are_not_slowed_down(clock):
    card = Card()
    reader = train.GpuReader(card, "mps")
    for _ in range(100):
        clock.seconds += 0.3
        reader.give_back()
    assert card.emptied <= 1 + 30 / train.GIVE_BACK_SECONDS, "giving back costs time at the next step"


def test_a_rented_card_keeps_its_reserve(clock):
    card = Card()
    card.held = 20 * GB
    reader = train.GpuReader(card, "cuda")
    assert reader.give_back() == 20.0
    assert card.emptied == 0, "nobody else uses that card"
