"""Learns several answers of one conversation. Each is learned after exactly the text that the model reads
when it gives that answer, and nothing else of the conversation is learned."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence

IGNORED = -100
TRUNK = 0
MOST_JOINED = 1
FILLER = 0
ALONE = 1
AT_ONCE_TOKENS = {"mac": ALONE, "modal": 2048}
Render = Callable[[list[dict], bool], list[int]]


def together(one: Sequence[int], other: Sequence[int]) -> int:
    """How many tokens two texts share from their start."""
    most = min(len(one), len(other))
    return next((place for place in range(most) if one[place] != other[place]), most)


def encode(messages: list[dict], places: Sequence[int], render: Render) -> dict:
    """The tokens of a conversation, with the ones to learn.

    Some models drop a mark from an earlier answer once the conversation goes on. The text they read when
    they gave that answer is then not the start of the whole conversation, so the answer gets a branch: it
    leaves the conversation where the texts part, and no token after it can see it."""
    assert places and list(places) == sorted(set(places)), f"answers to learn: {places}"
    assert places[-1] == len(messages) - 1, "the last message is always an answer to learn"
    whole = render(messages, False)
    labels = [IGNORED] * len(whole)
    ids, positions, branches = list(whole), list(range(len(whole))), [TRUNK] * len(whole)
    for place in places:
        assert messages[place]["role"] == "assistant", f"message {place} is not an answer of the model"
        asked, answered = render(messages[:place], True), render(messages[: place + 1], False)
        first = together(asked, answered)
        assert len(asked) - MOST_JOINED <= first < len(answered), "the answer doesn't follow its question"
        shared = together(answered, whole)
        if shared == len(answered):
            labels[first:shared] = answered[first:]
            continue
        start = min(shared, first - 1)
        ids += answered[start:]
        labels += [IGNORED] * (first - start) + answered[first:]
        positions += range(start, len(answered))
        branches += [max(branches) + 1] * (len(answered) - start)
    return {"input_ids": ids, "labels": labels, "position_ids": positions, "branch": branches}


def learned_from(labels: Sequence[int]) -> list[int]:
    """The tokens after which something is learned. The one before a branch is never among them."""
    return [place - 1 for place, label in enumerate(labels) if label != IGNORED]


def grouped(lengths: Sequence[int], most: int) -> list[list[int]]:
    """Which examples of a step are read together: those of close lengths, in as few readings as `most` tokens
    allow, filler included, and with the largest one as small as it can be. A longer example is read alone."""
    order = sorted(range(len(lengths)), key=lengths.__getitem__)

    def filled(room: int) -> list[list[int]]:
        groups: list[list[int]] = []
        for place in order:
            if groups and (len(groups[-1]) + 1) * lengths[place] <= room:
                groups[-1].append(place)
            else:
                groups.append([place])
        return groups

    fewest = len(filled(most))
    rooms = sorted({count * length for length in lengths for count in range(1, len(lengths) + 1)})
    return next(groups for room in rooms if len(groups := filled(room)) == fewest)


def readings(lengths: Sequence[int], batch: int, most: int) -> tuple[float, float]:
    """How many times the model reads during one step, and how many tokens with their filler, on average for
    examples in any order."""
    drawn = random.Random(0).sample(lengths, len(lengths))
    steps = [drawn[start : start + batch] for start in range(0, max(1, len(drawn) - batch + 1), batch)]
    groups = [[step[place] for place in group] for step in steps for group in grouped(step, most)]
    return len(groups) / len(steps), sum(len(group) * max(group) for group in groups) / len(steps)


def side_by_side(rows: list[dict]) -> dict:
    """Examples of several lengths in one table. The filler comes after each text, so no token of the text
    sees it."""
    import torch

    width = max(len(row["input_ids"]) for row in rows)

    def table(name: str, filler: int):
        return torch.tensor([[*row[name], *[filler] * (width - len(row[name]))] for row in rows])

    read = {"input_ids": table("input_ids", FILLER), "labels": table("labels", IGNORED)}
    if any(max(row["branch"]) for row in rows):
        read |= {"position_ids": table("position_ids", width), "branch": table("branch", TRUNK)}
    return read


def in_groups(most: int) -> Callable[[list[dict]], dict]:
    """Turns the examples of a step into the few tables that the model reads one after the other."""

    def collate(rows: list[dict]) -> dict:
        places = grouped([len(row["input_ids"]) for row in rows], most)
        return {"groups": [side_by_side([rows[place] for place in group]) for group in places]}

    return collate


def visible(places, own):
    """What each token of a text can see: the conversation before it, and its own branch before it."""
    count = len(places)
    starts = places.clone()
    for name in range(1, int(own.max()) + 1):
        starts[own == name] = places[own == name].min()
    in_trunk = (own[None, :] == TRUNK) & (places[None, :] < starts[:, None])
    in_own = (own[None, :] == own[:, None]) & (places[None, :] <= places[:, None])
    seen = in_trunk | in_own
    assert seen.shape == (count, count)
    return seen


def refuse_unreadable(rows: list[dict], config) -> None:
    """A branch works only when every layer looks where the mask says. A convolution reads its neighbours."""
    if not any(max(row["branch"]) for row in rows):
        return
    layers = set(getattr(config, "layer_types", None) or ["full_attention"])
    if layers != {"full_attention"}:
        raise RuntimeError(
            "This model changes its earlier answers as a conversation goes on, and it has layers that can't "
            "read them apart. Learn only the last answer of each example."
        )


def losses(model, read: dict):
    """The loss of each token to learn, and the example it belongs to. The last layer works only where
    something is learned: all the places need far more memory than a graphics card has when a conversation is
    long."""
    import torch

    wanted = read["labels"][:, 1:]
    learned = wanted != IGNORED
    asked = {"input_ids": read["input_ids"], "use_cache": False}
    if "branch" in read:
        rows = zip(read["position_ids"], read["branch"], strict=True)
        asked["attention_mask"] = torch.stack([visible(*row) for row in rows])[:, None]
        asked["position_ids"] = read["position_ids"]

    def only_learned(_, given):
        return (given[0][:, :-1][learned][None],)

    hook = model.get_output_embeddings().register_forward_pre_hook(only_learned)
    try:
        logits = model(**asked).logits[0]
    finally:
        hook.remove()
    assert len(logits) == int(learned.sum()), "one answer of the last layer for each token to learn"
    found = torch.nn.functional.cross_entropy(logits.float(), wanted[learned], reduction="none")
    return found, learned.nonzero()[:, 0]


def with_every_answer(base):
    """The usual trainer, which reads the examples of a step group by group. Each learned token counts as much
    as if every example were read alone, and so does each example of the validation."""

    class EveryAnswer(base):
        readings = 0

        def training_step(self, model, inputs, num_items_in_batch=None):
            groups = inputs["groups"]
            learned = sum(int((group["labels"] != IGNORED).sum()) for group in groups)
            self.readings += len(groups)
            return sum(super(EveryAnswer, self).training_step(model, group, learned) for group in groups)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            assert not return_outputs and num_items_in_batch, "a step gives the number of tokens it learns"
            return losses(model, inputs)[0].sum() / num_items_in_batch

        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            import torch

            means = []
            with torch.no_grad(), self.compute_loss_context_manager():
                for group in self._prepare_inputs(inputs)["groups"]:
                    found, owner = losses(model, group)
                    means += [found[owner == row].mean() for row in range(len(group["labels"]))]
            return torch.stack(means).mean(), None, None

    return EveryAnswer
