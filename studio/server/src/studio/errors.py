from __future__ import annotations


class StudioError(Exception):
    """An expected failure whose message is written for the person using the studio."""


class Refused(StudioError):
    """A limit or a rule forbids the action. Nothing was started and nothing was spent."""


class StepFailed(StudioError):
    """The step could not finish. Earlier steps keep their results."""


class NotSent(StepFailed):
    """The job was turned away before it was sent. It cost nothing, and trying again later is the answer."""


class Stopped(StudioError):
    """The person asked to stop, or this Mac had to. The step itself did not fail."""


class Waiting(Exception):
    """The step needs the person's decision before it can continue."""

    def __init__(self, outputs: dict) -> None:
        super().__init__("waiting for a decision")
        self.outputs = outputs


class Skipped(Exception):
    """The step has nothing to do in this loop."""

    def __init__(self, reason: str, outputs: dict) -> None:
        super().__init__(reason)
        self.reason = reason
        self.outputs = outputs


class NothingToDo(Exception):
    """The run ends here, and that is its result. Nothing failed, so nothing is left to resume."""

    def __init__(self, reason: str, outputs: dict) -> None:
        super().__init__(reason)
        self.reason = reason
        self.outputs = outputs
