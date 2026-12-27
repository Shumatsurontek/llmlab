"""Sends one paid training from inside Modal and watches it, so that its cost has an end even when the
studio's Mac is off. The studio only ever sends the guard: no training is at Modal without one.

Modal starts a crashed machine again without limit, and may move this guard too. What it did is written in the
shared store, so a guard that starts again goes on with the same training and the same times."""

from __future__ import annotations

import time
import uuid
from itertools import chain, repeat

LOOK_SECONDS = 60
AGAIN_SECONDS = 5
CONFIRM_SECONDS = 10
FIRST_PAUSES = (0, 5, 10, 20, 40)
LATER_PAUSE = 60
PATIENCE_SECONDS = 6 * 3600
GUARD = "guard"
CANCELLED = "cancelled"
NOT_SENT = "not sent"
LOST = "lost"
NEVER_BEGAN = "never began"
TOO_LONG = "too long"
STOPPED = "stopped"
STOPPING = "stopping"
NOT_STOPPED = "not stopped"
STILL_RUNS = "Modal still shows it as running."
ERROR_CHARS = 200


def claim_key(job_id: str) -> str:
    """Held by the call that trains, or by whoever stopped it first."""
    return f"{job_id}/claim"


def guard_key(job_id: str) -> str:
    """What the guard did to end the training."""
    return f"{job_id}/guard"


def call_key(job_id: str) -> str:
    """The training that the guard sent, or that it sent none."""
    return f"{job_id}/call"


def sending_key(job_id: str) -> str:
    """Written before the training is sent, by the only guard that may send it."""
    return f"{job_id}/sending"


def began_key(job_id: str) -> str:
    """The guard's first start. Both limits count from it, on Modal's clock."""
    return f"{job_id}/began"


def is_training(holder: str | None) -> bool:
    return holder not in (None, GUARD, CANCELLED, NOT_SENT)


def _pauses():
    return chain(FIRST_PAUSES, repeat(LATER_PAUSE))


def _describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"[:ERROR_CHARS]


def _ended(modal) -> tuple[type[BaseException], ...]:
    """How Modal says that a call is over. Anything else may be the network, so the guard stays."""
    errors = modal.exception
    return (
        errors.FunctionTimeoutError,
        errors.OutputExpiredError,
        errors.InputCancellation,
        errors.RemoteError,
        errors.InternalFailure,
        errors.ExecutionError,
    )


def _begin(modal, store, job_id: str) -> dict:
    """A guard that starts again learns only here that it has a training to end, so it insists."""
    own = {"at": time.time(), "guard": modal.current_function_call_id()}
    for pause in _pauses():
        time.sleep(pause)
        try:
            store.put(began_key(job_id), own, skip_if_exists=True)
            return store.get(began_key(job_id))
        except Exception as error:
            print(f"Asking again after {type(error).__name__}")
            if time.time() >= own["at"] + PATIENCE_SECONDS:
                raise
    raise AssertionError("the pauses have no end")


def _send(modal, store, watch: dict) -> str:
    """Sends the training at most once, and gives its name. A guard writes that it sends before it looks at
    the claim, and the studio claims before it looks at that: one of the two always sees the other.

    A training that has begun holds the claim with its own name, which finds a send whose answer was lost.
    That nothing was sent is written even after the time to begin: without it the studio never settles the
    job."""
    job, own, name, tried, heard = watch["id"], uuid.uuid4().hex, "", False, False
    while time.time() < (watch["begin_by"] if heard and name != NOT_SENT else watch["end_at"]):
        try:
            if name:
                store.put(call_key(job), name)
                return name
            if known := store.get(call_key(job)):
                return known
            store.put(sending_key(job), {"by": own, "at": time.time()}, skip_if_exists=True)
            mine = store.get(sending_key(job))["by"] == own and not tried
            holder = store.get(claim_key(job))
            heard = True
            if is_training(holder):
                name = holder
            elif mine and (holder == CANCELLED or time.time() >= watch["begin_by"]):
                name = NOT_SENT
            elif mine:
                tried = True
                name = modal.Function.from_name(watch["app"], watch["function"]).spawn(watch["job"]).object_id
            elif holder is not None:
                return LOST
            if name:
                continue
        except Exception as error:
            print(f"Asking again after {type(error).__name__}")
        time.sleep(AGAIN_SECONDS)
    return name or LOST


def _take(store, job_id: str) -> str:
    """Takes the job from a training that has not begun. One that has begun keeps it."""
    store.put(claim_key(job_id), GUARD, skip_if_exists=True)
    return store.get(claim_key(job_id))


def _wait(modal, store, watch: dict, name: str) -> str:
    """Why the training must be stopped, or nothing when it ended by itself."""
    begun = False
    while time.time() < watch["end_at"]:
        try:
            if not begun:
                late = time.time() >= watch["begin_by"]
                holder = _take(store, watch["id"]) if late else store.get(claim_key(watch["id"]))
                if holder in (GUARD, CANCELLED):
                    return NEVER_BEGAN if holder == GUARD else CANCELLED
                begun = holder == name
            limit = watch["end_at"] if begun else watch["begin_by"]
            left = max(0.0, min(LOOK_SECONDS, limit - time.time()))
            modal.FunctionCall.from_id(name).get(timeout=left)
            return ""
        except _ended(modal):
            return ""
        except TimeoutError:
            continue
        except Exception as error:
            print(f"Asking again after {type(error).__name__}")
            time.sleep(AGAIN_SECONDS)
    return TOO_LONG


def _over(modal, watch: dict, call) -> bool:
    """Modal hands on the training's own exception as it was, and it can look like a network failure. What
    the function still runs then tells them apart."""
    try:
        call.get(timeout=CONFIRM_SECONDS)
    except _ended(modal):
        return True
    except TimeoutError:
        return False
    except Exception:
        left = modal.Function.from_name(watch["app"], watch["function"]).get_current_stats()
        return left.num_total_runners == 0 and left.backlog == 0
    return True


def _tell(store, job_id: str, told: dict) -> bool:
    try:
        store.put(guard_key(job_id), told)
        return True
    except Exception as error:
        print(f"Could not tell the studio: {_describe(error)}")
        return False


def _end_app(modal, watch: dict) -> None:
    """Ends everything in the app of this training, this guard included."""
    assert watch["app"].endswith(f"-{watch['id']}"), f"{watch['app']} can hold other trainings"
    modal.App.lookup(watch["app"]).stop()


def _stop(modal, store, watch: dict, name: str, why: str) -> dict:
    """Ends the training and its machines, and leaves what happened where the studio can read it.

    Modal takes the cancel of a machine that crashes while starting, and starts it again all the same. So what
    a cancel did not end is ended with its app. This guard goes off with it, and says so first."""
    told = {"why": why, "at": time.time(), "state": NOT_STOPPED, "error": STILL_RUNS}
    until, warned = time.time() + PATIENCE_SECONDS, False
    for pause in _pauses():
        time.sleep(pause)
        try:
            call = modal.FunctionCall.from_id(name)
            call.cancel(terminate_containers=True)
            if _over(modal, watch, call):
                told = {**told, "at": time.time(), "state": STOPPED, "error": ""}
            else:
                told = {**told, "at": time.time(), "state": STOPPING, "error": ""}
                if _tell(store, watch["id"], told) or warned:
                    _end_app(modal, watch)
                warned = True
        except Exception as error:
            told = {**told, "state": NOT_STOPPED, "error": _describe(error)}
        if (_tell(store, watch["id"], told) and told["state"] == STOPPED) or time.time() >= until:
            break
    return told


def _stop_app(modal, store, watch: dict) -> dict:
    """The training was sent and never began, and its name is lost. The app holds this training only.

    This guard goes off with the app, so it only says that it is stopping. The studio asks Modal what is
    left."""
    told = {"why": NEVER_BEGAN, "at": time.time(), "state": STOPPING, "error": ""}
    until = time.time() + PATIENCE_SECONDS
    for pause in _pauses():
        time.sleep(pause)
        try:
            holder = _take(store, watch["id"])
            if is_training(holder):
                store.put(call_key(watch["id"]), holder)
                return _follow(modal, store, watch, holder)
            told = {**told, "at": time.time()}
            store.put(guard_key(watch["id"]), told)
            _end_app(modal, watch)
        except modal.exception.NotFoundError:
            break
        except Exception as error:
            told = {**told, "error": _describe(error)}
        if time.time() >= until:
            break
    return told


def _follow(modal, store, watch: dict, name: str) -> dict:
    why = _wait(modal, store, watch, name)
    return _stop(modal, store, watch, name, why) if why else {}


def run(watch: dict) -> dict:
    """Its own failure never has the type of a network failure, which the studio would take for its own."""
    try:
        return _run(watch)
    except Exception as error:
        raise RuntimeError(_describe(error)) from None


def _run(watch: dict) -> dict:
    """`watch` holds the job's id, the store, the app and its function, what to send it, and both limits."""
    import modal

    store = modal.Dict.from_name(watch["store"])
    began = _begin(modal, store, watch["id"])["at"]
    watch = {**watch, "begin_by": began + watch["begin_seconds"], "end_at": began + watch["life_seconds"]}
    name = _send(modal, store, watch)
    if name == NOT_SENT:
        return {}
    if name == LOST:
        return _stop_app(modal, store, watch)
    return _follow(modal, store, watch, name)
