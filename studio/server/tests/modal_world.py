"""A stand-in for Modal with a virtual clock. The studio, the guard and the training job are the real code,
each in its own thread, and exactly one of them runs at a time. Nothing reaches the network."""

from __future__ import annotations

import itertools
import sys
import tempfile
import threading
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace

import modal.exception as errors
from studio.trainer import Job
from studio.trainer.modal_gpu import SHARED_APP, ModalTrainer, own_app
from studio_gpu import guard, modal_job

from studio import catalogue, db, engine, gpu_job, ledger, together

START = 1_800_000_000.0
HOUR = 3600.0
FOREVER = float("inf")
RESULT_KEPT = 7 * 24 * HOUR
TRAINING_PIECE_SECONDS = 10
CALL_SECONDS = 0.05
MAX_TURNS = 400_000
OFFLINE = errors.ConnectionError("no network")


class Killed(BaseException):
    """The process or the machine of this thread is gone."""


class Clock:
    """Runs the actor that waits for the earliest moment, one at a time."""

    def __init__(self, horizon: float) -> None:
        self.now, self.horizon = START, START + horizon
        self._order, self._changed, self._own = itertools.count(), threading.Condition(), threading.local()
        self._waiting: list[SimpleNamespace] = []
        self._running, self._over = 0, False
        self.between = lambda: None

    @property
    def actor(self) -> SimpleNamespace:
        return self._own.actor

    def spawn(self, run, *, host: str, call: str = "", job: str = "") -> SimpleNamespace:
        actor = SimpleNamespace(host=host, call=call, job=job, dead=False, done=False, value=None, error=None)

        def body() -> None:
            self._own.actor = actor
            try:
                self.wait(0)
                actor.value = run()
            except Killed:
                actor.dead = True
            except BaseException as error:
                actor.error = error
            finally:
                actor.done = True
                with self._changed:
                    self._running -= 1
                    self._changed.notify_all()

        with self._changed:
            self._running += 1
        threading.Thread(target=body, daemon=True).start()
        return actor

    def wait(self, seconds: float, until=lambda: False) -> None:
        actor = self.actor
        if actor.dead:
            raise Killed
        turn = SimpleNamespace(
            at=self.now + seconds, order=next(self._order), until=until, go=False, actor=actor
        )
        with self._changed:
            self._waiting.append(turn)
            self._running -= 1
            self._changed.notify_all()
            while not turn.go:
                self._changed.wait()
        if actor.dead or self._over:
            raise Killed

    def run(self) -> None:
        with self._changed:
            for _ in range(MAX_TURNS):
                while self._running:
                    self._changed.wait()
                self.between()
                if not self._waiting:
                    return
                ready = [turn for turn in self._waiting if turn.actor.dead or turn.until()]
                if ready:
                    chosen = min(ready, key=lambda turn: turn.order)
                else:
                    chosen = min(self._waiting, key=lambda turn: (turn.at, turn.order))
                    self._over = self._over or chosen.at > self.horizon
                    self.now = self.horizon if self._over else max(self.now, chosen.at)
                self._waiting.remove(chosen)
                chosen.go = True
                self._running += 1
                self._changed.notify_all()
        raise AssertionError(f"the scenario needed more than {MAX_TURNS} turns")


@dataclass(kw_only=True)
class Machine:
    """What happens to a function's machines. Moments are in seconds after the studio sent the job."""

    queue: float = 5
    startup: float = 10
    crashes: bool = False
    moved_at: tuple[float, ...] = ()
    again_after: float = 20


@dataclass(kw_only=True)
class Training(Machine):
    """`dies_after` ends each of its machines that many seconds after it began to train."""

    work: float = 300
    dies_after: float = FOREVER
    raises: Exception | None = None
    ends_with: BaseException | None = None


@dataclass(kw_only=True)
class Watcher(Machine):
    queue: float = 2
    startup: float = 3


@dataclass(kw_only=True)
class Scene:
    """`faults(host, what, at)` gives the error of one call to Modal, and `slow(host, what)` its time. The
    studio's process dies at `dies_at`, or when it makes the call `dies_on`, and opens again at each of
    `opens_at`."""

    training: Training = field(default_factory=Training)
    guard: Watcher = field(default_factory=Watcher)
    faults: object = lambda host, what, at: None
    slow: object = lambda host, what: CALL_SECONDS
    stops_at: float = FOREVER
    dies_at: float = FOREVER
    dies_on: str = ""
    opens_at: tuple[float, ...] = ()
    sleeps: tuple[tuple[float, float], ...] = ()
    clock_off_by: float = 0
    horizon: float = 48 * HOUR


@dataclass(kw_only=True)
class Outcome:
    ended: str
    error: str
    result: dict | None
    entry: dict
    paid_seconds: float
    finished: int
    sent: int
    left_running: int
    outlived: int
    emitted: list
    store: dict

    @property
    def cost(self) -> float:
        return self.paid_seconds * catalogue.most_usd_per_second(JOB)

    @property
    def least_cost(self) -> float:
        return self.paid_seconds * catalogue.gpu(JOB.gpu).usd_per_second


JOB = Job(
    id="job",
    kind="train",
    gpu="L4",
    **catalogue.USUAL_MACHINE,
    max_seconds=1800,
    download_gb=0.0,
    spec={"resume": []},
    app=own_app("job"),
)


class World:
    """What the code sees as the library `modal`."""

    exception = errors

    def __init__(self, scene: Scene, *, jobs: dict[str, Scene] | None = None) -> None:
        """`jobs` gives each run its own machines and faults, by the first part of its job's name."""
        self.scene, self.clock, self.jobs = scene, Clock(scene.horizon), jobs or {}
        self.kept: dict = {}
        self.calls: dict[str, SimpleNamespace] = {}
        self.paid: Counter = Counter()
        self.up: Counter = Counter()
        self.finished: Counter = Counter()
        self.progress: Counter = Counter()
        self.emitted: list = []
        self.studio: SimpleNamespace | None = None
        self.stopped: set[str] = set()
        self.deployed: set[str] = set()
        self.Environment = SimpleNamespace(
            from_context=lambda: SimpleNamespace(apps=SimpleNamespace(list=lambda: self._listed()))
        )
        self.Dict = SimpleNamespace(from_name=lambda *_, **__: Kept(self))
        self.Volume = SimpleNamespace(
            from_name=lambda *_, **__: SimpleNamespace(commit=lambda: None, remove_file=lambda *_, **__: None)
        )
        self.Function = SimpleNamespace(from_name=self._function)
        self.FunctionCall = SimpleNamespace(from_id=lambda name: Call(self, name))
        self.App = SimpleNamespace(lookup=self._app)

    @property
    def at(self) -> float:
        return self.clock.now - START

    def of(self, job: str) -> Scene:
        return self.jobs.get(job.split("-")[0], self.scene)

    def current_function_call_id(self) -> str:
        return self.clock.actor.call

    def reach(self, what: str) -> None:
        """One call to Modal, from this Mac or from a machine there."""
        actor = self.clock.actor
        self.clock.wait(self.scene.slow(actor.host, what))
        if actor.host == "mac" and what == self.scene.dies_on and not self.studio.dead:
            self.studio.dead = True
            raise Killed
        self._fail(what)

    def _fail(self, what: str) -> None:
        error = self.of(self.clock.actor.job).faults(self.clock.actor.host, what, self.at)
        if error is not None:
            raise error

    def _app(self, name: str):
        def stop() -> None:
            self.reach("stop app")
            self.stopped.add(name)
            self.ended(name)
            for call in self.calls.values():
                if call.app == name and not call.over:
                    call.answer, call.over = (errors.RemoteError(""), None), True

        self.reach("look up app")
        if name in self.stopped:
            raise errors.NotFoundError("no such app")
        return SimpleNamespace(stop=stop)

    def ended(self, app: str) -> None:
        """A test can watch which apps are stopped."""

    def _listed(self) -> list:
        """Those that `modal run` opens have no name."""
        self.reach("list apps")
        return [SimpleNamespace(name=app) for app in (None, *sorted(self.deployed - self.stopped))]

    def deploy(self, app: str) -> None:
        self.reach("deploy")
        self.deployed.add(app)

    def _function(self, app: str, name: str):
        def stats():
            self.reach("stats")
            if app in self.stopped:
                raise errors.NotFoundError("no such app")
            own = (call.app == app and call.name == name for call in self.calls.values() if not call.over)
            up = self.up[app, name]
            return SimpleNamespace(num_total_runners=up, backlog=max(0, sum(own) - up))

        return SimpleNamespace(spawn=lambda sent: self._spawn(app, name, sent), get_current_stats=stats)

    def _spawn(self, app: str, name: str, sent: dict):
        self.reach(f"send {name}")
        if app in self.stopped:
            raise errors.NotFoundError("no such app")
        call = SimpleNamespace(
            id=f"fc-{name}-{len(self.calls)}",
            app=app,
            name=name,
            sent=sent,
            over=False,
            hears=True,
            answer=None,
            ended_at=None,
        )
        self.calls[call.id] = call
        self.clock.spawn(lambda: self._host(call), host="platform")
        actor = self.clock.actor
        if actor.host == "mac" and self.scene.dies_on == f"sent {name}" and not self.studio.dead:
            self.studio.dead = True
            raise Killed
        self._fail(f"sent {name}")
        return Call(self, call.id)

    def _host(self, call: SimpleNamespace) -> None:
        """Modal's own part: waits for a machine, starts it, and starts it again as often as it is lost."""
        scene, wait = self.of(call.sent["id"]), self.clock.wait
        plan = scene.training if call.name == "train" else scene.guard
        wait(plan.queue, lambda: call.over)
        while not call.over:
            since, call.hears = self.clock.now, False
            self.up[call.app, call.name] += 1
            wait(plan.startup, lambda: call.over)
            if not call.over and not plan.crashes:
                self._machine(call, plan)
            self.paid[call.sent["id"], call.name] += self.clock.now - since
            self.up[call.app, call.name] -= 1
            if not call.over:
                wait(plan.again_after, lambda: call.over)
        call.ended_at = self.clock.now

    def _machine(self, call: SimpleNamespace, plan: Machine) -> None:
        run = modal_job.run if call.name == "train" else guard.run
        if call.name == "train" and plan.ends_with is not None:
            run = self._breaks
        code = self.clock.spawn(lambda: run(call.sent), host="modal", call=call.id, job=call.sent["id"])
        since, call.hears = self.clock.now, True
        moved = min((START + at for at in plan.moved_at if START + at > since), default=FOREVER)
        dies = since + getattr(plan, "dies_after", FOREVER)
        limit = since + (call.sent["max_seconds"] if call.name == "train" else FOREVER)
        cut = min(moved, dies, limit)
        self.clock.wait(cut - since, lambda: code.done or call.over)
        if code.done and not call.over:
            call.answer, call.over = (code.error, code.value), True
        elif not call.over:
            code.dead = True
            if cut == limit:
                call.answer, call.over = (errors.FunctionTimeoutError("too long"), None), True
        else:
            code.dead = True
        call.hears = False

    def _breaks(self, sent: dict) -> None:
        raise self.of(sent["id"]).training.ends_with

    def train(self, spec: dict, out, report) -> dict:
        job = self.clock.actor.job
        plan = self.of(job).training
        while self.progress[job] < plan.work:
            piece = min(TRAINING_PIECE_SECONDS, plan.work - self.progress[job])
            self.clock.wait(piece)
            self.progress[job] += piece
        if plan.raises is not None:
            raise plan.raises
        self.finished[job] += 1
        return {"steps": 1, "files": []}


class Kept:
    def __init__(self, world: World) -> None:
        self._world = world

    def hydrate(self) -> Kept:
        return self

    def put(self, key: str, value, *, skip_if_exists: bool = False) -> bool:
        self._world.reach("put")
        if skip_if_exists and key in self._world.kept:
            return False
        self._world.kept[key] = value
        return True

    def get(self, key: str, default=None):
        self._world.reach("get")
        return self._world.kept.get(key, default)

    def pop(self, key: str, default=None):
        self._world.reach("pop")
        return self._world.kept.pop(key, default)


class Call:
    def __init__(self, world: World, name: str) -> None:
        self._world, self.object_id = world, name

    def get(self, timeout: float):
        world, call = self._world, self._world.calls[self.object_id]
        world.reach("result")
        world.clock.wait(0 if call.over else timeout, lambda: call.over)
        if not call.over:
            raise TimeoutError
        if world.clock.now - (call.ended_at or world.clock.now) > RESULT_KEPT:
            raise errors.OutputExpiredError
        error, value = call.answer
        if error is not None:
            raise error
        return value

    def cancel(self, *, terminate_containers: bool) -> None:
        """Seen on the real Modal on 27 December 2026: a call that crashes while starting takes a cancel
        without an error, and is started again all the same. It ends when its app does."""
        assert terminate_containers, "otherwise its machine goes on"
        self._world.reach("cancel")
        call = self._world.calls[self.object_id]
        if call.over or not call.hears:
            return
        call.answer = (errors.RemoteError("Function call was cancelled by user or a failure."), None)
        call.over = True


class QuietReport:
    def __init__(self, store, job_id: str, volume, *, before: float) -> None: ...

    def send(self, kind: str, **payload) -> None: ...

    def saved(self) -> None: ...

    def close(self) -> None: ...


class MovedTrainer(ModalTrainer):
    """The real trainer. Only the image of the machine isn't built."""

    name = "real"

    def account(self, job: Job) -> str:
        return "modal"

    def definition(self, job: Job):
        return SimpleNamespace(deploy=lambda **_: sys.modules["modal"].deploy(job.app or SHARED_APP)), None


def _install(world: World, monkeypatch, folder) -> None:
    clock, scene = world.clock, world.scene

    def on_mac() -> bool:
        return clock.actor.host == "mac"

    def slept() -> float:
        return sum(max(0.0, min(end, world.at) - start) for start, end in scene.sleeps)

    def now() -> float:
        return clock.now + (scene.clock_off_by if on_mac() else 0)

    def sleep(seconds: float) -> None:
        clock.wait(seconds)
        for start, end in scene.sleeps if on_mac() else ():
            if start <= world.at < end:
                clock.wait(end - world.at)

    def timer(seconds: float, run):
        made = SimpleNamespace(off=False)
        call, job = clock.actor.call, clock.actor.job

        def body() -> None:
            clock.wait(seconds)
            if not made.off:
                run()

        made.start = lambda: clock.spawn(body, host="modal", call=call, job=job)
        made.cancel = lambda: setattr(made, "off", True)
        return made

    class Dated(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromtimestamp(now(), tz)

    shared = SimpleNamespace(
        time=now, sleep=sleep, monotonic=lambda: clock.now - (slept() if on_mac() else 0)
    )
    for module in (guard, modal_job, sys.modules[ModalTrainer.__module__], gpu_job):
        monkeypatch.setattr(module, "time", shared)
    trains = ModuleType("studio_gpu.train")
    trains.train = world.train
    monkeypatch.setitem(sys.modules, "studio_gpu.train", trains)
    monkeypatch.setitem(sys.modules, "modal", world)
    monkeypatch.setattr(guard, "print", lambda *_: None, raising=False)
    monkeypatch.setattr(modal_job, "threading", SimpleNamespace(Timer=timer))
    monkeypatch.setattr(modal_job, "DictReport", QuietReport)
    monkeypatch.setattr(modal_job, "VOLUME_FOLDER", str(folder))
    monkeypatch.setattr(gpu_job, "datetime", Dated)
    monkeypatch.setattr("studio.trainer.modal_gpu._modal", lambda: world)
    monkeypatch.setattr("studio.trainer.modal_gpu.signed_in", lambda: True)
    for module in (db, ledger):
        monkeypatch.setattr(module, "now", lambda: datetime.fromtimestamp(now(), UTC).isoformat())


def _step(database) -> None:
    """The training step of a run whose price is approved."""
    db.initialise(database)
    with db.session(database) as connection:
        connection.execute("PRAGMA foreign_keys = OFF")
        for table, known in (
            ("pipelines", {"id": "p", "trainer": "real", "status": "stopped"}),
            ("steps", {"pipeline_id": "p", "loop": 1, "name": "train", "status": "running"}),
        ):
            columns = connection.execute(f"PRAGMA table_info({table})").fetchall()
            wanted = {row["name"]: 0 if "INT" in row["type"] else "" for row in columns if row["notnull"]}
            values = {**wanted, **known}
            marks = ", ".join("?" * len(values))
            connection.execute(
                f"INSERT INTO {table} ({', '.join(values)}) VALUES ({marks})", [*values.values()]
            )


def play(scene: Scene, monkeypatch, folder, *, after=None) -> Outcome:
    """Runs the scene to its end, then calls `after(world, connection, trainer)` on this Mac."""
    folder = Path(tempfile.mkdtemp(dir=folder))
    world, database = World(scene), folder / "studio.db"
    trainer = MovedTrainer(database)
    _install(world, monkeypatch, folder)
    _step(database)
    end = SimpleNamespace(ended="", error="", result=None, at=FOREVER)

    def studio() -> None:
        with db.session(database) as connection:
            connection.execute("PRAGMA foreign_keys = OFF")
            context = SimpleNamespace(
                connection=connection,
                trainer=trainer,
                id="p",
                loop=1,
                step="train",
                emit=lambda kind, **payload: world.emitted.append((world.at, kind, payload)),
                should_stop=lambda: world.at >= scene.stops_at,
            )
            try:
                end.result = gpu_job.run(context, lambda: JOB, download=lambda result: [])
                end.ended = "ok"
            except Exception as error:
                end.ended, end.error = type(error).__name__, str(error)
            if after is not None:
                after(world, connection, trainer)
            end.at = clock.now

    def director() -> None:
        world.studio = clock.spawn(studio, host="mac")
        if scene.dies_at < FOREVER:
            clock.wait(scene.dies_at)
            world.studio.dead = True
        for at in scene.opens_at:
            clock.wait(max(0.0, at - world.at))
            if world.studio.dead:
                world.studio = clock.spawn(studio, host="mac")

    clock = world.clock

    clock.spawn(director, host="platform")
    clock.run()
    with db.session(database) as connection:
        rows = connection.execute("SELECT state, spent_usd, note FROM ledger").fetchall()
    trainings = [call for call in world.calls.values() if call.name == "train"]
    return Outcome(
        ended=end.ended,
        error=end.error,
        result=end.result,
        entry=dict(rows[0]) if rows else {},
        paid_seconds=world.paid[JOB.id, "train"],
        finished=world.finished[JOB.id],
        sent=len(trainings),
        left_running=sum(not call.over for call in trainings),
        outlived=sum((call.ended_at or FOREVER) > end.at + 1 for call in trainings),
        emitted=world.emitted,
        store=world.kept,
    )


STUDIO_WAITS = 60
OPENED_FOR = 10 * HOUR


@dataclass(kw_only=True)
class Together:
    """Several runs at once, each with its own machines, faults and moment to be stopped. `dies_at_call` ends
    the studio at that call to Modal, counted over all its threads, and `dies_once_held` right after the sum
    is set aside. `stops_all_at` presses the button that stops them all."""

    jobs: tuple[Scene, ...]
    dies_at: float = FOREVER
    dies_at_call: int = 0
    dies_once_held: bool = False
    opens_at: tuple[float, ...] = ()
    sleeps: tuple[tuple[float, float], ...] = ()
    stops_all_at: float = FOREVER
    horizon: float = 24 * HOUR


@dataclass(kw_only=True)
class Ended:
    """What became of one run."""

    status: str
    training: str
    error: str
    ledger: list[dict]
    approved_usd: float
    paid_seconds: float
    sent: int
    finished: int
    left_running: int

    @property
    def cost(self) -> float:
        return self.paid_seconds * catalogue.most_usd_per_second(JOB)

    @property
    def least_cost(self) -> float:
        return self.paid_seconds * catalogue.gpu(JOB.gpu).usd_per_second


class ManyWorld(World):
    def __init__(self, scene: Together, ids: list[str]) -> None:
        super().__init__(
            Scene(horizon=scene.horizon, sleeps=scene.sleeps), jobs=dict(zip(ids, scene.jobs, strict=True))
        )
        self.together, self.mac_calls, self.mac = scene, 0, []

    def on_mac(self, run, job: str = "") -> SimpleNamespace:
        self.mac.append(self.clock.spawn(run, host="mac", job=job))
        return self.mac[-1]

    def close_studio(self) -> None:
        for actor in self.mac:
            actor.dead = True

    def reach(self, what: str) -> None:
        if self.clock.actor.host == "mac" and not self.clock.actor.dead:
            self.mac_calls += 1
            if self.mac_calls == self.together.dies_at_call:
                self.close_studio()
                raise Killed
        self.studio = self.clock.actor
        super().reach(what)


class ClockLock:
    """`threading.Lock` on the virtual clock."""

    def __init__(self, clock: Clock) -> None:
        self._clock, self._owner = clock, None

    def __enter__(self) -> None:
        self._clock.wait(FOREVER, lambda: self._owner is None or self._owner.done)
        self._owner = self._clock.actor

    def __exit__(self, *_) -> None:
        self._owner = None


def holds(page: dict) -> None:
    """What is true of the page of a comparison, whatever happened."""
    for run in page["runs"]:
        working = run["status"] in together.ALIVE
        assert not run["training"] or (working and run["at"] == "train"), run
        assert run["seconds_left"] is None or run["training"], "time is left only to a machine"
        assert run["most_usd"] >= run["usd"] >= 0, run
        assert run["training"] or run["most_usd"] == run["usd"], "no machine, so nothing more can be spent"
        assert bool(run["error"]) == (run["status"] in ("failed", "stopped")), run
        assert ("scores" in run) == (page["verdict"] is not None), "a score showed before the verdict"
    working = [run for run in page["runs"] if run["status"] in together.ALIVE]
    assert page["kept"] or (page["verdict"] is None) == bool(working), "decided once none is at work"


def play_together(scene: Together, monkeypatch, paths, trainer_of=MovedTrainer) -> dict[str, Ended]:
    """`paths` holds a studio whose comparison is approved and not started. The engine that sends and follows
    the trainings is the real one, with its threads on the virtual clock."""
    with db.session(paths.database) as connection:
        ids = [
            row["pipeline_id"]
            for row in connection.execute("SELECT pipeline_id FROM side_by_side_runs ORDER BY place")
        ]
        group = together.group_of(connection, ids[0])
    world = ManyWorld(scene, ids)
    clock = world.clock
    _install(world, monkeypatch, paths.home)

    class Thread:
        def __init__(self, *, target, args, daemon: bool) -> None:
            assert daemon, "a thread that the studio waits for would keep it open"
            self._run, self._job = lambda: target(*args), args[0]

        def start(self) -> None:
            self._actor = world.on_mac(self._run, self._job)

        def join(self) -> None:
            clock.wait(FOREVER, lambda: self._actor.done)

    trainer = trainer_of(paths.database)
    monkeypatch.setattr("studio.engine.threading", SimpleNamespace(Thread=Thread))
    for lock in ("DEPLOYING", "SENDING"):
        monkeypatch.setattr(f"studio.trainer.modal_gpu.{lock}", ClockLock(clock))
    hold = ledger.hold

    def held(*args, **kwargs) -> None:
        hold(*args, **kwargs)
        if scene.dies_once_held and not getattr(world, "died", False):
            world.died = True
            world.close_studio()
            raise Killed

    monkeypatch.setattr("studio.ledger.hold", held)

    def studio() -> None:
        with db.session(paths.database) as connection:
            until = clock.now + OPENED_FOR
            while clock.now < until:
                ready = next(filter(None, (together.ready_to_train(connection, one) for one in ids)), [])
                if ready:
                    engine._train_together(connection, paths, trainer, ready)
                    continue
                gpu_job.clear_unconfirmed(connection, trainer)
                clock.wait(STUDIO_WAITS)

    def pressed(at: float, run) -> None:
        def body() -> None:
            clock.wait(at)
            with db.session(paths.database) as connection:
                run(connection)

        world.on_mac(body)

    def director() -> None:
        world.on_mac(studio)
        for one, job in zip(ids, scene.jobs, strict=True):
            if job.stops_at < FOREVER:
                pressed(job.stops_at, lambda connection, one=one: engine.stop(connection, trainer, one))
        if scene.stops_all_at < FOREVER:
            pressed(scene.stops_all_at, lambda connection: engine.stop_together(connection, trainer, group))
        if scene.dies_at < FOREVER:
            clock.wait(scene.dies_at)
            world.close_studio()
        for at in scene.opens_at:
            clock.wait(max(0.0, at - world.at))
            if world.mac[0].dead and all(actor.dead or actor.done for actor in world.mac):
                world.on_mac(studio)

    clock.spawn(director, host="platform")
    with db.session(paths.database) as reader:
        written = None

        def someone_reads_the_page() -> None:
            nonlocal written
            version = reader.execute("PRAGMA data_version").fetchone()[0]
            if version != written:
                written = version
                holds(together.page(reader, paths, group))

        clock.between = someone_reads_the_page
        clock.run()
    found = {}
    with db.session(paths.database) as connection:
        for one in ids:
            trainings = [
                call
                for call in world.calls.values()
                if call.name == "train" and call.sent["id"].startswith(f"{one}-")
            ]
            step = next(s for s in engine.steps_of(connection, one) if s["name"] == "train")
            price = next(s for s in engine.steps_of(connection, one) if s["name"] == "price")
            rows = connection.execute(
                "SELECT * FROM ledger WHERE pipeline_id = ? AND account = 'modal'", (one,)
            ).fetchall()
            found[one] = Ended(
                status=engine.get(connection, one)["status"],
                training=step["status"],
                error=step["error"],
                ledger=[dict(row) for row in rows],
                approved_usd=price["outputs"]["approved_usd"],
                paid_seconds=sum(
                    v
                    for (job, name), v in world.paid.items()
                    if name == "train" and job.startswith(f"{one}-")
                ),
                sent=len(trainings),
                finished=sum(v for job, v in world.finished.items() if job.startswith(f"{one}-")),
                left_running=sum(not call.over for call in trainings),
            )
    return found
