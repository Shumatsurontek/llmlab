"""`studio serve` opens the page. `studio run` does the same steps from the terminal."""

from __future__ import annotations

import argparse
import os
import sys
import time
import webbrowser
from pathlib import Path

from studio import background, catalogue, claude_cli, engine, examples, llama
from studio.benchmarks import offered
from studio.config import HOME_VARIABLE, PREVIEW_VARIABLE, TRAINER_VARIABLE, Paths, load_paths, trainer_name
from studio.db import initialise, now, session
from studio.errors import StudioError
from studio.pipeline.writing import claude_ceiling
from studio.projects import load_project
from studio.rescore import bring_up_to_date
from studio.settings import HERE_MOST_MINUTES, STARTING_SETTINGS, TrainSettings
from studio.steps import STEPS
from studio.swarms import models
from studio.writer import writer_of

HOST = "127.0.0.1"
DEFAULT_PORT = 4600
AUTOMATIC = "auto"
WAITING_EXIT, FAILED_EXIT = 3, 1
FOLLOW_SECONDS = 0.5
FOLLOW_MAX_SECONDS = 6 * 3600
TITLES = {step.name: step.title for step in STEPS}


def _print_steps(steps: list[dict], shown: set[tuple]) -> None:
    for step in steps:
        key = (step["loop"], step["name"], step["status"], step["attempts"])
        if step["status"] == "todo" or key in shown:
            continue
        shown.add(key)
        cost = step["cost"] or {"gpu_usd": 0.0, "claude_usd": 0.0}
        note = f"  {step['error']}" if step["error"] else ""
        print(
            f"version {step['loop']}  {TITLES[step['name']]:<24} {step['status']:<8} {step['seconds']:6.1f}s"
            f"  GPU ${cost['gpu_usd']:.4f}  Claude ${cost['claude_usd']:.4f}{note}"
        )


def _ask(question: str) -> bool:
    if not sys.stdin.isatty():
        return False
    return input(f"{question} [y/N] ").strip().lower() == "y"


def _decide(connection, paths: Paths, trainer, pipeline: dict, args) -> bool:
    """Answers one of the two questions. False leaves the pipeline waiting."""
    step = next(
        s
        for s in engine.steps_of(connection, pipeline["id"])
        if s["loop"] == pipeline["loop"] and s["status"] == "waiting"
    )
    outputs = step["outputs"]
    if step["name"] == "approve":
        if outputs.get("blocked"):
            print(outputs["blocked"])
            return False
        project = load_project(paths.holding(pipeline["project"]), pipeline["project"])
        rows = examples.pool(connection, project.id, writer=pipeline["writer"], status="pending")
        for row in rows:
            print(
                f"  {row['question']}  {row['answer']}"
                + (f"  [{'; '.join(row['problems'])}]" if row["problems"] else "")
            )
        clean = sum(not row["problems"] for row in rows)
        by = "checks" if args.trust_checks else "person"
        if not (args.trust_checks or _ask(f"Approve the {clean} examples without a problem?")):
            return False
        engine.decide(connection, paths, trainer, pipeline["id"], "approve", {"by": by, "at": now()})
        return True
    if outputs["proposal"]:
        print(f"  Claude: {outputs['proposal']['diagnosis']}\n  Why: {outputs['proposal']['reason']}")
    for place in outputs["places"]:
        print(
            f"  {place['name']}: about {place['expected_seconds'] / 60:.0f} min, ${place['expected_usd']:.2f}"
            f"{', not possible: ' + place['refusal'] if place['refusal'] else ''}"
        )
    print(
        f"  {outputs['settings']}\n"
        f"  Expected ${outputs['expected_usd']:.2f}, at most ${outputs['worst_usd']:.2f}. "
        f"Spent so far ${outputs['spent_usd']:.2f} of ${outputs['budget_usd']:.2f}."
    )
    if not outputs["allowed"]:
        print(f"  {outputs['refusal']}")
        return False
    agreed = args.max_usd_per_version is not None and outputs["worst_usd"] <= args.max_usd_per_version + 1e-9
    if not (agreed or _ask("Start this training?")):
        return False
    decision = {"settings": outputs["settings"], "approved_usd": outputs["worst_usd"], "at": now()}
    engine.decide(connection, paths, trainer, pipeline["id"], "price", decision)
    return True


def _drive(paths: Paths, trainer, pipeline_id: str, args) -> int:
    """Runs the pipeline here, or follows it when the page's server already does the work."""
    shown: set[tuple] = set()
    started = time.monotonic()
    with session(paths.database) as connection:
        while time.monotonic() - started < FOLLOW_MAX_SECONDS:
            pipeline = engine.get(connection, pipeline_id)
            if pipeline["status"] == "running":
                with engine.worker_lock(paths) as mine:
                    if mine:
                        engine.advance(
                            connection, paths, trainer, pipeline_id, args.on_step(connection, shown)
                        )
                if not mine:
                    time.sleep(FOLLOW_SECONDS)
                _print_steps(engine.steps_of(connection, pipeline_id), shown)
                continue
            _print_steps(engine.steps_of(connection, pipeline_id), shown)
            if pipeline["status"] == "waiting":
                if _decide(connection, paths, trainer, pipeline, args):
                    continue
                print(f"Waiting for you. Continue with: studio continue {pipeline_id}")
                return WAITING_EXIT
            print(f"{pipeline['status']}: {pipeline['reason']}")
            return 0 if pipeline["status"] == "done" else FAILED_EXIT
    raise StudioError(f"Stopped following after {FOLLOW_MAX_SECONDS // 3600} hours. The run continues.")


def _serve(paths: Paths, trainer, args) -> int:
    import uvicorn

    from studio.api import create_app

    web = Path(args.web).resolve() if args.web else None
    assert web is None or (web / "index.html").is_file(), f"{web} holds no built page"
    llama.end_left(paths.home)
    models.end_dead(paths.home)
    app = create_app(paths, trainer, web, with_worker=True)
    kind = (
        "simulation, nothing is real or billed"
        if trainer.name == "fake"
        else "trains on this Mac or on Modal"
    )
    print(f"Studio: http://{HOST}:{args.port}  ({kind})", flush=True)
    uvicorn.run(app, host=HOST, port=args.port, log_level="warning", timeout_graceful_shutdown=2)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="studio", description=__doc__)
    parser.add_argument("--simulate", action="store_true", help="try the studio without training or paying")
    parser.add_argument(
        "--preview", action="store_true", help="show a copy of your data, with Claude and Modal closed"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="open the page's server")
    serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    serve.add_argument("--web", default="", help="folder of the built page")
    opened = commands.add_parser("open", help="start the page's server on its own, and leave it running")
    opened.add_argument("--port", type=int, default=DEFAULT_PORT)
    opened.add_argument("--web", required=True, help="folder of the built page")
    opened.add_argument("--browser", action="store_true", help="show the page in the browser")
    commands.add_parser("close", help="stop the server started by open")
    run = commands.add_parser("run", help="do a whole run")
    run.add_argument("--project", default="emoji")
    run.add_argument("--model", default=catalogue.DEFAULT_MODEL)
    run.add_argument("--examples", type=int, default=200)
    run.add_argument(
        "--gpu",
        choices=[AUTOMATIC, *(gpu.id for gpu in catalogue.GPUS)],
        default=STARTING_SETTINGS.gpu,
        help=f"{AUTOMATIC} takes the cheapest card at Modal that has the memory and the time",
    )
    run.add_argument(
        "--method", choices=[method.id for method in catalogue.METHODS], default=STARTING_SETTINGS.method
    )
    run.add_argument("--rank", type=int, default=STARTING_SETTINGS.lora_rank, help="unused by full")
    run.add_argument("--learning-rate", type=float, help="the method's own by default")
    run.add_argument("--epochs", type=int, default=STARTING_SETTINGS.epochs)
    run.add_argument("--noise", type=int, default=STARTING_SETTINGS.noise)
    run.add_argument("--seed", type=int, default=STARTING_SETTINGS.seed)
    run.add_argument(
        "--patience",
        type=int,
        default=STARTING_SETTINGS.patience,
        help="checks during training without progress before it stops, 0 to go to the last step",
    )
    run.add_argument(
        "--checks",
        type=int,
        default=STARTING_SETTINGS.checks,
        help="checks during training, on unseen examples",
    )
    run.add_argument(
        "--most-minutes",
        type=int,
        default=STARTING_SETTINGS.most_minutes,
        help=f"end it in time, 0 for the studio's own limit, over {HERE_MOST_MINUTES} on Modal only",
    )
    run.add_argument("--region", choices=catalogue.REGION_FACTOR, default=STARTING_SETTINGS.region)
    run.add_argument("--cores", type=int, default=STARTING_SETTINGS.cores, help="of the Modal machine")
    run.add_argument(
        "--memory-gb", type=int, default=STARTING_SETTINGS.memory_gb, help="of the Modal machine"
    )
    run.add_argument(
        "--without-tests",
        action="store_true",
        help="score on the messages kept aside only, to choose between methods",
    )
    run.add_argument(
        "--keep-weights",
        action="store_true",
        help="keep the trained weights of a full fine-tuning, to look inside the model later",
    )
    run.add_argument(
        "--benchmarks",
        nargs="*",
        choices=offered.IDS,
        default=[],
        help="benchmarks to add after the scores, free on this Mac",
    )
    run.add_argument("--versions", type=int, default=1)
    run.add_argument("--writer-model", choices=claude_cli.MODELS, default=claude_cli.MODELS[0])
    run.add_argument("--pilot-model", choices=claude_cli.MODELS, default=claude_cli.MODELS[0])
    go_on = commands.add_parser("continue", help="continue a waiting, stopped or failed run")
    go_on.add_argument("run")
    for command in (run, go_on):
        command.add_argument(
            "--trust-checks",
            action="store_true",
            help="accept every example that passes the automatic checks",
        )
        command.add_argument(
            "--max-usd-per-version", type=float, help="accept a version that can't cost more"
        )
    stop = commands.add_parser("stop", help="stop a run and its GPU")
    stop.add_argument("run")
    commands.add_parser("status", help="list the runs")
    return parser


def _on_step(connection, shown):
    return lambda pipeline_id: _print_steps(engine.steps_of(connection, pipeline_id), shown)


def _execute(args) -> int:
    if args.simulate:
        os.environ[TRAINER_VARIABLE] = "fake"
    if args.preview:
        os.environ[PREVIEW_VARIABLE] = "1"
        if not os.environ.get(HOME_VARIABLE):
            raise StudioError(f"A preview needs a copy of your data: give its folder in {HOME_VARIABLE}.")
    paths = load_paths()
    initialise(paths.database)
    with session(paths.database) as connection:
        bring_up_to_date(connection, paths.projects, paths.own_projects)
    trainer = engine.make_trainer(trainer_name(), paths)
    args.on_step = _on_step
    if args.command == "open":
        print(background.start(paths, port=args.port, web=args.web, simulate=args.simulate))
        if args.browser:
            webbrowser.open(f"http://{HOST}:{background.running(paths)['port']}")
        return 0
    if args.command == "close":
        print(background.stop(paths))
        return 0
    if args.command == "serve":
        return _serve(paths, trainer, args)
    with session(paths.database) as connection:
        if args.command == "status":
            for row in connection.execute("SELECT * FROM pipelines ORDER BY created_at DESC LIMIT 20"):
                print(
                    f"{row['id']}  {row['trainer']:<5}  {row['status']:<8} "
                    f"version {row['loop']}/{row['max_loops']}  {row['reason']}"
                )
            return 0
        if args.command == "stop":
            result = engine.stop(connection, trainer, args.run)
            print("Stopped. Nothing is running." if result["gpu_off"] else result["detail"])
            return 0 if result["gpu_off"] else FAILED_EXIT
        if args.command == "continue":
            if engine.get(connection, args.run)["status"] in ("failed", "stopped"):
                engine.resume(connection, paths, trainer, args.run)
            return _drive(paths, trainer, args.run, args)
        ceiling = claude_ceiling(
            new_examples=args.examples,
            max_loops=args.versions,
            writer=writer_of(trainer.name),
            writer_model=args.writer_model,
            pilot_model=args.pilot_model,
            waiting=len(examples.unreviewed(connection, args.project, writer=writer_of(trainer.name))),
        )
        print(f"Claude can use at most ${ceiling:.2f} over {args.versions} versions.")
        gpu = catalogue.USUAL_CARD if args.gpu == AUTOMATIC else args.gpu
        settings = TrainSettings(
            method=args.method,
            lora_rank=args.rank,
            learning_rate=args.learning_rate or catalogue.method(args.method).learning_rate,
            epochs=args.epochs,
            noise=args.noise,
            seed=args.seed,
            gpu=gpu,
            auto_card=args.gpu == AUTOMATIC,
            batch_size=catalogue.gpu(gpu).batch_size,
            keep=STARTING_SETTINGS.keep,
            patience=args.patience,
            checks=args.checks,
            most_minutes=args.most_minutes,
            region=args.region,
            cores=args.cores,
            memory_gb=args.memory_gb,
        )
        pipeline_id = engine.create(
            connection,
            paths,
            project_id=args.project,
            trainer=trainer.name,
            writer=writer_of(trainer.name),
            model=args.model,
            new_examples=args.examples,
            max_loops=args.versions,
            writer_model=args.writer_model,
            pilot_model=args.pilot_model,
            claude_ceiling_usd=ceiling,
            settings=settings,
            score_tests=not args.without_tests,
            keep_weights=args.keep_weights,
            benchmarks=args.benchmarks,
            focus="",
        )
        print(f"Run {pipeline_id}")
        return _drive(paths, trainer, pipeline_id, args)


def main() -> None:
    try:
        sys.exit(_execute(_parser().parse_args()))
    except StudioError as error:
        print(error, file=sys.stderr)
        sys.exit(FAILED_EXIT)


if __name__ == "__main__":
    main()
