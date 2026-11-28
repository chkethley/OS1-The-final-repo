"""The os1 command-line interface."""

import argparse
import json
import pickle
import sqlite3
import sys

from .habitat import Habitat
from .memory import MemoryBank
from .paths import state_dir


def parser():
    cli = argparse.ArgumentParser(
        prog="os1", description="CPU-first Lint inference, memory and habitat"
    )
    cli.add_argument(
        "--state-dir", help="state directory (default: OS1_STATE_DIR or XDG state)"
    )
    cli.add_argument(
        "--database", help="SQLite file (default: STATE_DIR/memory.sqlite)"
    )
    cli.add_argument("--checkpoint", help="parent model for ask or train")
    commands = cli.add_subparsers(dest="command", required=True)

    commands.add_parser(
        "demo", help="run an isolated synthetic encounter and print its plan"
    )
    ask = commands.add_parser("ask", help="ask Lint and journal the encounter")
    ask.add_argument("question")
    remember = commands.add_parser(
        "remember", help="append an alphabetic name/value pair"
    )
    remember.add_argument("name")
    remember.add_argument("value")
    history = commands.add_parser(
        "history", help="show a name's memory history in insertion order"
    )
    history.add_argument("name")
    observe = commands.add_parser("observe", help="record one labeled observation")
    for arg in ("subject", "value", "source"):
        observe.add_argument(arg)
    commands.add_parser(
        "dream-plan", help="show consolidation candidates and deferrals"
    )
    train = commands.add_parser(
        "train", help="train a new candidate from an explicit parent or synthetic seed"
    )
    train.add_argument(
        "--output", required=True, help="new checkpoint file outside the checkout"
    )
    train.add_argument(
        "--steps",
        type=int,
        default=1,
        help="number of CPU optimizer updates (default: 1)",
    )
    train.add_argument(
        "--corpus",
        help="local UTF-8 character corpus (default: built-in synthetic text)",
    )
    return cli


def dispatch(args, record_encounters):
    if args.command == "demo":
        from .demo import run_demo

        return run_demo()
    if args.command == "train":
        from .training import train

        return train(
            args.output,
            checkpoint=args.checkpoint,
            corpus=args.corpus,
            steps=args.steps,
        )

    state = state_dir(args.state_dir)
    database = args.database or state / "memory.sqlite"
    if args.command == "ask":
        checkpoint = args.checkpoint or state / "lint.pt"
        if record_encounters:
            return Habitat(database).ask(checkpoint, args.question)
        from .inference import Lint

        return Lint(checkpoint, database).ask(args.question)
    if args.command == "remember":
        MemoryBank(database).remember(args.name, args.value)
        return "Stored."
    if args.command == "history":
        return MemoryBank(database).history(args.name)

    habitat = Habitat(database)
    if args.command == "observe":
        habitat.observe(args.subject, args.value, args.source)
        return {"recorded": True}
    return habitat.dream_plan()


def main(argv=None, *, record_encounters=True):
    args = parser().parse_args(argv)
    try:
        result = dispatch(args, record_encounters)
    except (
        ValueError,
        OSError,
        sqlite3.Error,
        RuntimeError,
        EOFError,
        pickle.UnpicklingError,
    ) as exc:
        print(f"os1: {exc}", file=sys.stderr)
        return 1
    print(result if isinstance(result, str) else json.dumps(result, indent=2))
    return 0
