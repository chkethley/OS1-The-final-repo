"""Compatibility entry point for the original unjournaled chat CLI."""

from os1.cli import main as _main
from os1.inference import Lint

__all__ = ["Lint"]

if __name__ == "__main__":
    raise SystemExit(_main(record_encounters=False))
