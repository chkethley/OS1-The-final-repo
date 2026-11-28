"""Compatibility entry point for the original habitat CLI."""

from os1.cli import main
from os1.habitat import Habitat

__all__ = ["Habitat", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
