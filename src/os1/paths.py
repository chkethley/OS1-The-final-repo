"""Resolve local OS1 state independently of the working directory and wheel."""

import os
from pathlib import Path


def state_dir(override=None) -> Path:
    explicit = override or os.environ.get("OS1_STATE_DIR")
    if explicit:
        return Path(explicit).expanduser().resolve()
    xdg = Path(os.environ.get("XDG_STATE_HOME", ""))
    base = xdg if xdg.is_absolute() else Path.home() / ".local" / "state"
    return base / "os1"


def writable_path(path) -> Path:
    """Prepare a runtime file's parent. Protect the package and OS1 checkouts."""
    target = Path(path).expanduser().resolve()
    if Path(__file__).resolve().parent in target.parents or any(
        (root / ".git").exists() and (root / "src" / "os1").is_dir()
        for root in target.parents
    ):
        raise ValueError("Choose a state file outside the OS1 checkout and package")
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    return target
