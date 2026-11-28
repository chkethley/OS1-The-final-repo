"""CPU loading for the original {chars, model} format and configurable fixtures."""

import os
from dataclasses import asdict
from importlib.resources import as_file, files
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .model import GPT, ModelConfig
from .paths import writable_path


def fixture_path(filename):
    return as_file(files("os1").joinpath("fixtures", filename))


def limit_cpu_threads():
    torch.set_num_threads(min(4, torch.get_num_threads()))


def load_checkpoint(path):
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint missing at {path}. Supply --checkpoint or run 'os1 demo'."
        )
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or not {"chars", "model"} <= data.keys():
        raise ValueError("A checkpoint must contain 'chars' and 'model'")
    chars = data["chars"]
    if (
        not isinstance(chars, (list, tuple, str))
        or not chars
        or not all(isinstance(c, str) and len(c) == 1 for c in chars)
        or len(set(chars)) != len(chars)
    ):
        raise ValueError(
            "Checkpoint chars must be an ordered vocabulary of unique characters"
        )
    try:
        config = ModelConfig(**data.get("os1_model_config", {}))
    except TypeError as exc:
        raise ValueError("Invalid checkpoint config") from exc
    if not isinstance(data["model"], dict):
        raise ValueError("Checkpoint 'model' must be a state dictionary")
    brain = GPT(len(chars), config)
    brain.load_state_dict(data["model"], strict=True)
    return brain, chars


def save_candidate(path, brain, chars):
    """Publish a complete checkpoint exactly once, including across competing writers."""
    target = writable_path(path)
    temporary = NamedTemporaryFile(dir=target.parent, prefix=".os1-", delete=False)
    tmp = Path(temporary.name)
    try:
        with temporary:
            torch.save(
                {
                    "chars": chars,
                    "model": brain.state_dict(),
                    "os1_model_config": asdict(brain.config),
                },
                temporary,
            )
        os.link(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
