"""Explicit, bounded CPU next-character training. Each run writes a new candidate."""

from contextlib import nullcontext
from io import StringIO
from pathlib import Path

import torch
from torch.nn import functional as F

from .checkpoints import (
    fixture_path,
    limit_cpu_threads,
    load_checkpoint,
    save_candidate,
)
from .paths import writable_path

SYNTHETIC_TEXT = "The fern is jade.\nThe reed is blue.\n"


def _windows(stream, context):
    """Yield overlapping input/target pairs, restarting the corpus at EOF."""
    while True:
        stream.seek(0)
        first = stream.read(1)
        following = stream.read(context)
        if not following:
            raise ValueError("The training corpus needs at least two characters")
        while following:
            yield first + following
            first = following[-1]
            following = stream.read(context)


def train(output, *, checkpoint=None, corpus=None, steps=1):
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    output = writable_path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new candidate path; {output} already exists")

    limit_cpu_threads()
    source = (
        fixture_path("seeded-init.pt")
        if checkpoint is None
        else nullcontext(checkpoint)
    )
    with source as parent:
        brain, chars = load_checkpoint(parent)
    brain.train()
    stoi = {c: i for i, c in enumerate(chars)}
    optimizer = torch.optim.AdamW(brain.parameters(), lr=3e-4)
    stream = (
        StringIO(SYNTHETIC_TEXT)
        if corpus is None
        else Path(corpus).expanduser().open(encoding="utf-8")
    )
    with stream:
        windows = _windows(stream, brain.config.context)
        for _ in range(steps):
            window = next(windows)
            try:
                ids = torch.tensor([[stoi[c] for c in window]], dtype=torch.long)
            except KeyError as exc:
                raise ValueError(
                    f"Training character outside the tokenizer: {exc}"
                ) from exc
            optimizer.zero_grad(set_to_none=True)
            logits = brain(ids[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
            if not torch.isfinite(loss).item():
                raise ValueError("Training produced a non-finite loss")
            loss.backward()
            optimizer.step()

    save_candidate(output, brain, chars)
    return {"checkpoint": str(output), "steps": steps, "loss": loss.item()}
