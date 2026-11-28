"""Rebuild the two untrained package fixtures in an explicitly chosen directory."""

import argparse
import string
from dataclasses import asdict
from pathlib import Path

import torch

from os1.memory import evidence, prompt, question
from os1.model import GPT, ModelConfig


def build(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    chars = list(string.ascii_letters + " ':.?\n")
    config = ModelConfig(context=96, width=16, heads=2, layers=1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = GPT(len(chars), config)

    def write(filename):
        # Saving through a stream gives the archive a path-independent internal name.
        with (destination / filename).open("xb") as output:
            torch.save(
                {
                    "chars": chars,
                    "os1_model_config": asdict(config),
                    "model": model.state_dict(),
                },
                output,
            )

    write("seeded-init.pt")
    # A position selects the expected next character for one fixed synthetic probe.
    # No gradient steps or training corpus are involved.
    q = question("Fern")
    replies = [(prompt(q), "Search."), (evidence(q, "jade"), "jade.")]
    alphabet = sorted(set("Search.jade"))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.norm.weight.fill_(1)
        for column, char in enumerate(alphabet):
            model.emb.weight[chars.index(char), column] = 1
        model.pos.weight[:, alphabet.index(".")] = 8
        for prefix, reply in replies:
            for position, char in enumerate(reply, start=len(prefix) - 1):
                model.pos.weight[position].zero_()
                model.pos.weight[position, alphabet.index(char)] = 8
    write("search-demo.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination)
