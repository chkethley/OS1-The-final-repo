"""A single synthetic encounter in a disposable habitat."""

from pathlib import Path
from tempfile import TemporaryDirectory

from .checkpoints import fixture_path
from .habitat import Habitat
from .memory import MemoryBank, question


def run_demo():
    with (
        TemporaryDirectory(prefix="os1-demo-") as directory,
        fixture_path("search-demo.pt") as checkpoint,
    ):
        database = Path(directory) / "demo.sqlite"
        MemoryBank(database).remember("Fern", "jade")
        habitat = Habitat(database)
        encounter = habitat.ask(checkpoint, question("Fern"))
        for source in ("dawn", "noon", "dusk"):
            habitat.observe("fern", "jade", source)
        return {
            "fixture": "search-demo",
            "encounter": encounter,
            "plan": habitat.dream_plan(),
        }
