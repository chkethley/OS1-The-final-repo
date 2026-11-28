"""Append-only SQLite memory and the original box-color retrieval protocol."""

import re
import sqlite3
from contextlib import closing, contextmanager

from .paths import state_dir, writable_path


@contextmanager
def connection(path):
    with closing(sqlite3.connect(path)) as db, db:
        yield db


class MemoryBank:
    def __init__(self, path=None):
        self.path = writable_path(
            path if path is not None else state_dir() / "memory.sqlite"
        )
        with connection(self.path) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS memories "
                "(id INTEGER PRIMARY KEY, name TEXT, value TEXT, "
                "created TEXT DEFAULT CURRENT_TIMESTAMP)"
            )

    def remember(self, name, value):
        if not re.fullmatch("[A-Za-z]+", name) or not re.fullmatch("[a-z]+", value):
            raise ValueError("Use an alphabetic name and a lowercase alphabetic value")
        with connection(self.path) as db:
            db.execute(
                "INSERT INTO memories(name,value) VALUES (?,?)", (name.lower(), value)
            )

    def recall(self, name):
        with connection(self.path) as db:
            row = db.execute(
                "SELECT value FROM memories WHERE name=? ORDER BY id DESC LIMIT 1",
                (name.lower(),),
            ).fetchone()
        return row[0] if row else None

    def history(self, name):
        with connection(self.path) as db:
            return db.execute(
                "SELECT value,created FROM memories WHERE name=? ORDER BY id",
                (name.lower(),),
            ).fetchall()


def question(n, v=0):
    return (
        f"What color is {n}'s box?",
        f"What is the color of {n}'s box?",
        f"Name the color of {n}'s box.",
    )[v]


def key(q):
    match = re.search(r"([A-Za-z]+)'s box", q)
    return match[1] if match else None


def prompt(q):
    return "Q: " + q + "\nA: "


def evidence(q, v):
    return "Memory: " + (v or "missing") + ".\n" + prompt(q)
