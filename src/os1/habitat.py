"""Persist encounters and plan bounded, evidence-gated consolidation."""

import re

from .memory import connection
from .paths import state_dir, writable_path


class Habitat:
    def __init__(self, database=None):
        self.database = writable_path(
            database if database is not None else state_dir() / "memory.sqlite"
        )
        with connection(self.database) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS observations "
                "(id INTEGER PRIMARY KEY, subject TEXT NOT NULL, value TEXT NOT NULL, "
                "source TEXT NOT NULL, UNIQUE(subject,value,source))"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS encounters "
                "(id INTEGER PRIMARY KEY, question TEXT, decision TEXT, retrieved TEXT, answer TEXT)"
            )

    def observe(self, subject, value, source):
        if not all(
            re.fullmatch("[A-Za-z]+", label) for label in (subject, value, source)
        ):
            raise ValueError("Use alphabetic subject, value and source labels.")
        with connection(self.database) as db:
            db.execute(
                "INSERT OR IGNORE INTO observations(subject,value,source) VALUES (?,?,?)",
                (subject.lower(), value.lower(), source.lower()),
            )

    def dream_plan(self):
        with connection(self.database) as db:
            rows = db.execute(
                "SELECT DISTINCT subject,value,source FROM observations ORDER BY subject,value,source"
            )
            groups = {}
            for subject, value, source in rows:
                groups.setdefault(subject, {}).setdefault(value, []).append(source)

        plan = {"candidates": {}, "deferred": {}}
        for subject, values in groups.items():
            if len(values) != 1:
                reason = "conflict"
            elif len(next(iter(values.values()))) < 3:
                reason = "insufficient distinct sources"
            else:
                plan["candidates"][subject] = values
                continue
            plan["deferred"][subject] = {"reason": reason, "evidence": values}
        return plan

    def ask(self, checkpoint, question):
        from .inference import Lint

        result = Lint(checkpoint=checkpoint, database=self.database).ask(question)
        with connection(self.database) as db:
            db.execute(
                "INSERT INTO encounters(question,decision,retrieved,answer) VALUES (?,?,?,?)",
                tuple(
                    result[k] for k in ("question", "decision", "retrieved", "answer")
                ),
            )
        return result
