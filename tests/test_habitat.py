import tempfile
import unittest
from pathlib import Path

from os1.habitat import Habitat
from os1.memory import MemoryBank, connection, evidence, key, prompt, question


class HabitatTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "nested" / "memory.sqlite"

    def test_consolidation_gate(self):
        h = Habitat(self.path)
        for source in ("dawn", "noon", "dusk"):
            h.observe("Fern", "jade", source)
            h.observe("reed", "red", source)
        for _ in range(3):
            h.observe("ash", "gold", "dawn")
        h.observe("reed", "blue", "night")
        h = Habitat(self.path)
        plan = h.dream_plan()
        self.assertEqual(
            plan["candidates"], {"fern": {"jade": ["dawn", "dusk", "noon"]}}
        )
        self.assertEqual(
            plan["deferred"]["ash"]["reason"], "insufficient distinct sources"
        )
        self.assertEqual(plan["deferred"]["reed"]["reason"], "conflict")
        h.observe("fern", "amber", "night")
        self.assertNotIn("fern", h.dream_plan()["candidates"])
        self.assertIsNone(MemoryBank(self.path).recall("fern"))

    def test_existing_database_is_readable_and_appendable(self):
        self.path.parent.mkdir()
        with connection(self.path) as db:
            db.executescript("""
                CREATE TABLE memories (id INTEGER PRIMARY KEY, name TEXT, value TEXT,
                                       created TEXT DEFAULT CURRENT_TIMESTAMP);
                INSERT INTO memories VALUES (8,'fern','jade','2000-01-01 00:00:00');
                CREATE TABLE observations (id INTEGER PRIMARY KEY, subject TEXT NOT NULL,
                    value TEXT NOT NULL, source TEXT NOT NULL, UNIQUE(subject,value,source));
                INSERT INTO observations VALUES (5,'fern','jade','dawn');
                CREATE TABLE encounters (id INTEGER PRIMARY KEY, question TEXT,
                    decision TEXT, retrieved TEXT, answer TEXT);
            """)
        bank = MemoryBank(self.path)
        self.assertEqual(bank.recall("FERN"), "jade")
        bank.remember("Fern", "blue")
        self.assertEqual(MemoryBank(self.path).recall("fern"), "blue")
        history = bank.history("Fern")
        self.assertEqual(history[0], ("jade", "2000-01-01 00:00:00"))
        self.assertEqual([v for v, _ in history], ["jade", "blue"])
        self.assertIsNone(bank.recall("reed"))
        h = Habitat(self.path)
        h.observe("fern", "jade", "noon")
        self.assertEqual(
            h.dream_plan()["deferred"]["fern"]["evidence"], {"jade": ["dawn", "noon"]}
        )

    def test_invalid_labels_do_not_add_rows(self):
        h = Habitat(self.path)
        bank = MemoryBank(self.path)
        for name, value in (("fern!", "jade"), ("fern", "Jade")):
            with self.assertRaises(ValueError):
                bank.remember(name, value)
        with self.assertRaises(ValueError):
            h.observe("fern", "jade", "a source")
        self.assertEqual(h.dream_plan(), {"candidates": {}, "deferred": {}})
        self.assertEqual(bank.history("fern"), [])

    def test_protocol_text_is_stable(self):
        q = question("Fern")
        self.assertEqual(q, "What color is Fern's box?")
        self.assertEqual(key(question("Fern", 1)), "Fern")
        self.assertEqual(key(question("Fern", 2)), "Fern")
        self.assertIsNone(key("Where is the box?"))
        self.assertEqual(prompt(q), "Q: " + q + "\nA: ")
        self.assertEqual(evidence(q, None), "Memory: missing.\nQ: " + q + "\nA: ")
