import hashlib
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import torch

from os1.checkpoints import (
    fixture_path,
    limit_cpu_threads,
    load_checkpoint,
    save_candidate,
)
from os1.habitat import Habitat
from os1.inference import Lint
from os1.memory import MemoryBank, connection, evidence, question
from os1.model import GPT, ModelConfig
from os1.training import train


class NeuralTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.db = self.root / "bank.sqlite"
        limit_cpu_threads()

    def test_legacy_format_and_original_logits(self):
        # Generated with the original model.py at 0ae6b73, seed 214 and four synthetic tokens.
        expected = torch.tensor(
            [
                [
                    [0.10726747, 0.31896347, -0.20031323, 0.44322720],
                    [-0.54636115, -0.03527513, -0.14248197, -0.00466981],
                    [-0.63527775, 0.16230869, -0.20269939, 0.27082676],
                ]
            ]
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(214)
            original_shape = GPT(4)
        ck = self.root / "legacy.pt"
        torch.save(
            {
                "model": original_shape.state_dict(),
                "chars": "abcd",
                "config": {"legacy_note": "synthetic"},
            },
            ck,
        )
        loaded, chars = load_checkpoint(ck)
        self.assertEqual(chars, "abcd")
        self.assertEqual(loaded.pos.weight.shape, (96, 320))
        self.assertEqual(len(loaded.blocks), 4)
        self.assertEqual(loaded.blocks[0].heads, 5)
        self.assertIs(loaded.out.weight, loaded.emb.weight)
        self.assertEqual(loaded.out.weight.device.type, "cpu")
        with torch.inference_mode():
            logits = loaded(torch.tensor([[0, 2, 1]]))
        torch.testing.assert_close(logits, expected, atol=3e-5, rtol=1e-5)

    def test_checkpoint_format_errors(self):
        bad = self.root / "bad.pt"
        for data in (
            {},
            {"chars": ["x", "x"], "model": {}},
            {"chars": ["x"], "model": {}, "os1_model_config": {"heads": 0}},
        ):
            torch.save(data, bad)
            with self.subTest(keys=list(data)), self.assertRaises(ValueError):
                load_checkpoint(bad)
        torch.save(
            {
                "chars": ["x"],
                "model": {},
                "os1_model_config": {"context": 8, "width": 8, "heads": 2, "layers": 1},
            },
            bad,
        )
        with self.assertRaisesRegex(RuntimeError, "Missing key"):
            load_checkpoint(bad)
        with self.assertRaises(ValueError):
            ModelConfig(width=10, heads=3)

    def test_search_and_encounter_use_real_forward_passes(self):
        MemoryBank(self.db).remember("Fern", "jade")
        with fixture_path("search-demo.pt") as ck:
            result = Habitat(self.db).ask(ck, question("Fern"))
        self.assertEqual(
            result,
            dict(
                question=question("Fern"),
                decision="Search",
                retrieved="jade",
                answer="jade",
            ),
        )
        with connection(self.db) as db:
            rows = db.execute(
                "SELECT question,decision,retrieved,answer FROM encounters"
            ).fetchall()
        self.assertEqual(rows, [(question("Fern"), "Search", "jade", "jade")])

    def test_missing_memory_and_non_key_search(self):
        with fixture_path("search-demo.pt") as ck:
            lint = Lint(ck, self.db)
        q = question("Fern")
        with patch.object(
            lint, "generate", side_effect=("Search", "unknown")
        ) as generate:
            self.assertEqual(lint.ask(q)["answer"], "unknown")
            self.assertEqual(generate.call_args.args, (evidence(q, None),))
        with patch.object(lint, "generate", return_value="Search") as generate:
            self.assertEqual(lint.ask("Where?")["answer"], "Search")
            self.assertEqual(generate.call_count, 1)

    def test_generation_is_bounded_and_validates_vocabulary(self):
        with fixture_path("seeded-init.pt") as ck:
            lint = Lint(ck, self.db)
        self.assertFalse(lint.brain.training)
        self.assertLessEqual(len(lint.generate("a" * 500)), 20)
        with self.assertRaises(ValueError):
            lint.generate("☃")
        with self.assertRaises(ValueError):
            lint.generate("")

    def test_training_writes_reloadable_candidate_and_keeps_parent(self):
        candidate = self.root / "new" / "candidate.pt"
        corpus = self.root / "synthetic.txt"
        corpus.write_text("ab", encoding="utf-8")
        with fixture_path("seeded-init.pt") as parent:
            digest = hashlib.sha256(parent.read_bytes()).digest()
            result = train(candidate, checkpoint=parent, corpus=corpus, steps=2)
            self.assertEqual(digest, hashlib.sha256(parent.read_bytes()).digest())
            old, chars = load_checkpoint(parent)
        child, child_chars = load_checkpoint(candidate)
        self.assertEqual(result["steps"], 2)
        self.assertGreater(result["loss"], 0)
        self.assertEqual(chars, child_chars)
        self.assertIs(child.emb.weight, child.out.weight)
        self.assertFalse(torch.equal(old.emb.weight, child.emb.weight))
        snapshot = candidate.read_bytes()
        with self.assertRaises(FileExistsError):
            train(candidate)
        self.assertEqual(candidate.read_bytes(), snapshot)

    def test_failed_training_does_not_publish_partial_state(self):
        target = self.root / "candidate.pt"
        with self.assertRaises(ValueError):
            train(target, steps=0)
        corpus = self.root / "synthetic.txt"
        for text in ("a", "a" * 97 + "☃"):
            corpus.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                train(target, corpus=corpus, steps=2)
            self.assertFalse(target.exists())
        with (
            patch("os1.checkpoints.torch.save", side_effect=OSError("write failed")),
            self.assertRaises(OSError),
        ):
            train(target)
        self.assertEqual(list(self.root.glob(".os1-*")), [])
        self.assertFalse(target.exists())

    def test_concurrent_candidate_publish_has_one_winner(self):
        with fixture_path("seeded-init.pt") as ck:
            brain, chars = load_checkpoint(ck)
        target = self.root / "winner.pt"

        def publish():
            try:
                save_candidate(target, brain, chars)
            except FileExistsError:
                return False
            return True

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [pool.submit(publish) for _ in range(2)]
        self.assertEqual(sorted(job.result() for job in results), [False, True])
        loaded, _ = load_checkpoint(target)
        torch.testing.assert_close(loaded.out.weight, brain.out.weight)
        self.assertEqual(list(self.root.glob(".os1-*")), [])
