import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from os1.checkpoints import fixture_path
from os1.memory import connection
from os1.paths import state_dir, writable_path

ROOT = Path(__file__).resolve().parents[1]


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.state = self.root / "state"
        self.env = {
            **os.environ,
            "OS1_STATE_DIR": str(self.state),
            "HOME": str(self.root),
        }
        self.env.pop("PYTHONPATH", None)

    def run_python(self, *args, check=True):
        return subprocess.run(
            [sys.executable, "-I", *map(str, args)],
            cwd=self.root,
            env=self.env,
            capture_output=True,
            text=True,
            check=check,
        )

    def test_imports_are_inert(self):
        probe = textwrap.dedent("""
            import importlib, pkgutil, runpy, sys
            from pathlib import Path
            from unittest.mock import patch
            import torch
            import os1
            root = Path(sys.argv[1])
            state = torch.random.get_rng_state()
            threads = torch.get_num_threads()
            def forbidden(*args, **kwargs):
                raise AssertionError("import performed runtime work")
            with (patch("sqlite3.connect", forbidden), patch("torch.load", forbidden),
                  patch("torch.save", forbidden), patch("torch.nn.Module.__init__", forbidden)):
                for module in pkgutil.walk_packages(os1.__path__, "os1."):
                    importlib.import_module(module.name)
                for filename in ["chat.py", "habitat.py", "memory.py", "model.py", "tools/make_demo_checkpoints.py"]:
                    runpy.run_path(str(root / filename), run_name="import_probe")
            assert torch.equal(state, torch.random.get_rng_state())
            assert threads == torch.get_num_threads()
        """)
        run = self.run_python("-c", probe, ROOT)
        self.assertEqual((run.stdout, run.stderr), ("", ""))
        self.assertFalse(self.state.exists())
        self.assertEqual(list(self.root.glob("*.pt")), [])

    def test_state_precedence_and_checkout_guard(self):
        xdg = self.root / "xdg"
        with patch.dict(
            os.environ, {"HOME": str(self.root), "XDG_STATE_HOME": str(xdg)}, clear=True
        ):
            self.assertEqual(state_dir(), xdg / "os1")
            with patch.dict(os.environ, {"OS1_STATE_DIR": str(self.state)}):
                self.assertEqual(state_dir(), self.state)
                self.assertEqual(state_dir(self.root / "cli"), self.root / "cli")
            with patch.dict(os.environ, {"XDG_STATE_HOME": "relative"}):
                self.assertEqual(state_dir(), self.root / ".local" / "state" / "os1")
        # Exercise the guard even when the suite is run from an exported source tarball.
        checkout = self.root / "checkout"
        (checkout / "src" / "os1").mkdir(parents=True)
        (checkout / ".git").mkdir()
        link = self.root / "alias"
        link.symlink_to(checkout, target_is_directory=True)
        with self.assertRaises(ValueError):
            writable_path(link / "state" / "memory.sqlite")
        self.assertFalse((checkout / "state").exists())

    def test_memory_cli_works_without_importing_torch(self):
        code = textwrap.dedent("""
            import sys
            from os1.cli import main
            assert main(["remember", "Fern", "jade"]) == 0
            assert main(["observe", "fern", "jade", "dawn"]) == 0
            assert main(["dream-plan"]) == 0
            assert "torch" not in sys.modules
        """)
        self.run_python("-c", code)
        result = self.run_python("-m", "os1", "history", "FERN")
        self.assertEqual(json.loads(result.stdout)[0][0], "jade")
        self.assertTrue((self.state / "memory.sqlite").is_file())

    def test_demo_is_repeatable_and_leaves_local_state_untouched(self):
        isolated = self.root / "disposable"
        isolated.mkdir()
        self.env["TMPDIR"] = str(isolated)
        runs = [self.run_python("-m", "os1", "demo").stdout for _ in range(2)]
        self.assertEqual(runs[0], runs[1])
        demo = json.loads(runs[0])
        self.assertEqual(demo["encounter"]["answer"], "jade")
        self.assertEqual(
            demo["plan"]["candidates"]["fern"], {"jade": ["dawn", "dusk", "noon"]}
        )
        self.assertFalse(self.state.exists())
        self.assertEqual(list(isolated.iterdir()), [])

    def test_legacy_scripts_keep_their_encounter_semantics(self):
        db = self.root / "legacy.sqlite"
        self.run_python(ROOT / "chat.py", "--database", db, "remember", "Fern", "jade")
        with fixture_path("search-demo.pt") as ck:
            args = [
                "--database",
                db,
                "--checkpoint",
                ck,
                "ask",
                "What color is Fern's box?",
            ]
            unlogged = self.run_python(ROOT / "chat.py", *args)
            with connection(db) as con:
                self.assertFalse(
                    con.execute(
                        "SELECT 1 FROM sqlite_master WHERE name='encounters'"
                    ).fetchall()
                )
            logged = self.run_python(ROOT / "habitat.py", *args)
        self.assertEqual(json.loads(unlogged.stdout), json.loads(logged.stdout))
        with connection(db) as con:
            self.assertEqual(
                con.execute("SELECT COUNT(*) FROM encounters").fetchone()[0], 1
            )

    def test_cli_training_and_error_exit_codes(self):
        target = self.root / "candidate.pt"
        run = self.run_python("-m", "os1", "train", "--output", target)
        self.assertEqual(json.loads(run.stdout)["steps"], 1)
        failed = self.run_python("-m", "os1", "train", "--output", target, check=False)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("already exists", failed.stderr)
        missing = self.run_python("-m", "os1", "ask", "Example?", check=False)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("os1 demo", missing.stderr)

    def test_bundled_checkpoints_rebuild_exactly(self):
        out = self.root / "synthetic"
        self.run_python(ROOT / "tools" / "make_demo_checkpoints.py", out)
        for name in ("seeded-init.pt", "search-demo.pt"):
            with self.subTest(name=name), fixture_path(name) as shipped:
                self.assertEqual((out / name).read_bytes(), shipped.read_bytes())
