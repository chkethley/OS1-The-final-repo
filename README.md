# OS1 / Lint

OS1 runs the original Lint character Transformer on CPU. It pairs greedy inference with a SQLite memory bank, an encounter journal and a read-only planner for proposed memory consolidation. A synthetic demo exercises the complete retrieval path on a fresh install.

## Install on Linux

Use CPython 3.11, 3.12 or 3.13 and uv. The locked PyTorch CPU wheels for Linux target x86-64 and AArch64 with glibc 2.28 or newer. An 8 GB machine can run the small demo and the original nursery model. The initial install needs access to PyPI and the PyTorch CPU wheel index. Inference, planning and training then run locally.

```sh
git clone https://github.com/chkethley/OS1-The-final-repo.git
cd OS1-The-final-repo
uv sync --locked --python 3.12
uv run --locked os1 demo
```

When testing a pull request, check out its branch before running uv sync. If uv is missing, install it in a dedicated environment and then run the commands above. Python's venv and pip modules are required for this bootstrap.

```sh
python3 -m venv "$HOME/.local/share/os1-uv"
"$HOME/.local/share/os1-uv/bin/python" -m pip install uv==0.13.9
export PATH="$HOME/.local/share/os1-uv/bin:$PATH"
```

The demo prints JSON. Its `encounter` has decision `Search`, retrieved value `jade` and answer `jade`. Its plan lists three source labels for `fern`. Each invocation creates and removes a temporary database. The bundled model is explicitly wired for this synthetic question. Its output verifies the runtime plumbing.

For a persistent shell session, activate the environment once. The installed command works from any directory. `python -m os1` is equivalent.

```sh
. .venv/bin/activate
os1 --help
```

## State and existing installations

| Setting | Resolution |
| --- | --- |
| State directory | Global `--state-dir`, then `OS1_STATE_DIR`, then `$XDG_STATE_HOME/os1`, then `~/.local/state/os1` |
| Memory and journal | Global `--database`, otherwise `memory.sqlite` in the state directory |
| Inference checkpoint | Global `--checkpoint`, otherwise `lint.pt` in the state directory |
| Training parent | Global `--checkpoint`, otherwise the packaged untrained seed |
| Candidate checkpoint | Explicit new file supplied to `train --output` |

Global options go **before** the subcommand. OS1 creates state directories on demand. It rejects database and candidate writes inside an OS1 checkout or the installed package. Relative explicit paths resolve against the current directory. An absolute `XDG_STATE_HOME` follows the XDG convention.

To keep an existing installation, point the CLI at a trusted external checkpoint and SQLite file. The original vocabulary order, default model dimensions, state-dictionary keys and table schemas are supported. For files beside the old scripts, copy the checkpoint to a fresh external location and use SQLite's backup facility for a consistent database snapshot. Keep the originals until you verify the copy. Set `OS1_STATE_DIR` to the directory containing the two files if their names are `lint.pt` and `memory.sqlite`.

```sh
os1 --checkpoint /path/to/local/lint.pt --database /path/to/local/memory.sqlite ask "What color is Fern's box?"
```

## Commands

| Command | Result |
| --- | --- |
| `os1 demo` | Run isolated synthetic inference, retrieval, journaling and planning |
| `os1 ask QUESTION` | Run Lint and append a successful encounter to the journal |
| `os1 remember NAME VALUE` | Append an entry to the memory bank |
| `os1 history NAME` | List values and timestamps, oldest first |
| `os1 observe SUBJECT VALUE SOURCE` | Record a distinct normalized observation |
| `os1 dream-plan` | Show candidate values and reasons for deferral |
| `os1 train --output FILE [--corpus TEXTFILE] [--steps N]` | Run N CPU optimizer steps and save a new candidate |

Start with an external directory for a purely synthetic session. The training command defaults to the bundled random seed and a short synthetic text. Use a fresh output filename on subsequent runs.

```sh
export OS1_STATE_DIR="$(mktemp -d)"
os1 remember Fern jade
os1 history fern
os1 observe fern jade dawn
os1 observe fern jade noon
os1 observe fern jade dusk
os1 dream-plan
os1 train --steps 2 --output "$OS1_STATE_DIR/candidate.pt"
os1 --checkpoint "$OS1_STATE_DIR/candidate.pt" ask "What color is Fern's box?"
```

The seed has random weights. Its candidate shows that training, serialization and reloading work. Use `demo` for the predictable `Search` example. Production of a candidate is an explicit, offline step. Model selection and retention evaluation remain research work.

The original script names still work from a synced checkout, for example `uv run python chat.py history Fern`. The chat script preserves its unjournaled inference behavior. The habitat script journals encounters.

## Verification

```sh
uv run --locked python -m unittest discover -s tests -v
sh tools/test_clean_install.sh
```

The clean-install script builds a source distribution and a wheel, installs locked dependencies and the wheel into a new virtual environment, checks dependency consistency and the bundled assets, then runs the installed CLI and test suite from a temporary working directory. Set `OS1_TEST_PYTHON=3.11` or `3.13` to select another supported interpreter. CI uses this same script.

If `ask` reports a missing checkpoint, supply its path before `ask` or use `demo` for the self-contained example. A tokenizer error means a prompt or corpus contains a character absent from the checkpoint's ordered vocabulary. An existing candidate filename is protected against replacement.

See the module boundaries, checkpoint formats, training procedure and fixture provenance in [the architecture guide](docs/architecture.md). The original experiments are summarized in [Lint's growth journal](GROWTH.md).
