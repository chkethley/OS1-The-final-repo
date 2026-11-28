#!/bin/sh
# Build the wheel from the sdist, then exercise it in an isolated Linux environment.
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
unset PYTHONPATH VIRTUAL_ENV
export UV_PROJECT_ENVIRONMENT="$work/venv"
uv sync --project "$repo" --locked --no-dev --no-install-project --python "${OS1_TEST_PYTHON:-3.12}"
uv build --out-dir "$work/dist" "$repo"
uv pip install --python "$work/venv/bin/python" --no-deps "$work"/dist/os1-*.whl
uv pip check --python "$work/venv/bin/python"

mkdir "$work/run"
cd "$work/run"
export OS1_STATE_DIR="$work/state"
python_bin="$work/venv/bin/python"
"$python_bin" -I - "$work/dist" <<'CHECK_PACKAGE'
from pathlib import Path
import sys
from zipfile import ZipFile

import os1
import torch

assert Path(os1.__file__).is_relative_to(sys.prefix)
assert torch.version.cuda is None
with ZipFile(next(Path(sys.argv[1]).glob("*.whl"))) as wheel:
    files = {entry.filename for entry in wheel.infolist() if not entry.is_dir()}
assets = {name for name in files if not name.endswith(".py") and ".dist-info/" not in name}
assert assets == {"os1/fixtures/search-demo.pt", "os1/fixtures/seeded-init.pt"}, assets
CHECK_PACKAGE
"$work/venv/bin/os1" demo > demo.json
"$python_bin" -I -c '
import json
from pathlib import Path
demo = json.loads(Path("demo.json").read_text())
assert demo["encounter"]["decision"] == "Search"
assert demo["encounter"]["retrieved"] == demo["encounter"]["answer"] == "jade"
assert demo["plan"]["candidates"]["fern"] == {"jade": ["dawn", "dusk", "noon"]}
'
"$python_bin" -I -m unittest discover -s "$repo/tests" -v
