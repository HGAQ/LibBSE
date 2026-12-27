#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_CMD=()
if [[ -n "${EXCIVIEW_PYTHON:-}" ]]; then
  PYTHON_CMD=("$EXCIVIEW_PYTHON" -B)
elif command -v uv >/dev/null 2>&1 \
  && uv run --no-project --offline --with numpy --python 3.12 python -B \
       -c 'import numpy as np; np.linalg.eigh(np.eye(2))' >/dev/null 2>&1; then
  PYTHON_CMD=(uv run --no-project --offline --with numpy --python 3.12 python -B)
elif command -v uv >/dev/null 2>&1 \
  && uv run --no-project --offline --with numpy python -B \
       -c 'import numpy as np; np.linalg.eigh(np.eye(2))' >/dev/null 2>&1; then
  PYTHON_CMD=(uv run --no-project --offline --with numpy python -B)
else
  PYTHON_CMD=(python3 -B)
fi

"${PYTHON_CMD[@]}" -c '
import pathlib, sys
import exciview
repo = pathlib.Path(sys.argv[1]).resolve()
mod = pathlib.Path(exciview.__file__).resolve()
if repo not in mod.parents:
    sys.exit(f"ERROR: exciview resolved outside repo: {mod}")
' "$REPO_ROOT"

"${PYTHON_CMD[@]}" -m compileall -q exciview
"${PYTHON_CMD[@]}" -m unittest discover -b -s tests -p 'test_*.py'
