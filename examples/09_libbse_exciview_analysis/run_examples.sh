#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: ${0##*/} [--numpy-only] [OUT_DIR]"
}

numpy_only=false
out_dir=
while [[ $# -gt 0 ]]; do
    case "$1" in
        --numpy-only) numpy_only=true ;;
        -h|--help) usage; exit 0 ;;
        -*) usage >&2; exit 2 ;;
        *)
            if [[ -n "$out_dir" ]]; then usage >&2; exit 2; fi
            out_dir=$1
            ;;
    esac
    shift
done

LIBBSE_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="$LIBBSE_ROOT/tools/ExciView${PYTHONPATH:+:$PYTHONPATH}"
examples="$LIBBSE_ROOT/tools/ExciView/examples"
out_dir=${out_dir:-$(mktemp -d "${TMPDIR:-/tmp}/libbse-exciview.XXXXXX")}
mkdir -p -- "$out_dir"
out_dir=$(cd -- "$out_dir" && pwd)
echo "ExciView outputs: $out_dir"

cases=(conditional_density)
if ! "$numpy_only"; then
    cases+=(mulliken average_density)
fi

for example in "${cases[@]}"; do
    python3 "$examples/$example/run.py" "$out_dir/$example"
    python3 - "$examples/$example/expected" "$out_dir/$example" <<'PY'
import json
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np

from exciview.io.cube_tools import read_cube_grid_fast
from exciview.results import sha256_file


def compare(actual, expected, field):
    if type(actual) is not type(expected):
        raise AssertionError(
            f"{field}: expected {type(expected).__name__}, got {type(actual).__name__}"
        )
    if isinstance(expected, dict):
        np.testing.assert_equal(sorted(actual), sorted(expected), err_msg=field)
        for key, value in expected.items():
            compare(actual[key], value, f"{field}.{key}")
    elif isinstance(expected, (tuple, list)):
        np.testing.assert_equal(len(actual), len(expected), err_msg=field)
        for index, value in enumerate(expected):
            compare(actual[index], value, f"{field}[{index}]")
    elif isinstance(expected, float) or (
        isinstance(expected, np.ndarray) and expected.dtype.kind in "fc"
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12,
                                   equal_nan=False, err_msg=field)
    else:
        np.testing.assert_equal(actual, expected, err_msg=field)


expected_dir, actual_dir = map(Path, sys.argv[1:])
np.testing.assert_equal(sorted(path.name for path in actual_dir.iterdir()),
                        sorted(path.name for path in expected_dir.iterdir()))
for expected in sorted(expected_dir.iterdir()):
    actual = actual_dir / expected.name
    if expected.suffix == ".npz":
        with np.load(actual, allow_pickle=False) as new, np.load(expected, allow_pickle=False) as ref:
            np.testing.assert_equal(sorted(new.files), sorted(ref.files))
            for key in ref.files:
                compare(new[key], ref[key], f"{expected.name}.{key}")
    elif expected.suffix == ".json":
        documents = []
        for path in (actual, expected):
            document = json.loads(path.read_text(encoding="utf-8"))
            arrays = document["arrays"]
            np.testing.assert_equal(arrays.pop("sha256"),
                                    sha256_file(path.with_suffix(".npz")), err_msg=str(path))
            documents.append(document)
        compare(*documents, expected.name)
    elif expected.suffix == ".cube":
        new, new_header = read_cube_grid_fast(actual)
        reference, reference_header = read_cube_grid_fast(expected)
        compare(asdict(new_header), asdict(reference_header), expected.name)
        # Allow for rounding of the text cube values across NumPy/BLAS builds.
        np.testing.assert_allclose(new, reference, rtol=2e-6, atol=1e-12,
                                   equal_nan=False, err_msg=expected.name)
    else:
        np.testing.assert_equal(actual.read_bytes(), expected.read_bytes(), err_msg=expected.name)
print(f"{expected_dir.parent.name}: all outputs match expected/")
PY
done

# Exercise the scalar TDA path without loading orbital grids.
python3 -m exciview.nto_cli run --source "$examples/conditional_density/input" \
    --state 0 --bse-mode tda --v-start 4 --c-start 7 --output-prefix "$out_dir/lif-nto"

python3 -m exciview.report_cli "$examples/conditional_density/input" 0 \
    "$out_dir/lif-full" --bse-mode full --retained-mass 0.99
python3 - "$out_dir/lif-full" <<'PY'
import json
from pathlib import Path
import sys

import numpy as np

prefix = Path(sys.argv[1])
report = json.loads(prefix.with_suffix(".json").read_text())
np.testing.assert_allclose(report["y_norm2"], 0.000224454772616983)
np.testing.assert_allclose(report["promotion_number"], 1 + 2 * report["y_norm2"])
with np.load(prefix.with_suffix(".npz")) as data:
    np.testing.assert_allclose(data["weights"].sum(), 1.0)
PY
