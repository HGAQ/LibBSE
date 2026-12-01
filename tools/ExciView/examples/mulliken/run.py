#!/usr/bin/env python3
"""Generate the synthetic MgO Mulliken population example."""

import argparse
from pathlib import Path

from exciview.analysis.mulliken import analyze_mulliken_output
from exciview.data import ExcitonState
from exciview.run import RunMetadata


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    source = HERE / "input"
    args.output_directory.mkdir(parents=True, exist_ok=True)
    state = ExcitonState.from_run(RunMetadata.from_directory(source), 0)
    analyze_mulliken_output(
        state,
        str(source / "bandmlk{:04d}.out"),
        1001,
        source / "mulliken_snippet.in",
        output_file=args.output_directory / "mulliken.dat",
        bundle_prefix=args.output_directory / "mulliken",
        force=args.force,
    )


if __name__ == "__main__":
    main()
