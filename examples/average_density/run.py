#!/usr/bin/env python3
"""Generate the synthetic MgO average hole/electron density example."""

import argparse
from pathlib import Path

from exciview.analysis.volumetric import sum_average_density
from exciview.data import ExcitonState
from exciview.run import RunMetadata


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    source = HERE / "input"
    state = ExcitonState.from_run(RunMetadata.from_directory(source), 0)
    sum_average_density(
        state,
        str(source / "cube_*_eigenstate_density_{:05d}_spin_1_k_point_{:04d}.cube"),
        source / "cube_snippet.in",
        args.output_directory,
        bundle_prefix=args.output_directory / "average-density",
        density_unit="bohr^-3",
        force=args.force,
    )


if __name__ == "__main__":
    main()
