"""Prepare, validate, and analyze conditional BSE probability densities."""

import argparse
import json
from pathlib import Path

from .analysis.conditional import (
    compute_conditional_density,
    load_conditional_state,
    prepare_conditional_cube_inputs,
    validate_conditional_producer,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Generate FHI-aims orbital cube requests")
    prepare.add_argument("--geometry", required=True)
    prepare.add_argument("--kmesh", nargs=3, type=int, required=True)
    for option in ("nv", "nc", "v-start", "c-start"):
        prepare.add_argument(f"--{option}", type=int, required=True)
    prepare.add_argument("--grid", nargs=3, type=int, default=(24, 24, 24))
    prepare.add_argument("--origin", nargs=3, type=float, help="First output voxel in Å")
    prepare.add_argument("--output", default="cube_cond_snippet.in")
    prepare.add_argument("--charge", type=float, default=0)
    prepare.add_argument("--no-validation-cubes", action="store_true")

    validate = commands.add_parser("validate", help="Check density and translated Bloch phases")
    validate.add_argument("run_or_orbital_dir")
    validate.add_argument("--orbitals")
    validate.add_argument("--producer", choices=("auto", "libbse", "fhiaims"), default="auto")
    validate.add_argument("--json", nargs="?", const=True, metavar="PATH",
                          help="Show a JSON report on stdout or save it to PATH")

    run = commands.add_parser("run", help="Compute a conditional density for one state")
    run.add_argument("--source", required=True, help="Run directory or LibBSE NPZ")
    run.add_argument("--orbitals", required=True)
    run.add_argument("--geometry", help="Override the geometry.in lookup")
    run.add_argument("--state", type=int, required=True, help="Zero-based exciton index")
    run.add_argument("--fix", choices=("hole", "electron"), default="hole")
    fixed = run.add_mutually_exclusive_group(required=True)
    fixed.add_argument("--position", nargs=3, type=float, help="Fixed position in Å")
    fixed.add_argument("--atom", type=int, help="One-based atom index")
    run.add_argument("--offset", nargs=3, type=float, help="Cartesian offset from the atom in Å")
    run.add_argument("--spin", choices=("singlet", "triplet", "rpa", "ipa"))
    run.add_argument("--bse-mode", choices=("tda", "full"))
    run.add_argument("--v-start", type=int, help="First retained valence band for a LibBSE run")
    run.add_argument("--c-start", type=int, help="First virtual band for a LibBSE run")
    run.add_argument("--cube-unit", choices=("angstrom^-3/2", "bohr^-3/2"), default="angstrom^-3/2")
    run.add_argument("--output-prefix", default="conditional_density")
    run.add_argument("--write-cube", nargs="?", const=True, default=False, metavar="PATH")
    run.add_argument("--cube-output-unit", choices=("bohr^-3", "angstrom^-3"), default="bohr^-3")
    run.add_argument("--crop-cells", nargs=3, type=int)
    run.add_argument("--save-wavefunction", action="store_true")
    run.add_argument("--legacy-npz-only", action="store_true")
    run.add_argument("--source-root", help="Root for resolving the source files hashed in an archive")
    run.add_argument("--min-node-ratio", type=float, default=1e-8)
    run.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    try:
        if args.command == "prepare":
            path = prepare_conditional_cube_inputs(
                args.geometry, args.kmesh, args.nv, args.nc, args.v_start, args.c_start,
                grid=args.grid, origin=args.origin, output=args.output, charge=args.charge,
                validation_cubes=not args.no_validation_cubes,
            )
            if "force_complex_eigenvectors .true." in path.read_text():
                print("Small periodic mesh requires force_complex_eigenvectors .true. (included).")
            print(f"Wrote {path}")
        elif args.command == "validate":
            report = validate_conditional_producer(
                args.run_or_orbital_dir, orbitals_dir=args.orbitals, producer=args.producer,
                json_output=None if args.json is True else args.json,
            )
            if args.json is True:
                print(json.dumps(report, indent=2, sort_keys=True))
            else:
                print(f"Validated {report['orbitals']} orbitals from {report['producer']}. "
                      f"Maximum density error {report['max_density_relative_error']:.3g}, "
                      f"phase error {report['max_phase_relative_error']:.3g}.")
        else:
            exciton = load_conditional_state(
                args.source, args.state, orbitals=args.orbitals, spin=args.spin,
                bse_mode=args.bse_mode, v_start=args.v_start, c_start=args.c_start,
            )
            prefix = Path(args.output_prefix).expanduser()
            source = Path(args.source).expanduser().resolve()
            if source.is_file() and (
                source == prefix.with_suffix(".npz").resolve()
                or (isinstance(args.write_cube, str)
                    and source == Path(args.write_cube).expanduser().resolve())
            ):
                raise ValueError("A conditional output overlaps the input NPZ archive.")
            result = compute_conditional_density(
                exciton, args.orbitals, fix_particle=args.fix, position=args.position,
                atom_index=args.atom, offset=args.offset, geometry=args.geometry,
                cube_unit=args.cube_unit, output_prefix=prefix, write_cube=args.write_cube,
                cube_output_unit=args.cube_output_unit, crop_cells=args.crop_cells,
                save_wavefunction=args.save_wavefunction, legacy_npz_only=args.legacy_npz_only,
                source_root=args.source_root, min_node_ratio=args.min_node_ratio, force=args.force,
            )
            print("Wrote " + ", ".join(str(result[key]) for key in ("json", "npz", "cube")
                                      if key in result))
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
