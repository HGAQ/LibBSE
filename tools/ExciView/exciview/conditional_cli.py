"""Prepare, validate, and analyze conditional BSE probability densities."""

import argparse
import json
from pathlib import Path

from .analysis.conditional import (
    compute_conditional_density,
    load_conditional_states,
    prepare_conditional_cube_inputs,
    resolve_degenerate_states,
    validate_conditional_producer,
)
from .results import ensure_outputs_do_not_overlap_inputs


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
    validate.add_argument("--force", action="store_true")

    run = commands.add_parser("run", help="Compute a conditional density for one or more states")
    run.add_argument("--source", required=True, help="Run directory or LibBSE NPZ")
    run.add_argument("--orbitals", required=True)
    run.add_argument("--geometry", help="Override the geometry.in lookup")
    selection = run.add_mutually_exclusive_group(required=True)
    selection.add_argument("--state", type=int, help="Zero-based exciton index")
    selection.add_argument("--states", nargs="+", type=int, help="Zero-based indices to sum incoherently")
    run.add_argument("--degeneracy-tol", type=float, metavar="EV", help="Near-degeneracy warning tolerance")
    run.add_argument("--allow-unverified-gauge", action="store_true")
    run.add_argument("--fix", choices=("hole", "electron"), default="hole")
    fixed = run.add_mutually_exclusive_group(required=True)
    fixed.add_argument("--position", nargs=3, type=float, help="Fixed position in Å")
    fixed.add_argument("--atom", type=int, help="One-based atom index")
    run.add_argument("--offset", nargs=3, type=float, help="Cartesian offset from the atom in Å")
    run.add_argument("--spin", choices=("singlet", "triplet", "rpa", "ipa"))
    run.add_argument("--bse-mode", choices=("tda", "full"))
    run.add_argument("--v-start", type=int, help="First retained valence band for a LibBSE run")
    run.add_argument("--c-start", type=int, help="First virtual band for a LibBSE run")
    for command in (run, validate):
        command.add_argument("--cube-unit", choices=("angstrom^-3/2", "bohr^-3/2"), default="angstrom^-3/2")
        command.add_argument("--no-check-orbital-norm", dest="check_orbital_norm", action="store_false")
    run.add_argument("--output-prefix", default="conditional_density")
    run.add_argument("--write-cube", nargs="?", const=True, default=False, metavar="PATH")
    run.add_argument("--cube-output-unit", choices=("bohr^-3", "angstrom^-3"), default="bohr^-3")
    run.add_argument("--crop-cells", nargs=3, type=int)
    run.add_argument("--crop-only", action="store_true", help="Store only the --crop-cells window in the NPZ")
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
                cube_unit=args.cube_unit, check_orbital_norm=args.check_orbital_norm, force=args.force,
            )
            if args.json is True:
                print(json.dumps(report, indent=2, sort_keys=True))
            else:
                print(f"Validated {report['orbitals']} orbitals from {report['producer']}. "
                      f"Maximum density error {report['max_density_relative_error']:.3g}, "
                      f"phase error {report['max_phase_relative_error']:.3g}.")
        else:
            states = load_conditional_states(
                args.source, [args.state] if args.states is None else args.states,
                orbitals=args.orbitals, spin=args.spin,
                bse_mode=args.bse_mode, v_start=args.v_start, c_start=args.c_start,
            )
            warning_options = {}
            if args.degeneracy_tol is not None:
                resolve_degenerate_states(states[0], degeneracy_tol_ev=args.degeneracy_tol)
                warning_options["degeneracy_warning_tol_ev"] = args.degeneracy_tol
            prefix = Path(args.output_prefix).expanduser()
            source = Path(args.source).expanduser().resolve()
            if source.is_file():
                outputs = [prefix.with_suffix(".npz")]
                if not args.legacy_npz_only:
                    outputs.append(prefix.with_suffix(".json"))
                if isinstance(args.write_cube, str):
                    outputs.append(args.write_cube)
                elif args.write_cube:
                    outputs.append(prefix.with_suffix(".cube"))
                ensure_outputs_do_not_overlap_inputs(outputs, [source])
            result = compute_conditional_density(
                states, args.orbitals, fix_particle=args.fix, position=args.position,
                atom_index=args.atom, offset=args.offset, geometry=args.geometry,
                cube_unit=args.cube_unit, output_prefix=prefix, write_cube=args.write_cube,
                cube_output_unit=args.cube_output_unit, crop_cells=args.crop_cells,
                crop_npz=args.crop_only,
                save_wavefunction=args.save_wavefunction, legacy_npz_only=args.legacy_npz_only,
                source_root=args.source_root, min_node_ratio=args.min_node_ratio, force=args.force,
                check_orbital_norm=args.check_orbital_norm, allow_unverified_gauge=args.allow_unverified_gauge,
                **warning_options,
            )
            print("Wrote " + ", ".join(str(result[key]) for key in ("json", "npz", "cube")
                                      if key in result))
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
