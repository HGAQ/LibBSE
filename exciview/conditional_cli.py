"""Prepare, validate, and analyze conditional BSE probability densities."""

import argparse
import json
from pathlib import Path

from ._constants import LIBBSE_CHANNELS
from .analysis.conditional import (
    compute_conditional_density,
    load_conditional_states,
    prepare_conditional_cube_inputs,
    resolve_degenerate_states,
    validate_conditional_producer,
)
from .cli import add_orbital_options, add_producer_options, orbital_provider, producer_options, snippet_path
from .results import ensure_outputs_do_not_overlap_inputs, output_path


def main(argv=None, *, prog="exciview-conditional"):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Generate FHI-aims orbital cube requests")
    prepare.add_argument("--geometry", required=True)
    prepare.add_argument("--kmesh", nargs=3, type=int, required=True)
    for option in ("nv", "nc", "v-start", "c-start"):
        prepare.add_argument(f"--{option}", type=int, required=True)
    prepare.add_argument("--grid", nargs=3, type=int, default=(24, 24, 24))
    prepare.add_argument("--origin", nargs=3, type=float, help="First output voxel in Å")
    prepare.add_argument("--output", default="cube_cond_snippet.in")
    prepare.add_argument("--force", action="store_true")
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
    general = run.add_argument_group("General")
    particle = run.add_argument_group("Fixed-particle")
    provider = run.add_argument_group("Orbital provider")
    abacus = run.add_argument_group("ABACUS-specific")
    output = run.add_argument_group("Output")
    add_producer_options(general)
    general.add_argument("--source", required=True, help="Run directory or LibBSE NPZ")
    provider.add_argument("--orbitals", required=True)
    add_orbital_options(provider, abacus=abacus)
    provider.add_argument("--geometry", help="Override the geometry.in lookup")
    selection = general.add_mutually_exclusive_group(required=True)
    selection.add_argument("--state", type=int, help="Zero-based exciton index")
    selection.add_argument("--states", nargs="+", type=int, help="Zero-based indices to sum incoherently")
    general.add_argument("--degeneracy-tol", type=float, metavar="EV", help="Near-degeneracy warning tolerance")
    provider.add_argument("--allow-unverified-gauge", action="store_true")
    particle.add_argument("--fix", choices=("hole", "electron"), default="hole")
    fixed = particle.add_mutually_exclusive_group(required=True)
    fixed.add_argument("--position", nargs=3, type=float, help="Fixed position in Å")
    fixed.add_argument("--atom", type=int, help="One-based atom index")
    particle.add_argument("--offset", nargs=3, type=float, help="Cartesian offset from the atom in Å")
    general.add_argument("--spin", choices=LIBBSE_CHANNELS)
    general.add_argument("--bse-mode", choices=("tda", "full"))
    general.add_argument("--v-start", type=int, help="First retained valence band for a LibBSE run")
    general.add_argument("--c-start", type=int, help="First virtual band for a LibBSE run")
    for command in (provider, validate):
        command.add_argument("--cube-unit", choices=("angstrom^-3/2", "bohr^-3/2"),
                             default="angstrom^-3/2" if command is validate else None)
        command.add_argument("--no-check-orbital-norm", dest="check_orbital_norm", action="store_false")
    output.add_argument("--output-prefix", default="conditional_density")
    output.add_argument("--write-cube", nargs="?", const=True, default=False, metavar="PATH")
    output.add_argument("--cube-output-unit", choices=("bohr^-3", "angstrom^-3"), default="bohr^-3")
    output.add_argument("--crop-cells", nargs=3, type=int)
    output.add_argument("--crop-only", action="store_true", help="Store only the --crop-cells window in the NPZ")
    output.add_argument("--save-wavefunction", action="store_true")
    output.add_argument("--legacy-npz-only", action="store_true")
    general.add_argument("--source-root", help="Root for resolving the source files hashed in an archive")
    particle.add_argument("--min-node-ratio", type=float, default=1e-8)
    output.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    try:
        if args.command == "prepare":
            path = prepare_conditional_cube_inputs(
                args.geometry, args.kmesh, args.nv, args.nc, args.v_start, args.c_start,
                grid=args.grid, origin=args.origin, output=snippet_path(args.output, args.force), charge=args.charge,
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
            orbitals = orbital_provider(args)
            states = load_conditional_states(
                args.source, [args.state] if args.states is None else args.states,
                orbitals=args.orbitals, spin=args.spin, **producer_options(args),
                bse_mode=args.bse_mode, v_start=args.v_start, c_start=args.c_start,
            )
            warning_options = {}
            if args.degeneracy_tol is not None:
                resolve_degenerate_states(states[0], degeneracy_tol_ev=args.degeneracy_tol)
                warning_options["degeneracy_warning_tol_ev"] = args.degeneracy_tol
            prefix = Path(args.output_prefix).expanduser()
            source = Path(args.source).expanduser().resolve()
            if source.is_file():
                outputs = [output_path(prefix, ".npz")]
                if not args.legacy_npz_only:
                    outputs.append(output_path(prefix, ".json"))
                if isinstance(args.write_cube, str):
                    outputs.append(args.write_cube)
                elif args.write_cube:
                    outputs.append(output_path(prefix, ".cube"))
                ensure_outputs_do_not_overlap_inputs(outputs, [source])
            result = compute_conditional_density(
                states, orbitals, fix_particle=args.fix, position=args.position,
                atom_index=args.atom, offset=args.offset, geometry=args.geometry,
                cube_unit=args.cube_unit or "angstrom^-3/2", output_prefix=prefix, write_cube=args.write_cube,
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
