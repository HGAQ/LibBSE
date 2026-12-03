"""Interactive command-line entry point for ExciView."""

import argparse
from pathlib import Path

from exciview import __version__
from exciview.analysis import conditional, mulliken, reciprocal, volumetric
from exciview.data import ExcitonState
from exciview.run import RunMetadata


def _print_run_summary(metadata):
    summary = metadata.to_run_summary()
    approximation = "TDA" if summary["tda"] else "Full-BSE"
    print(
        f"Detected {tuple(summary['k_grid'])} grid, {metadata.nv} valence × "
        f"{metadata.nc} conduction bands, {summary['bse_channel']} {approximation}."
    )


def _conditional_inputs(exciton):
    default = exciton.run_metadata.directory / "geometry.in"
    geometry = input(f"Geometry [{default}]: ").strip() or default
    grid = tuple(map(int, input("Cube grid [24 24 24]: ").split() or (24, 24, 24)))
    charge = float(input("Cell charge [0]: ").strip() or 0)
    path = conditional.prepare_conditional_cube_inputs(
        geometry, exciton.nk_grid, exciton.nv, exciton.nc, exciton.v_start,
        exciton.c_start, grid=grid, charge=charge,
    )
    print(f"Wrote {path}.")


def _conditional_density(exciton, source):
    default = exciton.run_metadata.directory
    orbitals = input(f"Orbital cube directory [{default}]: ").strip() or default
    particle = input("Fixed particle [hole/electron, default hole]: ").strip() or "hole"
    position = input("Fixed position X Y Z in Å or one-based atom index: ").split()
    if len(position) == 1:
        offset = input("Cartesian offset DX DY DZ in Å [0 0 0]: ").split()
        fixed = dict(atom_index=int(position[0]), offset=tuple(map(float, offset)) if offset else None)
    else:
        fixed = dict(position=tuple(map(float, position)))
    default_prefix = f"conditional_density_state_{exciton.id}"
    prefix = input(f"Output prefix [{default_prefix}]: ").strip()
    cube = input("Write a cube [y/N]: ").strip().lower() in ("y", "yes")
    options = {}
    advanced = input("Configure advanced options (source_root/cube_unit/crop/geometry/states)? [y/N]: ")
    if advanced.strip().lower() in ("y", "yes"):
        options["source_root"] = input("Source root [auto]: ").strip() or None
        options["cube_unit"] = input("Orbital cube unit [angstrom^-3/2]: ").strip() or "angstrom^-3/2"
        crop = input("Cube crop cells CX CY CZ [full]: ").split()
        options["crop_cells"] = tuple(map(int, crop)) if crop else None
        options["geometry"] = input("Geometry [auto]: ").strip() or None
        states = input(f"Zero-based states [{exciton.id}]: ").split()
        if states:
            exciton = conditional.load_conditional_states(
                source, list(map(int, states)), orbitals=orbitals,
                spin=exciton.run_metadata.bse_channel, bse_mode=exciton.bse_approximation,
                v_start=exciton.v_start, c_start=exciton.c_start,
            )
    result = conditional.compute_conditional_density(
        exciton, orbitals, fix_particle=particle, **fixed,
        output_prefix=prefix or default_prefix, write_cube=cube, **options,
    )
    paths = [str(result[key]) for key in ("json", "npz", "cube") if result.get(key)]
    print("Wrote " + ", ".join(paths) + ".")


def main(argv=None):
    """Collect calculation metadata, load an exciton, and run the selected analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", nargs="?", help="Completed FHI-aims/LibBSE run or LibBSE NPZ")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    print("==================================================")
    print("          ExciView: BSE Analysis Toolkit          ")
    print("==================================================")

    source = Path(args.run_directory or input("FHI-aims/LibBSE run or LibBSE NPZ [.]: ").strip()
                  or ".").expanduser()
    archive = source.suffix == ".npz" and not source.expanduser().is_dir()
    libbse_run = (source / "libbse.in").is_file()

    # Load the selected state once; all menu actions reuse this in-memory object.
    try:
        if archive or libbse_run:
            prompt = "State Index (zero-based): "
        else:
            metadata = RunMetadata.from_directory(source, allow_kpoint_reordering=True)
            _print_run_summary(metadata)
            prompt = f"State Index [0-{metadata.dimension - 1}]: "
        try:
            s_idx = int(input(prompt))
        except ValueError:
            return print("[Error] State index must be an integer.")
        if archive:
            exciton = ExcitonState.from_npz(source, s_idx)
            _print_run_summary(exciton.run_metadata)
        elif libbse_run:
            spin = input("LibBSE channel [singlet]: ").strip() or None
            mode = input("LibBSE approximation [tda]: ").strip() or None
            band = input("First conduction band [auto]: ").strip()
            exciton = conditional.load_conditional_state(
                source, s_idx, spin=spin, bse_mode=mode, c_start=int(band) if band else None,
            )
            _print_run_summary(exciton.run_metadata)
        else:
            if not 0 <= s_idx < metadata.dimension:
                return print(f"[Error] State index must be in [0, {metadata.dimension - 1}].")
            exciton = ExcitonState.from_run(metadata, s_idx)
    except (OSError, ValueError, KeyError) as error:
        return print(f"[Error] {error}")

    while True:
        print("\n--- Menu ---")
        print("1. [Mulliken] Generate Inputs")
        print("2. [Mulliken] Analyze Output")
        print("3. [Volumetric] Generate Inputs (Avg)")
        print("4. [Volumetric] Sum Cubes (Avg)")
        print("5. [Reciprocal] Band/BZ Analysis")
        print("6. [Conditional] Generate Orbital Cube Inputs")
        print("7. [Conditional] Calculate Conditional Density")
        print("0. Exit")
        
        opt = input("Select: ").strip()
        
        if opt == "0":
            break
        try:
            if opt in {"1", "2", "3", "4", "5"}:
                exciton.require_tda()
            if opt == "1":
                retained = float(input("Retained probability mass %: ")) / 100
                mulliken.generate_mulliken_inputs(exciton, retained)
            elif opt == "2":
                pat = input("Pattern: ")
                off = int(input("Offset: "))
                mulliken.analyze_mulliken_output(
                    exciton, pat, off, "mulliken_snippet.in",
                    bundle_prefix=f"mulliken_state_{exciton.id}",
                )
            elif opt == "3":
                retained = float(input("Retained probability mass %: ")) / 100
                volumetric.generate_cube_inputs(exciton, retained)
            elif opt == "4":
                pat = input("Pattern: ")
                unit = input("Cube density unit [bohr^-3/angstrom^-3]: ").strip()
                volumetric.sum_average_density(
                    exciton,
                    pat,
                    bundle_prefix=f"average_density_state_{exciton.id}",
                    density_unit=unit,
                )
            elif opt == "5":
                reciprocal.analyze_bz_and_bands(exciton)
            elif opt == "6":
                _conditional_inputs(exciton)
            elif opt == "7":
                _conditional_density(exciton, source)
            else:
                print("[Error] Unknown menu option.")
        except (ImportError, OSError, TypeError, ValueError) as error:
            print(f"[Error] {error}")


if __name__ == "__main__":
    main()
