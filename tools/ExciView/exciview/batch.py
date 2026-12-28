"""Inspect a source, stage ABACUS files or analyze diagonal exciton densities."""

import argparse
import sys
from zipfile import BadZipFile
from pathlib import Path

import numpy as np

from ._constants import LIBBSE_CHANNELS, RYDBERG_TO_EV
from .analysis import mulliken, reciprocal, volumetric
from .cli import add_orbital_options, add_producer_options, orbital_provider, producer_options, snippet_path
from .io.abacus_binding import stage_abacus_librpa_v0
from ._load import _source_kind, load_conditional_state
from .results import output_path


_INDICES = "States and k indices are 0-based. Bands and atoms are 1-based."


def stage(argv=None, *, prog="exciview stage"):
    parser = argparse.ArgumentParser(prog=prog, description="Stage ABACUS LibRPA v0 files.",
                                     epilog=_INDICES)
    for name in ("scf", "librpa", "solver", "analysis"):
        parser.add_argument("--" + name, type=Path, required=True,
                            help=("Input" if name in ("scf", "librpa") else "New output") + " directory")
    try:
        print(stage_abacus_librpa_v0(**vars(parser.parse_args(argv))))
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))
    return 0


def _source_options(parser, *, required=True):
    parser.add_argument("--source", required=required, help="FHI-aims, LibBSE or ABACUS LR directory, or LibBSE NPZ")
    parser.add_argument("--state", type=int, help="Exciton index (default 0 or first archived state)")
    parser.add_argument("--spin", choices=LIBBSE_CHANNELS)
    parser.add_argument("--bse-mode", choices=("tda", "full"))
    parser.add_argument("--v-start", type=int)
    parser.add_argument("--c-start", type=int)
    add_producer_options(parser)


def _load(args):
    if not args.source:
        raise ValueError("Supply a source with --source.")
    index = args.state
    path = Path(args.source).expanduser()
    if index is None and path.is_file() and path.suffix == ".npz":
        with np.load(path) as archive:
            if "state_ids" in archive:
                index = int(archive["state_ids"][0])
    return load_conditional_state(
        path, 0 if index is None else index, spin=args.spin, bse_mode=args.bse_mode,
        v_start=args.v_start, c_start=args.c_start, orbitals=getattr(args, "orbitals", None),
        **producer_options(args),
    )


def print_summary(state):
    print(f"Detected {tuple(map(int, state.nk_grid))} grid, {state.nv} valence × "
          f"{state.nc} conduction bands, {state.run_metadata.bse_channel} "
          f"{'TDA' if state.bse_approximation == 'tda' else 'Full-BSE'}.")


def _inspect(state):
    meta = state.run_metadata
    kind = _source_kind(meta)
    print(f"Producer: {kind}  |  Spin: {meta.bse_channel}  |  k-grid: {tuple(map(int, state.nk_grid))}")
    print("BSE approximation:", "TDA" if state.bse_approximation == "tda" else "Full-BSE")
    print(f"Bands: {state.v_start}–{state.v_start + state.nv - 1} → "
          f"{state.c_start}–{state.c_start + state.nc - 1}")
    energies = getattr(meta, "energies_ev", None)
    if energies is None:
        energies = (meta.energies_ry * RYDBERG_TO_EV if hasattr(meta, "energies_ry")
                    else meta.excitation_energies_eV)
    ids = getattr(meta, "state_ids", None) or range(len(energies))
    rows = list(zip(ids, energies))
    print("Excitations (eV):", ", ".join(f"{i}: {e:.6f}" for i, e in rows[:8]) or "unavailable")
    groups = []
    previous = -np.inf
    for index, energy in sorted(rows, key=lambda item: item[1]):
        if energy - previous > 1e-4:
            groups.append([])
        groups[-1].append(index)
        previous = energy
    print("Near-degenerate groups (gaps ≤ 0.0001 eV):",
          [group for group in groups if len(group) > 1] or "none" if rows else "unavailable")
    roots = {meta.directory, getattr(meta, "data_directory", None), meta.directory / "aims_export"}

    def found(pattern):
        return any(any(root.glob(pattern)) for root in roots if root and root.is_dir())

    available = ["inspect"]
    if getattr(meta, "transition_dipole_file", None):
        available.append("spectrum")
    if kind == "abacus-lr" and state.bse_approximation != "tda":
        print("Available analyses: inspection only (native ABACUS Full-BSE)")
        return
    if kind != "abacus-lr":
        available.append("report")
    if state.bse_approximation == "tda":
        available.append("nto")
    if found("bandmlk*.out") or found("pbands1.xml"):
        available.append("mulliken")
    if found("*eigenstate_density*.cube"):
        available.append("average")
    abacus = found("wfi*.cube") or found("wfk*_nao.*")
    if abacus and "average" not in available:
        available.append("average")
    if (abacus or found("*eigenstate_[0-9]*.cube")) and state.wavefunction_gauge == "native":
        available.append("conditional")
    print("Analyses suggested by local files (inputs checked on run):", ", ".join(available))


def inspect(argv=None, *, prog="exciview inspect"):
    parser = argparse.ArgumentParser(prog=prog, description="Summarize a run or archive.",
                                     epilog=_INDICES)
    parser.add_argument("path", nargs="?", help="Source, alternative to --source")
    _source_options(parser, required=False)
    args = parser.parse_args(argv)
    if args.path and args.source:
        parser.error("Choose a positional source or --source.")
    args.source = args.source or args.path
    try:
        state = _load(args)
        _inspect(state)
        if args.state is not None:
            reciprocal.analyze_bz_and_bands(state)
    except (BadZipFile, KeyError, IndexError, ValueError, OSError, EOFError) as error:
        parser.error(str(error))
    return 0


def _snippet(args, directory, name):
    if args.snippet:
        return Path(args.snippet).expanduser()
    for root in (directory, Path(args.source).expanduser(), Path.cwd()):
        if (root / name).is_file():
            return root / name
    raise ValueError(f"Missing {name}. Run prepare or supply --snippet.")


def _populations(state, args, prefix):
    options = dict(output_file=output_path(prefix, ".dat"), bundle_prefix=prefix, force=args.force)
    if args.orbital_format == "abacus" or args.pbands:
        if args.orbital_format == "aims" or args.files or args.snippet or args.offset is not None:
            raise ValueError("Do not mix FHI-aims and ABACUS projection inputs.")
        if not all((args.pbands, args.stru_out, args.band_out)):
            raise ValueError("ABACUS requires --pbands, --stru-out and --band-out.")
        return mulliken.analyze_abacus_mulliken(
            state, args.pbands, args.stru_out, args.band_out, source_root=args.source_root, **options,
        )
    if args.stru_out or args.band_out or args.source_root:
        raise ValueError("Supply --pbands for ABACUS projections.")
    files = Path(args.files or args.source).expanduser()
    directory = files if files.is_dir() else files.parent
    if files.is_dir():
        files /= "bandmlk*.out" if args.offset is None else "bandmlk{:04d}.out"
    return mulliken.analyze_mulliken_output(
        state, str(files), args.offset, _snippet(args, directory, "mulliken_snippet.in"), **options,
    )


def _average(state, args, prefix):
    options = dict(output_directory=prefix.parent, bundle_prefix=prefix, force=args.force)
    if args.orbital_format == "aims":
        if any((args.stru_out, args.binding_manifest, args.stru, args.grid, args.band_out,
                args.orb, args.nao_source, args.overlaps, args.cube_unit)):
            raise ValueError("For ABACUS inputs specify --orbital-format abacus or abacus-nao.")
        files = Path(args.orbitals).expanduser()
        directory = files if files.is_dir() else files.parent
        return volumetric.sum_average_density(
            state, str(files), _snippet(args, directory, "cube_snippet.in"),
            density_unit=args.density_unit, **options,
        )
    if args.snippet:
        raise ValueError("ABACUS uses all active orbitals and does not accept --snippet.")
    return volumetric.sum_abacus_average_density(
        state, orbital_provider(args), source_root=args.source_root,
        density_unit=args.density_unit or "bohr^-3", **options,
    )


def density(argv, *, prog, command):
    population = command == "mulliken"
    name = "mulliken_snippet.in" if population else "cube_snippet.in"
    parser = argparse.ArgumentParser(prog=prog, epilog=_INDICES)
    actions = parser.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser("prepare", prog=prog+" prepare", epilog=_INDICES,
                                 help="Generate FHI-aims requests")
    prepare.add_argument("--retained-mass", type=float, default=0.99, help="Fraction (default 0.99)")
    prepare.add_argument("--output", default=name, help=f"Snippet path (default {name})")
    run = actions.add_parser("run", prog=prog+" run", epilog=_INDICES,
                             help="Analyze FHI-aims or ABACUS outputs")
    for action in (prepare, run):
        _source_options(action)
        action.add_argument("--force", action="store_true", help="Replace existing outputs")
    run.add_argument("--snippet", help=f"FHI-aims requests (default {name})")
    run.add_argument("--source-root", help="Original files for archived ABACUS provenance")
    run.add_argument("--output-prefix", help="Bundle prefix including optional directory")
    if population:
        run.add_argument("--files", help="Directory or quoted glob of bandmlk*.out files")
        run.add_argument("--offset", type=int, help="First file number for a legacy format pattern")
        run.add_argument("--orbital-format", "--format", choices=("aims", "abacus"))
        run.add_argument("--pbands", help="ABACUS pbands1.xml")
        run.add_argument("--stru-out")
        run.add_argument("--band-out")
    else:
        run.add_argument("--orbitals", required=True, help="Cube directory, pattern or NAO directory")
        add_orbital_options(run)
        run.add_argument("--cube-unit", dest="density_unit", choices=("bohr^-3", "angstrom^-3"),
                         help="Required for FHI-aims input. ABACUS output defaults to bohr^-3.")
        run.add_argument("--orbital-unit", dest="cube_unit", choices=("bohr^-3/2", "angstrom^-3/2"),
                         help="ABACUS input amplitude (default bohr^-3/2)")
    args = parser.parse_args(argv)
    try:
        state = _load(args)
        if args.action == "prepare":
            if _source_kind(state.run_metadata) == "abacus-lr":
                raise ValueError("ABACUS LR cannot use FHI-aims snippets. Use the ABACUS run options.")
            generate = mulliken.generate_mulliken_inputs if population else volumetric.generate_cube_inputs
            generate(state, args.retained_mass, snippet_path(args.output, args.force))
        else:
            default = "mulliken" if population else "average_density"
            prefix = Path(args.output_prefix or f"{default}_state_{state.id}").expanduser()
            result = (_populations if population else _average)(state, args, prefix)
            print(f"Wrote {result['bundle']['json']} and {result['bundle']['npz']}")
    except (BadZipFile, KeyError, IndexError, ValueError, OSError, EOFError, ImportError) as error:
        print(f"[Error] {error}", file=sys.stderr)
        return 1
    return 0
