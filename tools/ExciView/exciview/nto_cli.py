"""Analyze a TDA state and optionally write primitive-cell NTO densities."""

import argparse
import tempfile
from itertools import chain
from pathlib import Path

import numpy as np

from . import __version__
from .analysis import nto
from .conditional_cli import add_orbital_options, add_producer_options, nao_provider, producer_options
from .analysis.conditional import (
    OrbitalCubeStore, _geometry_for, _source_kind, _verified_provenance,
    canonical_kpoints, load_conditional_state,
)
from .io.abacus import AbacusCubeProvider
from .io.abacus_binding import validate_route
from .io.cube_tools import write_bvk_cube
from .results import ensure_outputs_do_not_overlap_inputs, sha256_file, write_result_bundle


class _CheckedOrbitals:
    """Keep preview pairs on the common grid chosen for the full marginal."""

    def __init__(self, store):
        self.store = store
        self.norms = {}
        self.shape = None

    def select_grid(self, pairs):
        if self.shape is None:
            self.store.select_grid(pairs)
            self.shape = self.store.shape

    def read_orbital(self, k, band):
        grid, norm = self.store.read_orbital(k, band)
        if not abs(norm - 1) <= 1e-3:
            raise ValueError(f"Invalid orbital norm {norm} at k={k}, band={band}.")
        self.norms[f"{k},{band}"] = norm
        return grid, norm


def _fields(args, state, result, points, prefix, temporary, document, inputs):
    if state.wavefunction_gauge != "native":
        raise ValueError("NTO fields require the native orbital gauge.")
    _, verified = _verified_provenance(state, args.source_root, dict(state.provenance))
    inputs.update(verified)
    canonical_kpoints(points, state.nk_grid)
    meta = state.run_metadata
    if _source_kind(meta) == "abacus-lr" and args.orbital_format == "aims":
        raise ValueError("ABACUS LR fields require --orbital-format abacus.")
    nao = nao_provider(args)
    if nao is not None:
        store = nao
        document["abacus_binding"] = validate_route(store, state, points, verified)
    elif args.orbital_format == "abacus":
        if not args.stru_out:
            raise ValueError("ABACUS orbitals require --stru-out.")
        store = AbacusCubeProvider(args.orbitals, args.stru_out,
                                   binding_manifest=args.binding_manifest,
                                   cube_unit=args.cube_unit or "bohr^-3/2")
        document["abacus_binding"] = validate_route(store, state, points, verified)
    else:
        geometry = _geometry_for(args.orbitals, meta.directory, args.source_root, verified,
                                 data_directory=getattr(meta, "data_directory", None))
        store = OrbitalCubeStore(args.orbitals, geometry=geometry,
                                 cube_unit=args.cube_unit or "angstrom^-3/2",
                                 nspin=getattr(meta, "n_spin", 1))
        if not store.periodic and state.nk != 1:
            raise ValueError("A multi-k state requires periodic orbital cubes.")
        if store.geometry.is_file():
            inputs.add(store.geometry)
    if nao is None:
        checked = _CheckedOrbitals(store)
        document["input_cube_unit"] = store.cube_unit
    else:
        checked = store
        bands = range(state.v_start, state.c_start+state.nc)
        norms = store.orbital_norms(bands)
        if not np.max(abs(norms-1)) <= 1e-3:
            raise ValueError("Invalid NAO orbital norms.")
        document["normalization_evidence"] = "C†SC" if store.overlap_error is not None else "grid"
        document["orbital_norms"] = {f"{k},{b}": float(v) for k, row in enumerate(norms, 1)
                                     for b, v in zip(bands, row)}
    bands = dict(v_start=state.v_start, c_start=state.c_start)
    staged = []
    cubes = []

    def stage(label, densities):
        for particle, density in zip(("hole", "electron"), densities):
            path = prefix.with_suffix(f".{label}.{particle}.cube")
            tmp = temporary / path.name
            write_bvk_cube(tmp, density, store.origin, store.spacing,
                           *(store.geometry_atoms or store.atoms), periodic=store.periodic,
                           cube_output_unit=args.cube_output_unit,
                           comment=f"ExciView NTO {label} {particle}")
            staged.append((tmp, path))
            cubes.append(dict(file=path.name, sha256=sha256_file(tmp),
                              integral=float(density.sum() * store.voxel_volume)))

    stage("coherent", nto.coherent_marginals(result, checked, **bands))
    for k, i, hole, electron in nto.iter_fields(result, checked, pairs=args.pair, **bands):
        stage(f"k{k}.i{i}", (hole, electron))
    inputs.update(store.used_files)
    if nao is None:
        document["orbital_norms"] = checked.norms
    document.update(orbital_format=args.orbital_format, cube_density_unit=args.cube_output_unit,
                    cube_files=cubes, cell_angstrom=store.cell.tolist(),
                    origin_angstrom=store.origin.tolist(), grid_shape=list(map(int, store.shape)))
    ensure_outputs_do_not_overlap_inputs([path for _, path in staged],
                                        chain.from_iterable(getattr(store, "files", {}).values()))
    return staged


def _run(args):
    if not args.orbitals and (args.pair or args.stru_out or args.binding_manifest
                              or args.cube_unit or args.orbital_format != "aims" or args.stru
                              or args.grid or args.orb or args.band_out or args.nao_source or args.overlaps):
        raise ValueError("Field options require --orbitals.")
    if args.orbital_format == "aims" and (args.stru_out or args.binding_manifest):
        raise ValueError("--stru-out and --binding-manifest require --orbital-format abacus.")
    state = load_conditional_state(args.source, args.state, orbitals=args.orbitals,
                                   spin=args.spin, bse_mode=args.bse_mode, **producer_options(args),
                                   v_start=args.v_start, c_start=args.c_start)
    producer = _source_kind(state.run_metadata)
    result = nto.from_state(state)
    points = np.array([state.get_k_coords(k) for k in range(state.nk)])
    if len(set(map(tuple, args.pair))) != len(args.pair):
        raise ValueError("Duplicate --pair.")
    nto.validate_pairs(result, args.pair)
    arrays = dict(sigma=result.sigma, weights=result.weights, fractions=result.weights/result.norm2,
                  hole=result.hole, electron=result.electron, k_indices=result.k_indices,
                  kpoints=points, norm2=result.norm2, participation=result.participation)
    document = dict(
        schema_version=1, kind="natural_transition_orbitals", exciview_version=__version__,
        method="per_k_reduced_svd", run=state.run_metadata.to_run_summary(),
        producer=producer, state=state.id, channel=state.run_metadata.bse_channel,
        amplitude_convention=state.amplitude_convention, wavefunction_gauge=state.wavefunction_gauge,
        kpoints=points.tolist(), v_start=state.v_start, c_start=state.c_start, nv=state.nv, nc=state.nc,
        norm2=result.norm2, participation=result.participation, tie_groups=result.tie_groups,
        tie_tolerance=result.tie_tolerance.tolist(), reconstruction_error=result.reconstruction_error,
        retained_mass=float(result.weights.sum()), pairs=args.pair, provenance=state.provenance,
    )
    prefix = Path(args.output_prefix).expanduser().absolute()
    inputs = set(state.input_paths)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=prefix.parent) as tmp:
        staged = []
        if args.orbitals:
            staged = _fields(args, state, result, points, prefix, Path(tmp), document, inputs)
            mass = float(sum(result.weights[k, i] for k, i in args.pair))
            document.update(pair_retained_mass=mass, pair_omitted_mass=max(0., result.norm2 - mass))
        outputs = [prefix.with_suffix(".json"), prefix.with_suffix(".npz")]
        ensure_outputs_do_not_overlap_inputs(outputs + [p for _, p in staged], inputs)
        document["source_sha256"] = {str(p): sha256_file(p) for p in sorted(inputs)}
        return write_result_bundle(prefix, document, arrays, force=args.force, staged_files=staged)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    run = parser.add_subparsers(required=True).add_parser("run", help=__doc__)
    run.add_argument("--source", required=True, help="Run directory or LibBSE NPZ")
    add_producer_options(run)
    run.add_argument("--state", type=int, required=True, help="Zero-based exciton index")
    run.add_argument("--spin", choices=("singlet", "triplet", "rpa", "ipa"))
    run.add_argument("--bse-mode", choices=("tda", "full"))
    run.add_argument("--v-start", type=int)
    run.add_argument("--c-start", type=int)
    run.add_argument("--source-root", help="Original source root for archived input hashes")
    run.add_argument("--orbitals", help="Native orbital directory for coherent marginal cubes")
    add_orbital_options(run)
    run.add_argument("--cube-unit", choices=("angstrom^-3/2", "bohr^-3/2"))
    run.add_argument("--cube-output-unit", choices=("angstrom^-3", "bohr^-3"), default="bohr^-3")
    run.add_argument("--pair", nargs=2, type=int, action="append", default=[], metavar=("K", "I"),
                     help="Also write an unweighted pair of densities (zero-based, repeatable)")
    run.add_argument("--output-prefix", required=True)
    run.add_argument("--force", action="store_true")
    try:
        bundle = _run(parser.parse_args(argv))
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {bundle['json']} and {bundle['npz']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
