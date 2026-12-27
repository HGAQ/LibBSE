"""State loading for FHI-aims, LibBSE and ABACUS LR."""

from collections.abc import Sequence
from pathlib import Path
from typing import Optional

import numpy as np

from .data import ExcitonState
from .io.abacus_lr import AbacusLRMetadata, _native_states, read_abacus_lr_states
from .io.abacus import AbacusCubeProvider
from .io.abacus_nao import NaoProvider
from .io.aims_cubes import OrbitalCubeStore, _check_scalar_directory
from .io.libbse import (
    _energy_qp_path, _occupied_band_count, _parse_energy_qp, _read_basis_header,
    _read_k_grid, _read_parameters, _relative_provenance,
)
from .run import RunMetadata, _read_aims_output


def _geometry_for(orbitals, directory, source_root=None, input_paths=(), *, data_directory=None):
    for path in input_paths:
        if path.name == "geometry.in":
            return path
    run_roots = (path.parent for path in input_paths if path.name == "libbse.in")
    for root in (source_root, data_directory, directory, *run_roots, orbitals):
        if root is not None:
            file = Path(root).expanduser() / "geometry.in"
            if file.is_file():
                return file
    return None


def open_orbitals(directory, metadata=None, *, orbital_format="aims", cube_unit=None,
                  geometry=None, source_root=None, inputs=(), periodic=None,
                  stru_out=None, binding_manifest=None, **nao):
    """Open one scalar orbital provider, preserving pre-opened Python inputs."""
    if isinstance(directory, (OrbitalCubeStore, AbacusCubeProvider, NaoProvider)):
        return directory
    if orbital_format == "abacus-nao":
        if not nao.get("stru") or not nao.get("grid") or cube_unit or geometry:
            raise ValueError("NAOs require --stru and --grid and exclude cube or gauge overrides.")
        return NaoProvider.from_directory(directory, stru_out=stru_out,
                                          binding_manifest=binding_manifest, **nao)
    if nao:
        raise ValueError("NAO inputs require --orbital-format abacus-nao.")
    if orbital_format == "abacus":
        if not stru_out or geometry:
            raise ValueError("ABACUS requires --stru-out and excludes geometry and gauge overrides.")
        return AbacusCubeProvider(directory, stru_out, binding_manifest=binding_manifest,
                                  cube_unit=cube_unit or "bohr^-3/2")
    if orbital_format != "aims" or stru_out or binding_manifest:
        raise ValueError("--stru-out and --binding-manifest require --orbital-format abacus.")
    geometry = geometry or _geometry_for(
        directory, getattr(metadata, "directory", None), source_root, inputs,
        data_directory=getattr(metadata, "data_directory", None),
    )
    return OrbitalCubeStore(directory, geometry=geometry, periodic=periodic,
                            cube_unit=cube_unit or "angstrom^-3/2",
                            nspin=getattr(metadata, "n_spin", 1))


def detect_source(source, *, data_directory=None):
    """Recognize a state source, or a bare LibRPA export during producer validation."""
    root = Path(source).expanduser()
    if is_abacus_lr_source(root):
        return "abacus-lr"
    if (root.is_file() and root.suffix == ".npz") or (root / "libbse.in").is_file():
        return "libbse"
    if (root / "bse_eigenvector.csc").is_file():
        return "fhiaims"
    if data_directory is not None and (data_directory / "bz_sampling_out").is_file():
        return "libbse"
    if (root / "control.in").is_file():
        return "fhiaims"
    raise ValueError(f"Unrecognized source {root}. Expected a native FHI-aims run "
                     "(control.in, bse_eigenvector.csc), LibBSE run (libbse.in) or "
                     "LibBSE NPZ, or ABACUS LR output (INPUT.info, Excitation_*).")


def _source_kind(metadata):
    if isinstance(metadata, AbacusLRMetadata):
        return "abacus-lr"
    if isinstance(metadata, RunMetadata):
        return "fhiaims"
    return "libbse" if metadata is not None else "in_memory"


def _band_out_index(path, nk):
    """Read LibRPA band_out ordering and the occupied edge without loading KS vectors."""
    with Path(path).open() as stream:
        try:
            count, nspin, nband, nbasis = (int(stream.readline()) for _ in range(4))
            fermi = float(stream.readline())
            if nspin != 1:
                raise ValueError("Conditional density requires nspin=1 in band_out.")
            if count != nk or not 0 < nband <= nbasis or not np.isfinite(fermi):
                raise ValueError("Invalid band_out dimensions for the k mesh.")
            first_virtual = []
            for k in range(1, nk + 1):
                if tuple(map(int, stream.readline().split())) != (k, 1):
                    raise ValueError("Invalid k-point or spin ordering in band_out.")
                occupations = []
                for band in range(1, nband + 1):
                    row = stream.readline().split()
                    if len(row) != 4 or int(row[0]) != band:
                        raise ValueError("Invalid band ordering in band_out.")
                    occupations.append(float(row[1]))
                first_virtual.append(_occupied_band_count(occupations, "band_out") + 1)
        except ValueError as error:
            raise ValueError(f"Invalid band_out: {error}") from error
    if len(set(first_virtual)) != 1 or not 1 < first_virtual[0] <= nband:
        raise ValueError("band_out has no uniform occupied/virtual band edge.")
    basis_file = Path(path).with_name("basis_out")
    if basis_file.is_file() and _read_basis_header(basis_file)[0][1] != nbasis:
        raise ValueError("basis_out and band_out basis dimensions differ (possible SOC spinor export).")
    return first_virtual[0], nband, nbasis


def _orbital_directory(directory, explicit, data=None):
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    candidates = list(dict.fromkeys(path for path in (directory, data, directory / "aims",
                                                     directory / "orbitals") if path is not None))
    matches = [path for path in candidates if any(path.glob("*eigenstate*.cube"))]
    if len(matches) != 1:
        raise ValueError("Select a unique orbital cube directory with --orbitals.")
    return matches[0]


def _load_legacy_state(source, state: int, *, kind=None, orbitals=None, spin=None, bse_mode=None,
                       v_start: Optional[int] = None,
                       c_start: Optional[int] = None) -> ExcitonState:
    """Load a native FHI-aims run, LibBSE run, or portable LibBSE NPZ."""
    source = Path(source).expanduser().resolve()
    kind = kind or detect_source(source)
    if source.is_file():
        if source.suffix != ".npz":
            raise ValueError("The conditional source must be a run directory or LibBSE NPZ.")
        exciton = ExcitonState.from_npz(source, state)
    elif kind == "libbse":
        parameters = _read_parameters(source / "libbse.in")
        try:
            nv = int(parameters["nocc"])
            data = source / parameters["input_dir"]
        except KeyError as error:
            raise ValueError("libbse.in requires nocc and input_dir.") from error
        band_out = data / "band_out"
        band_edge_inputs = []
        if band_out.is_file():
            band_edge_inputs.append(band_out)
            _, points = _read_k_grid(data / "bz_sampling_out")
            inferred, _, _ = _band_out_index(band_out, len(points))
            if c_start is not None and c_start != inferred:
                raise ValueError("--c-start does not match band_out occupations.")
            c_start = inferred
        if c_start is None and v_start is not None:
            c_start = v_start + nv
        if c_start is None:
            qp = _energy_qp_path(source, data, parameters)
            if qp is not None:
                _, points = _read_k_grid(data / "bz_sampling_out")
                c_start = _parse_energy_qp(qp, k_points=points)
        if c_start is None:
            for directory in (orbitals, data, source):
                if directory is None:
                    continue
                output = Path(directory).expanduser() / "aims.out"
                if output.is_file():
                    band_edge_inputs.append(output)
                    ne = _read_aims_output(output).get("n_electrons")
                    if ne is not None and np.isfinite(ne) and ne % 2 == 0:
                        c_start = int(ne) // 2 + 1
                        break
        if c_start is None:
            raise ValueError("Cannot infer the LibBSE band edge. Supply --c-start.")
        exciton = ExcitonState.from_libbse(
            source, state, c_start - nv if v_start is None else v_start, c_start,
            spin or "singlet", bse_mode or "tda",
        )
        exciton.input_paths += tuple(band_edge_inputs)
        exciton.provenance.update(_relative_provenance(band_edge_inputs, source))
    else:
        _check_scalar_directory(source)
        metadata = RunMetadata.from_directory(source, allow_kpoint_reordering=True)
        exciton = ExcitonState.from_run(metadata, state)
        exciton.provenance = _relative_provenance(metadata.source_files, source)
    if bse_mode is not None and bse_mode != exciton.bse_approximation:
        raise ValueError("--bse-mode does not match the source approximation.")
    if spin is not None and spin != exciton.run_metadata.bse_channel:
        raise ValueError("--spin does not match the source BSE channel.")
    if ((v_start is not None and v_start != exciton.v_start)
            or (c_start is not None and c_start != exciton.c_start)):
        raise ValueError("Requested band indices do not match the source band window.")
    return exciton


def is_abacus_lr_source(root):
    return (root/"INPUT.info").is_file() and any(root.glob("Excitation_*"))


def load_conditional_state(source, state: int, **options) -> ExcitonState:
    """Load a single state with the same producer checks as a subspace."""
    return load_conditional_states(source, [state], **options)[0]


def load_conditional_states(source, states, *, producer="auto", lr_layout=None, lr_step=None,
                            ks_dir=None, kmesh=None, **options):
    """Load a nonempty sequence of distinct zero-based state indices."""
    if (not isinstance(states, Sequence) or not states or any(
        isinstance(index, bool) or not isinstance(index, (int, np.integer)) or index < 0
        for index in states
    )):
        raise ValueError("Expected a nonempty sequence of nonnegative integer state indices.")
    if len(set(states)) != len(states):
        raise ValueError("Duplicate state indices in the conditional subspace.")
    root = Path(source).expanduser().resolve()
    kind = "abacus-lr" if producer == "abacus-lr" else detect_source(root)
    if kind == "abacus-lr":
        if producer not in ("auto", "abacus-lr"):
            raise ValueError("Requested producer does not match ABACUS LR.")
        result = read_abacus_lr_states(root, states, spin=options.get("spin"), mode=options.get("bse_mode"),
                                       step=lr_step, layout=lr_layout, mesh=kmesh, ks_dir=ks_dir)
        if any(options.get(name) not in (None, getattr(result[0], name)) for name in ("v_start", "c_start")):
            raise ValueError("Requested band indices do not match the LR band window.")
        if ks_dir and result[0].wavefunction_gauge == "first_k" and result[0].bse_approximation == "tda":
            return _native_states(result, ks_dir)
        return result
    if any(value is not None for value in (lr_layout, lr_step, ks_dir, kmesh)):
        raise ValueError("LR options require an ABACUS LR source.")
    result = tuple(_load_legacy_state(root, index, kind=kind, **options) for index in states)
    if producer not in ("auto", _source_kind(result[0].run_metadata)):
        raise ValueError("Requested producer does not match the source.")
    return result
