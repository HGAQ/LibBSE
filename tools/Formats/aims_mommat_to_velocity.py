#!/usr/bin/env python3
"""Convert FHI-aims SCF-grid momentum matrices to LibRPA velocity_matrix binary v1.

Momentum sources, in the order they are tried:
  mommat.h5              compute_momentummatrix (needs h5py)
  mommat_nao_kpt_*.dat   output librpa ... mommat:nao (with KS_eigenvector_*.dat)
  mommat_ks_kpt_*.dat    output librpa ... mommat
"""

from __future__ import annotations

import argparse
import contextlib
from itertools import islice
from math import prod
import os
from pathlib import Path
import re
import struct
import sys
import tempfile

try:
    import numpy as np
except ImportError as error:  # pragma: no cover - depends on the installation
    raise SystemExit(
        "aims_mommat_to_velocity.py requires the numpy package"
    ) from error

try:
    import h5py
except ImportError:  # pragma: no cover - depends on the installation
    # Only the mommat.h5 source needs h5py.
    h5py = None


VELOCITY_V1_MARKER = -12345680
VELOCITY_V1_COMPLEX_DOUBLE = 29
HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANGSTROM = 0.529177210544
ATOMIC_TO_EV_ANGSTROM = HARTREE_TO_EV * BOHR_TO_ANGSTROM
OCCUPATION_TOLERANCE = 0.1  # Match LibBSE's mean-field band selection.
K_POINT_TOLERANCE = 1.0e-5
# Files of each momentum source, relative to the FHI-aims export directory.
MOMENTUM_SOURCE_FILES = {
    "hdf5": "mommat.h5",
    "nao": "mommat_nao_kpt_*.dat",
    "ks": "mommat_ks_kpt_*.dat",
}


def _exact_integer(value: float, description: str) -> int:
    if not np.isfinite(value):
        raise ValueError(f"invalid integer in {description}: {value}")
    nearest = round(float(value))
    if abs(float(value) - nearest) > 1.0e-8:
        raise ValueError(f"invalid integer in {description}: {value}")
    return nearest


def _read_band_dimensions(input_dir: Path) -> tuple[int, int, int, int]:
    try:
        with (input_dir / "band_out").open(encoding="utf-8") as stream:
            words = (word for line in stream for word in line.split())
            dimensions = tuple(map(int, islice(words, 4)))
    except (OSError, ValueError) as error:
        raise ValueError("cannot read dimensions from FHI-aims band_out") from error
    if len(dimensions) != 4 or any(value <= 0 for value in dimensions):
        raise ValueError("invalid dimensions in FHI-aims band_out")
    if dimensions[1] != 1:
        raise ValueError("only spin-unpolarized FHI-aims momentum data are supported")
    return dimensions


def _read_energy_window(handle: h5py.File, nbands: int) -> tuple[int, int]:
    window = handle["Energy_window"]
    if window.size != 2:
        raise ValueError("unsupported FHI-aims Energy_window layout")
    state_min, state_max = (
        _exact_integer(value, "Energy_window") for value in np.asarray(window).reshape(-1)
    )
    if not 1 <= state_min <= state_max <= nbands:
        raise ValueError("mommat.h5 band window is outside band_out")
    return state_min, state_max


def _read_bz_coordinates(path: Path, nk: int) -> np.ndarray:
    coordinates = np.empty((nk, 3))
    with path.open(encoding="utf-8") as stream:
        mesh = tuple(map(int, stream.readline().split()))
        counts = stream.readline().split()
        if len(mesh) != 3 or min(mesh) < 1 or prod(mesh) != nk or not counts or int(counts[0]) != nk:
            raise ValueError("bz_sampling_out grid is inconsistent with band_out")
        for ik in range(nk):
            words = stream.readline().split()
            if len(words) < 5 or int(words[0]) != ik + 1:
                raise ValueError(f"invalid k-point record {ik + 1} in bz_sampling_out")
            coordinates[ik] = [float(word) for word in words[2:5]]
    if not np.isfinite(coordinates).all():
        raise ValueError("bz_sampling_out contains non-finite k-point coordinates")
    return coordinates


def _read_k_cell_map(handle: h5py.File, path: Path, nk: int, npairs: int) -> np.ndarray:
    k_points = handle["k_points"]
    if k_points.ndim != 4 or k_points.shape[-1] != 4:
        raise ValueError("unsupported FHI-aims k_points layout")
    k_shape = k_points.shape[:3]
    if prod(k_shape) != nk:
        raise ValueError("mommat.h5 k grid is inconsistent with band_out")
    if handle["Momentummatrix"].shape != (*k_shape, npairs, 6):
        raise ValueError("unsupported FHI-aims Momentummatrix layout")

    cells = np.asarray(k_points, dtype=np.float64).reshape(nk, 4)
    raw_indices = cells[:, 0]
    indices = np.rint(raw_indices)
    if not np.isfinite(cells).all():
        raise ValueError("mommat.h5 contains non-finite k-point data")
    if np.any(np.abs(raw_indices - indices) > 1.0e-8):
        raise ValueError("mommat.h5 contains a non-integral k-point index")
    order = np.argsort(indices)
    if not (np.array_equal(indices[order], np.arange(nk))
            or np.array_equal(indices[order], np.arange(1, nk + 1))):
        raise ValueError("mommat.h5 contains an invalid k-point index range")

    difference = cells[order, 1:4] - _read_bz_coordinates(path, nk)
    distance = np.linalg.norm(difference - np.rint(difference), axis=1)
    mismatches = np.flatnonzero(~(distance < K_POINT_TOLERANCE))
    if mismatches.size:
        raise ValueError(f"mommat.h5 k-point {mismatches[0] + 1} does not match bz_sampling_out")

    # The Fortran HDF5 interface exposes the grid axes as (kz, ky, kx).
    return np.column_stack(np.unravel_index(order, k_shape))


def _read_libbse_parameters(path: Path) -> dict[str, str]:
    parameters = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = re.split(r"[#!]", line, maxsplit=1)[0].strip()
        match = re.fullmatch(r"(\w+)(?:(?:\s*=\s*|\s+)(.*))?", line)
        if match:
            parameters[match[1].lower()] = match[2] or ""
    return parameters


def _scf_velocity_requirements(parameters: dict[str, str]) -> tuple[str, str | None]:
    # Match LibBSE's defaults and accepted parameter values.
    fine_kgrid = parameters.get("bse_use_fine_kgrid", "1")
    if not re.fullmatch(r"[+-]?[0-9]+", fine_kgrid) or int(fine_kgrid) not in (0, 1):
        raise ValueError("bse_use_fine_kgrid must be 0 or 1")

    velocity_kgrid = parameters.get("velocity_kgrid", "coarse").lower()
    if velocity_kgrid not in ("coarse", "fine"):
        raise ValueError("velocity_kgrid must be coarse or fine")
    if velocity_kgrid == "fine" and int(fine_kgrid) != 1:
        raise ValueError("velocity_kgrid fine requires bse_use_fine_kgrid 1")
    velocity_file = parameters.get("velocity_file")
    if velocity_kgrid == "coarse" and velocity_file:
        raise ValueError("velocity_file is only used with velocity_kgrid fine")

    screened_format = parameters.get("screened_format", "librpa_wc").lower()
    headwing = parameters.get("chi0_headwing", "true").lower()
    if headwing in ("1", "true", "t", ".true.", "yes"):
        headwing_enabled = True
    elif headwing in ("0", "false", "f", ".false.", "no"):
        headwing_enabled = False
    else:
        raise ValueError(f"invalid boolean for chi0_headwing: {headwing}")

    spin_types = parameters.get("bse_spin_types", "singlet triplet").lower().replace(",", " ").split()
    requires_screened = "singlet" in spin_types or "triplet" in spin_types
    requires_chi0_headwing = requires_screened and headwing_enabled and "chi0" in screened_format
    if velocity_kgrid == "fine" and requires_chi0_headwing and not velocity_file:
        raise ValueError("chi0_headwing needs the SCF-grid velocity_matrix in input_dir; "
                         "give the fine-grid one with velocity_file")
    # Spectrum-only restarts skip screening and the RI reader.
    if requires_chi0_headwing and parameters.get("bse_solver", "elpa").lower() != "spectrum":
        return velocity_kgrid, "chi0_headwing screening"
    if velocity_kgrid == "coarse" and int(fine_kgrid) == 1:
        return velocity_kgrid, "fine-k velocity interpolation (bse_use_fine_kgrid=1)"
    return velocity_kgrid, None


def _read_active_window(
    band_file: Path, dimensions: tuple[int, int, int, int], parameters: dict[str, str]
) -> tuple[int, int]:
    nk, _nspin, nbands, _nao = dimensions
    # These are the defaults in LibBSE's InputParameters.
    nocc, nvirt = (int(parameters.get(key, "4")) for key in ("nocc", "nvirt"))
    if nocc <= 0 or nvirt <= 0:
        raise ValueError("nocc and nvirt must be positive")

    occupied_bands = set()
    k_indices = set()
    weight_scale = 1.0 / nk
    weight_tolerance = OCCUPATION_TOLERANCE / nk
    with band_file.open(encoding="utf-8") as stream:
        words = (word for line in stream for word in line.split())
        if len(list(islice(words, 5))) != 5:
            raise ValueError("incomplete band_out header")
        for _ in range(nk):
            header = tuple(map(int, islice(words, 2)))
            if len(header) != 2 or header[1] != 1 or not 1 <= header[0] <= nk or header[0] in k_indices:
                raise ValueError("invalid k-point or spin index in band_out")
            k_indices.add(header[0])
            highest_occupied = 0
            for band in range(1, nbands + 1):
                row = list(islice(words, 4))
                if len(row) != 4 or int(row[0]) != band:
                    raise ValueError("invalid band index in band_out")
                occupation = float(row[1])
                if not np.isfinite(occupation):
                    raise ValueError("non-finite occupation in band_out")
                if occupation * weight_scale > weight_tolerance:
                    highest_occupied = band
            occupied_bands.add(highest_occupied)
    if len(occupied_bands) != 1:
        raise ValueError("highest occupied band differs across k points in band_out")
    highest_occupied = occupied_bands.pop()
    if highest_occupied < nocc or highest_occupied + nvirt > nbands:
        raise ValueError("nocc and nvirt select bands outside band_out")
    return highest_occupied - nocc + 1, highest_occupied + nvirt


def _check_window(
    input_dir: Path,
    output_file: Path,
    dimensions: tuple[int, int, int, int],
    state_min: int,
    state_max: int,
    band_window: tuple[int, int] | None,
    libbse_in: Path | None,
    allow_partial_window: bool,
) -> None:
    if band_window is not None and libbse_in is not None:
        raise ValueError("--band-window and --libbse-in are mutually exclusive")
    nbands = dimensions[2]
    partial = state_min > 1 or state_max < nbands
    candidates = (libbse_in,) if libbse_in is not None else (
        input_dir / "libbse.in", input_dir.parent / "libbse.in"
    )
    scf_velocity_unused = False
    for path in candidates:
        if libbse_in is None and not path.is_file():
            continue
        parameters = _read_libbse_parameters(path)
        export_dir = parameters.get("input_dir", parameters.get("aims_output_dir"))
        if not export_dir or (path.absolute().parent / export_dir).resolve() != input_dir:
            if libbse_in is not None:
                raise ValueError(f"{path} does not identify the FHI-aims export directory {input_dir}")
            continue

        velocity_kgrid, consumer = _scf_velocity_requirements(parameters)
        if velocity_kgrid == "fine":
            velocity_file = parameters.get("velocity_file")
            fine_path = (path.absolute().parent / velocity_file if velocity_file
                         else input_dir / "velocity_matrix")
            if output_file.resolve() == fine_path.resolve() or (
                output_file.exists() and fine_path.exists() and output_file.samefile(fine_path)
            ):
                raise ValueError(f"{path}: {fine_path} is the fine-grid velocity_file. "
                                 "Use a separate path for SCF-grid output.")
            scf_velocity_unused = consumer is None
        if consumer:
            if partial and not allow_partial_window:
                raise ValueError(f"{path}: {consumer} requires the full Energy_window "
                                 f"[1, {nbands}]. Use --allow-partial-window to override.")
        elif not scf_velocity_unused and band_window is None and (
            libbse_in is not None or (partial and not allow_partial_window)
        ):
            try:
                band_window = _read_active_window(input_dir / "band_out", dimensions, parameters)
            except ValueError as error:
                raise ValueError(f"cannot infer active band window from {path}: {error}") from error
        break

    if band_window is None:
        if not partial:
            return
        if allow_partial_window:
            print(f"Warning: partial Energy_window [{state_min}, {state_max}]. "
                  "Bands outside the window will be zero-filled.", file=sys.stderr)
            return
        if scf_velocity_unused:
            raise ValueError("this LibBSE input does not use SCF-grid velocity. "
                             "For a standalone partial file, supply --band-window V_START C_END "
                             "or --allow-partial-window.")
        raise ValueError(f"partial Energy_window [{state_min}, {state_max}] would zero-fill "
                         "unsampled bands. Supply --band-window V_START C_END, a matching "
                         "--libbse-in PATH, or --allow-partial-window.")
    first, last = band_window
    if not state_min <= first <= last <= state_max:
        raise ValueError(f"active band window [{first}, {last}] is not contained in "
                         f"Energy_window [{state_min}, {state_max}]")


KS_EIGENVECTOR_V1_MARKER = -12345679
KS_EIGENVECTOR_V1_COMPLEX_DOUBLE = 28
GAUGE_UNITARITY_TOLERANCE = 1.0e-8
GAUGE_WINDOW_LEAK_TOLERANCE = 1.0e-6


def _read_scf_eigenvectors(input_dir: Path, nk: int, nbands: int, nao: int,
                           consumer: str = "--band-gauge-dir") -> np.ndarray:
    """Read KS_eigenvector_*.dat (binary v1) of the SCF run: C[k, band, ao]."""
    scf_eigenvectors = np.zeros((nk, nbands, nao), dtype=complex)
    scf_k_found = np.zeros(nk, dtype=bool)
    scf_eigenvector_files = sorted(input_dir.glob("KS_eigenvector_*.dat"))
    if not scf_eigenvector_files:
        raise ValueError(f"{consumer} needs KS_eigenvector_*.dat in {input_dir}")
    for scf_eigenvector_file in scf_eigenvector_files:
        file_bytes = scf_eigenvector_file.read_bytes()
        if len(file_bytes) < 24:
            raise ValueError(f"truncated KS eigenvector file: {scf_eigenvector_file}")
        marker, kind, kcount, nspin, nstates, nbasis = struct.unpack_from("<6i", file_bytes, 0)
        if (marker, kind, nspin, nstates, nbasis) != (
                KS_EIGENVECTOR_V1_MARKER, KS_EIGENVECTOR_V1_COMPLEX_DOUBLE, 1, nbands, nao):
            raise ValueError(f"unsupported KS eigenvector header or dimensions: {scf_eigenvector_file}")
        for block_index in range(kcount):
            k_label, payload_offset = struct.unpack_from("<iq", file_bytes, 24 + 12 * block_index)
            if not 1 <= k_label <= nk or scf_k_found[k_label - 1]:
                raise ValueError(f"invalid k-point {k_label} in {scf_eigenvector_file}")
            if payload_offset + nbands * nao * 16 > len(file_bytes):
                raise ValueError(f"truncated KS eigenvector file: {scf_eigenvector_file}")
            scf_eigenvector_block = np.frombuffer(
                file_bytes, dtype="<c16", count=nbands * nao, offset=payload_offset)
            scf_eigenvectors[k_label - 1] = scf_eigenvector_block.reshape(nbands, nao)
            scf_k_found[k_label - 1] = True
    if not scf_k_found.all():
        raise ValueError(f"KS_eigenvector_*.dat miss k-point {np.flatnonzero(~scf_k_found)[0] + 1}")
    return scf_eigenvectors


def _read_band_eigenvector(band_gauge_dir: Path, ik: int, nbands: int, nao: int) -> np.ndarray:
    """Read band_KS_eigenvector_k_<ik+1>.txt (raw complex, band-major): C[band, ao]."""
    band_eigenvector_file = band_gauge_dir / f"band_KS_eigenvector_k_{ik + 1:05d}.txt"
    band_eigenvector_values = np.fromfile(band_eigenvector_file, dtype="<c16")
    if band_eigenvector_values.size != nbands * nao:
        raise ValueError(f"{band_eigenvector_file} does not hold {nbands} x {nao} complex values")
    return band_eigenvector_values.reshape(nbands, nao)


def _band_gauge_rotation(scf_eigenvectors_k: np.ndarray, band_eigenvectors_k: np.ndarray,
                         ik: int, bands: np.ndarray) -> np.ndarray:
    """U[m, n] = <band_m | scf_n> on one k point.

    Orthonormality conj(C) S C^T = 1 of a complete (square) set gives
    S = (C_band^T conj(C_band))^-1, so U = conj(C_band) S C_scf^T = (C_band^T)^-1 C_scf^T.
    """
    gauge_rotation = np.linalg.solve(band_eigenvectors_k.T, scf_eigenvectors_k.T)
    nbands = gauge_rotation.shape[0]
    # U is unitary only if both sets span the same space with the same overlap S_k:
    # this fails for a different k order, geometry or basis.
    unitarity_error = np.linalg.norm(gauge_rotation @ gauge_rotation.conj().T - np.eye(nbands))
    if not unitarity_error < GAUGE_UNITARITY_TOLERANCE * nbands:
        raise ValueError(f"k-point {ik + 1}: band and SCF eigenvectors are not related by a "
                         f"unitary rotation (error {unitarity_error:.2e}); check the k order")
    # States in the Energy_window must not mix with states outside it.
    window_rotation = gauge_rotation[np.ix_(bands, bands)]
    window_leak = np.max(np.abs(1.0 - np.sum(np.abs(window_rotation) ** 2, axis=0)))
    if window_leak > GAUGE_WINDOW_LEAK_TOLERANCE:
        raise ValueError(f"k-point {ik + 1}: the Energy_window cuts a degenerate group "
                         f"(leak {window_leak:.2e}); widen compute_momentummatrix")
    return window_rotation


def _select_momentum_source(input_dir: Path, momentum_source: str) -> str:
    """Return "hdf5", "nao" or "ks": the requested source, or the first one present."""
    if momentum_source != "auto":
        return momentum_source
    if (input_dir / MOMENTUM_SOURCE_FILES["hdf5"]).is_file():
        return "hdf5"
    for librpa_source in ("nao", "ks"):
        librpa_momentum_files = sorted(input_dir.glob(MOMENTUM_SOURCE_FILES[librpa_source]))
        if librpa_momentum_files:
            return librpa_source
    raise ValueError(f"no momentum matrix in {input_dir}: need mommat.h5 (compute_momentummatrix), "
                     "mommat_nao_kpt_*.dat (output librpa ... mommat:nao) or "
                     "mommat_ks_kpt_*.dat (output librpa ... mommat)")


def _read_hdf5_upper_gradients(momenta: h5py.Dataset, k_cell: np.ndarray, ik: int) -> np.ndarray:
    """<n|grad|m> for n <= m from mommat.h5: upper_gradients[direction, pair]."""
    kz, ky, kx = k_cell
    raw_k = np.asarray(momenta[kz, ky, kx, :, :], dtype=np.float64)
    if not np.isfinite(raw_k).all():
        raise ValueError(f"non-finite Momentummatrix data at k-point {ik + 1}")
    upper_gradients = np.empty((3, raw_k.shape[0]), dtype=complex)
    for alpha in range(3):
        # Columns (2 alpha, 2 alpha + 1) hold the real and imaginary part for direction alpha.
        upper_gradients[alpha] = raw_k[:, 2 * alpha] + 1j * raw_k[:, 2 * alpha + 1]
    return upper_gradients


def _read_nao_upper_gradients(
    input_dir: Path, ik: int, nao: int, scf_eigenvectors_k: np.ndarray,
    rows: np.ndarray, columns: np.ndarray
) -> np.ndarray:
    """<n|grad|m> for n <= m from mommat_nao_kpt_<ik+1>.dat: upper_gradients[direction, pair].

    The file ('output librpa ... mommat:nao') holds the Bloch-NAO matrix M[a, b] = <a|grad|b>
    of one k point: four 4-byte integers (i_k_point, n_basis, n_basis^2, 3), then for
    x, y, z the complex n_basis x n_basis matrix in Fortran (column-major) order.
    """
    nao_momentum_file = input_dir / f"mommat_nao_kpt_{ik + 1:06d}.dat"
    nao_momentum_bytes = nao_momentum_file.read_bytes()
    if len(nao_momentum_bytes) != 16 + 3 * nao * nao * 16:
        raise ValueError(f"{nao_momentum_file} does not hold 3 x {nao} x {nao} complex values")
    nao_momentum_header = struct.unpack_from("<4i", nao_momentum_bytes, 0)
    if nao_momentum_header != (ik + 1, nao, nao * nao, 3):
        raise ValueError(f"unsupported header in {nao_momentum_file}: {nao_momentum_header}")
    nao_momentum_columns = np.frombuffer(nao_momentum_bytes, dtype="<c16", offset=16)
    if not np.isfinite(nao_momentum_columns).all():
        raise ValueError(f"non-finite momentum data at k-point {ik + 1}")
    nao_momentum_columns = nao_momentum_columns.reshape(3, nao, nao)

    upper_gradients = np.empty((3, rows.size), dtype=complex)
    for alpha in range(3):
        # Column-major storage: M[a, b] = nao_momentum_columns[alpha, b, a].
        nao_momentum = nao_momentum_columns[alpha].T
        # <n|grad|m> = sum_ab conj(C[n, a]) M[a, b] C[m, b], the sum FHI-aims does for mommat.h5.
        ks_gradient = scf_eigenvectors_k.conj() @ nao_momentum @ scf_eigenvectors_k.T
        upper_gradients[alpha] = ks_gradient[rows, columns]
    return upper_gradients


def _read_ks_momentum_window(input_dir: Path, nbands: int) -> tuple[int, int]:
    """State range (1-based, inclusive) in the header of mommat_ks_kpt_000001.dat."""
    ks_momentum_file = input_dir / "mommat_ks_kpt_000001.dat"
    with ks_momentum_file.open("rb") as stream:
        ks_momentum_header_bytes = stream.read(24)
    if len(ks_momentum_header_bytes) != 24:
        raise ValueError(f"truncated momentum file: {ks_momentum_file}")
    _k_label, state_min, state_max, _npairs, _nspin, _ndirections = struct.unpack(
        "<6i", ks_momentum_header_bytes)
    if not 1 <= state_min <= state_max <= nbands:
        raise ValueError(f"{ks_momentum_file} band window is outside band_out")
    return state_min, state_max


def _read_ks_upper_gradients(input_dir: Path, ik: int, state_min: int, state_max: int) -> np.ndarray:
    """<i|grad|j> for i <= j from mommat_ks_kpt_<ik+1>.dat: upper_gradients[direction, pair].

    The file ('output librpa ... mommat') holds six 4-byte integers (i_k_point, n_state_min,
    n_state_max, n_pairs, n_spin, 3), then complex values [n_pairs, n_spin, 3] in Fortran
    order. Pair (i, j), i <= j (i outer, j inner), stores the lower-triangle element
    <j|grad|i>.
    """
    ks_momentum_file = input_dir / f"mommat_ks_kpt_{ik + 1:06d}.dat"
    ks_momentum_bytes = ks_momentum_file.read_bytes()
    nwindow = state_max - state_min + 1
    npairs = nwindow * (nwindow + 1) // 2
    if len(ks_momentum_bytes) != 24 + 3 * npairs * 16:
        raise ValueError(f"{ks_momentum_file} does not hold 3 x {npairs} complex values")
    ks_momentum_header = struct.unpack_from("<6i", ks_momentum_bytes, 0)
    if ks_momentum_header != (ik + 1, state_min, state_max, npairs, 1, 3):
        raise ValueError(f"unsupported header in {ks_momentum_file}: {ks_momentum_header}")
    # Fortran order with n_spin = 1: the pair index runs fastest, the direction slowest.
    lower_gradients = np.frombuffer(ks_momentum_bytes, dtype="<c16", offset=24).reshape(3, npairs)
    if not np.isfinite(lower_gradients).all():
        raise ValueError(f"non-finite momentum data at k-point {ik + 1}")
    # grad is anti-Hermitian: <i|grad|j> = -conj(<j|grad|i>).
    return -np.conjugate(lower_gradients)


def convert(
    input_dir: Path, output_file: Path, *, band_window: tuple[int, int] | None = None,
    libbse_in: Path | None = None, allow_partial_window: bool = False,
    band_gauge_dir: Path | None = None, momentum_source: str = "auto"
) -> str:
    """Write output_file; return the momentum source that was read ("hdf5", "nao" or "ks")."""
    input_dir = input_dir.resolve()
    output_file = output_file.absolute()
    if output_file.is_symlink():
        raise ValueError(f"refusing to replace symbolic link: {output_file}")

    hdf5_file = input_dir / "mommat.h5"
    bz_file = input_dir / "bz_sampling_out"
    inputs = [hdf5_file, bz_file, input_dir / "band_out", input_dir / "libbse.in",
              input_dir.parent / "libbse.in"]
    inputs.extend(sorted(input_dir.glob(MOMENTUM_SOURCE_FILES["nao"])))
    inputs.extend(sorted(input_dir.glob(MOMENTUM_SOURCE_FILES["ks"])))
    inputs.extend(sorted(input_dir.glob("KS_eigenvector_*.dat")))
    if libbse_in is not None:
        inputs.append(libbse_in)
    output_path = output_file.resolve()
    for path in inputs:
        if output_path == path.resolve() or (
            output_file.exists() and path.exists() and output_file.samefile(path)
        ):
            raise ValueError(f"refusing to overwrite input file: {path}")

    dimensions = _read_band_dimensions(input_dir)
    nk, nspin, nbands, nao = dimensions
    momentum_source = _select_momentum_source(input_dir, momentum_source)
    if momentum_source == "hdf5" and h5py is None:
        raise ValueError("reading mommat.h5 requires the h5py package")

    header_bytes = 7 * 4
    table_bytes = nk * (4 + 8)
    block_bytes = nspin * 3 * nbands * nbands * 16
    temporary_name: str | None = None
    try:
        if momentum_source == "hdf5":
            momentum_handle_context = h5py.File(hdf5_file, "r")
        else:
            # The LibRPA momentum files are read one k point at a time: nothing stays open.
            momentum_handle_context = contextlib.nullcontext()
        with momentum_handle_context as handle:
            if momentum_source == "hdf5":
                state_min, state_max = _read_energy_window(handle, nbands)
            elif momentum_source == "ks":
                state_min, state_max = _read_ks_momentum_window(input_dir, nbands)
            else:
                # C^dagger M C is evaluated for every band in band_out.
                state_min, state_max = 1, nbands
            _check_window(input_dir, output_file, dimensions, state_min, state_max, band_window,
                          libbse_in, allow_partial_window)
            nwindow = state_max - state_min + 1
            if momentum_source == "hdf5":
                k_cell_map = _read_k_cell_map(handle, bz_file, nk, nwindow * (nwindow + 1) // 2)
                momenta = handle["Momentummatrix"]

            # All three sources pack the band pairs in row-major upper-triangle order.
            rows, columns = np.triu_indices(nwindow)
            diagonal = rows == columns
            rows += state_min - 1
            columns += state_min - 1
            bands = np.arange(state_min - 1, state_max)
            block = np.zeros((nspin, 3, nbands, nbands), dtype="<c16")
            if band_gauge_dir is not None:
                if nbands != nao:
                    raise ValueError("--band-gauge-dir needs all KS states (n_states = n_basis)")
                scf_eigenvectors = _read_scf_eigenvectors(input_dir, nk, nbands, nao)
            elif momentum_source == "nao":
                scf_eigenvectors = _read_scf_eigenvectors(
                    input_dir, nk, nbands, nao, "the mommat_nao_kpt_*.dat momentum source")

            output_file.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=output_file.name + ".", suffix=".tmp",
                dir=output_file.parent, delete=False
            ) as output:
                temporary_name = output.name
                output.write(struct.pack(
                    "<7i", VELOCITY_V1_MARKER, VELOCITY_V1_COMPLEX_DOUBLE,
                    nk, nspin, nbands, nao, 3
                ))
                payload_start = header_bytes + table_bytes
                for ik in range(nk):
                    output.write(struct.pack("<iq", ik + 1, payload_start + ik * block_bytes))
                for ik in range(nk):
                    if momentum_source == "hdf5":
                        upper_gradients = _read_hdf5_upper_gradients(momenta, k_cell_map[ik], ik)
                    elif momentum_source == "nao":
                        upper_gradients = _read_nao_upper_gradients(
                            input_dir, ik, nao, scf_eigenvectors[ik], rows, columns)
                    else:
                        upper_gradients = _read_ks_upper_gradients(
                            input_dir, ik, state_min, state_max)
                    for alpha in range(3):
                        # v = -i grad; block[x, y] = <y|v|x> with y = rows <= x = columns.
                        upper_velocities = -1j * upper_gradients[alpha]
                        block[0, alpha, columns, rows] = upper_velocities
                        block[0, alpha, rows, columns] = np.conjugate(upper_velocities)
                        block[0, alpha, bands, bands] = upper_velocities[diagonal].real
                    if band_gauge_dir is not None:
                        gauge_rotation = _band_gauge_rotation(
                            scf_eigenvectors[ik],
                            _read_band_eigenvector(band_gauge_dir, ik, nbands, nao), ik, bands)
                        window_index = np.ix_(bands, bands)
                        for alpha in range(3):
                            # block[x, y] = <y|v|x>, i.e. block = V^T with V[p, q] = <p|v|q>.
                            # V_band = U V_scf U^H  ->  block_band = conj(U) block_scf U^T
                            block[0, alpha][window_index] = (
                                gauge_rotation.conj() @ block[0, alpha][window_index]
                                @ gauge_rotation.T)
                    # Every sampled element was replaced. The other bands stay zero.
                    block *= ATOMIC_TO_EV_ANGSTROM
                    output.write(memoryview(block).cast("B"))
                    del upper_gradients
                output.flush()
                os.fsync(output.fileno())
        os.replace(temporary_name, output_file)
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
    return momentum_source


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="FHI-aims export directory")
    parser.add_argument(
        "output_file", type=Path, nargs="?",
        help="output path (default: INPUT_DIR/velocity_matrix)"
    )
    parser.add_argument("--band-window", type=int, nargs=2, metavar=("V_START", "C_END"),
                        help="required inclusive band window (1-based)")
    parser.add_argument("--libbse-in", type=Path, metavar="PATH",
                        help="check SCF velocity requirements from a matching LibBSE input")
    parser.add_argument("--allow-partial-window", action="store_true",
                        help="allow zero-filled unsampled bands without a proven active window")
    parser.add_argument("--momentum-source", choices=("auto", "hdf5", "nao", "ks"), default="auto",
                        help="hdf5: mommat.h5; nao: mommat_nao_kpt_*.dat with KS_eigenvector_*.dat "
                             "(same numbers as mommat.h5); ks: mommat_ks_kpt_*.dat; "
                             "auto (default): the first of these that is present")
    parser.add_argument("--band-gauge-dir", type=Path, metavar="DIR",
                        help="for velocity_kgrid fine from a separate SCF: rotate into the gauge of "
                             "DIR/band_KS_eigenvector_k_*.txt (needs INPUT_DIR/KS_eigenvector_*.dat)")
    arguments = parser.parse_args(argv)
    output = arguments.output_file or arguments.input_dir / "velocity_matrix"
    try:
        momentum_source = convert(
            arguments.input_dir, output, band_window=arguments.band_window,
            libbse_in=arguments.libbse_in, allow_partial_window=arguments.allow_partial_window,
            band_gauge_dir=arguments.band_gauge_dir, momentum_source=arguments.momentum_source)
    except (OSError, KeyError, ValueError) as error:
        print(f"aims_mommat_to_velocity.py: {error}", file=sys.stderr)
        return 1
    print(f"Converted {arguments.input_dir / MOMENTUM_SOURCE_FILES[momentum_source]} -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
