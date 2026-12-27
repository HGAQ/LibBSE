"""Import LibBSE rank-local excitation amplitudes with NumPy."""

import argparse
import json
import math
import os
import re
import struct
import sys
import tempfile
import warnings
import zlib
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Optional, Tuple
from zipfile import BadZipFile, ZipFile

import numpy as np

from .._constants import LIBBSE_CHANNELS, LIBBSE_OCCUPATION_TOLERANCE, RYDBERG_TO_EV
from ..data import KPoint
from ..results import _publish_files, ensure_outputs_do_not_overlap_inputs, sha256_file
from .aims_parser import _mulliken_kpoint, _parse_mulliken_block_lines


ASCII_NORM_ATOL = 2e-6
_CHANNELS = LIBBSE_CHANNELS
_AMPLITUDE_TRANSLATION = str.maketrans("(),", "   ")
_BASIS_INTEGER = re.compile(rb"\s*([+-]?[0-9]+)")


@dataclass(frozen=True)
class LibBSERunMetadata:
    """Band and k-point indices, energy list, and source files for one channel."""

    directory: Path
    k_grid: Tuple[int, int, int]
    k_points: np.ndarray
    v_start: int
    c_start: int
    nv: int
    nc: int
    bse_channel: str
    bse_approximation: str
    wavefunction_gauge: str
    input_format: str
    energies_ry: np.ndarray
    data_directory: Optional[Path] = None
    source_files: Tuple[Path, ...] = ()
    amplitude_files_x: Tuple[Path, ...] = ()
    amplitude_files_y: Tuple[Path, ...] = ()
    state_ids: Optional[Tuple[int, ...]] = None

    def __post_init__(self):
        integers = (self.v_start, self.c_start, self.nv, self.nc)
        if (any(type(value) is not int or value < 1 for value in integers)
                or self.c_start != self.v_start + self.nv):
            raise ValueError("Expected contiguous one-based occupied and virtual band windows.")
        if (len(self.k_grid) != 3
                or any(type(value) is not int or value < 1 for value in self.k_grid)
                or self.k_points.shape != (math.prod(self.k_grid), 3)
                or self.k_points.dtype.kind not in "fiu"
                or not np.isfinite(self.k_points).all()
                or len(np.unique(np.round(self.k_points % 1, 9) % 1, axis=0)) != self.nk):
            raise ValueError("Expected a complete regular k grid.")
        if (self.energies_ry.ndim != 1 or not 0 < self.nstates <= self.dimension
                or self.energies_ry.dtype.kind not in "fiu"
                or not np.isfinite(self.energies_ry).all()):
            raise ValueError("Invalid LibBSE excitation energy list.")
        if self.state_ids is not None and (len(self.state_ids) != self.nstates
                or len(set(self.state_ids)) != self.nstates
                or any(not 0 <= index < self.dimension for index in self.state_ids)):
            raise ValueError("Invalid LibBSE archive state IDs.")
        if self.bse_approximation not in ("tda", "full"):
            raise ValueError("LibBSE BSE approximation must be 'tda' or 'full'.")
        if self.bse_channel not in (*_CHANNELS, "unknown"):
            raise ValueError("Invalid LibBSE BSE channel.")
        if self.wavefunction_gauge not in ("native", "first_k", "unknown"):
            raise ValueError("Invalid LibBSE wavefunction gauge.")

    @property
    def nk(self):
        return len(self.k_points)

    @property
    def dimension(self):
        return self.nk * self.nv * self.nc

    @property
    def nstates(self):
        return self.energies_ry.size

    def state_row(self, state_idx):
        return _state_row(state_idx, self.nstates, self.state_ids)

    @property
    def kpoint_records(self):
        return tuple(KPoint(i, tuple(float(c) for c in point), 1 / self.nk)
                     for i, point in enumerate(self.k_points))

    def to_run_summary(self):
        """Return JSON-ready run fields for summaries and result bundles."""
        return {
            "producer": "LibBSE",
            "k_grid": list(self.k_grid),
            "bse_channel": self.bse_channel,
            "tda": self.bse_approximation == "tda",
            "input_format": self.input_format,
            "wavefunction_gauge": self.wavefunction_gauge,
        }

    @classmethod
    def from_directory(cls, run_dir, v_start, c_start, spin="singlet", bse_mode="tda"):
        """Read indexing and resolve the gauge from a completed LibBSE run."""
        if spin not in _CHANNELS or bse_mode not in ("tda", "full"):
            raise ValueError("Invalid LibBSE spin channel or BSE approximation.")
        run = Path(run_dir).expanduser().resolve()
        control = run / "libbse.in"
        params = _read_parameters(control)
        try:
            nv, nc = int(params["nocc"]), int(params["nvirt"])
            data_dir = run / params["input_dir"]
        except (KeyError, ValueError) as error:
            raise ValueError("Missing or invalid nocc, nvirt, or input_dir in libbse.in.") from error
        if int(params.get("bse_use_fine_kgrid", "1")) != 0:
            raise ValueError("LibBSE import requires the regular SCF grid (bse_use_fine_kgrid 0).")
        if params.get("bse_tda", "both").lower() not in (bse_mode, "both"):
            raise ValueError(f"Requested BSE mode {bse_mode!r} is excluded by bse_tda in libbse.in.")
        if spin not in _parse_string_list(params.get("bse_spin_types", "singlet triplet")):
            raise ValueError(f"Requested spin {spin!r} is excluded by bse_spin_types in libbse.in.")
        if bse_mode == "full" and (data_dir / "abacus_stage.json").is_file():
            # Reciprocal reports have no orbital provider to validate the staged control.
            from .abacus_binding import _native_control
            _native_control(control, mode=bse_mode, spin=spin)
        if not _parse_bool("out_bse_eigenvectors", params.get("out_bse_eigenvectors", "true")):
            raise ValueError("LibBSE import requires out_bse_eigenvectors in libbse.in.")

        bz = data_dir / "bz_sampling_out"
        mesh, points = _read_k_grid(bz)
        dimension = len(points) * nv * nc
        nstates = int(params.get("bse_nstates", "-1"))
        if nstates != -1 and not 1 <= nstates <= dimension:
            raise ValueError(f"bse_nstates must be -1 or between 1 and {dimension}.")
        expected_nstates = dimension if nstates == -1 else nstates

        sources = [control]
        basis = data_dir / "basis_out"
        input_format = params.get("input_format", "auto").lower()
        aims_basis = basis_identifies_aims(data_dir)
        if input_format == "auto":
            input_format = "fhi_aims" if aims_basis else "librpa"
        if input_format == "fhi_aims" and not aims_basis:
            raise ValueError("input_format fhi_aims requires an aims producer tag in basis_out.")
        if input_format not in ("fhi_aims", "librpa"):
            raise ValueError("Invalid input_format in libbse.in.")
        if basis.is_file():
            sources.append(basis)
        gauge = params.get("wavefunction_gauge", "auto").lower()
        if gauge == "auto":
            gauge = "native" if input_format == "fhi_aims" else "first_k"

        qp_file = _energy_qp_path(run, data_dir, params)
        if qp_file is not None:
            _parse_energy_qp(qp_file, k_points=points, v_start=v_start, c_start=c_start, nc=nc)
            sources.append(qp_file)

        out_dir = run / params.get("output_dir", "libbse.d")
        energy_label = f"full_{spin}" if bse_mode == "full" else spin
        energy_file = out_dir / f"Excitation_Energy_{energy_label}.dat"
        energies = np.loadtxt(energy_file).reshape(-1)
        if energies.size != expected_nstates:
            raise ValueError(f"Expected {expected_nstates} excitation energies from bse_nstates, "
                             f"found {energies.size} in {energy_file}.")
        sources.extend((bz, energy_file))
        optical_file = out_dir / f"oscillator_strength_{spin}_{bse_mode}.dat"
        if optical_file.is_file():
            optical = np.loadtxt(optical_file, ndmin=2)
            if (optical.shape[0] != energies.size or optical.shape[1] < 2
                    or not np.allclose(optical[:, 1], energies * RYDBERG_TO_EV,
                                       atol=1e-5, rtol=0)):
                raise ValueError("Excitation energy units/order disagree with the eV optical table.")
            sources.append(optical_file)
        x_label = f"full_X_{spin}" if bse_mode == "full" else spin
        files_x = _rank_files(out_dir, x_label)
        files_y = _rank_files(out_dir, f"full_Y_{spin}") if bse_mode == "full" else ()
        if files_y and len(files_x) != len(files_y):
            raise ValueError("Full-BSE X and Y have different MPI rank sets.")
        return cls(run, mesh, points, v_start, c_start, nv, nc, spin, bse_mode,
                   gauge, input_format, energies, data_dir, tuple(sources) + files_x + files_y,
                   files_x, files_y)


def _read_parameters(path):
    params = {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        line = line.split("#", 1)[0].split("!", 1)[0].strip()
        if not line or line.lower() == "input_parameters":
            continue
        key = re.match(r"[^=\s]*", line)[0]
        value = line[len(key):].lstrip().removeprefix("=").lstrip()
        if not key or not value:
            raise ValueError(f"Invalid libbse.in assignment at line {number}.")
        params[key.lower()] = value
    return params


def _parse_string_list(value):
    return value.lower().replace(",", " ").split()


def _parse_bool(key, value):
    normalized = value.strip().lower()
    if normalized in ("1", "true", "t", ".true.", "yes"):
        return True
    if normalized in ("0", "false", "f", ".false.", "no"):
        return False
    raise ValueError(f"Invalid boolean for {key} in libbse.in: {value!r}.")


def _read_basis_header(path):
    with path.open("rb") as stream:
        header = b" ".join(islice((word for line in stream for word in line.split()), 4))
    values = []
    offset = 0
    for _ in range(3):
        match = _BASIS_INTEGER.match(header, offset)
        if match is None or not -(2**31) <= int(match[1]) < 2**31:
            raise ValueError(f"Invalid basis_out header: {path}")
        values.append(int(match[1]))
        offset = match.end()
    return values, next(iter(header[offset:].split()), None)


def basis_identifies_aims(input_dir):
    """Check for the LibBSE basis_out header of three integers and an aims tag."""
    try:
        _, tag = _read_basis_header(Path(input_dir) / "basis_out")
    except (OSError, ValueError):
        return False
    return tag == b"aims"


def _binary_ks_indices(path, nk, nband, nbasis):
    header = struct.Struct("<6i")
    record = struct.Struct("<iq")
    with path.open("rb") as stream:
        data = stream.read(header.size)
        if len(data) != header.size:
            raise ValueError(f"Truncated binary KS eigenvector header: {path}")
        marker, kind, count, nspin, nstates, basis = header.unpack(data)
        if (marker, kind, nspin, nstates, basis) != (-12345679, 28, 1, nband, nbasis):
            raise ValueError(f"Invalid binary KS eigenvector header or dimensions: {path}")
        payload = nstates * basis * 16
        start = header.size + count * record.size
        if not 0 <= count <= nk or os.fstat(stream.fileno()).st_size != start + count * payload:
            raise ValueError(f"Invalid binary KS eigenvector byte size or k-point count: {path}")
        for block in range(count):
            index, offset = record.unpack(stream.read(record.size))
            if offset != start + block * payload:
                raise ValueError(f"Invalid binary KS eigenvector offset: {path}")
            yield index


def _text_ks_indices(path, nband, nbasis):
    with path.open() as stream:
        for header in stream:
            if not header.strip():
                continue
            if not header.strip().isdecimal():
                raise ValueError(f"Invalid text KS eigenvector k-point header: {path}")
            index = int(header)
            for _ in range(nband * nbasis):
                words = stream.readline().split()
                if len(words) != 2 or not all(math.isfinite(float(re.sub(
                    r"(?<=\d)([+-]\d{3})$", r"E\1", word.lower().replace("d", "e")
                ))) for word in words):
                    raise ValueError(f"Invalid text KS eigenvector payload: {path}")
            yield index


def _validate_ks_eigenvectors(directory, nk, nband, nbasis):
    binary = sorted(path for path in directory.glob("KS_eigenvector_*.dat") if path.is_file())
    ascii_files = sorted(path for path in directory.glob("KS_eigenvector_*.txt") if path.is_file())
    if binary and ascii_files:
        raise ValueError("Cannot mix LibRPA KS_eigenvector_*.dat and KS_eigenvector_*.txt files.")
    files = binary or ascii_files
    if not files:
        raise ValueError("No LibRPA KS_eigenvector_*.dat or KS_eigenvector_*.txt files to validate.")
    seen = set()
    for path in files:
        indices = (_binary_ks_indices(path, nk, nband, nbasis) if binary
                   else _text_ks_indices(path, nband, nbasis))
        for index in indices:
            if not 1 <= index <= nk or index in seen:
                raise ValueError(f"Invalid or duplicate KS eigenvector k-point {index}: {path}")
            seen.add(index)
    if len(seen) != nk:
        raise ValueError(f"Incomplete KS eigenvector k-point coverage ({len(seen)} of {nk}).")
    return files


def _energy_qp_path(run, data_dir, params):
    qp_format = params.get("qp_format", "auto").lower()
    path = run / params["qp_data"] if "qp_data" in params else data_dir
    if path.is_dir():
        path /= "energy_qp"
    if qp_format == "energy_qp" or (qp_format == "auto" and ("qp_data" in params or path.is_file())):
        return path
    return None


def _occupied_band_count(occupations, source):
    occupations = np.asarray(occupations, dtype=float)
    if not np.isfinite(occupations).all() or np.any(occupations < 0):
        raise ValueError(f"Invalid occupations in {source}.")
    maximum = occupations.max()
    tolerance = LIBBSE_OCCUPATION_TOLERANCE
    if (not any(full - tolerance < maximum < full + tolerance for full in (1.0, 2.0))
            or np.any((occupations > 0.05) & (occupations < maximum - 0.05))):
        raise ValueError(f"Fractional occupations in {source}; expected an insulating band window.")
    occupied = occupations >= tolerance
    count = int(np.count_nonzero(occupied))
    if not occupied[:count].all():
        raise ValueError(f"Occupied bands follow a virtual band in {source}.")
    return count


def _parse_energy_qp(path, *, k_points=None, v_start=None, c_start=None, nc=None):
    """Validate energy_qp coverage and return its uniform one-based conduction edge."""
    blocks = re.split(r"^[ \t]*K_point\b", path.read_text(), flags=re.M)[1:]
    if not blocks:
        raise ValueError("Missing K_point blocks in energy_qp.")
    if k_points is not None and len(blocks) != len(k_points):
        raise ValueError("K_point block count in energy_qp differs from bz_sampling_out.")

    seen = set()
    edges = set()
    for block in blocks:
        header, _, body = block.partition("\n")
        label, colon, coordinates = header.partition(":")
        if not label.strip().isdecimal() or int(label) < 1:
            raise ValueError("Invalid K_point header in energy_qp.")
        index = int(label) - 1
        if colon:
            point = np.array([float(value) for value in coordinates.split()])
            if point.shape != (3,) or not np.isfinite(point).all():
                raise ValueError("Invalid k-point coordinates in energy_qp.")
            if k_points is not None:
                delta = k_points - point
                hits = np.flatnonzero(np.max(np.abs(delta - np.rint(delta)), axis=1) <= 5.1e-5)
                if hits.size != 1:
                    raise ValueError("energy_qp k-point coordinates do not uniquely match bz_sampling_out.")
                index = int(hits[0])
        if index in seen or (k_points is not None and index >= len(k_points)):
            raise ValueError("Invalid or duplicate k-point coverage in energy_qp.")
        seen.add(index)

        rows = [line.split() for line in body.splitlines() if line.strip().strip("-")]
        if not rows or any(len(row) != 4 for row in rows):
            raise ValueError("Expected four columns per band in energy_qp.")
        band_ids = [int(row[0]) for row in rows]
        first_band, last_band = band_ids[0], band_ids[-1]
        if first_band < 1 or band_ids != list(range(first_band, first_band + len(rows))):
            raise ValueError("Expected consecutive one-based band IDs in energy_qp.")
        values = np.array([row[1:] for row in rows], dtype=float)
        if not np.isfinite(values[:, 1:]).all():
            raise ValueError("Non-finite band energies in energy_qp.")
        count = _occupied_band_count(values[:, 0], "energy_qp")
        edge = first_band + count
        edges.add(edge)
        if c_start is not None and edge != c_start:
            raise ValueError("Band window does not match occupied bands in energy_qp.")
        if ((v_start is not None and first_band > v_start)
                or (nc is not None and last_band < edge + nc - 1)):
            raise ValueError("energy_qp does not cover the full active band window.")
    if len(edges) != 1:
        raise ValueError("energy_qp has no uniform occupied/virtual band edge.")
    return edges.pop()


def _integer_triplet(values, name: str) -> np.ndarray:
    values = np.asarray(values)
    if values.shape != (3,) or values.dtype.kind not in "iu" or np.any(values < 1):
        raise ValueError(f"{name} must contain three positive integers.")
    return values.astype(int)


def canonical_kpoints(kpoints, kmesh, *, atol: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Return exact modulo-one Γ-centered coordinates and integer FFT indices."""
    mesh = _integer_triplet(kmesh, "kmesh")
    indices = _regular_kpoint_indices(kpoints, mesh, atol=atol)
    return indices / mesh, indices


def _regular_kpoint_indices(kpoints, mesh, *, atol=1e-5):
    points = np.asarray(kpoints, dtype=float)
    nk = math.prod(mesh)
    if points.shape != (nk, 3) or not np.isfinite(points).all():
        raise ValueError("Expected a complete regular k mesh.")
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("k-point tolerance must be finite and nonnegative.")
    wrapped = points % 1
    rounded = np.rint(wrapped * mesh)
    indices = rounded.astype(int) % mesh
    if np.any(abs(wrapped - rounded / mesh) > atol) or len(np.unique(indices, axis=0)) != nk:
        raise ValueError("Expected a complete, unique, unshifted Gamma-centered k mesh.")
    return indices


def _read_k_grid(path):
    with path.open() as stream:
        mesh = tuple(int(value) for value in stream.readline().split())
        count_line = stream.readline().split()
        if not count_line:
            raise ValueError("Missing k-point count in bz_sampling_out.")
        nk = int(count_line[0])
        if len(mesh) != 3 or min(mesh) < 1 or math.prod(mesh) != nk:
            raise ValueError("Expected a complete regular k grid.")
        records = np.loadtxt(islice(stream, nk), ndmin=2)
    if (records.shape[0] != nk or records.shape[1] < 5
            or not np.isfinite(records[:, :5]).all()
            or not np.array_equal(records[:, 0], np.arange(1, nk + 1))):
        raise ValueError("Invalid k-point coverage/order in bz_sampling_out.")
    if not np.allclose(records[:, 1], 1 / nk, atol=1e-10, rtol=0):
        raise ValueError("Expected uniform k-point weights in bz_sampling_out.")
    points = records[:, 2:5]
    _regular_kpoint_indices(points, mesh)
    return mesh, points


def _rank_files(directory, label):
    prefix = f"Excitation_Amplitude_{label}_"
    files = sorted(directory.glob(f"{prefix}*.dat"), key=lambda path: int(path.stem[len(prefix):]))
    if not files or [int(path.stem[len(prefix):]) for path in files] != list(range(len(files))):
        raise ValueError(f"Missing/non-contiguous MPI rank files for {label} in {directory}.")
    return tuple(files)


def _read_rank_amplitudes(files, dimension, nstates, state_idx):
    if not files:
        raise ValueError("No LibBSE amplitude files are associated with this metadata.")
    selected = state_idx if isinstance(state_idx, tuple) else (state_idx,)
    rows = None if state_idx is None else {index: row for row, index in enumerate(selected)}
    amplitudes = np.empty((nstates if rows is None else len(rows), dimension), dtype=complex)
    offset = 0
    for rank, path in enumerate(files):
        count = dimension // len(files) + (rank < dimension % len(files))
        with path.open() as stream:
            for index in range(nstates):
                line = stream.readline()
                if not line:
                    raise ValueError(f"{path}: missing state {index}.")
                if bool(line.strip()) != (count > 0):
                    raise ValueError(f"{path}: state {index}: expected {count} complex amplitudes.")
                row = index if rows is None else rows.get(index)
                if not count or row is None:
                    continue
                tokens = line.split()
                if len(tokens) != count or any(
                    len(t) < 5 or t[0] != "(" or t[-1] != ")"
                    or t.count("(") != 1 or t.count(")") != 1 or t.count(",") != 1
                    for t in tokens
                ):
                    raise ValueError(f"{path}: state {index}: expected {count} complex amplitudes.")
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", DeprecationWarning)
                        values = np.fromstring(line.translate(_AMPLITUDE_TRANSLATION) + " nan", sep=" ")
                except ValueError as error:
                    raise ValueError(f"{path}: state {index}: invalid complex amplitudes.") from error
                if (values.size != 2 * count + 1 or not np.isnan(values[-1])
                        or not np.isfinite(values[:-1]).all()):
                    raise ValueError(f"{path}: state {index}: invalid complex amplitudes.")
                amplitudes[row, offset:offset + count] = values[:-1:2] + 1j * values[1:-1:2]
            if any(line.strip() for line in stream):
                raise ValueError(f"{path}: unexpected extra states.")
        offset += count
    return amplitudes


def _norm_errors(x, y=None):
    """Validate ASCII normalization and return each state's absolute error."""
    def squared_norm(values):
        dtype = np.result_type(values.real, np.float64)
        return (np.einsum("ij,ij->i", values.real, values.real, dtype=dtype)
                + np.einsum("ij,ij->i", values.imag, values.imag, dtype=dtype))

    with np.errstate(over="ignore", invalid="ignore"):
        x_norm = squared_norm(x)
        if y is None:
            errors = np.abs(x_norm - 1)
            if np.any(~np.isfinite(errors) | (errors > ASCII_NORM_ATOL)):
                raise ValueError("LibBSE TDA state norm differs from one.")
            return errors
        y_norm = squared_norm(y)
        scale = x_norm + y_norm
        symplectic_norm = x_norm - y_norm
        errors = np.abs(symplectic_norm - 1)
    if np.any(scale > 10.0):
        warnings.warn("Large Full-BSE X/Y norms can lose precision through symplectic cancellation.",
                      RuntimeWarning, stacklevel=2)
    tolerance = np.clip(1e-6 * scale, ASCII_NORM_ATOL, 1e-2)
    if np.any(~np.isfinite(scale) | (symplectic_norm <= 0) | (errors > tolerance)):
        raise ValueError("LibBSE Full-BSE symplectic norm differs from one.")
    return errors


def _check_state_index(state_idx, nstates):
    if (isinstance(state_idx, bool) or not isinstance(state_idx, (int, np.integer))
            or not 0 <= state_idx < nstates):
        raise ValueError(f"State index must be an integer in [0, {nstates}).")


def _state_row(state_idx, nstates, state_ids):
    if state_ids is None:
        _check_state_index(state_idx, nstates)
        return state_idx
    if (isinstance(state_idx, bool) or not isinstance(state_idx, (int, np.integer))
            or state_idx not in state_ids):
        raise ValueError(f"State index {state_idx} is absent from this archive subset.")
    return state_ids.index(state_idx)


def read_libbse_amplitudes(metadata, *, state_idx=None):
    """Return (X, Y) shaped (states, nk, nv, nc), with Y absent for TDA."""
    x, y, _ = _load_libbse_amplitudes(metadata, state_idx)
    return x, y


def _load_libbse_amplitudes(metadata, state_idx):
    if isinstance(state_idx, tuple):
        if not state_idx:
            raise ValueError("Select at least one LibBSE state.")
        for index in state_idx:
            _check_state_index(index, metadata.nstates)
        if len(set(state_idx)) != len(state_idx):
            raise ValueError("Duplicate LibBSE state indices.")
    elif state_idx is not None:
        _check_state_index(state_idx, metadata.nstates)
    x = _read_rank_amplitudes(metadata.amplitude_files_x, metadata.dimension,
                              metadata.nstates, state_idx)
    y = None
    if metadata.bse_approximation == "full":
        y = _read_rank_amplitudes(metadata.amplitude_files_y, metadata.dimension,
                                  metadata.nstates, state_idx)
    errors = _norm_errors(x, y)
    shape = (-1, metadata.nk, metadata.nv, metadata.nc)
    return x.reshape(shape), None if y is None else y.reshape(shape), errors


def _find_mulliken_files(requested):
    if requested is None:
        return []
    directory = Path(requested).expanduser().resolve()
    files = sorted(directory.glob("bandmlk*.out"))
    if not files:
        raise ValueError(f"No bandmlk*.out files in {directory}.")
    return files


def _read_mulliken(files, kpoints, bands):
    """Match path k-points modulo reciprocal vectors and merge repeated endpoints."""
    records = {}
    for path in files:
        blocks = re.split(r"(?=^\s*k point number:)", path.read_text(), flags=re.M)
        for block in filter(str.strip, blocks):
            lines = block.strip().splitlines()
            coord = np.asarray(_mulliken_kpoint(lines[0], path))
            delta = kpoints - coord
            hits = np.flatnonzero(np.max(np.abs(delta - np.rint(delta)), axis=1) < 1e-6)
            if hits.size != 1:
                raise ValueError(f"Mulliken k point {coord} does not uniquely match BSE grid: {path}")
            block_data = _parse_mulliken_block_lines(lines[1:], path)
            populations = {
                (band, atom): np.r_[row["total"], row["orbitals"]]
                for band in bands for atom, row in block_data.get(band, {}).items()
            }
            index = int(hits[0])
            if index in records:
                previous = records[index]
                if previous.keys() != populations.keys() or any(
                    previous[key].shape != values.shape
                    or not np.allclose(previous[key], values, atol=1e-7, rtol=0)
                    for key, values in populations.items()
                ):
                    raise ValueError(f"Conflicting duplicate Mulliken k point {index}: {path}")
            else:
                records[index] = populations
    if len(records) != len(kpoints):
        raise ValueError(f"Incomplete Mulliken k grid: got {len(records)}, expected {len(kpoints)}.")
    atoms = sorted({atom for rows in records.values() for _, atom in rows})
    expected = {(band, atom) for band in bands for atom in atoms}
    if not atoms or any(rows.keys() != expected for rows in records.values()):
        raise ValueError("Inconsistent Mulliken band or atom coverage between k points.")
    ncolumns = max(values.size for rows in records.values() for values in rows.values())
    data = np.zeros((len(kpoints), len(bands), len(atoms), ncolumns))
    for k, rows in records.items():
        for ib, band in enumerate(bands):
            for ia, atom in enumerate(atoms):
                values = rows[band, atom]
                data[k, ib, ia, :values.size] = values
    return {"mulliken_populations": data, "mulliken_band_ids": np.array(bands),
            "mulliken_atom_ids": np.array(atoms)}


def _relative_provenance(files, root):
    return {Path(os.path.relpath(path, root)).as_posix(): sha256_file(path) for path in files}


def _read_provenance(archive):
    if "provenance" in archive:
        provenance = json.loads(archive["provenance"].item())
    elif "source_paths" in archive:
        if "source_sha256" not in archive:
            raise ValueError("LibBSE archive source_paths requires source_sha256.")
        paths = archive["source_paths"]
        digests = archive["source_sha256"]
        if paths.ndim != 1 or paths.shape != digests.shape:
            raise ValueError("LibBSE archive source paths and hashes differ in shape.")
        provenance = dict(zip(paths.tolist(), digests.tolist()))
    else:
        return {}
    if not isinstance(provenance, dict) or any(
        not isinstance(path, str) or not isinstance(digest, str)
        for path, digest in provenance.items()
    ):
        raise ValueError("Invalid LibBSE archive provenance.")
    return provenance


def _read_npz_coefficients(members, key, state_idx, state_ids):
    name = key + ".npy"
    info = members.getinfo(name)
    with members.open(info) as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
        elif version == (3, 0):
            try:
                from numpy.lib.format import _read_array_header
            except ImportError:
                from numpy.lib._format_impl import _read_array_header
            shape, fortran_order, dtype = _read_array_header(stream, version)
        else:
            raise ValueError(f"Unsupported NPY version for {name}: {version}.")
        if len(shape) != 4 or any(size <= 0 for size in shape) or dtype.hasobject or dtype.kind not in "fc":
            raise ValueError(f"Expected numeric LibBSE {key} shaped (states, nk, nv, nc).")
        header_bytes = stream.tell()
        state_bytes = math.prod(shape[1:]) * dtype.itemsize
        if info.file_size != header_bytes + shape[0] * state_bytes:
            raise ValueError(f"Invalid LibBSE archive byte size for {name}.")
        if state_ids is not None and len(state_ids) != shape[0]:
            raise ValueError("LibBSE archive state IDs do not match the coefficient count.")
        row = _state_row(state_idx, shape[0], state_ids)
        if fortran_order:
            stream.seek(0)
            return shape, np.lib.format.read_array(stream, allow_pickle=False)[row].copy()
        stream.seek(header_bytes + row * state_bytes)
        data = stream.read(state_bytes)
        if len(data) != state_bytes:
            raise ValueError(f"Truncated LibBSE archive member {name}.")
        return shape, np.frombuffer(data, dtype=dtype).copy().reshape(shape[1:])


def _read_npz(filename, state_idx):
    try:
        return _read_npz_archive(filename, state_idx)
    except (BadZipFile, EOFError, zlib.error) as error:
        raise ValueError(f"Invalid or truncated LibBSE archive: {filename}") from error


def _read_npz_archive(filename, state_idx):
    path = Path(filename).expanduser().resolve()
    with ZipFile(path) as members, np.load(path, allow_pickle=False) as archive:
        state_ids = None
        if "state_ids" in archive:
            ids = archive["state_ids"]
            if ids.ndim != 1 or ids.dtype.kind not in "iu" or np.unique(ids).size != ids.size:
                raise ValueError("Invalid LibBSE archive state IDs.")
            state_ids = tuple(ids.tolist())
        shape, x = _read_npz_coefficients(members, "coefficients", state_idx, state_ids)
        nstates, nk, nv, nc = shape
        mode = archive["bse_approximation"].item() if "bse_approximation" in archive else "tda"
        y = None
        if "coefficients_y" in archive:
            y_shape, y = _read_npz_coefficients(members, "coefficients_y", state_idx, state_ids)
            if mode != "full" or y_shape != shape:
                raise ValueError("Full-BSE X and Y coefficient arrays must match in shape.")
        if mode == "full" and y is None:
            raise ValueError("Full-BSE archive is missing Y coefficients.")
        gauge = archive["wavefunction_gauge"].item() if "wavefunction_gauge" in archive else "unknown"
        spin = archive["bse_channel"].item() if "bse_channel" in archive else "unknown"
        input_format = archive["input_format"].item() if "input_format" in archive else "unknown"
        convention = (archive["amplitude_convention"].item() if "amplitude_convention" in archive
                      else "pv_pc_conj")
        mesh = archive["kmesh"]
        points = archive["kpoints"]
        energies = archive["energies_ry"]
        if mesh.shape != (3,) or points.shape != (nk, 3) or energies.shape != (nstates,):
            raise ValueError("LibBSE archive dimensions do not match its k-points or energies.")
        metadata = LibBSERunMetadata(
            path.parent, tuple(mesh.tolist()), points, archive["v_start"].item(),
            archive["c_start"].item(), nv, nc, spin, mode,
            "unknown" if gauge == "auto" else gauge, input_format, energies,
            state_ids=state_ids,
        )
        provenance = _read_provenance(archive)
    _norm_errors(x.reshape(1, -1), None if y is None else y.reshape(1, -1))
    return metadata, x, y, convention, provenance


def convert_libbse_to_npz(run_dir, output, v_start, c_start, spin="singlet",
                          mulliken_dir=None, *, bse_mode="tda", states=None):
    """Write a LibBSE amplitude archive with source paths relative to the archive."""
    metadata = LibBSERunMetadata.from_directory(run_dir, v_start, c_start, spin, bse_mode)
    selected = None if states is None else tuple(states)
    # shortcut: ASCII rank files have no constant-time state seek; use an indexed binary export for direct seeks.
    x, y, errors = _load_libbse_amplitudes(metadata, selected)
    energies = metadata.energies_ry if selected is None else metadata.energies_ry[list(selected)]
    output = Path(output).expanduser()
    if output.suffix != ".npz":
        output = output.with_name(output.name + ".npz")
    output = output.parent.resolve() / output.name
    mulliken_files = _find_mulliken_files(mulliken_dir)
    mulliken = {}
    if mulliken_files:
        bands = range(v_start, c_start + metadata.nc)
        mulliken = _read_mulliken(mulliken_files, metadata.k_points, bands)
    source_files = (*metadata.source_files, *mulliken_files)
    ensure_outputs_do_not_overlap_inputs([output], source_files)
    provenance = _relative_provenance(source_files, output.parent)
    arrays = dict(
        coefficients=x, energies_ry=energies, energies_ha=energies / 2,
        kpoints=metadata.k_points, kmesh=metadata.k_grid, v_start=v_start, c_start=c_start,
        wavefunction_gauge=metadata.wavefunction_gauge, input_format=metadata.input_format,
        amplitude_convention="pv_pc_conj", bse_approximation=bse_mode, bse_channel=spin,
        source="LibBSE TDA" if bse_mode == "tda" else "LibBSE Full-BSE",
        provenance=json.dumps(provenance, sort_keys=True), **mulliken,
    )
    if y is not None:
        arrays["coefficients_y"] = y
    if selected is not None:
        arrays["state_ids"] = np.asarray(selected, dtype=int)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "excitons.npz"
        np.savez(staged, **arrays)
        if output.is_file() and not output.is_symlink():
            print(f"Warning: overwriting existing archive {output}", file=sys.stderr)
        _publish_files([(staged, output)], force=True)
    return {
        "states": energies.size,
        "dimension": metadata.dimension,
        "mpi_ranks": len(metadata.amplitude_files_x),
        "mulliken_dir": str(mulliken_files[0].parent) if mulliken_files else None,
        "mulliken_kpoints": metadata.nk if mulliken_files else 0,
        "max_norm_error": float(errors.max()),
    }


def main(argv=None, *, prog="exciview-import-libbse"):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--v-start", type=int, required=True)
    parser.add_argument("--c-start", type=int, required=True)
    parser.add_argument("--spin", choices=_CHANNELS, default="singlet")
    parser.add_argument("--bse-mode", choices=("tda", "full"), default="tda")
    parser.add_argument("-o", "--output", default="excitons.npz")
    parser.add_argument("--mulliken-dir", help="Directory containing original bandmlk*.out files")
    parser.add_argument("--states", nargs="+", type=int, help="Original zero-based state indices to export")
    args = parser.parse_args(argv)
    try:
        report = convert_libbse_to_npz(args.run_dir, args.output, args.v_start, args.c_start,
                                      args.spin, args.mulliken_dir, bse_mode=args.bse_mode, states=args.states)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
