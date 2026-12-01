"""Import LibBSE rank-local excitation amplitudes with NumPy."""

import argparse
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from ..data import KPoint
from ..results import sha256_file


ASCII_NORM_ATOL = 2e-6
_CHANNELS = ("singlet", "triplet", "rpa", "ipa")
_AMPLITUDE = re.compile(r"\(([^(),]+),([^(),]+)\)")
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
        if int(params.get("bse_use_fine_kgrid", "0")) != 0:
            raise ValueError("LibBSE import requires the regular SCF grid (bse_use_fine_kgrid 0).")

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

        qp_format = params.get("qp_format", "auto").lower()
        qp_path = run / params["qp_data"] if "qp_data" in params else data_dir
        if qp_format == "energy_qp" or (
            qp_format == "auto" and ("qp_data" in params or (qp_path / "energy_qp").is_file())
        ):
            qp_file = qp_path / "energy_qp" if qp_path.is_dir() else qp_path
            _check_occupied_bands(qp_file, c_start)
            sources.append(qp_file)

        bz = data_dir / "bz_sampling_out"
        mesh, points = _read_k_grid(bz)
        out_dir = run / params.get("output_dir", "libbse.d")
        energy_label = f"full_{spin}" if bse_mode == "full" else spin
        energy_file = out_dir / f"Excitation_Energy_{energy_label}.dat"
        energies = np.loadtxt(energy_file).reshape(-1)
        sources.extend((bz, energy_file))
        optical_file = out_dir / f"oscillator_strength_{spin}_{bse_mode}.dat"
        if optical_file.is_file():
            optical = np.loadtxt(optical_file, ndmin=2)
            if (optical.shape[0] != energies.size or optical.shape[1] < 2
                    or not np.allclose(optical[:, 1], energies * (27.211386245988 / 2),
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
    for line in path.read_text().splitlines():
        words = line.split("#", 1)[0].split("!", 1)[0].replace("=", " ").split()
        if len(words) >= 2:
            params[words[0].lower()] = words[1]
    return params


def basis_identifies_aims(input_dir):
    """Check for the LibBSE basis_out header of three integers and an aims tag."""
    try:
        with (Path(input_dir) / "basis_out").open("rb") as stream:
            header = b" ".join(islice((word for line in stream for word in line.split()), 4))
    except OSError:
        return False
    offset = 0
    for _ in range(3):
        match = _BASIS_INTEGER.match(header, offset)
        if match is None:
            return False
        try:
            if not -(2**31) <= int(match[1]) < 2**31:
                return False
        except ValueError:
            return False
        offset = match.end()
    return header[offset:].split()[:1] == [b"aims"]


def _check_occupied_bands(path, c_start):
    blocks = path.read_text().split("K_point")[1:]
    if not blocks:
        raise ValueError("Missing K_point blocks in energy_qp.")
    for block in blocks:
        rows = [line.split() for line in block.splitlines()[1:]]
        occupied = [int(row[0]) for row in rows
                    if len(row) == 4 and row[0].isdigit() and float(row[1]) > 1e-6]
        if not occupied or max(occupied) + 1 != c_start:
            raise ValueError("Band window does not match occupied bands in energy_qp.")


def _read_k_grid(path):
    with path.open() as stream:
        mesh = tuple(int(value) for value in stream.readline().split())
        count_line = stream.readline().split()
        if not count_line:
            raise ValueError("Missing k-point count in bz_sampling_out.")
        nk = int(count_line[0])
        if nk <= 0 or math.prod(mesh) != nk:
            raise ValueError("Expected a complete regular k grid.")
        records = np.loadtxt(islice(stream, nk), ndmin=2)
    if (records.shape[0] != nk or records.shape[1] < 5
            or not np.isfinite(records[:, :5]).all()
            or not np.array_equal(records[:, 0], np.arange(1, nk + 1))):
        raise ValueError("Invalid k-point coverage/order in bz_sampling_out.")
    if not np.allclose(records[:, 1], 1 / nk, atol=1e-10, rtol=0):
        raise ValueError("Expected uniform k-point weights in bz_sampling_out.")
    return mesh, records[:, 2:5]


def _rank_files(directory, label):
    prefix = f"Excitation_Amplitude_{label}_"
    files = sorted(directory.glob(f"{prefix}*.dat"), key=lambda path: int(path.stem[len(prefix):]))
    if not files or [int(path.stem[len(prefix):]) for path in files] != list(range(len(files))):
        raise ValueError(f"Missing/non-contiguous MPI rank files for {label} in {directory}.")
    return tuple(files)


def _read_rank_amplitudes(files, dimension, nstates, state_idx):
    if not files:
        raise ValueError("No LibBSE amplitude files are associated with this metadata.")
    amplitudes = np.empty((nstates if state_idx is None else 1, dimension), dtype=complex)
    offset = 0
    for rank, path in enumerate(files):
        count = dimension // len(files) + (rank < dimension % len(files))
        with path.open() as stream:
            for index in range(nstates):
                line = stream.readline()
                if not line:
                    raise ValueError(f"{path}: missing state {index}.")
                if state_idx is not None and index != state_idx:
                    continue
                tokens = _AMPLITUDE.findall(line)
                if len(tokens) != count or _AMPLITUDE.sub("", line).strip():
                    raise ValueError(f"{path}: state {index}: expected {count} complex amplitudes.")
                row = index if state_idx is None else 0
                amplitudes[row, offset:offset + count] = [
                    complex(float(real), float(imag)) for real, imag in tokens
                ]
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
        errors = np.abs(x_norm - y_norm - 1)
    if np.any(~np.isfinite(scale) | (errors > np.maximum(ASCII_NORM_ATOL, 1e-6 * scale))):
        raise ValueError("LibBSE Full-BSE symplectic norm differs from one.")
    return errors


def _check_state_index(state_idx, nstates):
    if (isinstance(state_idx, bool) or not isinstance(state_idx, (int, np.integer))
            or not 0 <= state_idx < nstates):
        raise ValueError(f"State index must be an integer in [0, {nstates}).")


def read_libbse_amplitudes(metadata, *, state_idx=None):
    """Return (X, Y) shaped (states, nk, nv, nc), with Y absent for TDA."""
    if state_idx is not None:
        _check_state_index(state_idx, metadata.nstates)
    x = _read_rank_amplitudes(metadata.amplitude_files_x, metadata.dimension,
                              metadata.nstates, state_idx)
    y = None
    if metadata.bse_approximation == "full":
        y = _read_rank_amplitudes(metadata.amplitude_files_y, metadata.dimension,
                                  metadata.nstates, state_idx)
    _norm_errors(x, y)
    shape = (-1, metadata.nk, metadata.nv, metadata.nc)
    return x.reshape(shape), None if y is None else y.reshape(shape)


def _find_mulliken_files(run, data_dir, requested):
    options = (Path(requested).expanduser().resolve(),) if requested is not None else (
        run, data_dir, *(run.parent / name for name in
                         ("DFT_muliken", "DFT_mulliken", "aims_mulliken_333")),
    )
    for directory in options:
        files = sorted(directory.glob("bandmlk*.out"))
        if files:
            return files
    if requested is not None:
        raise ValueError(f"No bandmlk*.out files in {options[0]}.")
    return []


def _read_mulliken(files, kpoints, bands):
    """Match path k-points modulo reciprocal vectors and merge repeated endpoints."""
    records = {}
    for path in files:
        blocks = re.split(r"(?=^\s*k point number:)", path.read_text(), flags=re.M)
        for block in filter(str.strip, blocks):
            lines = block.strip().splitlines()
            header = re.fullmatch(r"k point number:\s*\d+:\s*\(([^)]+)\)\s*", lines[0])
            if header is None:
                raise ValueError(f"Invalid Mulliken k-point header in {path}.")
            coord = np.array([_mulliken_float(value) for value in header[1].split()])
            if coord.shape != (3,) or not np.isfinite(coord).all():
                raise ValueError(f"Invalid Mulliken coordinates in {path}.")
            delta = kpoints - coord
            hits = np.flatnonzero(np.max(np.abs(delta - np.rint(delta)), axis=1) < 1e-6)
            if hits.size != 1:
                raise ValueError(f"Mulliken k point {coord} does not uniquely match BSE grid: {path}")
            populations = {}
            for line in lines[1:]:
                words = line.split()
                if not words or not words[0].isdigit() or int(words[0]) not in bands:
                    continue
                if len(words) < 6:
                    raise ValueError(f"Incomplete Mulliken row in {path}: {line}")
                key = (int(words[0]), int(words[3]))
                values = np.array([_mulliken_float(value) for value in words[4:]])
                if key[1] < 1 or key in populations or not np.isfinite(values).all():
                    raise ValueError(f"Invalid/duplicate Mulliken row in {path}: {line}")
                populations[key] = values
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


def _mulliken_float(value):
    return float(value.replace("D", "E").replace("d", "e"))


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


def _read_npz(filename, state_idx):
    path = Path(filename).expanduser().resolve()
    with np.load(path, allow_pickle=False) as archive:
        x = archive["coefficients"]
        if x.ndim != 4 or x.dtype.kind not in "fc":
            raise ValueError("Expected LibBSE coefficients shaped (states, nk, nv, nc).")
        nstates, nk, nv, nc = x.shape
        _check_state_index(state_idx, nstates)
        x = x[state_idx].copy()
        mode = archive["bse_approximation"].item() if "bse_approximation" in archive else "tda"
        y = None
        if "coefficients_y" in archive:
            y = archive["coefficients_y"]
            if mode != "full" or y.shape != (nstates, nk, nv, nc) or y.dtype.kind not in "fc":
                raise ValueError("Full-BSE X and Y coefficient arrays must match in shape.")
            y = y[state_idx].copy()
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
        )
        provenance = _read_provenance(archive)
    _norm_errors(x.reshape(1, -1), None if y is None else y.reshape(1, -1))
    return metadata, x, y, convention, provenance


def convert_libbse_to_npz(run_dir, output, v_start, c_start, spin="singlet",
                          mulliken_dir=None, *, bse_mode="tda"):
    """Write a LibBSE amplitude archive with source paths relative to the archive."""
    metadata = LibBSERunMetadata.from_directory(run_dir, v_start, c_start, spin, bse_mode)
    x, y = read_libbse_amplitudes(metadata)
    output = Path(output).expanduser()
    if output.suffix != ".npz":
        output = output.with_name(output.name + ".npz")
    output = output.parent.resolve() / output.name
    mulliken_files = _find_mulliken_files(metadata.directory, metadata.data_directory, mulliken_dir)
    mulliken = {}
    if mulliken_files:
        bands = range(v_start, c_start + metadata.nc)
        mulliken = _read_mulliken(mulliken_files, metadata.k_points, bands)
    source_files = (*metadata.source_files, *mulliken_files)
    if output.resolve() in {path.resolve() for path in source_files}:
        raise ValueError("The LibBSE archive path overlaps an input file.")
    provenance = _relative_provenance(source_files, output.parent)
    arrays = dict(
        coefficients=x, energies_ry=metadata.energies_ry, energies_ha=metadata.energies_ry / 2,
        kpoints=metadata.k_points, kmesh=metadata.k_grid, v_start=v_start, c_start=c_start,
        wavefunction_gauge=metadata.wavefunction_gauge, input_format=metadata.input_format,
        amplitude_convention="pv_pc_conj", bse_approximation=bse_mode, bse_channel=spin,
        source="LibBSE TDA" if bse_mode == "tda" else "LibBSE Full-BSE",
        provenance=json.dumps(provenance, sort_keys=True), **mulliken,
    )
    if y is not None:
        arrays["coefficients_y"] = y
    errors = _norm_errors(x.reshape(metadata.nstates, -1),
                          None if y is None else y.reshape(metadata.nstates, -1))
    descriptor, name = tempfile.mkstemp(dir=output.parent)
    staged = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez(stream, **arrays)
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    return {
        "states": metadata.nstates,
        "dimension": metadata.dimension,
        "mpi_ranks": len(metadata.amplitude_files_x),
        "mulliken_dir": str(mulliken_files[0].parent) if mulliken_files else None,
        "mulliken_kpoints": metadata.nk if mulliken_files else 0,
        "max_norm_error": float(errors.max()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--v-start", type=int, required=True)
    parser.add_argument("--c-start", type=int, required=True)
    parser.add_argument("--spin", choices=_CHANNELS, default="singlet")
    parser.add_argument("--bse-mode", choices=("tda", "full"), default="tda")
    parser.add_argument("-o", "--output", default="excitons.npz")
    parser.add_argument("--mulliken-dir", help="Directory containing original bandmlk*.out files")
    args = parser.parse_args(argv)
    try:
        report = convert_libbse_to_npz(args.run_dir, args.output, args.v_start, args.c_start,
                                      args.spin, args.mulliken_dir, bse_mode=args.bse_mode)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
