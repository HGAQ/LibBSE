"""Helpers for reading, combining, sampling, and writing Gaussian cube data."""

import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
try:
    from ase.io.cube import read_cube as ase_read
    from ase.io.cube import write_cube
    ASE_AVAILABLE = True
except ImportError:
    # Keep imports usable when ASE is absent; callers receive a focused error later.
    ASE_AVAILABLE = False
    write_cube = None

def read_cube_grid(filename):
    """Read cube data, atoms, origin, and voxel vectors."""
    if not ASE_AVAILABLE:
        raise ImportError("ASE not installed")

    with open(filename, "r") as f:
        content = ase_read(f, read_data=True)

    required = {"data", "atoms", "origin", "spacing"}
    if not isinstance(content, dict) or not required.issubset(content):
        raise ValueError(f"Cube reader did not provide a complete grid: {filename}")
    data = content["data"]
    atoms = content["atoms"]
    origin = content["origin"]
    spacing = content["spacing"]
    data = np.asarray(data)
    origin = np.asarray(origin, dtype=float)
    spacing = np.asarray(spacing, dtype=float)
    cell = np.asarray(atoms.cell, dtype=float)
    if (
        data.ndim != 3
        or not np.isrealobj(data)
        or not np.all(np.isfinite(data))
        or origin.shape != (3,)
        or spacing.shape != (3, 3)
        or cell.shape != (3, 3)
        or not np.all(np.isfinite(origin))
        or not np.all(np.isfinite(spacing))
        or not np.all(np.isfinite(cell))
        or not np.all(np.isfinite(atoms.positions))
    ):
        raise ValueError(f"Invalid cube grid or data: {filename}")
    return data, atoms, origin, spacing


def safe_read_cube(filename):
    """Read cube data and atoms while validating the volumetric array."""
    data, atoms, _, _ = read_cube_grid(filename)
    return data, atoms


read_cube_data = safe_read_cube


# ASE uses CODATA 2014 by default.
BOHR_TO_ANGSTROM = 0.5291772105638411
_FORTRAN_EXPONENT = re.compile(r"(?<!\S)([+-]?(?:\d+\.\d*|\.\d+))([+-]\d{3})(?!\S)")


@dataclass(frozen=True)
class CubeHeader:
    """Geometry of a scalar Gaussian cube, with C-order voxel axes."""

    origin_angstrom: np.ndarray
    cell_angstrom: np.ndarray
    shape: tuple
    voxel_vectors_angstrom: np.ndarray
    n_atoms: int
    atom_numbers: np.ndarray
    atom_positions_angstrom: np.ndarray
    comments: tuple


def _cube_grid_header(stream):
    comments = tuple(stream.readline().rstrip("\n") for _ in range(2))
    first = stream.readline().split()
    if len(first) not in (4, 5) or (len(first) == 5 and int(first[4]) != 1):
        raise ValueError("Expected a scalar Gaussian cube header.")
    n_atoms = int(first[0])
    if n_atoms < 0:
        raise ValueError("Orbital labels in multi-orbital cube headers are unsupported.")
    origin = np.array(first[1:4], dtype=float) * BOHR_TO_ANGSTROM
    rows = [stream.readline().split() for _ in range(3)]
    if any(len(row) != 4 for row in rows):
        raise ValueError("Expected three Gaussian cube voxel vectors.")
    shape = tuple(int(row[0]) for row in rows)
    spacing = np.array([row[1:] for row in rows], dtype=float) * BOHR_TO_ANGSTROM
    if (min(shape) <= 0 or not np.isfinite(origin).all()
            or not np.isfinite(spacing).all() or np.linalg.det(spacing) == 0):
        raise ValueError("Invalid Gaussian cube origin, shape, or voxel vectors.")
    return origin, spacing * np.array(shape)[:, None], shape, spacing, n_atoms, comments


def read_cube_origin_fast(path):
    """Read only the cube grid header, returning Å geometry and the atom count."""
    with Path(path).open() as stream:
        return _cube_grid_header(stream)[:5]


def read_cube_grid_fast(path) -> tuple[np.ndarray, CubeHeader]:
    """Read a scalar, X/Y/Z-ordered Gaussian cube using only NumPy."""
    with Path(path).open() as stream:
        origin, cell, shape, spacing, n_atoms, comments = _cube_grid_header(stream)
        rows = [stream.readline().split() for _ in range(n_atoms)]
        if any(len(row) != 5 for row in rows):
            raise ValueError(f"Invalid Gaussian cube atom rows: {path}")
        numbers = np.array([int(row[0]) for row in rows], dtype=int)
        positions = np.array([row[2:] for row in rows], dtype=float).reshape(-1, 3)
        positions *= BOHR_TO_ANGSTROM
        body = stream.read()
    # The sentinel makes fromstring's partial parse on older NumPy fail closed.
    expected = math.prod(shape) + 1
    body = body.replace("D", "E").replace("d", "e") + "\nnan"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            values = np.fromstring(body, sep=" ")
        except ValueError:
            values = None
        if values is None or values.size != expected:
            # Fortran's E16.8 format can omit E when the exponent has three digits.
            try:
                values = np.fromstring(_FORTRAN_EXPONENT.sub(r"\1E\2", body), sep=" ")
            except ValueError as error:
                raise ValueError(f"Invalid Gaussian cube data: {path}") from error
    if (values.size != expected or not np.isnan(values[-1])
            or not np.isfinite(values[:-1]).all() or not np.isfinite(positions).all()
            or np.any((numbers < 0) | (numbers > 118))):
        raise ValueError(f"Invalid Gaussian cube data or atom positions: {path}")
    header = CubeHeader(origin, cell, shape, spacing, n_atoms, numbers, positions, comments)
    return values[:-1].reshape(shape), header


def replicated_cube_atoms(origin, cell, shape, atom_numbers, atom_positions):
    """Place primitive atoms in the half-open periodic box starting at origin."""
    fraction = (atom_positions - origin) @ np.linalg.inv(cell)
    fraction = np.where(np.isclose(fraction, np.rint(fraction), atol=1e-8, rtol=0),
                        np.rint(fraction), fraction) % 1
    translations = np.indices(tuple(shape)).reshape(3, -1).T
    positions = origin + (fraction + translations[:, None, :]) @ cell
    return np.tile(atom_numbers, len(translations)), positions.reshape(-1, 3)


def write_bvk_cube(path, density, origin, voxel_vectors, atom_numbers, atom_positions, *,
                   cube_output_unit="bohr^-3", crop_cells=None, kmesh=(1, 1, 1),
                   fixed_position=None, periodic=True):
    """Write Å⁻³ density with Bohr geometry and optional whole-cell periodic cropping.

    Atoms are supplied for the full output box. Cropping preserves density values
    and places periodic images of the atoms inside the cropped box.
    """
    density = np.asarray(density, dtype=float)
    origin, spacing = np.asarray(origin, dtype=float), np.asarray(voxel_vectors, dtype=float)
    numbers, positions = np.asarray(atom_numbers), np.asarray(atom_positions, dtype=float)
    if (density.ndim != 3 or not density.size or origin.shape != (3,)
            or spacing.shape != (3, 3) or numbers.ndim != 1
            or positions.shape != (len(numbers), 3) or numbers.dtype.kind not in "iu"
            or np.any((numbers < 0) | (numbers > 118)) or np.linalg.det(spacing) == 0
            or not all(np.isfinite(a).all() for a in (density, origin, spacing, positions))):
        raise ValueError("Invalid output Gaussian cube geometry or density.")
    if cube_output_unit not in ("bohr^-3", "angstrom^-3"):
        raise ValueError("Unknown cube output density unit.")
    if crop_cells is not None:
        crop, mesh = np.asarray(crop_cells), np.asarray(kmesh)
        shape = np.array(density.shape)
        if (crop.shape != (3,) or crop.dtype.kind not in "iu" or np.any(crop < 1)
                or mesh.shape != (3,) or mesh.dtype.kind not in "iu" or np.any(mesh < 1)
                or np.any(shape % mesh) or (not periodic and np.any(mesh != 1))):
            raise ValueError("Expected three positive crop cell counts on a valid BvK grid.")
        fixed = np.asarray(fixed_position, dtype=float)
        if fixed.shape != (3,) or not np.isfinite(fixed).all():
            raise ValueError("Cropping requires a finite Cartesian fixed position.")
        crop = np.minimum(crop, mesh)
        primitive_shape = shape // mesh
        cell = primitive_shape[:, None] * spacing
        # Choose aligned cells whose box center is nearest to the fixed position.
        fraction = (fixed - origin) @ np.linalg.inv(cell)
        start = np.floor(fraction - (crop - 1) / 2).astype(int)
        start = np.where(crop == mesh, 0, start)
        crop_origin = origin + start @ cell
        indices = [(start[i] * n + np.arange(crop[i] * n)) % shape[i]
                   for i, n in enumerate(primitive_shape)]
        density = density[np.ix_(*indices)]
        if periodic:
            full_cell = mesh[:, None] * cell
            numbers, positions = replicated_cube_atoms(
                crop_origin, full_cell, (1, 1, 1), numbers, positions
            )
            coordinates = (positions - crop_origin) @ np.linalg.inv(cell)
            inside = np.all(coordinates < crop - 1e-8, axis=1)
            numbers, positions = numbers[inside], positions[inside]
        origin = crop_origin
    if cube_output_unit == "bohr^-3":
        density = density * BOHR_TO_ANGSTROM**3

    def geometry_row(index, coordinates):
        return f"{index} " + " ".join(f"{v:.12e}" for v in coordinates / BOHR_TO_ANGSTROM)

    with Path(path).open("w") as stream:
        stream.write(f"ExciView conditional density\ndensity_unit={cube_output_unit}\n")
        stream.write(geometry_row(len(numbers), origin) + "\n")
        for count, vector in zip(density.shape, spacing):
            stream.write(geometry_row(count, vector) + "\n")
        for number, position in zip(numbers, positions):
            stream.write(geometry_row(f"{number} 0.0", position) + "\n")
        flat = density.ravel()
        stop = len(flat) // 6 * 6
        np.savetxt(stream, flat[:stop].reshape(-1, 6), fmt="%.16e")
        if stop < len(flat):
            np.savetxt(stream, flat[None, stop:], fmt="%.16e")
