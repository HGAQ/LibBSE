"""FHI-aims scalar orbital cubes and geometry."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np

from .._constants import ELEMENTS as _ELEMENTS
from ..run import _read_aims_output
from .cube_tools import BOHR_TO_ANGSTROM, read_cube_grid_fast, read_cube_origin_fast


_ATOM_ATOL = 1e-4
_GRID_ATOL = 2e-6
_CUBE_NAME = re.compile(
    r"(?:^|_)eigenstate(?P<part>_imag|_density)?_(?P<band>\d+)"
    r"(?:_spin_(?P<spin>\d+))?(?:_k_point_(?P<k>\d+))?\.cube$"
)
_CUBE_SCALE = {"angstrom^-3/2": 1.0, "bohr^-3/2": BOHR_TO_ANGSTROM**-1.5}


def _position(values, name: str) -> np.ndarray:
    values = np.asarray(values)
    if values.dtype.kind == "U":
        values = np.char.replace(np.char.replace(values, "D", "E"), "d", "e")
    values = values.astype(float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain three finite Cartesian coordinates.")
    return values


def _cell_atol(shape):
    return max(1e-4, 2e-6 * BOHR_TO_ANGSTROM * max(shape))


def _read_geometry(path):
    vectors, atoms = [], []
    for line in Path(path).read_text().splitlines():
        fields = line.partition("#")[0].split()
        if fields and fields[0] == "lattice_vector":
            vectors.append(_position(fields[1:], "Lattice vector"))
        if fields and fields[0] in ("atom", "atom_frac"):
            element = re.match(r"^([A-Z][a-z]?)(?:$|[^a-z])", fields[4]) if len(fields) == 5 else None
            if element is None or element[1] not in _ELEMENTS[1:]:
                raise ValueError(f"Invalid atom in {path}: {line}")
            atoms.append((fields[0], _position(fields[1:4], "Atom"), _ELEMENTS.index(element[1])))
    cell = None
    if vectors:
        cell = np.asarray(vectors)
        if cell.shape != (3, 3) or abs(np.linalg.det(cell)) < 1e-14:
            raise ValueError("Periodic geometry requires three independent lattice vectors.")
    if any(kind == "atom_frac" for kind, _, _ in atoms) and cell is None:
        raise ValueError("atom_frac requires lattice vectors.")
    return (
        cell, np.array([number for _, _, number in atoms], dtype=int),
        np.array([xyz @ cell if kind == "atom_frac" else xyz
                  for kind, xyz, _ in atoms]).reshape(-1, 3),
    )


def _check_scalar_directory(directory):
    control = directory / "control.in"
    if control.is_file():
        for line in control.read_text().splitlines():
            words = line.partition("#")[0].lower().split()
            if (words[:1] in (["include_spin_orbit"], ["out_cube_soc"])
                    and words[1:] not in ([".false."], ["false"])):
                raise ValueError("SOC orbital cubes are unsupported.")
            if words[:2] == ["spin", "collinear"]:
                raise ValueError("Conditional density requires nspin=1.")
    output = directory / "aims.out"
    if output.is_file() and _read_aims_output(output).get("n_spin", 1) != 1:
        raise ValueError("Conditional density requires nspin=1.")


class OrbitalCubeStore:
    """Locate primitive and translated scalar cubes and read one complex orbital at a time."""

    def __init__(self, directory, *, geometry=None, periodic: Optional[bool] = None,
                 cube_unit: str = "angstrom^-3/2", nspin: int = 1):
        self.directory = Path(directory).expanduser().resolve()
        if nspin != 1:
            raise ValueError("Conditional density requires nspin=1.")
        if cube_unit not in _CUBE_SCALE:
            raise ValueError("Unknown orbital cube unit.")
        self.cube_unit = cube_unit
        self.scale = _CUBE_SCALE[cube_unit]
        self.geometry = Path(geometry) if geometry is not None else self.directory / "geometry.in"
        lattice = None
        self.geometry_atoms = None
        if self.geometry.is_file() or geometry is not None:
            lattice, numbers, positions = _read_geometry(self.geometry)
            if len(numbers):
                self.geometry_atoms = numbers, positions
        self.periodic = lattice is not None if periodic is None else periodic
        if self.periodic and lattice is None:
            raise ValueError("Periodic orbital cubes require geometry.in lattice vectors.")
        if not self.periodic and lattice is not None:
            raise ValueError("Molecular mode requires a geometry without lattice vectors.")
        for folder in {self.directory, self.geometry.parent}:
            _check_scalar_directory(folder)
        self.files = {}
        self.headers = {}
        for path in sorted(self.directory.glob("*.cube")):
            if re.search(r"(?:^|_)eigenstate.*_soc(?:_|\.)", path.name):
                raise ValueError("SOC orbital cubes are unsupported.")
            match = _CUBE_NAME.search(path.name)
            if not match:
                continue
            band, spin, k = (int(match[name] or 1) for name in ("band", "spin", "k"))
            if spin != 1:
                raise ValueError("Conditional density requires nspin=1.")
            key = k, band, match["part"] or ""
            self.files.setdefault(key, []).append(path)
        self.lattice = lattice

    def _get_header(self, path):
        if path not in self.headers:
            self.headers[path] = read_cube_origin_fast(path)
        return self.headers[path]

    def select_grid(self, k_bands):
        """Choose a common primitive origin for the required orbital set."""
        keys = [(k, band, "") for k, band in k_bands]
        parts = keys + [(k, band, "_imag") for k, band, _ in keys
                        if self.periodic or (k, band, "_imag") in self.files]
        missing = next((key for key in parts if key not in self.files), None)
        if missing:
            raise ValueError(f"Missing orbital cube for k-point {missing[0]}, band {missing[1]}"
                             f" (eigenstate{missing[2]}).")
        reference = min(keys, key=lambda key: len(self.files[key]))
        candidates = []
        for path in self.files[reference]:
            origin, cell, shape, spacing, _ = self._get_header(path)
            if self.periodic and not np.allclose(cell, self.lattice, atol=_cell_atol(shape), rtol=0):
                continue
            if all(self.at_origin(key, origin) for key in parts):
                candidates.append((origin, cell, shape, spacing))
        if len(candidates) != 1:
            raise ValueError("Expected one common primitive cube grid matching the geometry.in lattice and origin.")
        self.origin, cube_cell, self.shape, self.header_spacing = candidates[0]
        # Use the lattice rather than the six-decimal cube header for periodic translations.
        self.cell = self.lattice if self.periodic else cube_cell
        self.spacing = self.cell / np.array(self.shape)[:, None]
        self.voxel_volume = float(abs(np.linalg.det(self.spacing)))
        self.atoms = None
        self.used_files = set()

    def at_origin(self, key, origin):
        paths = [path for path in self.files.get(key, ())
                 if np.allclose(self._get_header(path)[0], origin, atol=_GRID_ATOL, rtol=0)]
        if len(paths) > 1:
            raise ValueError(f"Duplicate orbital cubes at the same origin: {paths[0]}, {paths[1]}")
        return paths[0] if paths else None

    def read_grid(self, path, *, reference_atoms: bool = True):
        grid, header = read_cube_grid_fast(path)
        expected_origin = self._get_header(path)[0]
        if (header.shape != self.shape
                or not np.allclose(header.origin_angstrom, expected_origin, atol=_GRID_ATOL, rtol=0)
                or not np.allclose(header.voxel_vectors_angstrom, self.header_spacing,
                                   atol=_GRID_ATOL, rtol=0)
                or (self.periodic and not np.allclose(
                    header.cell_angstrom, self.lattice, atol=_cell_atol(header.shape), rtol=0))):
            raise ValueError(f"Inconsistent orbital cube grid: {path}")
        atoms = header.atom_numbers, header.atom_positions_angstrom
        if self.geometry_atoms is not None:
            numbers, positions = self.geometry_atoms
            if not np.array_equal(numbers, atoms[0]):
                raise ValueError(f"Orbital cube atom species/order differ from geometry.in: {path}")
            displacement = atoms[1] - positions
            if self.periodic:
                fractional = displacement @ np.linalg.inv(self.cell)
                displacement -= np.rint(fractional) @ self.cell
            if np.any(np.linalg.norm(displacement, axis=1) > _ATOM_ATOL):
                raise ValueError(f"Orbital cube atom positions differ from geometry.in: {path}")
        elif reference_atoms:
            if self.atoms is None:
                self.atoms = atoms
            if (not np.array_equal(self.atoms[0], atoms[0])
                    or not np.allclose(self.atoms[1], atoms[1], atol=_GRID_ATOL, rtol=0)):
                raise ValueError(f"Inconsistent atom records in primitive cube: {path}")
        self.used_files.add(path)
        return grid

    def read_orbital(self, k: int, band: int, *, origin=None) -> tuple[np.ndarray, float]:
        """Return one orbital in Å⁻³/² and its discrete primitive norm."""
        base = origin is None
        origin = self.origin if base else origin
        real = self.at_origin((k, band, ""), origin)
        imag = self.at_origin((k, band, "_imag"), origin)
        if real is None or (self.periodic and imag is None):
            raise ValueError(f"Incomplete complex orbital at k-point {k}, band {band}, origin {origin}.")
        grid = self.read_grid(real, reference_atoms=base).astype(np.complex128)
        if imag is not None:
            grid.imag = self.read_grid(imag, reference_atoms=base)
        grid *= self.scale
        return grid, float(np.vdot(grid, grid).real * self.voxel_volume)
