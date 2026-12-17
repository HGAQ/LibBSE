"""Real-space conditional densities from scalar Bloch orbitals."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import warnings
from collections.abc import Sequence
from contextlib import ExitStack
from itertools import chain, product
from pathlib import Path
from typing import Optional

import numpy as np

from .._constants import ELEMENTS as _ELEMENTS, RYDBERG_TO_EV
from ..data import ExcitonState
from ..io.abacus import AbacusCubeProvider
from ..io.abacus_nao import NaoProvider
from ..io.abacus_binding import validate_route
from ..io.abacus_lr import AbacusLRMetadata, _native_states, read_abacus_lr_states
from ..io.cube_tools import (
    BOHR_TO_ANGSTROM,
    _crop_atoms,
    _crop_window,
    read_cube_grid_fast,
    read_cube_origin_fast,
    replicated_cube_atoms,
    write_bvk_cube,
)
from ..io.libbse import (
    _energy_qp_path,
    _occupied_band_count,
    _parse_energy_qp,
    _read_basis_header,
    _read_k_grid,
    _read_parameters,
    _regular_kpoint_indices,
    _relative_provenance,
    _validate_ks_eigenvectors,
)
from ..results import (
    _publish_files, ensure_outputs_do_not_overlap_inputs, sha256_file, write_result_bundle,
)
from ..run import RunMetadata, _read_aims_output


_ATOM_ATOL = 1e-4
_GRID_ATOL = 2e-6
_CUBE_NAME = re.compile(
    r"(?:^|_)eigenstate(?P<part>_imag|_density)?_(?P<band>\d+)"
    r"(?:_spin_(?P<spin>\d+))?(?:_k_point_(?P<k>\d+))?\.cube$"
)
_CUBE_SCALE = {"angstrom^-3/2": 1.0, "bohr^-3/2": BOHR_TO_ANGSTROM**-1.5}


def _integer_triplet(values, name: str) -> np.ndarray:
    values = np.asarray(values)
    if values.shape != (3,) or values.dtype.kind not in "iu" or np.any(values < 1):
        raise ValueError(f"{name} must contain three positive integers.")
    return values.astype(int)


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


def canonical_kpoints(kpoints, kmesh, *, atol: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Return exact modulo-one Γ-centered coordinates and integer FFT indices."""
    mesh = _integer_triplet(kmesh, "kmesh")
    indices = _regular_kpoint_indices(kpoints, mesh, atol=atol)
    return indices / mesh, indices


def _interpolation_stencil(origin, cell, k_frac, position, shape, periodic):
    fractional = (position - origin) @ np.linalg.inv(cell)
    if periodic:
        translation = np.floor(fractional)
        coordinate = (fractional - translation) * shape
    else:
        coordinate = fractional * shape
        if np.any(coordinate < -1e-10) or np.any(coordinate > shape - 1 + 1e-10):
            raise ValueError("Fixed position lies outside the molecular cube bounding box.")
        coordinate = np.clip(coordinate, 0, shape - 1)
    lower = np.floor(coordinate).astype(int)
    upper = lower + 1
    weight = coordinate - lower
    corners = np.array(list(product((0, 1), repeat=3)))
    indices = np.where(corners, upper, lower)
    factors = np.prod(np.where(corners, weight, 1 - weight), axis=1).astype(complex)
    if periodic:
        indices %= shape
        factors *= np.exp(2j * np.pi * ((fractional - indices / shape) @ k_frac))
    else:
        indices = np.minimum(indices, shape - 1)
    return tuple(indices.T), factors


def interpolate_bloch_orbital(grid, origin, cell, k_frac, position, *,
                              periodic: bool = True) -> complex:
    """Interpolate the cell-periodic orbital and restore its exact Bloch phase."""
    grid = np.asarray(grid, dtype=np.complex128)
    if grid.ndim != 3 or not grid.size:
        raise ValueError("Expected a nonempty three-dimensional orbital grid.")
    indices, factors = _interpolation_stencil(
        _position(origin, "Origin"), np.asarray(cell), _position(k_frac, "k-point"),
        _position(position, "Fixed position"), np.array(grid.shape), periodic,
    )
    return complex(grid[indices] @ factors)


def expand_bvk_amplitude(phi_k, fft_indices, kmesh, *,
                         fix_particle: str = "hole") -> tuple[np.ndarray, np.ndarray]:
    """Scatter primitive amplitudes and Fourier-transform centered cell translations."""
    mesh = _integer_triplet(kmesh, "kmesh")
    phi_k, indices = np.asarray(phi_k), np.asarray(fft_indices)
    nk = math.prod(mesh)
    if (phi_k.ndim != 4 or phi_k.shape[0] != nk or not phi_k.size
            or indices.shape != (nk, 3) or indices.dtype.kind not in "iu"
            or np.any(indices < 0) or np.any(indices >= mesh)
            or len(np.unique(indices, axis=0)) != nk):
        raise ValueError("FFT indices must cover the k mesh exactly once.")
    if fix_particle not in ("hole", "electron"):
        raise ValueError("Fix either the hole or the electron.")
    start = -(mesh // 2)
    if nk == 1:
        return phi_k[0].astype(np.complex128, copy=False), start
    grid = np.empty((*mesh, *phi_k.shape[1:]), dtype=np.complex128)
    grid[tuple(indices.T)] = phi_k
    axes = (0, 1, 2)
    if fix_particle == "hole":
        expanded = np.fft.ifftn(grid, axes=axes)
        expanded *= nk
    else:
        expanded = np.fft.fftn(grid, axes=axes)
    del grid
    expanded = np.roll(expanded, tuple(-start), axis=axes)
    return expanded.transpose(0, 3, 1, 4, 2, 5).reshape(tuple(mesh * phi_k.shape[1:])), start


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


def _minkowski_reduce_cell(cell):
    """Return a Minkowski-reduced row basis and its integer unimodular transform."""
    transform = np.eye(3, dtype=object)

    def basis():
        return transform.astype(float) @ cell

    # LLL size reduction gives a short starting basis even in a sheared slab.
    k = 1
    while k < 3:
        _, r = np.linalg.qr(basis().T)
        for j in range(k - 1, -1, -1):
            q = int(np.rint(r[j, k] / r[j, j]))
            if q:
                transform[k] -= q * transform[j]
                _, r = np.linalg.qr(basis().T)
        if r[k, k]**2 + r[k - 1, k]**2 >= 0.99 * r[k - 1, k - 1]**2:
            k += 1
        else:
            transform[[k - 1, k]] = transform[[k, k - 1]]
            k = max(1, k - 1)

    neighbors = np.array(list(product((-1, 0, 1), repeat=2)))
    while True:
        vectors = basis()
        order = np.argsort(np.einsum("ij,ij->i", vectors, vectors), kind="stable")
        vectors, transform = vectors[order], transform[order]
        lengths2 = np.einsum("ij,ij->i", vectors, vectors)
        # Gauss-reduce the first two vectors, then minimize the third in their plane's coset.
        q = int(np.rint((vectors[0] @ vectors[1]) / lengths2[0]))
        reduced = vectors[1] - q * vectors[0]
        if reduced @ reduced < (1 - 1e-14) * lengths2[1]:
            transform[1] -= q * transform[0]
            continue
        q_plane, r = np.linalg.qr(vectors[:2].T, mode="reduced")
        center = np.rint(np.linalg.solve(r, q_plane.T @ vectors[2])).astype(int)
        coefficients = center + neighbors
        candidates = vectors[2] - coefficients @ vectors[:2]
        squared = np.einsum("ij,ij->i", candidates, candidates)
        best = int(np.argmin(squared))
        if squared[best] >= (1 - 1e-14) * lengths2[2]:
            return vectors, transform.astype(np.int64)
        a, b = map(int, coefficients[best])
        transform[2] -= a * transform[0] + b * transform[1]


_MOMENT_BLOCK = 4096


class _DensityMoments:
    def __init__(self, shape, origin, cell, fixed, periodic, dv):
        self.shape, self.cell, self.dv = shape, cell, dv
        self.offset = origin - fixed
        self.periodic = periodic
        self.raw = self.square = self.mean = self.mean2 = 0.0
        self.centroid = np.zeros(3)
        if periodic:
            self.basis, _ = _minkowski_reduce_cell(cell)
            self.inverse = np.linalg.inv(self.basis)
            self.lengths2 = np.einsum("ij,ij->i", self.basis, self.basis)
            correlations = (self.basis @ self.basis.T) / np.sqrt(self.lengths2[:, None] * self.lengths2)
            self.orthogonal = np.max(np.abs(np.triu(correlations, k=1))) < 1e-12
            if not self.orthogonal:
                self.neighbors = np.array(list(product((-1, 0, 1), repeat=3))) @ self.basis

    def add(self, values, ids):
        voxel_fraction = np.array(np.unravel_index(ids, self.shape)).T / self.shape
        displacement = voxel_fraction @ self.cell + self.offset
        if self.periodic:
            fraction = displacement @ self.inverse
            f = fraction - np.rint(fraction)
            if self.orthogonal:
                squared = (f * f) @ self.lengths2
                tol = np.maximum(1e-12, 1e-12 * squared)
                tied = (1.0 - 2.0 * np.abs(f)) * self.lengths2 <= tol[:, None]
                displacement = np.where(tied, 0.0, f) @ self.basis
            else:
                images = (f @ self.basis)[:, None, :] + self.neighbors
                d2 = np.einsum("...i,...i->...", images, images)
                min_d2 = d2.min(axis=-1, keepdims=True)
                # Average only the displacement so boundary ties preserve inversion symmetry.
                tied = d2 <= min_d2 + np.maximum(1e-12, 1e-12 * min_d2)
                displacement = (images * tied[..., None]).sum(axis=-2) / tied.sum(axis=-1, keepdims=True)
                squared = min_d2[:, 0]
        else:
            squared = np.einsum("ij,ij->i", displacement, displacement)
        mass = values * self.dv
        self.raw += float(mass.sum())
        self.square += float(np.vdot(values, values) * self.dv)
        self.mean2 += float(mass @ squared)
        self.mean += float(mass @ np.sqrt(squared))
        self.centroid += mass @ displacement

    def descriptors(self, normalization):
        return {
            "rms_radius_angstrom": math.sqrt(self.mean2 / normalization),
            "mean_distance_angstrom": self.mean / normalization,
            "centroid_shift_angstrom": (self.centroid / normalization).tolist(),
            "inverse_participation_volume_angstrom3": normalization**2 / self.square,
        }


def conditional_descriptors(density, origin, cell, fixed_position, *,
                            periodic: bool = True) -> dict:
    """Compute moments and participation volume of a normalized Cartesian density."""
    density = np.asarray(density, dtype=float)
    origin = _position(origin, "Origin")
    fixed = _position(fixed_position, "Fixed position")
    cell = np.asarray(cell, dtype=float)
    if (density.ndim != 3 or not density.size or not np.isfinite(density).all()
            or np.any(density < 0) or cell.shape != (3, 3)
            or not np.isfinite(cell).all() or np.linalg.det(cell) == 0):
        raise ValueError("Descriptors require a finite density and an invertible cell.")
    dv = abs(np.linalg.det(cell)) / density.size
    if not math.isclose(float(density.sum()) * dv, 1.0, rel_tol=1e-11):
        raise ValueError("Descriptors require a normalized density.")
    moments = _DensityMoments(density.shape, origin, cell, fixed, periodic, dv)
    for start in range(0, density.size, _MOMENT_BLOCK):
        stop = min(density.size, start + _MOMENT_BLOCK)
        moments.add(density.flat[start:stop], np.arange(start, stop))
    return moments.descriptors(1.0)


def _phi_chunks(nk, shape):
    nx, ny, nz = shape
    ranges = np.array_split(np.arange(nx), min(nx, 8))
    return [np.empty((nk, len(indices), ny, nz), dtype=complex) for indices in ranges]


def _consume_chunks(chunks):
    if isinstance(chunks, list):
        for i in range(len(chunks)):
            chunk, chunks[i] = chunks[i], None
            yield chunk
            del chunk
    else:
        yield from chunks


def _bvk_slabs(chunks, indices, mesh, shape, fix_particle):
    """Yield one interleaved x plane per translation at each primitive x coordinate."""
    _, ny, nz = shape
    mx, my, mz = mesh
    grid = np.empty((*mesh, ny, nz), dtype=complex)
    planes = np.empty((mx, my * ny, mz * nz), dtype=complex)
    scatter = tuple(indices.T)
    rx_src, ry_src, rz_src = [(np.arange(m) - m // 2) % m for m in mesh]
    nk = math.prod(mesh)
    ix = 0
    for chunk in _consume_chunks(chunks):
        for i in range(chunk.shape[1]):
            grid[scatter] = chunk[:, i]
            if nk == 1:
                transformed = grid
            elif fix_particle == "hole":
                transformed = np.fft.ifftn(grid, axes=(0, 1, 2))
                transformed *= nk
            else:
                transformed = np.fft.fftn(grid, axes=(0, 1, 2))
            for rx, ry, rz in np.ndindex(*mesh):
                planes[rx, ry * ny:(ry + 1) * ny, rz * nz:(rz + 1) * nz] = (
                    transformed[rx_src[rx], ry_src[ry], rz_src[rz]]
                )
            del transformed
            yield ix, chunk.shape[1] if i == 0 else 0, planes
            ix += 1
        del chunk


class _CroppedDensity:
    """Keep a cell-aligned window while accumulating full-space observables."""

    def __init__(self, origin, cell, shape, mesh, crop, fixed, periodic, dv):
        start, self.origin = _crop_window(origin, cell, mesh, crop, fixed)
        self.cell = crop[:, None] * cell
        self.density = np.empty(tuple(crop * shape), dtype=float)
        self.nx = shape[0]
        full_shape = tuple(np.asarray(mesh) * shape)
        self.moments = _DensityMoments(full_shape, origin, np.asarray(mesh)[:, None] * cell,
                                       fixed, periodic, dv)
        self.x_cells = np.full(mesh[0], -1)
        self.x_cells[(start[0] + np.arange(crop[0])) % mesh[0]] = np.arange(crop[0])
        self.yz = np.ix_(*[(start[i] * shape[i] + np.arange(crop[i] * shape[i])) % full_shape[i]
                           for i in (1, 2)])

    def add(self, ix, planes):
        for rx, plane in enumerate(planes):
            target = self.x_cells[rx]
            if target >= 0:
                self.density[target * self.nx + ix] = plane[self.yz]
            flat = plane.ravel()
            offset = (rx * self.nx + ix) * len(flat)
            for start in range(0, len(flat), _MOMENT_BLOCK):
                stop = min(len(flat), start + _MOMENT_BLOCK)
                self.moments.add(flat[start:stop], offset + np.arange(start, stop))


def _accumulate_bvk(chunks, indices, mesh, shape, fix_particle, *,
                    density=None, amplitude=None, cropped=None):
    """Accumulate one state's squared amplitude with at most one output density."""
    rho_chunks = []
    planes_shape = (mesh[0], mesh[1] * shape[1], mesh[2] * shape[2])
    rho = np.empty(planes_shape, dtype=float)
    square = np.empty_like(rho)
    for ix, width, planes in _bvk_slabs(chunks, indices, mesh, shape, fix_particle):
        np.square(planes.real, out=rho)
        np.square(planes.imag, out=square)
        rho += square
        if amplitude is not None:
            amplitude[ix::shape[0]] = planes
        if cropped is not None:
            cropped.add(ix, rho)
        elif density is not None:
            density[ix::shape[0]] += rho
        else:
            if width:
                rho_chunks.append(np.empty((width, *planes_shape), dtype=float))
                chunk_start = ix
            rho_chunks[-1][ix - chunk_start] = rho
    if cropped is not None:
        return cropped.density
    if density is None:
        density = np.empty(tuple(np.asarray(mesh) * shape), dtype=float)
        ix = 0
        for c in range(len(rho_chunks)):
            chunk = rho_chunks[c]
            rho_chunks[c] = None
            for plane in chunk:
                density[ix::shape[0]] = plane
                ix += 1
            del plane, chunk
    return density


def _verified_provenance(exciton, source_root, provenance):
    metadata = exciton.run_metadata
    root = Path(source_root).expanduser().resolve() if source_root is not None else getattr(
        metadata, "directory", None
    )
    if isinstance(metadata, RunMetadata) and not provenance:
        provenance.update(_relative_provenance(metadata.source_files, metadata.directory))
    portable, inputs = {}, []
    for name, digest in provenance.items():
        original = Path(name)
        if root is None and not original.is_absolute():
            raise ValueError("Source SHA-256 verification requires --source-root.")
        if original.is_absolute():
            candidate = original
            if source_root is not None:
                # Old archives used absolute paths. A supplied root can suffix-map
                # those paths if the remapped file is present.
                candidate = root / original.name
                for count in range(len(original.parts) - 1, 0, -1):
                    alternative = root.joinpath(*original.parts[-count:])
                    if alternative.is_file():
                        candidate = alternative
                        break
        else:
            candidate = root / original
        if not candidate.is_file() or sha256_file(candidate) != digest:
            raise ValueError(f"Source SHA-256 verification failed for {name}. Check --source-root.")
        key = Path(os.path.relpath(candidate, root)).as_posix() if root is not None else name
        portable[key] = digest
        inputs.append(candidate)
    return portable, inputs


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


def _check_orbital_norm(norm, k, band, check):
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError(f"Invalid orbital norm at k-point {k}, band {band}: {norm}.")
    if check and not 0.5 <= norm <= 1.5:
        raise ValueError(f"Orbital norm {norm:.6g} at k-point {k}, band {band} is outside [0.5, 1.5]. "
                         "Check --cube-unit or use --no-check-orbital-norm for a coarse grid.")


def _orbital_norm_fields(store, norms, check):
    if isinstance(store, NaoProvider):
        return dict(orbital_norm_checked=True, fixed_evaluation="direct",
                    normalization_evidence="C†SC" if store.overlap_error is not None else "grid",
                    orbital_norm_min=float(min(norms)), orbital_norm_max=float(max(norms)))
    return dict(input_cube_unit=store.cube_unit, orbital_norm_checked=check,
                orbital_norm_min=float(min(norms)), orbital_norm_max=float(max(norms)))


def _cube_provenance(store):
    return _relative_provenance(sorted(getattr(store, "used_files", ())), getattr(store, "directory", None))


def _source_kind(metadata):
    if isinstance(metadata, AbacusLRMetadata):
        return "abacus-lr"
    if isinstance(metadata, RunMetadata):
        return "fhiaims"
    return "libbse" if metadata is not None else "in_memory"


def _check_conditional_states(exciton):
    states = (exciton,) if isinstance(exciton, ExcitonState) else exciton
    if (not isinstance(states, Sequence) or not states
            or any(not isinstance(state, ExcitonState) for state in states)):
        raise ValueError("Expected a nonempty sequence of ExcitonState objects or one ExcitonState.")
    if len({state.id for state in states}) != len(states):
        raise ValueError("Duplicate state indices in the conditional subspace.")

    def source(state):
        metadata = state.run_metadata
        return (_source_kind(metadata), getattr(metadata, "directory", None),
                getattr(metadata, "bse_channel", None))

    def base_provenance(state):
        return {name: digest for name, digest in state.provenance.items()
                if not Path(name).name.startswith("Excitation_Amplitude_")
                and Path(name).name != "bse_eigenvector.csc"}

    first = states[0]
    attributes = ("nk", "nv", "nc", "nk_grid", "k_points", "v_start", "c_start",
                  "bse_approximation", "amplitude_convention", "wavefunction_gauge")
    signature = tuple(getattr(first, name) for name in attributes)
    producer, common = source(first), base_provenance(first)
    provenance = dict(first.provenance)
    for state in states[1:]:
        if tuple(getattr(state, name) for name in attributes) != signature or source(state) != producer:
            raise ValueError("Conditional states must share band and k-point metadata, mode, gauge, and source channel.")
        if base_provenance(state) != common or any(
            name in provenance and provenance[name] != digest for name, digest in state.provenance.items()
        ):
            raise ValueError("Conditional states have inconsistent source provenance.")
        provenance.update(state.provenance)
    return states, provenance


def _degenerate_state_ids(exciton, tolerance):
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Degeneracy tolerance must be finite and nonnegative.")
    metadata = exciton.run_metadata
    energies = getattr(metadata, "energies_ry", None)
    if energies is not None:
        energies = energies * RYDBERG_TO_EV
    elif isinstance(metadata, RunMetadata):
        if exciton.id < len(metadata.excitation_energies_eV):
            energies = np.asarray(metadata.excitation_energies_eV)
    if energies is None:
        return None
    state_ids = getattr(metadata, "state_ids", None)
    if state_ids is not None:
        row = metadata.state_row(exciton.id)
        matches = np.flatnonzero(np.abs(energies - energies[row]) <= tolerance)
        return tuple(sorted(state_ids[i] for i in matches))
    if exciton.id >= len(energies):
        raise ValueError("Selected state is outside the excitation energy table.")
    return tuple(int(i) for i in np.flatnonzero(np.abs(energies - energies[exciton.id]) <= tolerance))


def resolve_degenerate_states(exciton, *, degeneracy_tol_ev=None):
    """Return the selected state and companions within the energy tolerance."""
    states = _degenerate_state_ids(exciton, 1e-4 if degeneracy_tol_ev is None else degeneracy_tol_ev)
    if states is not None:
        return states
    if degeneracy_tol_ev is not None:
        raise ValueError("An excitation energy table is required for an explicit degeneracy tolerance.")
    return (exciton.id,)


def _contract_primitive_chunks(x, y, store, kpoints, fixed, fix_particle, fixed_bands, free_bands,
                              fixed_values, read_orbital):
    chunks = _phi_chunks(len(kpoints), store.shape)
    acc = np.empty(store.shape, dtype=complex)
    primitive_shape = np.asarray(store.shape)
    parseval, average = 0.0, 0.0
    for k, k_frac in enumerate(kpoints):
        corners, factors = _interpolation_stencil(
            store.origin, store.cell, k_frac, fixed, primitive_shape, store.periodic
        )
        x_k, y_k = x[k], None if y is None else y[k]
        if fix_particle == "electron":
            x_k = x_k.T
            if y_k is not None:
                y_k = y_k.T
        left, right = np.empty(len(fixed_bands)), np.empty(len(free_bands))
        fixed_grids = []
        for i, band in enumerate(fixed_bands):
            grid, left[i] = read_orbital(k + 1, band)
            fixed_values[k, i] = grid[corners] @ factors
            if y_k is not None:
                fixed_grids.append(grid)
        values = fixed_values[k, :len(fixed_bands)]
        weights = (values.conj() if fix_particle == "hole" else values) @ x_k
        acc.fill(0)
        for i, band in enumerate(free_bands):
            grid, right[i] = read_orbital(k + 1, band)
            if y_k is not None:
                fixed_values[k, len(fixed_bands) + i] = grid[corners] @ factors
            if fix_particle == "electron":
                np.conjugate(grid, out=grid)
            acc += weights[i] * grid
        amplitude_weight = np.abs(x_k)**2
        if y_k is not None:
            cross = fixed_values[k, len(fixed_bands):]
            weights = y_k @ (cross.conj() if fix_particle == "hole" else cross)
            for weight, grid in zip(weights, fixed_grids):
                if fix_particle == "electron":
                    np.conjugate(grid, out=grid)
                acc += weight * grid
            amplitude_weight += np.abs(y_k)**2
        average += float(left @ amplitude_weight @ right)
        parseval += float(np.vdot(acc, acc).real)
        start = 0
        for chunk in chunks:
            stop = start + chunk.shape[1]
            chunk[k] = acc[start:stop]
            start = stop
    dv = store.voxel_volume
    return chunks, parseval * dv * len(kpoints), average * len(kpoints) / (dv * math.prod(store.shape))


def _nao_vectors(store, x, fixed, particle, fixed_bands, free_bands, fixed_values):
    """Reduce one TDA state to one moving AO vector per k."""
    for k in range(len(x)):
        fixed_values[k] = store.evaluate(fixed[None], k+1, fixed_bands)[0]
    c = store.coefficients[:, :, np.array(free_bands)-1]
    if particle == "hole":
        weights = np.einsum("kvc,kv->kc", x, fixed_values.conj())
    else:
        weights = np.einsum("kvc,kc->kv", x, fixed_values)
        c = c.conj()
    return np.einsum("kab,kb->ak", c, weights)


def _nao_chunks(store, vectors, particle, k_norms):
    nx, ny, nz = store.shape
    plane = np.empty((vectors.shape[1], 1, ny, nz), complex)
    yz = np.indices((ny, nz)).reshape(2, -1).T @ store.spacing[1:]
    for i in range(nx):
        points = store.origin+i*store.spacing[0]+yz
        for start in range(0, len(points), 1024):
            tile = slice(start, start+1024)
            plane.reshape(len(plane), -1)[:, tile] = store.contract(
                points[tile], vectors, store.structure.kpoints, conjugate=particle == "electron").T
        k_norms.append(float(np.vdot(plane, plane).real))
        yield plane


def compute_conditional_density(
    exciton: ExcitonState | Sequence[ExcitonState], orbitals, *, fix_particle: str = "hole",
    position=None, atom_index: Optional[int] = None, offset=None, geometry=None,
    periodic: Optional[bool] = None, cube_unit: str = "angstrom^-3/2", source_root=None,
    min_node_ratio: float = 1e-8, output_prefix=None, write_cube=False,
    cube_output_unit: str = "bohr^-3", crop_cells=None, crop_npz: bool = False,
    save_wavefunction: bool = False,
    legacy_npz_only: bool = False, force: bool = False, check_orbital_norm: bool = True,
    allow_unverified_gauge: bool = False, degeneracy_warning_tol_ev: float = 1e-4,
) -> dict:
    """Contract states, sum their raw intensities, and optionally publish a bundle."""
    if fix_particle not in ("hole", "electron"):
        raise ValueError("Fix either the hole or the electron.")
    if ((position is None) == (atom_index is None)
            or (position is not None and offset is not None)):
        raise ValueError("Supply either a Cartesian position or a one-based atom with optional offset.")
    if not np.isfinite(min_node_ratio) or min_node_ratio < 0:
        raise ValueError("min_node_ratio must be finite and nonnegative.")
    if (write_cube or legacy_npz_only) and output_prefix is None:
        raise ValueError("An output prefix is required for cube or legacy NPZ output.")
    if crop_cells is not None and not (write_cube or crop_npz):
        raise ValueError("--crop-cells requires --write-cube or --crop-only.")
    if crop_npz and (crop_cells is None or save_wavefunction):
        raise ValueError("--crop-only requires --crop-cells and excludes --save-wavefunction.")
    if cube_output_unit not in ("bohr^-3", "angstrom^-3"):
        raise ValueError("Unknown cube output density unit.")
    states, source_provenance = _check_conditional_states(exciton)
    # shortcut: multi-state crop requires full-space cross-state intensity sums for IPV;
    # add a slab-streaming implementation if multi-state grids exceed RAM.
    if crop_npz and len(states) > 1:
        raise ValueError("--crop-only supports a single exciton state.")
    exciton = states[0]
    crop = None if crop_cells is None else _integer_triplet(crop_cells, "Crop cells")
    if crop is not None and np.any(crop > exciton.nk_grid):
        raise ValueError("Crop cell counts cannot exceed the BvK k mesh.")
    shape = (exciton.nk, exciton.nv, exciton.nc)
    mode = exciton.bse_approximation
    if isinstance(exciton.run_metadata, AbacusLRMetadata):
        if mode != "tda" or not isinstance(orbitals, (AbacusCubeProvider, NaoProvider)):
            raise ValueError("ABACUS LR fields require TDA and an ABACUS orbital provider.")
    xs, ys = [], []
    for state in states:
        x = np.asarray(state.canonical_x_coefficients())
        y = state.canonical_y_coefficients()
        if (x.shape != shape or not np.isfinite(x).all() or mode not in ("tda", "full")
                or ((y is None) != (mode == "tda"))
                or (y is not None and (y.shape != shape or not np.isfinite(y).all()))):
            raise ValueError("Invalid canonical X/Y amplitudes for the selected BSE approximation.")
        xs.append(x)
        if y is not None:
            ys.append(y)
    gauge = exciton.wavefunction_gauge
    if gauge == "first_k":
        raise ValueError("Conditional density requires the native orbital gauge. Use wavefunction_gauge native.")
    if gauge != "native" and not (gauge == "unknown" and allow_unverified_gauge):
        raise ValueError("Unverified orbital gauge. Use --allow-unverified-gauge to accept an unknown gauge.")
    if min(exciton.v_start, exciton.c_start) < 1 or exciton.v_start + exciton.nv > exciton.c_start:
        raise ValueError("Conditional density requires disjoint one-based band windows.")
    provenance, input_paths = _verified_provenance(exciton, source_root, source_provenance)
    metadata = exciton.run_metadata
    kmesh = exciton.nk_grid
    producer_points = np.array([exciton.get_k_coords(k) for k in range(exciton.nk)])
    kpoints, indices = canonical_kpoints(producer_points, kmesh)
    # Integer shifts are invisible to the BvK transform but change the cell-periodic orbital.
    native_kpoints = kpoints + np.rint(producer_points - kpoints)
    if isinstance(orbitals, (AbacusCubeProvider, NaoProvider)):
        store = orbitals
        binding = validate_route(store, exciton, producer_points, input_paths)
        input_paths.extend(store.used_files)
    elif isinstance(orbitals, OrbitalCubeStore):
        store = orbitals
    else:
        geometry = geometry or _geometry_for(
            orbitals, getattr(metadata, "directory", None), source_root, input_paths,
            data_directory=getattr(metadata, "data_directory", None),
        )
        store = OrbitalCubeStore(
            orbitals, geometry=geometry, periodic=periodic, cube_unit=cube_unit,
            nspin=getattr(metadata, "n_spin", 1),
        )
    if not store.periodic and exciton.nk != 1:
        raise ValueError("Molecular conditional density requires a Gamma-only state.")
    vb = range(exciton.v_start, exciton.v_start + exciton.nv)
    cb = range(exciton.c_start, exciton.c_start + exciton.nc)
    store.select_grid([(k, band) for k in range(1, exciton.nk + 1) for band in (*vb, *cb)])
    if store.geometry_atoms is not None:
        numbers, positions = store.geometry_atoms
    else:
        # The cube is read in the streaming pass below, including its atom records.
        first_grid, first_norm = store.read_orbital(1, vb[0])
        numbers, positions = store.atoms
    if position is None:
        if (isinstance(atom_index, bool) or not isinstance(atom_index, (int, np.integer))
                or not 1 <= atom_index <= len(numbers)):
            raise ValueError("Atom index is outside the one-based atom range.")
        position = positions[atom_index - 1] + (0 if offset is None else _position(offset, "Offset"))
    fixed = _position(position, "Fixed position")
    fixed_bands, free_bands = (vb, cb) if fix_particle == "hole" else (cb, vb)
    fixed_values = np.empty((exciton.nk, len(fixed_bands) + (len(free_bands) if ys else 0)),
                            dtype=np.complex128)
    norms = []

    def read_orbital(k, band):
        if store.geometry_atoms is None and (k, band) == (1, vb[0]):
            # The electron-fixed contraction conjugates this valence grid in place.
            grid = first_grid.copy() if fix_particle == "electron" else first_grid
            norm = first_norm
        else:
            grid, norm = store.read_orbital(k, band)
        _check_orbital_norm(norm, k, band, check_orbital_norm)
        if state_index == 0:
            norms.append(norm)
        return grid, norm

    start = -(np.asarray(kmesh) // 2)
    origin = store.origin + start @ store.cell
    cell = np.asarray(kmesh)[:, None] * store.cell
    dv = store.voxel_volume
    full_shape = tuple(np.asarray(kmesh) * store.shape)
    nao = isinstance(store, NaoProvider)
    if nao:
        output_size = math.prod(map(int, crop*store.shape if crop_npz else full_shape))
        if (output_size*(8+16*len(states)*save_wavefunction) > 64 << 20
                or math.prod(map(int, full_shape[1:]))*kmesh[0]*16 > 16 << 20):
            raise ValueError("NAO memory budget exceeded. Request --crop-only --crop-cells 1 1 1 or a smaller grid.")
        if not check_orbital_norm and store.overlap_error is None:
            raise ValueError("NAO fields require overlaps or streamed norm checks.")
        band_norms = store.orbital_norms([*vb, *cb])
        for k, row in enumerate(band_norms, 1):
            for b, norm in zip((*vb, *cb), row):
                _check_orbital_norm(norm, k, b, True)
                norms.append(norm)
    # shortcut: single-pass cube I/O retains primitive chunks (2x full density, about
    # 2.3x peak in the benchmark); reducing that peak requires rereading cubes or binary slabs.
    cropped = (_CroppedDensity(origin, store.cell, store.shape, kmesh, crop, fixed, store.periodic, dv)
               if crop_npz else None)
    amplitudes = np.empty((len(states), *full_shape), dtype=complex) if save_wavefunction else None
    density = np.zeros(full_shape, dtype=float) if save_wavefunction else None
    parseval_integral, average = 0.0, 0.0
    for state_index, x in enumerate(xs):
        y = ys[state_index] if ys else None
        if nao:
            vectors = _nao_vectors(store, x, fixed, fix_particle, fixed_bands, free_bands, fixed_values)
            k_norms = []
            chunks = _nao_chunks(store, vectors, fix_particle, k_norms)
            state_average = float(np.einsum("kv,kvc,kc->", band_norms[:, :len(vb)], abs(x)**2,
                                            band_norms[:, len(vb):])) * exciton.nk / (dv*math.prod(store.shape))
            if density is None and cropped is None:
                density = np.zeros(full_shape)
        else:
            chunks, state_parseval, state_average = _contract_primitive_chunks(
                x, y, store, native_kpoints, fixed, fix_particle, fixed_bands, free_bands,
                fixed_values, read_orbital,
            )
        density = _accumulate_bvk(
            chunks, indices, kmesh, store.shape, fix_particle, density=density, cropped=cropped,
            amplitude=None if amplitudes is None else amplitudes[state_index],
        )
        if nao:
            state_parseval = math.fsum(k_norms)*dv*exciton.nk
        parseval_integral += state_parseval
        average += state_average
    raw = cropped.moments.raw if cropped is not None else float(density.sum() * dv)
    eta = raw / average if average > 0 else np.nan
    if not np.isfinite(raw) or raw <= 0 or not np.isfinite(eta) or eta < min_node_ratio:
        raise ValueError("Fixed position has negligible orbital weight. Try --offset dx dy dz "
                         "with --atom, or move --position away from the node.")
    error = abs(raw - parseval_integral) / raw
    if not np.isfinite(error) or error >= 1e-11:
        raise ValueError(f"Discrete Parseval check failed (relative error {error:.3g}).")
    density /= raw
    if store.periodic:
        numbers, positions = replicated_cube_atoms(origin, store.cell, kmesh, numbers, positions)
    if cropped is not None:
        origin, cell = cropped.origin, cropped.cell
        if store.periodic:
            numbers, positions = _crop_atoms(origin, store.cell, kmesh, crop, numbers, positions)
    arrays = dict(
        density=density, origin_angstrom=origin, cell_angstrom=cell, fixed_position_angstrom=fixed,
        fixed_orbital_values=fixed_values, kpoints=kpoints,
        atom_positions_angstrom=positions, atom_numbers=numbers, states=np.array([s.id for s in states]),
    )
    if amplitudes is not None:
        if len(states) == 1:
            arrays["amplitude"] = amplitudes[0]
        else:
            arrays["amplitudes"] = amplitudes
    document = dict(
        schema_version=1,
        kind=("periodic_bse_conditional_density" if store.periodic
              else "molecular_bse_conditional_density"),
        states=[state.id for state in states], fix_particle=fix_particle, bse_approximation=mode,
        amplitude_convention=exciton.amplitude_convention,
        source_kind=_source_kind(metadata), wavefunction_gauge=gauge,
        observable=("conditional_probability_density" if mode == "tda"
                    else "conditional_transition_density_intensity"),
        amplitude_normalization="unnormalized_raw", amplitude_unit="angstrom^-3",
        origin_convention="first_voxel_angstrom",
        gauge_verification_status=("declared_native_unverified_ks_binding" if gauge == "native"
                                   else "unverified_override"),
        npz_density_unit="angstrom^-3", raw_integral_angstrom_inv3=raw,
        parseval_integral_angstrom_inv3=parseval_integral,
        cell_average_integral_angstrom_inv3=average, node_relative_weight=eta,
        normalized_integral=1.0 if cropped is not None else float(density.sum() * dv),
        parseval_relative_error=error,
        descriptors=(cropped.moments.descriptors(raw) if cropped is not None
                     else conditional_descriptors(density, origin, cell, fixed, periodic=store.periodic)),
        provenance=provenance, orbital_cube_provenance=_cube_provenance(store),
        **_orbital_norm_fields(store, norms, check_orbital_norm),
    )
    if nao or isinstance(store, AbacusCubeProvider):
        document.update(orbital_format="abacus-nao" if nao else "abacus", abacus_binding=binding)
        if nao:
            document["orbital_provenance"] = document.pop("orbital_cube_provenance")
            if binding["solver_frame"]:
                document["gauge_verification_status"] = "matched_solver_coefficients"
        if isinstance(metadata, AbacusLRMetadata):
            document["run"] = metadata.to_run_summary()
    if crop is not None:
        document["effective_crop_cells"] = crop.tolist()
    if cropped is not None:
        document.update(npz_cropped=True, descriptors_scope="full_bvk",
                        cropped_density_integral=float(density.sum() * dv))
    if len(states) == 1:
        document["state"] = exciton.id
        # The default warning is optional when the producer supplies no excitation energies.
        companions = _degenerate_state_ids(exciton, degeneracy_warning_tol_ev) or ()
        companions = [state_id for state_id in companions if state_id != exciton.id]
        if companions:
            document.update(near_degenerate_states=companions, degeneracy_warning=True)
            warnings.warn(f"State {exciton.id} has near-degenerate companions {companions}. "
                          "Use --states to aggregate their conditional intensities.",
                          RuntimeWarning, stacklevel=2)
    result = {"arrays": arrays, "document": document}
    if output_prefix is not None:
        inputs = {*input_paths, *(path for state in states for path in state.input_paths)}
        result.update(_write_outputs(
            output_prefix, arrays, document, write_cube, cube_output_unit,
            None if crop_npz else crop, kmesh, store, inputs, legacy_npz_only, force,
        ))
    return result


def _triplet_text(values):
    return " ".join(f"{value:.12g}" for value in values)


def prepare_conditional_cube_inputs(
    geometry, kmesh, nv: int, nc: int, v_start: int, c_start: int, *,
    grid=(24, 24, 24), origin=None, output="cube_cond_snippet.in",
    charge: float = 0, validation_cubes: bool = True,
) -> Path:
    """Write FHI-aims scalar cube requests. Origin denotes the first voxel in Å."""
    shape, mesh = _integer_triplet(grid, "grid"), _integer_triplet(kmesh, "kmesh")
    if (any(not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1
            for n in (nv, nc, v_start, c_start)) or v_start + nv != c_start):
        raise ValueError("Supply contiguous positive one-based valence and conduction windows.")
    lattice, numbers, atoms = _read_geometry(geometry)
    if not len(numbers):
        raise ValueError("geometry.in must contain at least one atom.")
    if not np.isfinite(charge) or not math.isclose(
        float(numbers.sum()) - charge, 2 * (c_start - 1), abs_tol=1e-8
    ):
        raise ValueError("The closed-shell band edge disagrees with the electron count. Check --charge.")
    _check_scalar_directory(Path(geometry).resolve().parent)
    lines = ["# ExciView conditional scalar orbital cube requests"]
    periodic = lattice is not None
    if periodic:
        spacing = lattice / shape[:, None]
        first = np.zeros(3) if origin is None else _position(origin, "Origin")
        if max(mesh) <= 2:
            lines.extend([
                "# Required on this small mesh for complex Bloch orbital export.",
                "force_complex_eigenvectors .true.",
            ])
    else:
        if np.any(mesh != 1) or np.any(shape < 2):
            raise ValueError("Molecular cube inputs require a Gamma mesh and at least two points per axis.")
        first = atoms.min(axis=0) - 3 if origin is None else _position(origin, "Origin")
        span = atoms.max(axis=0) + 3 - first
        if np.any(span <= 0):
            raise ValueError("The molecular cube origin must precede the upper box corner.")
        spacing = np.diag(span / (shape - 1))
    # FHI-aims defines the center offset per Cartesian component.
    center = first + (shape - 1) * spacing.sum(axis=0) / 2
    nk = math.prod(mesh)
    parts = ("", "_imag") if periodic else ("",)
    axes = (np.flatnonzero(mesh > 1).tolist() or [0]) if periodic else []
    total_cubes = nk * (nv + nc) * len(parts)
    if validation_cubes:
        total_cubes += len(axes) * (1 + len(parts)) if periodic else 1
    width = max(4, len(str(total_cubes)))
    cube_index = 0

    def request(part, band, k, center):
        nonlocal cube_index
        cube_index += 1
        tail = f"_k_point_{k:04d}" if periodic else ""
        filename = f"cube_{cube_index:0{width}d}_eigenstate{part}_{band:05d}_spin_1{tail}.cube"
        lines.extend([f"output cube eigenstate{part} {band}",
                      f"  cube origin {_triplet_text(center)}",
                      f"  cube filename {filename}"])
        if periodic:
            lines.append(f"  cube kpoint {k}")
        for steps, vector in zip(shape, spacing):
            lines.append(f"  cube edge {steps} {_triplet_text(vector)}")

    for k in range(1, nk + 1):
        for band in range(v_start, c_start + nc):
            for part in parts:
                request(part, band, k, center)
    if validation_cubes:
        if periodic:
            for axis in axes:
                k = 1 + (math.prod(mesh[axis + 1:]) if mesh[axis] > 1 else 0)
                request("_density", v_start, k, center)
                for part in parts:
                    request(part, v_start, k, center + lattice[axis])
        else:
            request("_density", v_start, 1, center)
    output = Path(output).expanduser()
    geometry_dir = Path(geometry).expanduser().resolve().parent
    ensure_outputs_do_not_overlap_inputs(
        [output], [geometry, geometry_dir / "control.in", geometry_dir / "aims.out"],
    )
    output.write_text("\n".join(lines) + "\n")
    return output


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


def _load_legacy_state(source, state: int, *, orbitals=None, spin=None, bse_mode=None,
                       v_start: Optional[int] = None,
                       c_start: Optional[int] = None) -> ExcitonState:
    """Load a native FHI-aims run, LibBSE run, or portable LibBSE NPZ."""
    source = Path(source).expanduser().resolve()
    if source.is_file():
        if source.suffix != ".npz":
            raise ValueError("The conditional source must be a run directory or LibBSE NPZ.")
        exciton = ExcitonState.from_npz(source, state)
    elif (source / "libbse.in").is_file():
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
    if producer == "abacus-lr" or is_abacus_lr_source(root):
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
    result = tuple(_load_legacy_state(root, index, **options) for index in states)
    if producer not in ("auto", _source_kind(result[0].run_metadata)):
        raise ValueError("Requested producer does not match the source.")
    return result


def validate_conditional_producer(run_or_orbital_dir, *, orbitals_dir=None,
                                  producer: str = "auto", json_output=None,
                                  cube_unit: str = "angstrom^-3/2",
                                  check_orbital_norm: bool = True, force: bool = False) -> dict:
    """Verify producer metadata, scalar-orbital density and translated Bloch phases."""
    root = Path(run_or_orbital_dir).expanduser().resolve()
    libinput = root / "libbse.in"
    data = root
    if libinput.is_file():
        params = _read_parameters(libinput)
        if "input_dir" not in params:
            raise ValueError("libbse.in does not specify input_dir.")
        data = root / params["input_dir"]
    if not (data / "bz_sampling_out").is_file() and producer != "fhiaims":
        candidates = (Path(orbitals_dir).expanduser().resolve(),) if orbitals_dir is not None else (
            root / "aims", root / "orbitals",
        )
        matches = [path for path in candidates if (path / "bz_sampling_out").is_file()]
        if len(matches) == 1:
            data = matches[0]
    if producer == "auto":
        if libinput.is_file():
            producer = "libbse"
        elif (root / "bse_eigenvector.csc").is_file():
            producer = "fhiaims"
        elif (data / "bz_sampling_out").is_file():
            producer = "libbse"
        else:
            raise ValueError("Cannot detect a LibBSE/LibRPA or native FHI-aims producer.")
    orbitals = _orbital_directory(root, orbitals_dir, data)
    geometry = _geometry_for(orbitals, root, data)
    store = OrbitalCubeStore(orbitals, geometry=geometry, cube_unit=cube_unit)
    if producer == "libbse":
        bz, bands = data / "bz_sampling_out", data / "band_out"
        mesh, points = _read_k_grid(bz)
        c_start, last_band, nbasis = _band_out_index(bands, len(points))
        sources = [bz, bands]
        basis_file = data / "basis_out"
        if basis_file.is_file():
            sources.append(basis_file)
        sources.extend(_validate_ks_eigenvectors(data, len(points), last_band, nbasis))
        if libinput.is_file():
            sources.append(libinput)
            nv, nc = (int(params[name]) for name in ("nocc", "nvirt"))
            v_start = c_start - nv
            if min(nv, nc, v_start) < 1 or c_start + nc - 1 > last_band:
                raise ValueError("LibBSE active band window is outside band_out coverage.")
            qp = _energy_qp_path(root, data, params)
            if qp is not None:
                _parse_energy_qp(qp, k_points=points, v_start=v_start, c_start=c_start, nc=nc)
                sources.append(qp)
            required = [(k, band) for k in range(1, len(points) + 1)
                        for band in range(v_start, c_start + nc)]
        else:
            required = sorted((k, band) for k, band, part in store.files if part == "")
    elif producer == "fhiaims":
        metadata = RunMetadata.from_directory(root, allow_kpoint_reordering=True)
        mesh, points = metadata.k_grid, metadata.k_points
        last_band = metadata.conduction_bands[-1]
        required = [(k, band) for k in range(1, metadata.nk + 1)
                    for band in (*metadata.valence_bands, *metadata.conduction_bands)]
        sources = [metadata.eigenvector_file, *(root / name for name in
                   ("control.in", "geometry.in", "aims.out"))]
    else:
        raise ValueError("Producer must be auto, libbse, or fhiaims.")
    if geometry is not None:
        sources.append(geometry)
    exact, _ = canonical_kpoints(points, mesh)
    if (not required or any(not 1 <= k <= len(exact) or not 1 <= band <= last_band
                            for k, band in required)):
        raise ValueError("Orbital cube indices disagree with producer metadata.")
    store.select_grid(required)
    density_errors, phase_errors, norms = [], [], []
    density_references = 0
    nontrivial_phase = False

    def relative_error(actual, expected):
        scale = float(np.max(np.abs(expected)))
        if scale <= 0:
            raise ValueError("Validation requires a nonzero orbital.")
        return float(np.max(np.abs(actual - expected)) / scale)

    for k, band in required:
        density = store.at_origin((k, band, "_density"), store.origin)
        origins = [origin for path in store.files[k, band, ""]
                   if not np.allclose(origin := store._get_header(path)[0], store.origin, atol=_GRID_ATOL, rtol=0)]
        imag_origins = [origin for path in store.files.get((k, band, "_imag"), ())
                        if not np.allclose(origin := store._get_header(path)[0], store.origin, atol=_GRID_ATOL, rtol=0)]
        if any(store.at_origin((k, band, ""), origin) is None for origin in imag_origins):
            raise ValueError(f"Translated imaginary cube has no real partner at k-point {k}, band {band}.")
        orbital, norm = store.read_orbital(k, band)
        _check_orbital_norm(norm, k, band, check_orbital_norm)
        norms.append(norm)
        expected = np.abs(orbital)**2
        if density is not None:
            density_references += 1
            density_errors.append(relative_error(store.read_grid(density) * store.scale**2, expected))
        for origin in origins:
            fractional = (origin - store.origin) @ np.linalg.inv(store.cell)
            translation = np.rint(fractional)
            if not store.periodic or np.all(translation == 0) or not np.allclose(
                origin - store.origin, translation @ store.cell, atol=_cell_atol(store.shape), rtol=0
            ):
                raise ValueError("Validation cube origin is not a lattice translation of the primitive cube.")
            phase = np.exp(2j * np.pi * (exact[k - 1] @ translation))
            nontrivial_phase |= abs(phase - 1) > 1e-8
            shifted, _ = store.read_orbital(k, band, origin=origin)
            phase_errors.append(relative_error(shifted, orbital * phase))
            density_errors.append(relative_error(np.abs(shifted)**2, expected))
    if density_references == 0:
        raise ValueError("Validation requires a primitive eigenstate_density reference cube.")
    if store.periodic and (not phase_errors or (len(exact) > 1 and not nontrivial_phase)):
        raise ValueError("Validation requires translated cubes probing a nontrivial Bloch phase for off-Gamma meshes.")
    density_error, phase_error = max(density_errors), max(phase_errors, default=0.0)
    if not (density_error < 3e-5 and phase_error < 3e-5):
        raise ValueError(f"Producer validation failed: density error {density_error:.3g}, "
                         f"Bloch phase error {phase_error:.3g} (required < 3e-5).")
    report = dict(
        producer=producer, kmesh=list(mesh), orbitals=len(required),
        density_checks=len(density_errors), phase_checks=len(phase_errors),
        max_density_relative_error=density_error, max_phase_relative_error=phase_error,
        cube_consistency=dict(primitive_density_checks=density_references,
                              translated_phase_checks=len(phase_errors)),
        producer_binding=dict(same_scf_phase_proven=False),
        trim_mesh_phase_sign_ambiguous=bool(np.allclose(2 * exact, np.rint(2 * exact),
                                                      atol=1e-12, rtol=0)),
        provenance=_relative_provenance(sources, root),
        orbital_cube_provenance=_cube_provenance(store),
        **_orbital_norm_fields(store, norms, check_orbital_norm),
    )
    if json_output is not None:
        output = Path(json_output).expanduser().absolute()
        inputs = {*sources, *chain.from_iterable(store.files.values())}
        for directory in {store.directory, store.geometry.parent}:
            inputs.update(path for name in ("control.in", "aims.out")
                          if (path := directory / name).is_file())
        ensure_outputs_do_not_overlap_inputs([output], inputs)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as directory:
            staged = Path(directory) / "validation.json"
            staged.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
            _publish_files([(staged, output)], force=force)
    return report


def _write_outputs(prefix, arrays, document, cube, unit, crop, mesh, store, input_paths, legacy, force):
    prefix = Path(prefix).expanduser().absolute()
    npz = prefix.with_suffix(".npz")
    json_path = prefix.with_suffix(".json")
    cube_path = (prefix.with_suffix(".cube") if cube is True else
                 Path(cube).expanduser().absolute() if cube else None)
    outputs = [npz] if legacy else [npz, json_path]
    if cube_path is not None:
        outputs.append(cube_path)
    inputs = {*input_paths, *chain.from_iterable(getattr(store, "files", {}).values()), store.geometry}
    if len({p.resolve() for p in outputs}) != len(outputs):
        raise ValueError("Each conditional output must have a distinct path.")
    ensure_outputs_do_not_overlap_inputs(outputs, inputs)
    if not force and any(path.exists() or path.is_symlink() for path in outputs):
        raise ValueError(f"Conditional output already exists for prefix: {prefix}")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        staged = []
        if cube_path is not None:
            document["cube_density_unit"] = unit
            cube_path.parent.mkdir(parents=True, exist_ok=True)
            cube_directory = stack.enter_context(tempfile.TemporaryDirectory(dir=cube_path.parent))
            cube_tmp = Path(cube_directory) / "conditional.cube"
            write_bvk_cube(
                cube_tmp, arrays["density"], arrays["origin_angstrom"], store.spacing,
                arrays["atom_numbers"], arrays["atom_positions_angstrom"],
                cube_output_unit=unit, crop_cells=crop, kmesh=mesh, periodic=store.periodic,
                fixed_position=arrays["fixed_position_angstrom"],
            )
            staged.append((cube_tmp, cube_path))
        if legacy:
            npz_directory = stack.enter_context(tempfile.TemporaryDirectory(dir=prefix.parent))
            npz_tmp = Path(npz_directory) / "conditional.npz"
            np.savez_compressed(npz_tmp, **arrays)
            _publish_files([*staged, (npz_tmp, npz)], force=force)
            result = {"npz": npz}
        else:
            result = write_result_bundle(prefix, document, arrays, force=force, staged_files=staged)
        if cube_path is not None:
            result["cube"] = cube_path
        return result
