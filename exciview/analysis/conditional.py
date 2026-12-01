"""Coherent real-space conditional probability from scalar Bloch orbital cubes."""

import json
import math
import os
import re
import tempfile
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from typing import Optional

import numpy as np

from ..data import ExcitonState
from ..io.cube_tools import (
    BOHR_TO_ANGSTROM,
    read_cube_grid_fast,
    read_cube_origin_fast,
    replicated_cube_atoms,
    write_bvk_cube,
)
from ..io.libbse import _read_k_grid, _read_parameters, _relative_provenance
from ..results import _publish_files, sha256_file, write_result_bundle
from ..run import RunMetadata, _read_aims_output


_CELL_ATOL = 1e-4
_GRID_ATOL = 2e-6
_CUBE_NAME = re.compile(
    r"(?:^|_)eigenstate(?P<part>_imag|_density)?_(?P<band>\d+)"
    r"(?:_spin_(?P<spin>\d+))?(?:_k_point_(?P<k>\d+))?\.cube$"
)
_CUBE_SCALE = {"angstrom^-3/2": 1.0, "bohr^-3/2": BOHR_TO_ANGSTROM**-1.5}
_ELEMENTS = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl "
    "Mc Lv Ts Og"
).split()


def _integer_triplet(values, name: str) -> np.ndarray:
    values = np.asarray(values)
    if values.shape != (3,) or values.dtype.kind not in "iu" or np.any(values < 1):
        raise ValueError(f"{name} must contain three positive integers.")
    return values.astype(int)


def _position(values, name: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain three finite Cartesian coordinates.")
    return values


def canonical_kpoints(kpoints, kmesh, *, atol: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Return exact modulo-one Γ-centered coordinates and integer FFT indices."""
    mesh = _integer_triplet(kmesh, "kmesh")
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
        factors *= np.exp(2j * np.pi * ((translation + indices // shape) @ k_frac))
        indices %= shape
    else:
        indices = np.minimum(indices, shape - 1)
    return tuple(indices.T), factors


def interpolate_bloch_orbital(grid, origin, cell, k_frac, position, *,
                              periodic: bool = True) -> complex:
    """Interpolate a scalar orbital, including the phase at wrapped voxel corners."""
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
            if len(fields) != 5 or fields[4] not in _ELEMENTS[1:]:
                raise ValueError(f"Invalid atom in {path}: {line}")
            atoms.append((fields[0], _position(fields[1:4], "Atom"), _ELEMENTS.index(fields[4])))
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
                    and words[1:] != [".false."]):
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
            self.headers[path] = read_cube_origin_fast(path)
        self.lattice = lattice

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
            origin, cell, shape, spacing, _ = self.headers[path]
            if self.periodic and not np.allclose(cell, self.lattice, atol=_CELL_ATOL, rtol=0):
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

    def at_origin(self, key, origin):
        paths = [path for path in self.files.get(key, ())
                 if np.allclose(self.headers[path][0], origin, atol=_GRID_ATOL, rtol=0)]
        if len(paths) > 1:
            raise ValueError(f"Duplicate orbital cubes at the same origin: {paths[0]}, {paths[1]}")
        return paths[0] if paths else None

    def read_grid(self, path, *, reference_atoms: bool = True):
        grid, header = read_cube_grid_fast(path)
        expected_origin = self.headers[path][0]
        if (header.shape != self.shape
                or not np.allclose(header.origin_angstrom, expected_origin, atol=_GRID_ATOL, rtol=0)
                or not np.allclose(header.voxel_vectors_angstrom, self.header_spacing,
                                   atol=_GRID_ATOL, rtol=0)
                or (self.periodic and not np.allclose(
                    header.cell_angstrom, self.lattice, atol=_CELL_ATOL, rtol=0))):
            raise ValueError(f"Inconsistent orbital cube grid: {path}")
        if reference_atoms:
            atoms = header.atom_numbers, header.atom_positions_angstrom
            if self.atoms is None:
                self.atoms = atoms
            if (not np.array_equal(self.atoms[0], atoms[0])
                    or not np.allclose(self.atoms[1], atoms[1], atol=_GRID_ATOL, rtol=0)):
                raise ValueError(f"Inconsistent atom records in primitive cube: {path}")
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
    shape = np.array(density.shape)
    dv = abs(np.linalg.det(cell)) / density.size
    total = float(density.sum())
    if not math.isclose(total * dv, 1.0, rel_tol=1e-11):
        raise ValueError("Descriptors require a normalized density.")
    inverse = np.linalg.inv(cell)
    offset = (origin - fixed) @ inverse
    neighbors = np.array(list(product((-1, 0, 1), repeat=3))) @ cell
    mean2, mean, centroid = 0.0, 0.0, np.zeros(3)
    # Restrict the MIC workspace even when the supercell has millions of voxels.
    for start in range(0, density.size, 16384):
        ids = np.arange(start, min(density.size, start + 16384))
        fraction = np.array(np.unravel_index(ids, density.shape)).T / shape + offset
        if periodic:
            fraction -= np.rint(fraction)
        displacement = fraction @ cell
        if periodic:
            displacements = displacement[:, None, :] + neighbors
            d2 = np.einsum("...i,...i->...", displacements, displacements)
            min_d2 = d2.min(axis=-1, keepdims=True)
            # Average only the displacement so boundary ties preserve inversion symmetry.
            tied = d2 <= min_d2 + np.maximum(1e-12, 1e-12 * min_d2)
            displacement = (displacements * tied[..., None]).sum(axis=-2) / tied.sum(axis=-1, keepdims=True)
            squared = min_d2[:, 0]
        else:
            squared = np.einsum("ij,ij->i", displacement, displacement)
        mass = density.flat[ids] * dv
        mean2 += float(mass @ squared)
        mean += float(mass @ np.sqrt(squared))
        centroid += mass @ displacement
    return {
        "rms_radius_angstrom": math.sqrt(mean2),
        "mean_distance_angstrom": mean,
        "centroid_shift_angstrom": centroid.tolist(),
        "inverse_participation_volume_angstrom3": 1.0 / float(np.vdot(density, density) * dv),
    }


def _verified_provenance(exciton, source_root):
    metadata = exciton.run_metadata
    root = Path(source_root).expanduser().resolve() if source_root is not None else getattr(
        metadata, "directory", None
    )
    provenance = dict(exciton.provenance)
    if isinstance(metadata, RunMetadata) and not provenance:
        paths = [metadata.directory / name for name in ("control.in", "geometry.in", "aims.out")]
        paths.append(metadata.eigenvector_file)
        provenance.update(_relative_provenance(paths, metadata.directory))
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


def compute_conditional_density(
    exciton: ExcitonState, orbitals, *, fix_particle: str = "hole",
    position=None, atom_index: Optional[int] = None, offset=None, geometry=None,
    periodic: Optional[bool] = None, cube_unit: str = "angstrom^-3/2", source_root=None,
    min_node_ratio: float = 1e-8, output_prefix=None, write_cube=False,
    cube_output_unit: str = "bohr^-3", crop_cells=None, save_wavefunction: bool = False,
    legacy_npz_only: bool = False, force: bool = False,
) -> dict:
    """Contract one state and optionally publish its conditional-density bundle."""
    if fix_particle not in ("hole", "electron"):
        raise ValueError("Fix either the hole or the electron.")
    if ((position is None) == (atom_index is None)
            or (position is not None and offset is not None)):
        raise ValueError("Supply either a Cartesian position or a one-based atom with optional offset.")
    if not np.isfinite(min_node_ratio) or min_node_ratio < 0:
        raise ValueError("min_node_ratio must be finite and nonnegative.")
    if (write_cube or legacy_npz_only) and output_prefix is None:
        raise ValueError("An output prefix is required for cube or legacy NPZ output.")
    if crop_cells is not None and not write_cube:
        raise ValueError("--crop-cells requires --write-cube.")
    if cube_output_unit not in ("bohr^-3", "angstrom^-3"):
        raise ValueError("Unknown cube output density unit.")
    x = np.asarray(exciton.canonical_x_coefficients())
    y = exciton.canonical_y_coefficients()
    shape = (exciton.nk, exciton.nv, exciton.nc)
    mode = exciton.bse_approximation
    if (x.shape != shape or not np.isfinite(x).all() or mode not in ("tda", "full")
            or ((y is None) != (mode == "tda"))
            or (y is not None and (y.shape != shape or not np.isfinite(y).all()))):
        raise ValueError("Invalid canonical X/Y amplitudes for the selected BSE approximation.")
    if exciton.wavefunction_gauge == "first_k":
        raise ValueError("Conditional density requires the native orbital gauge. Use wavefunction_gauge native.")
    if min(exciton.v_start, exciton.c_start) < 1 or exciton.v_start + exciton.nv > exciton.c_start:
        raise ValueError("Conditional density requires disjoint one-based band windows.")
    provenance, input_paths = _verified_provenance(exciton, source_root)
    metadata = exciton.run_metadata
    kmesh = exciton.nk_grid
    kpoints, indices = canonical_kpoints(
        [exciton.get_k_coords(k) for k in range(exciton.nk)], kmesh
    )
    if isinstance(orbitals, OrbitalCubeStore):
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
    phi = np.empty((exciton.nk, *store.shape), dtype=np.complex128)
    fixed_bands, free_bands = (vb, cb) if fix_particle == "hole" else (cb, vb)
    fixed_values = np.empty((exciton.nk, len(fixed_bands) + (len(free_bands) if y is not None else 0)),
                            dtype=np.complex128)
    average_weight = 0.0

    def read_orbital(k, band):
        if store.geometry_atoms is None and (k, band) == (1, vb[0]):
            return first_grid, first_norm
        return store.read_orbital(k, band)

    for k, k_frac in enumerate(kpoints):
        corners, factors = _interpolation_stencil(
            store.origin, store.cell, k_frac, fixed, np.array(store.shape), store.periodic
        )
        # Transpose the band indices so both modes contract fixed bands first.
        x_k, y_k = x[k], None if y is None else y[k]
        if fix_particle == "electron":
            x_k = x_k.T
            if y_k is not None:
                y_k = y_k.T
        left = np.empty(len(fixed_bands))
        right = np.empty(len(free_bands))
        fixed_grids = []
        for i, band in enumerate(fixed_bands):
            grid, left[i] = read_orbital(k + 1, band)
            fixed_values[k, i] = grid[corners] @ factors
            if y_k is not None:
                fixed_grids.append(grid)
        values = fixed_values[k, :len(fixed_bands)]
        weights = (values.conj() if fix_particle == "hole" else values) @ x_k
        phi[k].fill(0)
        for i, band in enumerate(free_bands):
            grid, right[i] = read_orbital(k + 1, band)
            if y_k is not None:
                fixed_values[k, len(fixed_bands) + i] = grid[corners] @ factors
            if fix_particle == "electron":
                np.conjugate(grid, out=grid)
            phi[k] += weights[i] * grid
        amplitude_weight = np.abs(x_k)**2
        if y_k is not None:
            cross = fixed_values[k, len(fixed_bands):]
            weights = y_k @ (cross.conj() if fix_particle == "hole" else cross)
            for weight, grid in zip(weights, fixed_grids):
                if fix_particle == "electron":
                    np.conjugate(grid, out=grid)
                phi[k] += weight * grid
            amplitude_weight += np.abs(y_k)**2
        average_weight += float(left @ amplitude_weight @ right)

    dv = store.voxel_volume
    parseval_integral = float(np.vdot(phi, phi).real * dv * exciton.nk)
    amplitude, start = expand_bvk_amplitude(phi, indices, kmesh, fix_particle=fix_particle)
    del phi
    density = np.abs(amplitude)**2
    raw = float(density.sum() * dv)
    average = average_weight * exciton.nk / (dv * math.prod(store.shape))
    eta = raw / average if average > 0 else np.nan
    if not np.isfinite(raw) or raw <= 0 or not np.isfinite(eta) or eta < min_node_ratio:
        raise ValueError("Fixed position has negligible orbital weight. Try --offset dx dy dz "
                         "with --atom, or move --position away from the node.")
    error = abs(raw - parseval_integral) / raw
    if not np.isfinite(error) or error >= 1e-11:
        raise ValueError(f"Discrete Parseval check failed (relative error {error:.3g}).")
    density /= raw
    origin = store.origin + start @ store.cell
    cell = np.asarray(kmesh)[:, None] * store.cell
    if store.periodic:
        numbers, positions = replicated_cube_atoms(origin, store.cell, kmesh, numbers, positions)
    arrays = dict(
        density=density, origin_angstrom=origin, cell_angstrom=cell, fixed_position_angstrom=fixed,
        fixed_orbital_values=fixed_values, kpoints=kpoints,
        atom_positions_angstrom=positions, atom_numbers=numbers,
    )
    if save_wavefunction:
        arrays["amplitude"] = amplitude
    document = dict(
        schema_version=1,
        kind=("periodic_bse_conditional_density" if store.periodic
              else "molecular_bse_conditional_density"),
        state=exciton.id, fix_particle=fix_particle, bse_approximation=mode,
        amplitude_convention=exciton.amplitude_convention,
        source_kind=("fhiaims" if isinstance(metadata, RunMetadata) else
                     "libbse" if metadata is not None else "in_memory"),
        wavefunction_gauge=exciton.wavefunction_gauge, input_cube_unit=store.cube_unit,
        npz_density_unit="angstrom^-3", raw_integral_angstrom_inv3=raw,
        cell_average_integral_angstrom_inv3=average, node_relative_weight=eta,
        normalized_integral=float(density.sum() * dv), parseval_relative_error=error,
        descriptors=conditional_descriptors(density, origin, cell, fixed, periodic=store.periodic),
        provenance=provenance,
    )
    if not save_wavefunction:
        del amplitude
    result = {"arrays": arrays, "document": document}
    if output_prefix is not None:
        result.update(_write_outputs(
            output_prefix, arrays, document, write_cube, cube_output_unit,
            crop_cells, kmesh, store, input_paths, legacy_npz_only, force,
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
    if output.resolve() == Path(geometry).expanduser().resolve():
        raise ValueError("The cube snippet path overlaps the input geometry.")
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
                if not np.isfinite(occupations).all() or min(occupations) < -1e-6:
                    raise ValueError("Invalid occupations in band_out.")
                occupied = np.flatnonzero(np.asarray(occupations) > 1e-6)
                first_virtual.append(int(occupied[-1]) + 2 if occupied.size else 1)
        except ValueError as error:
            raise ValueError(f"Invalid band_out: {error}") from error
    if len(set(first_virtual)) != 1 or not 1 < first_virtual[0] <= nband:
        raise ValueError("band_out has no uniform occupied/virtual band edge.")
    return first_virtual[0], nband


def _orbital_directory(directory, explicit, data=None):
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    candidates = list(dict.fromkeys(path for path in (directory, data, directory / "aims",
                                                     directory / "orbitals") if path is not None))
    matches = [path for path in candidates if any(path.glob("*eigenstate*.cube"))]
    if len(matches) != 1:
        raise ValueError("Select a unique orbital cube directory with --orbitals.")
    return matches[0]


def load_conditional_state(source, state: int, *, orbitals=None, spin=None, bse_mode=None,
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
        if band_out.is_file():
            inferred, _ = _band_out_index(band_out, math.prod(_read_k_grid(data / "bz_sampling_out")[0]))
            if c_start is not None and c_start != inferred:
                raise ValueError("--c-start does not match band_out occupations.")
            c_start = inferred
        if c_start is None and v_start is not None:
            c_start = v_start + nv
        if c_start is None:
            qp = source / parameters.get("qp_data", str(data))
            qp = qp / "energy_qp" if qp.is_dir() else qp
            if qp.is_file():
                _, found, block = qp.read_text().partition("K_point")
                if not found:
                    raise ValueError("Missing K_point blocks in energy_qp.")
                rows = block.split("K_point", 1)[0].splitlines()[1:]
                occupied = [int(row[0]) for line in rows if len(row := line.split()) == 4
                            and row[0].isdigit() and float(row[1]) > 1e-6]
                if occupied:
                    c_start = max(occupied) + 1
        if c_start is None:
            for directory in (orbitals, data, source):
                if directory is None:
                    continue
                output = Path(directory).expanduser() / "aims.out"
                if output.is_file():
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
        if band_out.is_file():
            exciton.provenance.update(_relative_provenance([band_out], source))
    else:
        _check_scalar_directory(source)
        metadata = RunMetadata.from_directory(source, allow_kpoint_reordering=True)
        exciton = ExcitonState.from_run(metadata, state)
        exciton.provenance = _relative_provenance(
            [metadata.eigenvector_file, *(source / name for name in
                ("control.in", "geometry.in", "aims.out"))], source
        )
    if bse_mode is not None and bse_mode != exciton.bse_approximation:
        raise ValueError("--bse-mode does not match the source approximation.")
    if spin is not None and spin != exciton.run_metadata.bse_channel:
        raise ValueError("--spin does not match the source BSE channel.")
    if ((v_start is not None and v_start != exciton.v_start)
            or (c_start is not None and c_start != exciton.c_start)):
        raise ValueError("Requested band indices do not match the source band window.")
    return exciton


def validate_conditional_producer(run_or_orbital_dir, *, orbitals_dir=None,
                                  producer: str = "auto", json_output=None) -> dict:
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
    store = OrbitalCubeStore(orbitals, geometry=geometry)
    if producer == "libbse":
        bz, bands = data / "bz_sampling_out", data / "band_out"
        mesh, points = _read_k_grid(bz)
        _, last_band = _band_out_index(bands, math.prod(mesh))
        binary_vectors = sorted(path for path in data.glob("KS_eigenvector_*.dat") if path.is_file())
        text_vectors = sorted(path for path in data.glob("KS_eigenvector_*.txt") if path.is_file())
        if binary_vectors and text_vectors:
            raise ValueError("Cannot mix LibRPA KS_eigenvector_*.dat and KS_eigenvector_*.txt files.")
        vectors = binary_vectors or text_vectors
        if not vectors:
            raise ValueError("No LibRPA KS_eigenvector_*.dat or KS_eigenvector_*.txt files to hash.")
        sources = [bz, bands, *vectors]
        if libinput.is_file():
            sources.append(libinput)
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
    density_errors, phase_errors = [], []
    density_references = 0
    nontrivial_phase = False

    def relative_error(actual, expected):
        scale = float(np.max(np.abs(expected)))
        if scale <= 0:
            raise ValueError("Validation requires a nonzero orbital.")
        return float(np.max(np.abs(actual - expected)) / scale)

    for k, band in required:
        density = store.at_origin((k, band, "_density"), store.origin)
        origins = [store.headers[path][0] for path in store.files[k, band, ""]
                   if not np.allclose(store.headers[path][0], store.origin, atol=_GRID_ATOL, rtol=0)]
        imag_origins = [store.headers[path][0] for path in store.files.get((k, band, "_imag"), ())
                        if not np.allclose(store.headers[path][0], store.origin, atol=_GRID_ATOL, rtol=0)]
        if any(store.at_origin((k, band, ""), origin) is None for origin in imag_origins):
            raise ValueError(f"Translated imaginary cube has no real partner at k-point {k}, band {band}.")
        orbital, norm = store.read_orbital(k, band)
        if norm <= 0 or not np.isfinite(norm):
            raise ValueError(f"Invalid orbital norm at k-point {k}, band {band}.")
        expected = np.abs(orbital)**2
        if density is not None:
            density_references += 1
            density_errors.append(relative_error(store.read_grid(density), expected))
        for origin in origins:
            fractional = (origin - store.origin) @ np.linalg.inv(store.cell)
            translation = np.rint(fractional)
            if not store.periodic or np.all(translation == 0) or not np.allclose(
                origin - store.origin, translation @ store.cell, atol=_CELL_ATOL, rtol=0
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
        provenance=_relative_provenance(sources, root),
    )
    if json_output is not None:
        with Path(json_output).expanduser().open("x") as stream:
            stream.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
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
    inputs = {*input_paths, *store.headers, store.geometry}
    if len({p.resolve() for p in outputs}) != len(outputs):
        raise ValueError("Each conditional output must have a distinct path.")
    if {p.resolve() for p in outputs} & {p.resolve() for p in inputs}:
        raise ValueError("A conditional output overlaps an input file.")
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
