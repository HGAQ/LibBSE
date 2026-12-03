"""Independent references for coherent contractions, Bloch phases, and producer I/O."""

import errno
import io
import json
import math
import os
import re
import shutil
import struct
import tempfile
import tracemalloc
import unittest
from copy import copy
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from exciview.analysis.conditional import (
    _CUBE_NAME,
    _accumulate_bvk,
    _minkowski_reduce_cell,
    _phi_chunks,
    OrbitalCubeStore,
    canonical_kpoints,
    compute_conditional_density,
    conditional_descriptors,
    expand_bvk_amplitude,
    interpolate_bloch_orbital,
    load_conditional_state,
    load_conditional_states,
    prepare_conditional_cube_inputs,
    resolve_degenerate_states,
    validate_conditional_producer,
)
from exciview.conditional_cli import main as conditional_main
from exciview.data import ExcitonState, KPoint
from exciview.io.cube_tools import (
    BOHR_TO_ANGSTROM,
    _crop_atoms,
    read_cube_grid_fast,
    read_cube_origin_fast,
    replicated_cube_atoms,
    write_bvk_cube,
)
from exciview.io.libbse import convert_libbse_to_npz
from exciview.main import main as interactive_main
from exciview.results import sha256_file
from test_run import AIMS_OUTPUT, CONTROL


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
LIF = EXAMPLES / "conditional_density" / "input"
LIF_ORBITALS = LIF / "aims_export"
CELL = np.diag([2.0, 3.0, 4.0])
ATOMS = np.array([[0.5, 0.0, 0.0]])
NUMBERS = np.array([2])


def _state(mesh, x, y=None, *, points=None, convention="pv_pc_conj"):
    nk, nv, nc = x.shape
    records = None if points is None else [
        KPoint(i, tuple(point), 1 / nk) for i, point in enumerate(points)
    ]
    state = ExcitonState(0, nk, nv, nc, mesh, records)
    state.v_start, state.c_start = 1, 1 + nv
    state.coefficients, state.coefficients_y = x, y
    state.amplitude_convention = convention
    state.wavefunction_gauge = "native"
    state.bse_approximation = "tda" if y is None else "full"
    return state


def _coefficients(rng, nk, nv, nc, full):
    shape = (nk, nv, nc)
    x = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    x /= np.linalg.norm(x)
    if not full:
        return x, None
    y = 0.13 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    return x * np.sqrt(1 + np.linalg.norm(y)**2), y


def _geometry(directory, *, periodic=True):
    geometry = directory / "geometry.in"
    text = "atom 0.5 0 0 He\n"
    if periodic:
        text = "".join(f"lattice_vector {a} {b} {c}\n" for a, b, c in CELL) + text
    geometry.write_text(text)
    return geometry


def _write_cube(path, grid, origin=(0, 0, 0), *, six_decimals=False):
    spacing = CELL / np.array(grid.shape)[:, None]
    write_bvk_cube(path, grid, origin, spacing, NUMBERS, ATOMS, cube_output_unit="angstrom^-3")
    if six_decimals:
        lines = path.read_text().splitlines()
        body = [" ".join(f"{float(value):.6e}" for value in line.split()) for line in lines[7:]]
        path.write_text("\n".join(lines[:7] + body) + "\n")


def _cube_path(directory, k, band, part="", prefix="cube"):
    tail = "" if k is None else f"_k_point_{k:04d}"
    return directory / f"{prefix}_eigenstate{part}_{band:05d}_spin_1{tail}.cube"


def _orbital_cubes(directory, orbitals, *, periodic=True, six_decimals=False):
    for k, grids in enumerate(orbitals, 1):
        for band, grid in enumerate(grids, 1):
            _write_cube(_cube_path(directory, k if periodic else None, band), grid.real,
                        six_decimals=six_decimals)
            if periodic:
                _write_cube(_cube_path(directory, k, band, "_imag"), grid.imag,
                            six_decimals=six_decimals)


def _unit_orbitals(orbitals):
    dv = abs(np.linalg.det(CELL)) / math.prod(orbitals.shape[-3:])
    norm = (np.abs(orbitals)**2).sum(axis=(-3, -2, -1), keepdims=True) * dv
    return orbitals / np.sqrt(norm)


def _ks_binary(path, indices, nband, nbasis, *, offset_error=0):
    payload = nband * nbasis * 16
    start = 24 + 12 * len(indices)
    path.write_bytes(
        struct.pack("<6i", -12345679, 28, len(indices), 1, nband, nbasis)
        + b"".join(struct.pack("<iq", index, start + i * payload + offset_error)
                   for i, index in enumerate(indices))
        + bytes(len(indices) * payload)
    )


def _librpa_metadata(directory, mesh):
    nk = math.prod(mesh)
    kpoints = np.indices(mesh).reshape(3, -1).T / mesh
    (directory / "bz_sampling_out").write_text(
        " ".join(map(str, mesh)) + f"\n{nk} 1\n"
        + "".join(f"{i} {1 / nk:.14f} {a:.14f} {b:.14f} {c:.14f}\n"
                  for i, (a, b, c) in enumerate(kpoints, 1))
    )
    (directory / "band_out").write_text(
        f"{nk}\n1\n2\n2\n0\n" + "".join(f"{k} 1\n1 1 -1 0\n2 0 1 0\n" for k in range(1, nk + 1))
    )
    (directory / "basis_out").write_text("1 2 3 aims\n")
    _ks_binary(directory / "KS_eigenvector_0.dat", range(1, nk + 1), 2, 2)
    return kpoints


class _MemoryStore(OrbitalCubeStore):
    def __init__(self, orbitals, periodic=True):
        self.orbitals = orbitals
        self.periodic = periodic
        self.cube_unit = "angstrom^-3/2"
        self.origin = np.zeros(3)
        self.cell = CELL
        self.shape = orbitals.shape[-3:]
        self.voxel_volume = abs(np.linalg.det(self.cell)) / math.prod(self.shape)
        self.geometry_atoms = NUMBERS, ATOMS

    def select_grid(self, k_bands):
        pass

    def read_orbital(self, k, band):
        grid = self.orbitals[k - 1, band - 1].astype(complex, copy=True)
        return grid, float(np.vdot(grid, grid).real * self.voxel_volume)


def _explicit_bvk(phi, points, mesh, sign):
    """Direct cell-loop einsum used by the original conditional implementation."""
    mesh = np.asarray(mesh)
    translations = list(product(*(range(-(n // 2), n - n // 2) for n in mesh)))
    cells = [np.einsum("k,kxyz->xyz", np.exp(sign * 2j * np.pi * (points @ t)), phi)
             for t in translations]
    return np.asarray(cells).reshape(*mesh, *phi.shape[1:]).transpose(
        0, 3, 1, 4, 2, 5
    ).reshape(tuple(mesh * phi.shape[1:]))


def _csc(path, column):
    size = len(column)
    matrix, _ = np.linalg.qr(np.column_stack((column, np.eye(size)[:, 1:])))
    matrix[:, 0] = column
    path.write_bytes(
        struct.pack("<16q", *([170915, -910910, 1, size, size, size**2] + [0] * 10))
        + np.arange(1, size**2 + 1, size, dtype="<i8").tobytes()
        + np.tile(np.arange(1, size + 1, dtype="<i4"), size).tobytes()
        + matrix.astype("<c16").tobytes(order="F")
    )


def _native_run(directory, raw_x):
    _geometry(directory)
    (directory / "control.in").write_text(
        CONTROL.replace("k_grid 2 1 1", "k_grid 3 1 1").replace("limit 2", "limit 1")
        .replace("limit 3", "limit 2")
    )
    aims = AIMS_OUTPUT.replace("grid:         2", "grid:         3")
    aims = aims.replace(":       2\nK-point", ":       3\nK-point")
    aims = aims.replace("4.000 electrons", "2.000 electrons").replace("state= 3", "state= 2")
    aims = aims.replace("n_low_state= 2", "n_low_state= 1").replace("dimension: 2", "dimension: 3")
    aims = aims.replace("cell is : 10.0", "cell is : 161.96002755")
    aims = aims.replace(
        "K-point: 2 at 0.500000 0.000000 0.000000 (in units of recip. lattice)",
        "K-point: 2 at -0.333333 0.000000 0.000000\nK-point: 3 at 0.333333 0.000000 0.000000",
    )
    (directory / "aims.out").write_text(aims)
    _csc(directory / "bse_eigenvector.csc", raw_x.ravel())


class ConditionalTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.rng = np.random.default_rng(331)

    def _orbitals(self, nk, bands=2, shape=(4, 3, 2)):
        dimensions = (nk, bands, *shape)
        return _unit_orbitals(self.rng.normal(size=dimensions) + 1j * self.rng.normal(size=dimensions))

    def _compute(self, state, orbitals, position=(0.28, 0.17, 0.75), *, periodic=True, **kwargs):
        return compute_conditional_density(
            state, _MemoryStore(orbitals, periodic), position=position,
            save_wavefunction=True, **kwargs,
        )

    def test_01_songrui_direct_einsum_parity(self):
        mesh = (2, 3, 1)
        indices = np.indices(mesh).reshape(3, -1).T
        points = indices / mesh
        phi = self._orbitals(6)[:, 0]
        result, start = expand_bvk_amplitude(phi, indices, mesh)
        np.testing.assert_array_equal(start, (-1, -1, 0))
        np.testing.assert_allclose(result, _explicit_bvk(phi, points, mesh, 1), atol=1e-13, rtol=0)

    def test_sliced_fft_density_parity_and_peak_memory(self):
        mesh, shape = (4, 4, 4), (32, 32, 32)
        nk = math.prod(mesh)
        indices = np.indices(mesh).reshape(3, -1).T[self.rng.permutation(nk)]
        phi = self._orbitals(nk, shape=shape)[:, 0]
        for fix, states, limit in (("hole", 1, 2.6), ("electron", 3, 3.5)):
            with self.subTest(fix=fix, states=states):
                density = None
                tracemalloc.start()
                try:
                    for _ in range(states):
                        chunks = _phi_chunks(nk, shape)
                        start = 0
                        for chunk in chunks:
                            stop = start + chunk.shape[1]
                            chunk[:] = phi[:, start:stop]
                            start = stop
                        del chunk
                        density = _accumulate_bvk(chunks, indices, mesh, shape, fix, density=density)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                self.assertLessEqual(peak / density.nbytes, limit)
                self.assertTrue(all(chunk is None for chunk in chunks))
                reference, _ = expand_bvk_amplitude(phi, indices, mesh, fix_particle=fix)
                np.testing.assert_allclose(density, states * np.abs(reference)**2, atol=1e-13, rtol=0)

    def test_crop_only_matches_full_space_and_writes_one_crop(self):
        state = load_conditional_state(LIF, 0)
        crop = (1, 2, 1)
        options = dict(atom_index=2, offset=(0.25, 0, 0), crop_cells=crop)
        full = compute_conditional_density(state, LIF_ORBITALS, **options,
                                           write_cube=True, output_prefix=self.root / "full",
                                           cube_output_unit="angstrom^-3")
        reference, header = read_cube_grid_fast(full["cube"])
        arrays = full["arrays"]
        primitive_cell = arrays["cell_angstrom"] / np.array([2, 2, 2])[:, None]
        expected_origin = arrays["origin_angstrom"] + np.array([1, 0, 1]) @ primitive_cell
        expected_cell = np.asarray(crop)[:, None] * primitive_cell
        positions = arrays["atom_positions_angstrom"]
        fraction = (positions - expected_origin) @ np.linalg.inv(primitive_cell)
        inside = np.all((fraction >= -1e-8) & (fraction < np.asarray(crop) - 1e-8), axis=1)
        for name, cube_flag in (("npz-only", []), ("also-cube", ["--write-cube"])):
            prefix = self.root / name
            args = ["run", "--source", str(LIF), "--orbitals", str(LIF_ORBITALS), "--state", "0",
                    "--atom", "2", "--offset", "0.25", "0", "0", "--crop-only", "--crop-cells",
                    *map(str, crop), "--output-prefix", str(prefix),
                    "--cube-output-unit", "angstrom^-3", *cube_flag]
            with redirect_stdout(io.StringIO()):
                self.assertEqual(conditional_main(args), 0)
            self.assertEqual(prefix.with_suffix(".cube").exists(), bool(cube_flag))
            with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as archive:
                for key, expected in (("density", arrays["density"][8:, :, 8:]),
                                      ("origin_angstrom", expected_origin), ("cell_angstrom", expected_cell),
                                      ("atom_positions_angstrom", positions[inside]),
                                      ("atom_numbers", arrays["atom_numbers"][inside])):
                    np.testing.assert_allclose(archive[key], expected, atol=1e-13, rtol=0)
                cropped_integral = archive["density"].mean() * abs(np.linalg.det(archive["cell_angstrom"]))
            if cube_flag:
                cube, crop_header = read_cube_grid_fast(prefix.with_suffix(".cube"))
                np.testing.assert_allclose(cube, reference, atol=1e-13, rtol=0)
                np.testing.assert_allclose(crop_header.origin_angstrom, header.origin_angstrom, atol=1e-13, rtol=0)
            report = json.loads(prefix.with_suffix(".json").read_text())
            self.assertTrue(report["npz_cropped"])
            self.assertEqual(report["effective_crop_cells"], list(crop))
            self.assertEqual(report["descriptors_scope"], "full_bvk")
            self.assertLess(report["cropped_density_integral"], 1.0)
            self.assertAlmostEqual(report["cropped_density_integral"], cropped_integral, delta=1e-12)
            for key in ("raw_integral_angstrom_inv3", "parseval_integral_angstrom_inv3", "normalized_integral"):
                self.assertAlmostEqual(report[key], full["document"][key], delta=1e-12)
            for key, values in full["document"]["descriptors"].items():
                np.testing.assert_allclose(report["descriptors"][key], values, atol=1e-12, rtol=0)
        with self.assertRaisesRegex(ValueError, "single exciton state"):
            compute_conditional_density(load_conditional_states(LIF, (0, 1)), LIF_ORBITALS,
                                        **options, crop_npz=True)
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            compute_conditional_density(state, LIF_ORBITALS, atom_index=2, crop_cells=(3, 2, 1), crop_npz=True)
        with self.assertRaisesRegex(ValueError, "excludes --save-wavefunction"):
            compute_conditional_density(state, LIF_ORBITALS, **options, crop_npz=True, save_wavefunction=True)
        with self.assertRaisesRegex(ValueError, "requires --crop-cells"):
            compute_conditional_density(state, LIF_ORBITALS, atom_index=2, crop_npz=True)

    def test_multi_state_electron_fix_preserves_cached_valence_orbital(self):
        geometry = _geometry(self.root)
        geometry.write_text(geometry.read_text().split("atom", 1)[0])
        _orbital_cubes(self.root, self._orbitals(2))
        mesh = (2, 1, 1)
        states = [_state(mesh, coeff.reshape(2, 1, 1)) for coeff in np.eye(2, dtype=complex)]
        states[1].id = 1
        options = dict(position=(0.28, 0.17, 0.75), fix_particle="electron", save_wavefunction=True)
        group = compute_conditional_density(states, self.root, **options)["arrays"]["amplitudes"]
        for index, state in enumerate(states):
            single = compute_conditional_density(state, self.root, **options)["arrays"]["amplitude"]
            np.testing.assert_allclose(group[index], single, atol=1e-13, rtol=0)

    def test_02_scattered_fft_shuffled_odd_even_wrapped_meshes(self):
        for mesh in ((3, 3, 3), (2, 2, 2), (4, 2, 1)):
            with self.subTest(mesh=mesh):
                nk = math.prod(mesh)
                original = np.indices(mesh).reshape(3, -1).T[self.rng.permutation(nk)]
                exact = original / mesh
                presented = np.round(exact - (exact >= 0.5) + (exact == 0.25), 6)
                points, indices = canonical_kpoints(presented, mesh)
                np.testing.assert_array_equal(points, exact)
                np.testing.assert_array_equal(indices, original)
                phi = self._orbitals(nk)[:, 0]
                for particle, sign in (("hole", 1), ("electron", -1)):
                    density, _ = expand_bvk_amplitude(phi, indices, mesh, fix_particle=particle)
                    np.testing.assert_allclose(density, _explicit_bvk(phi, exact, mesh, sign),
                                               atol=1e-13, rtol=0)
                for invalid in (presented[:-1], presented + 0.01,
                                np.concatenate((presented[:1], presented[:-1]))):
                    with self.assertRaises(ValueError):
                        canonical_kpoints(invalid, mesh)

    def test_03_parseval_normalization_and_cube_units(self):
        state = load_conditional_state(LIF, 0)
        options = dict(atom_index=2, offset=(0.25, 0, 0), write_cube=True, save_wavefunction=True)
        first, second = (compute_conditional_density(
            state, LIF_ORBITALS, output_prefix=self.root / name, cube_output_unit=unit,
            **options,
        ) for name, unit in (("bohr", "bohr^-3"), ("ang", "angstrom^-3")))
        report = first["document"]
        self.assertLess(report["parseval_relative_error"], 1e-12)
        self.assertEqual(report["amplitude_normalization"], "unnormalized_raw")
        self.assertEqual(report["amplitude_unit"], "angstrom^-3")
        arrays = first["arrays"]
        volume = abs(np.linalg.det(arrays["cell_angstrom"]))
        self.assertAlmostEqual(arrays["density"].mean() * volume, 1, delta=1e-12)
        dv = volume / arrays["density"].size
        integrated = (np.abs(arrays["amplitude"])**2).sum() * dv
        self.assertAlmostEqual(integrated, report["raw_integral_angstrom_inv3"], delta=1e-12)
        data_bohr, header = read_cube_grid_fast(first["cube"])
        data_ang, _ = read_cube_grid_fast(second["cube"])
        dv = abs(np.linalg.det(header.voxel_vectors_angstrom))
        self.assertAlmostEqual(float(data_bohr.sum() * dv / BOHR_TO_ANGSTROM**3), 1, delta=1e-12)
        np.testing.assert_allclose(data_bohr, data_ang * BOHR_TO_ANGSTROM**3, rtol=1e-15, atol=0)
        for result, unit in ((first, "bohr^-3"), (second, "angstrom^-3")):
            manifest = json.loads(result["json"].read_text())
            self.assertEqual(manifest["cube_density_unit"], unit)
            self.assertEqual(manifest["npz_density_unit"], "angstrom^-3")
            self.assertEqual(manifest["arrays"]["sha256"], sha256_file(result["npz"]))
            self.assertIn(f"density_unit={unit}", result["cube"].read_text().splitlines()[1])
        header_only = self.root / "header.cube"
        header_only.write_text("\n".join(first["cube"].read_text().splitlines()[:6]) + "\n")
        np.testing.assert_array_equal(read_cube_origin_fast(header_only)[2], data_bohr.shape)
        with self.assertRaises(ValueError):
            read_cube_grid_fast(header_only)

    @unittest.skipUnless(find_spec("ase"), "ASE is required for Cube reader parity")
    def test_cube_reader_matches_ase(self):
        from ase.io.cube import read_cube
        from ase.units import Bohr

        self.assertAlmostEqual(BOHR_TO_ANGSTROM, Bohr, delta=1e-9)
        paths = [*(EXAMPLES / "average_density").rglob("*.cube"), *LIF_ORBITALS.glob("*.cube")]
        ase_to_codata = BOHR_TO_ANGSTROM / Bohr
        for cube in paths:
            with self.subTest(cube=cube.name), cube.open() as stream:
                ase = read_cube(stream)
                new, metadata = read_cube_grid_fast(cube)
                np.testing.assert_allclose(new, ase["data"], atol=1e-12, rtol=0)
                for actual, ase_geometry in (
                    (metadata.origin_angstrom, ase["origin"]),
                    (metadata.voxel_vectors_angstrom, ase["spacing"]),
                    (metadata.cell_angstrom, ase["atoms"].cell),
                    (metadata.atom_positions_angstrom, ase["atoms"].positions),
                ):
                    np.testing.assert_allclose(actual, np.asarray(ase_geometry) * ase_to_codata,
                                               atol=1e-12, rtol=0)
                np.testing.assert_array_equal(metadata.atom_numbers, ase["atoms"].numbers)

    def test_04_libbse_gauge_in_memory_and_six_decimal_cubes(self):
        mesh = (2, 2, 1)
        orbitals = self._orbitals(4, 4)
        x, y = _coefficients(self.rng, 4, 2, 2, True)
        phase = np.exp(1j * self.rng.uniform(-np.pi, np.pi, (4, 4)))
        rotated = orbitals * phase[..., None, None, None]
        xy = phase[:, :2, None] * phase[:, None, 2:].conj()
        initial, gauged = _state(mesh, x, y), _state(mesh, x * xy, y * xy.conj())
        opposite = _state(mesh, x.conj(), y.conj(), convention="pv_conj_pc")
        gauged_opposite = _state(mesh, x.conj() * xy.conj(), y.conj() * xy,
                                 convention="pv_conj_pc")
        for fix in ("electron", "hole"):
            base = self._compute(initial, orbitals, fix_particle=fix)["arrays"]
            for state, grids in ((gauged, rotated), (opposite, orbitals), (gauged_opposite, rotated)):
                with self.subTest(fix=fix, convention=state.amplitude_convention, rotated=grids is rotated):
                    changed = self._compute(state, grids, fix_particle=fix)["arrays"]
                    for observable in ("amplitude", "density"):
                        np.testing.assert_allclose(base[observable], changed[observable],
                                                   atol=1e-13, rtol=0)
        fields = []
        for name, state, grids in (("original", initial, orbitals), ("gauged", gauged, rotated)):
            folder = self.root / name
            folder.mkdir()
            _geometry(folder)
            _orbital_cubes(folder, grids, six_decimals=True)
            fields.append(compute_conditional_density(state, folder, position=(0.28, 0.17, 0.75))
                          ["arrays"]["density"])
        np.testing.assert_allclose(*fields, atol=1e-5, rtol=0)

    def test_05_hole_electron_reciprocity_tda_and_full(self):
        mesh = (3, 2, 1)
        orbitals = self._orbitals(6, 4)
        origin = -(np.array(mesh) // 2) @ CELL
        voxel = CELL / np.array(orbitals.shape[-3:])[:, None]
        ih, ie = np.array((2, 5, 1)), np.array((10, 1, 1))
        for full in (False, True):
            state = _state(mesh, *_coefficients(self.rng, 6, 2, 2, full))
            hole = self._compute(state, orbitals, origin + ih @ voxel, fix_particle="hole")
            electron = self._compute(state, orbitals, origin + ie @ voxel, fix_particle="electron")
            raw_h = hole["arrays"]["density"][tuple(ie)] * hole["document"]["raw_integral_angstrom_inv3"]
            raw_e = electron["arrays"]["density"][tuple(ih)] * electron["document"]["raw_integral_angstrom_inv3"]
            self.assertAlmostEqual(raw_h, raw_e, delta=1e-12)

    def test_06_bloch_corner_phases_and_rigid_translation(self):
        k = np.array([1/3, 0.5, 0.25])
        periodic_grid = np.arange(8, dtype=complex).reshape(2, 2, 2) + 1j
        coords = np.moveaxis(np.indices(periodic_grid.shape), 0, -1) / 2
        grid = periodic_grid * np.exp(2j * np.pi * (coords @ k))
        f = np.array([0.85, 0.92, 0.72])
        w = 2*f - 1
        expected = sum(
            periodic_grid[tuple(1 - np.array(corner))] * math.prod(w[i] if bit else 1 - w[i]
            for i, bit in enumerate(corner))
            for corner in product((0, 1), repeat=3)
        ) * np.exp(2j * np.pi * (f @ k))
        position = f @ CELL
        np.testing.assert_allclose(interpolate_bloch_orbital(grid, np.zeros(3), CELL, k, position),
                                   expected, atol=1e-14, rtol=0)
        for translation in (np.array([1, 0, 0]), np.array([-1, 2, -2])):
            value = interpolate_bloch_orbital(grid, np.zeros(3), CELL, k, position + translation @ CELL)
            self.assertAlmostEqual(value, expected * np.exp(2j * np.pi * (k @ translation)), delta=1e-13)
        mesh = (3, 2, 2)
        orbitals = self._orbitals(12, shape=(3, 3, 3))
        state = _state(mesh, *_coefficients(self.rng, 12, 1, 1, True))
        for fix in ("electron", "hole"):
            reference = self._compute(state, orbitals, position, fix_particle=fix)["arrays"]["density"]
            for axis in range(3):
                density = self._compute(state, orbitals, position + CELL[axis],
                                        fix_particle=fix)["arrays"]["density"]
                np.testing.assert_allclose(density, np.roll(reference, 3, axis=axis), atol=1e-13, rtol=0)

    def test_bloch_demodulated_interpolation_exact_on_plane_wave(self):
        shape = (8, 5, 3)
        coordinates = np.moveaxis(np.indices(shape), 0, -1) / shape
        k = np.array([1/3, -2/7, 1/5])
        cell = np.array([[2, 0, 0], [1, 3, 0], [0.3, 0.8, 4]])
        origin = np.array([0.2, -1.75, 0.7])
        grid = (0.7 + 0.5j) * np.exp(2j * np.pi * (coordinates @ k))
        for f in ([0.0625, 0.1, 1/6], [0.99, 0.91, 0.97], *self.rng.uniform(-2, 2, size=(32, 3))):
            expected = (0.7 + 0.5j) * np.exp(2j * np.pi * (f @ k))
            value = interpolate_bloch_orbital(grid, origin, cell, k, origin + f @ cell)
            self.assertAlmostEqual(expected, value, delta=1e-14)

        points = np.array([[0, 0, 0], [1/3, 0, 0], [-1/3, 0, 0]])
        orbitals = np.exp(2j * np.pi * np.einsum("kd,xyzd->kxyz", points, coordinates))
        orbitals = np.repeat(orbitals[:, None], 2, axis=1) / np.sqrt(abs(np.linalg.det(CELL)))
        state = _state((3, 1, 1), np.full((3, 1, 1), np.sqrt(1/3)), points=points)
        fractional = np.array([0.93, 0.91, 0.03])
        result = self._compute(state, orbitals, fractional @ CELL)["arrays"]
        expected = np.exp(2j * np.pi * (points @ fractional)) / np.sqrt(abs(np.linalg.det(CELL)))
        np.testing.assert_allclose(result["fixed_orbital_values"][:, 0], expected, atol=1e-14, rtol=0)

    def test_07_full_bse_tda_limit_and_transition_dipole(self):
        mesh = (1, 1, 1)
        grids = self._orbitals(1, 4, shape=(2, 2, 2))
        x, y = _coefficients(self.rng, 1, 2, 2, True)
        normalized = x / np.linalg.norm(x)
        full = _state(mesh, x, y)
        for fix in ("hole", "electron"):
            tda = self._compute(_state(mesh, normalized), grids, fix_particle=fix)["arrays"]
            limit = self._compute(_state(mesh, normalized, np.zeros_like(y)), grids,
                                  fix_particle=fix)["arrays"]
            np.testing.assert_allclose(limit["amplitude"], tda["amplitude"], atol=1e-14, rtol=0)
        coords = np.moveaxis(np.indices((2, 2, 2)), 0, -1) @ (CELL / 2)
        dv = abs(np.linalg.det(CELL)) / 8
        dipoles = dv * np.einsum("xyzd,vxyz,cxyz->vcd", coords, grids[0, :2].conj(), grids[0, 2:])
        expected = np.sqrt(2) * (np.einsum("vc,vcd->d", x[0], dipoles)
                                 + np.einsum("vc,vcd->d", y[0], dipoles.conj()))
        diagonal = np.empty((2, 2, 2), dtype=complex)
        for i in np.ndindex(diagonal.shape):
            diagonal[i] = self._compute(full, grids, coords[i], periodic=False)["arrays"]["amplitude"][i]
        observed = np.sqrt(2) * dv * np.einsum("xyzd,xyz->d", coords, diagonal)
        np.testing.assert_allclose(observed, expected, atol=1e-12, rtol=0)

    def test_08_closed_form_nodal_guard_and_cli_offset_rescue(self):
        v = np.broadcast_to(np.array([-1, 0, 1, 0])[:, None, None], (4, 2, 2))
        c = np.ones_like(v)
        grids = _unit_orbitals(np.array([[v, c], [v, c]]))
        mesh = (2, 1, 1)
        state = _state(mesh, np.full((2, 1, 1), np.sqrt(0.5)))
        etas = np.zeros(v.shape)
        for i in np.ndindex(v.shape):
            if v[i]:
                result = self._compute(state, grids, np.array(i) @ (CELL / np.array(v.shape)[:, None]))
                etas[i] = result["document"]["node_relative_weight"]
        self.assertAlmostEqual(float(etas.mean()), 1, delta=1e-12)
        _geometry(self.root)
        _orbital_cubes(self.root, grids)
        archive = self.root / "excitons.npz"
        np.savez(archive, coefficients=state.coefficients[None], kmesh=mesh,
                 v_start=1, c_start=2, kpoints=[[0, 0, 0], [0.5, 0, 0]], energies_ry=[1],
                 wavefunction_gauge="native")
        args = ["run", "--source", str(archive), "--orbitals", str(self.root), "--state", "0",
                "--atom", "1", "--output-prefix", str(self.root / "rescued")]
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit):
            conditional_main(args)
        self.assertIn("--offset dx dy dz", stderr.getvalue())
        with redirect_stdout(io.StringIO()):
            self.assertEqual(conditional_main([*args, "--offset", "0.2", "0", "0"]), 0)
        self.assertTrue((self.root / "rescued.npz").exists())

    def test_09_molecular_real_only_and_reject_outside_box(self):
        _geometry(self.root, periodic=False)
        grids = _unit_orbitals(self._orbitals(1).real)
        _orbital_cubes(self.root, grids, periodic=False)
        state = _state((1, 1, 1), np.ones((1, 1, 1)))
        result = compute_conditional_density(
            state, self.root, position=(0.5, 0, 0), periodic=False, output_prefix=self.root / "legacy",
            legacy_npz_only=True,
        )
        self.assertEqual(result["document"]["kind"], "molecular_bse_conditional_density")
        self.assertEqual(result["arrays"]["density"].shape, grids.shape[-3:])
        self.assertTrue(result["npz"].exists())
        self.assertFalse((self.root / "legacy.json").exists())
        with self.assertRaisesRegex(ValueError, "outside the molecular"):
            compute_conditional_density(state, self.root, position=(-0.01, 0, 0), periodic=False)
        state.amplitude_convention = None
        with self.assertRaisesRegex(ValueError, "amplitude convention"):
            compute_conditional_density(state, self.root, position=(0.5, 0, 0))

    def test_10_native_elsi_gauge_and_negative_control(self):
        grids = self._orbitals(3)
        raw, _ = _coefficients(self.rng, 3, 1, 1, False)
        phase = np.exp(1j * np.array([[0.4, -0.8], [1.6, 0.2], [-0.2, 2.2]]))
        rotated_grids = grids * phase[..., None, None, None]
        rotated_raw = raw * (phase[:, :1].conj() * phase[:, 1:])[:, :, None]
        results, wrong_results = [], []
        for name, cube_grids, amplitudes in (("native", grids, raw), ("rotated", rotated_grids, rotated_raw)):
            run = self.root / name
            run.mkdir()
            _native_run(run, amplitudes)
            _orbital_cubes(run, cube_grids, six_decimals=True)
            exciton = load_conditional_state(run, 0)
            self.assertEqual(exciton.amplitude_convention, "pv_conj_pc")
            self.assertEqual(exciton.get_k_coords(1), (-0.333333, 0, 0))
            result = compute_conditional_density(exciton, run, position=(0.28, 0.17, 0.75))
            results.append(result["arrays"]["density"])
            self.assertEqual(result["document"]["source_kind"], "fhiaims")
            np.testing.assert_array_equal(result["arrays"]["kpoints"][:, 0], [0, 2/3, 1/3])
            exciton.amplitude_convention = "pv_pc_conj"  # Deliberately contract the raw ELSI values.
            wrong = compute_conditional_density(exciton, run, position=(0.28, 0.17, 0.75))
            wrong_results.append(wrong["arrays"]["density"])
        np.testing.assert_allclose(*results, atol=1e-5, rtol=0)
        self.assertGreater(float(np.max(np.abs(wrong_results[0] - wrong_results[1]))), 1e-3)

    def test_11_relocated_archive_and_tamper_rejection(self):
        original = self.root / "original"
        shutil.copytree(LIF, original)
        exported = self.root / "external.npz"
        convert_libbse_to_npz(original, exported, 4, 7)
        state = load_conditional_state(exported, 0)
        external = compute_conditional_density(
            state, original / "aims_export", atom_index=2, offset=(0.25, 0, 0)
        )
        self.assertAlmostEqual(external["document"]["normalized_integral"], 1, delta=1e-12)
        archive = original / "excitons.npz"
        convert_libbse_to_npz(original, archive, 4, 7)
        portable = self.root / archive.name
        archive.replace(portable)
        relocated = original.rename(self.root / "moved")
        state = load_conditional_state(portable, 0)
        kwargs = dict(source_root=relocated, atom_index=2, offset=(0.25, 0, 0))
        result = compute_conditional_density(state, relocated / "aims_export", **kwargs)
        self.assertAlmostEqual(result["document"]["normalized_integral"], 1, delta=1e-12)
        file = relocated / "libbse.d" / "Excitation_Energy_singlet.dat"
        file.write_bytes(file.read_bytes().replace(b"9", b"8", 1))
        with self.assertRaisesRegex(ValueError, "SHA-256 verification failed"):
            compute_conditional_density(state, relocated / "aims_export", **kwargs)

    def test_12_hexagonal_euclidean_minimum_image(self):
        cell = np.array([[1, 0, 0], [-0.5, np.sqrt(3)/2, 0], [0, 0, 2]])
        fixed = np.array([-0.45, 0.45, 0]) @ cell
        d = np.array([[[1 / abs(np.linalg.det(cell))]]])
        periodic = conditional_descriptors(d, np.zeros(3), cell, fixed)
        direct = conditional_descriptors(d, np.zeros(3), cell, fixed, periodic=False)
        self.assertAlmostEqual(periodic["rms_radius_angstrom"]**2, 0.2575, delta=1e-14)
        self.assertAlmostEqual(periodic["mean_distance_angstrom"]**2, 0.2575, delta=1e-14)
        self.assertAlmostEqual(direct["rms_radius_angstrom"]**2, 0.6075, delta=1e-14)
        # The two nearest displacements differ by a lattice vector.
        midpoint = -fixed + (cell[1] - cell[0]) / 2
        np.testing.assert_allclose(periodic["centroid_shift_angstrom"], midpoint, atol=1e-14, rtol=0)

    def test_voronoi_boundary_averages_tied_images(self):
        for axes in (1, 2, 3):
            for perturbation in (-1e-15, 0, 1e-15):
                with self.subTest(axes=axes, perturbation=perturbation):
                    fixed = np.zeros(3)
                    fixed[:axes] = 0.5 + perturbation
                    report = conditional_descriptors(
                        np.ones((1, 1, 1)), np.zeros(3), np.eye(3), fixed
                    )
                    np.testing.assert_allclose(report["centroid_shift_angstrom"], 0, atol=2e-15)
                    distance = np.sqrt(axes) * (0.5 - abs(perturbation))
                    self.assertAlmostEqual(report["rms_radius_angstrom"], distance, delta=2e-15)
                    self.assertAlmostEqual(report["mean_distance_angstrom"], distance, delta=2e-15)

    def test_minkowski_mic_skewed_anisotropic_and_rotated_orthogonal(self):
        fcc = 2.014 * (np.ones((3, 3)) - np.eye(3))
        hexagonal = np.array([[1, 0, 0], [-0.5, np.sqrt(3)/2, 0], [0, 0, 2]])
        skewed = np.array([[3, 0, 0], [12, 3, 0], [0, 0, 3]])
        angle = np.pi / 4
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        cases = (
            (skewed, (0, 0.49, 0)),
            (np.diag([6, 2, 1]) @ fcc, (0.48, -0.47, 0.41)),
            (np.diag([1, 6, 1]) @ hexagonal, (0.3, 0.49, -0.39)),
            (np.diag([2, 3, 4]) @ rotation, (0.5, 0.23, 0.5)),
            (np.diag([2, 3, 100]) @ rotation, (0.23, 0.5, -0.5)),
        )
        translations = np.array(list(product(range(-4, 5), repeat=3)))
        for cell, fraction in cases:
            with self.subTest(cell=cell.tolist()):
                origin = np.asarray(fraction) @ cell
                density = np.full((1, 1, 1), 1 / abs(np.linalg.det(cell)))
                basis, transform = _minkowski_reduce_cell(cell)
                self.assertEqual(round(abs(np.linalg.det(transform))), 1)
                np.testing.assert_array_equal(basis, transform @ cell)
                candidates = origin + translations @ cell
                squared = (candidates**2).sum(axis=1)
                minimum = squared.min()
                centroid = candidates[squared <= minimum + max(1e-12, minimum * 1e-12)].mean(axis=0)
                report = conditional_descriptors(density, origin, cell, np.zeros(3))
                self.assertAlmostEqual(report["rms_radius_angstrom"], np.sqrt(minimum), delta=1e-12)
                self.assertAlmostEqual(report["mean_distance_angstrom"], np.sqrt(minimum), delta=1e-12)
                np.testing.assert_allclose(report["centroid_shift_angstrom"], centroid, atol=1e-12, rtol=0)
        self.assertAlmostEqual(np.linalg.norm([-0.12, 1.47]), 1.474890, delta=1e-6)

    def test_degenerate_subspace_unitary_invariance_and_guards(self):
        options = dict(orbitals=LIF_ORBITALS, atom_index=2, offset=(0.25, 0, 0), save_wavefunction=True)
        unitary, _ = np.linalg.qr(self.rng.normal(size=(3, 3)) + 1j * self.rng.normal(size=(3, 3)))
        for mode in ("tda", "full"):
            with self.subTest(mode=mode):
                states = load_conditional_states(LIF, [0, 1, 2], bse_mode=mode)
                original = compute_conditional_density(states, **options)
                rotated = [copy(state) for state in states]
                for name in ("coefficients", "coefficients_y"):
                    if getattr(states[0], name) is not None:
                        array = np.stack([getattr(s, name) for s in states])
                        for state, coeff in zip(rotated, np.einsum("ij,jkvc->ikvc", unitary, array)):
                            setattr(state, name, coeff)
                changed = compute_conditional_density(rotated, **options)
                np.testing.assert_allclose(changed["arrays"]["density"], original["arrays"]["density"],
                                           atol=1e-12, rtol=0)
                np.testing.assert_allclose(changed["arrays"]["amplitudes"], np.einsum(
                    "ij,jxyz->ixyz", unitary, original["arrays"]["amplitudes"]), atol=1e-12, rtol=0)
                doc = original["document"]
                self.assertEqual(doc["states"], [0, 1, 2])
                self.assertNotIn("state", doc)
                self.assertEqual(doc["amplitude_normalization"], "unnormalized_raw")
                self.assertEqual(doc["amplitude_unit"], "angstrom^-3")
                arrays = original["arrays"]
                dv = abs(np.linalg.det(arrays["cell_angstrom"])) / arrays["density"].size
                integrated = (np.abs(arrays["amplitudes"])**2).sum() * dv
                self.assertAlmostEqual(integrated, doc["raw_integral_angstrom_inv3"], delta=1e-12)
                self.assertEqual(doc["observable"], "conditional_probability_density" if mode == "tda"
                                 else "conditional_transition_density_intensity")
                with self.assertWarnsRegex(RuntimeWarning, "near-degenerate"):
                    singles = [compute_conditional_density(s, **options) for s in states]
                self.assertEqual(singles[0]["document"]["near_degenerate_states"], [1, 2])
                raw = sum(result["document"]["raw_integral_angstrom_inv3"] for result in singles)
                average = sum(result["document"]["cell_average_integral_angstrom_inv3"] for result in singles)
                parseval = sum(result["document"]["parseval_integral_angstrom_inv3"] for result in singles)
                self.assertAlmostEqual(doc["raw_integral_angstrom_inv3"], raw, delta=1e-12)
                self.assertAlmostEqual(doc["node_relative_weight"], raw / average, delta=1e-12)
                self.assertAlmostEqual(doc["parseval_integral_angstrom_inv3"], parseval, delta=1e-12)
                centroid = doc["descriptors"]["centroid_shift_angstrom"]
                self.assertAlmostEqual(centroid[1], centroid[2], delta=2e-9)
                self.assertAlmostEqual(changed["document"]["node_relative_weight"],
                                       doc["node_relative_weight"], delta=1e-12)
        mixed = copy(states[1])
        mixed.run_metadata = replace(mixed.run_metadata, bse_channel="triplet")
        with self.assertRaisesRegex(ValueError, "source channel"):
            compute_conditional_density([states[0], mixed], **options)
        mixed.run_metadata = states[1].run_metadata
        mixed.provenance = {**states[1].provenance, "libbse.in": "changed"}
        with self.assertRaisesRegex(ValueError, "inconsistent source provenance"):
            compute_conditional_density([states[0], mixed], **options)
        for selection, message in (([states[0], states[0]], "Duplicate"), ([], "nonempty")):
            with self.assertRaisesRegex(ValueError, message):
                compute_conditional_density(selection, **options)
        args = ["run", "--source", str(LIF), "--orbitals", str(LIF_ORBITALS),
                "--atom", "2", "--states", "0", "0", "1"]
        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit):
            conditional_main(args)
        self.assertIn("Duplicate state", errors.getvalue())

        native = self.root / "native"
        native.mkdir()
        _native_run(native, np.full((3, 1, 1), np.sqrt(1/3)))
        _orbital_cubes(native, self._orbitals(3))
        args = ["run", "--source", str(native), "--orbitals", str(native), "--state", "0",
                "--position", "0.28", "0.17", "0.75", "--output-prefix", str(self.root / "native-density")]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(conditional_main(args), 0)
        native_report = json.loads((self.root / "native-density.json").read_text())
        self.assertNotIn("degeneracy_warning", native_report)
        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit):
            conditional_main([*args, "--degeneracy-tol", "1e-4"])
        self.assertIn("excitation energy table", errors.getvalue())
        with self.assertRaisesRegex(ValueError, "excitation energy table"):
            resolve_degenerate_states(load_conditional_state(native, 0), degeneracy_tol_ev=1e-4)
        dipoles = native / "BSE_transition_dipole.dat"
        dipoles.write_text("".join(f"{energy} 1 0 1 0 0 0 0 0 0\n" for energy in (2, 2.00005, 3)))
        state = load_conditional_state(native, 0)
        self.assertEqual(resolve_degenerate_states(state, degeneracy_tol_ev=1e-4), (0, 1))
        with self.assertWarnsRegex(RuntimeWarning, "near-degenerate"):
            report = compute_conditional_density(state, native, position=(0.28, 0.17, 0.75))["document"]
        self.assertEqual(report["near_degenerate_states"], [1])
        self.assertEqual(report["provenance"][dipoles.name], sha256_file(dipoles))

    def test_prepare_cli_charge_and_translated_requests(self):
        geometry = _geometry(self.root)
        output = self.root / "cube_cond_snippet.in"
        command = ["prepare", "--geometry", str(geometry), "--kmesh", "2", "1", "1",
                   "--nv", "1", "--nc", "1", "--v-start", "1", "--c-start", "2",
                   "--grid", "4", "3", "2", "--origin", "1", "2", "3", "--output", str(output)]
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(conditional_main(command), 0)
        self.assertIn("requires force_complex_eigenvectors .true.", stdout.getvalue())
        text = output.read_text()
        self.assertIn("cube origin 1.75 3 4", text)
        self.assertIn("cube origin 3.75 3 4", text)
        self.assertIn("cube edge 4 0.5 0 0", text)
        self.assertIn("cube filename cube_0001_eigenstate_00001_spin_1_k_point_0001.cube", text)
        self.assertEqual(text.count("output cube eigenstate"), 11)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(conditional_main([*command, "--no-validation-cubes"]), 0)
        self.assertEqual(output.read_text().count("output cube eigenstate"), 8)
        geometry.write_text(geometry.read_text().replace("He", "Li"))
        with self.assertRaisesRegex(ValueError, "--charge"):
            prepare_conditional_cube_inputs(geometry, (2, 1, 1), 1, 1, 1, 2, output=output)
        self.assertEqual(prepare_conditional_cube_inputs(
            geometry, (2, 1, 1), 1, 1, 1, 2, charge=1, output=output
        ), output)

    def test_prepare_nonorthogonal_anisotropic_origin_and_verification_kpoints(self):
        geometry = self.root / "geometry.in"
        geometry.write_text("lattice_vector 4 0 0\nlattice_vector 1 6 0\n"
                            "lattice_vector 2 3 8\natom 0 0 0 He\n")
        output = self.root / "anisotropic.in"
        prepare_conditional_cube_inputs(
            geometry, (2, 3, 4), 1, 1, 1, 2,
            grid=(5, 4, 2), origin=(0.25, -1, 2), output=output,
        )
        text = output.read_text()
        # FHI-aims sums the voxel vector components before scaling each Cartesian axis.
        self.assertIn("cube origin 4.35 3.5 4", text)
        for edge in ("5 0.8 0 0", "4 0.25 1.5 0", "2 1 1.5 4"):
            self.assertIn(f"cube edge {edge}", text)
        probes = [request for request in text.split("output cube ") if request.startswith("eigenstate_density")]
        self.assertEqual([int(re.search(r"cube kpoint (\d+)", block)[1]) for block in probes], [13, 5, 2])
        for translated_center in ("8.35 3.5 4", "5.35 9.5 4", "6.35 6.5 12"):
            self.assertIn(f"cube origin {translated_center}", text)

    def test_prepare_has_unique_cube_filenames_above_ten_thousand_requests(self):
        output = self.root / "cube_cond_snippet.in"
        prepare_conditional_cube_inputs(LIF / "geometry.in", (10, 10, 10), 4, 4, 3, 7, output=output)
        lines = output.read_text().splitlines()
        directives = [line for line in lines if line.startswith("  cube filename ")]
        names = [line.split()[-1] for line in directives]
        total = 2 * 10**3 * (4 + 4) + 9
        self.assertEqual(sum(line.startswith("output cube ") for line in lines), total)
        self.assertEqual(len(names), total)
        self.assertEqual(len(set(names)), total)
        self.assertTrue(all(_CUBE_NAME.search(name) and len(name) <= 100 for name in names))
        self.assertTrue(all(len(line) <= 132 for line in directives))
        self.assertEqual([name.split("_")[1] for name in names],
                         [f"{i:05d}" for i in range(1, total + 1)])
        self.assertEqual(sum("_eigenstate_density_" in name for name in names[-9:]), 3)

    def test_cube_grid_parses_fortran_three_digit_exponents(self):
        path = self.root / "vacuum.cube"
        _write_cube(path, np.zeros((1, 1, 4)))
        header = "\n".join(path.read_text().splitlines()[:7]) + "\n"
        body = "0.12345678-105 -0.98765432-117 0.25+102 0.125D-3"
        path.write_text(header + body + "\n")
        values, _ = read_cube_grid_fast(path)
        np.testing.assert_array_equal(values.ravel(), [0.12345678e-105, -0.98765432e-117,
                                                        0.25e102, 0.125e-3])
        for invalid in (body + " garbage", body.replace("0.125D-3", "nan"),
                        body.replace("0.125D-3", "inf")):
            with self.subTest(body=invalid), self.assertRaisesRegex(ValueError, "Invalid Gaussian cube"):
                path.write_text(header + invalid + "\n")
                read_cube_grid_fast(path)

    def test_geometry_is_discovered_in_libbse_data_directory(self):
        run = self.root / "run"
        shutil.copytree(LIF, run)
        orbitals = run / "aims_export"
        (run / "geometry.in").rename(orbitals / "geometry.in")
        state = load_conditional_state(run, 0)
        result = compute_conditional_density(state, orbitals, atom_index=2, offset=(0.25, 0, 0))
        self.assertEqual(result["document"]["kind"], "periodic_bse_conditional_density")
        self.assertAlmostEqual(result["document"]["normalized_integral"], 1.0, delta=1e-12)

    def test_conditional_band_edge_uses_libbse_occupations_in_both_input_formats(self):
        run = self.root / "occupations"
        shutil.copytree(LIF, run)
        band_out = run / "aims_export" / "band_out"
        energy_qp = run / "aims_gw" / "energy_qp"
        for path in (band_out, energy_qp):
            with self.subTest(path=path.name):
                lines = path.read_text().splitlines(keepends=True)
                for occupation in ("5e-5", "0.5"):
                    changed = []
                    for line in lines:
                        fields = line.split()
                        if len(fields) == 4 and fields[0] == "7":
                            fields[1] = occupation
                            line = " ".join(fields) + "\n"
                        changed.append(line)
                    path.write_text("".join(changed))
                    if occupation == "5e-5":
                        state = load_conditional_state(run, 0)
                        self.assertEqual((state.v_start, state.c_start), (4, 7))
                    else:
                        with self.assertRaisesRegex(ValueError, f"Fractional occupations in {path.name}"):
                            load_conditional_state(run, 0)
                if path == band_out:
                    path.unlink()

    def test_explicit_cube_stages_on_destination_filesystem_and_rolls_back(self):
        state = load_conditional_state(LIF, 0)
        prefix = self.root / "scratch" / "density"
        cube_directory = self.root / "visualization"
        cube_path = cube_directory / "view.cube"
        manifest = prefix.with_suffix(".json")
        replace = os.replace
        fail_manifest = False

        def replace_on_same_filesystem(source, destination):
            source, destination = Path(source).resolve(), Path(destination).resolve()
            cube_root = cube_directory.resolve()
            if (cube_root in source.parents) != (cube_root in destination.parents):
                raise OSError(errno.EXDEV, "Cross-device rename")
            if fail_manifest and destination == manifest.resolve() and source.name == manifest.name:
                raise OSError(errno.EIO, "Manifest publish failed")
            replace(source, destination)

        kwargs = dict(orbitals=LIF_ORBITALS, atom_index=2, output_prefix=prefix, write_cube=cube_path)
        with patch("exciview.results.os.replace", side_effect=replace_on_same_filesystem):
            result = compute_conditional_density(state, **kwargs, offset=(0.25, 0, 0))
            published = {result[key]: result[key].read_bytes() for key in ("cube", "npz", "json")}
            fail_manifest = True
            with self.assertRaisesRegex(OSError, "Manifest publish failed"):
                compute_conditional_density(state, **kwargs, offset=(0.4, 0, 0), force=True)
        self.assertEqual({path: path.read_bytes() for path in published}, published)
        self.assertEqual(list(cube_directory.iterdir()), [cube_path])

    def test_validate_both_producers_and_detect_bad_translation(self):
        output = self.root / "validator.json"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(conditional_main(["validate", str(LIF), "--orbitals", str(LIF_ORBITALS),
                                              "--producer", "libbse", "--json", str(output)]), 0)
        report = json.loads(output.read_text())
        self.assertEqual(report["phase_checks"], 3)
        self.assertIn("aims_export/KS_eigenvector_0.dat", report["provenance"])
        run, orbitals = self.root / "native", self.root / "separate-cubes"
        run.mkdir()
        orbitals.mkdir()
        grids = self._orbitals(3)
        raw, _ = _coefficients(self.rng, 3, 1, 1, False)
        _native_run(run, raw)
        _orbital_cubes(orbitals, grids)
        orbit = grids[1, 0]
        _write_cube(_cube_path(orbitals, 2, 1, "_density"), np.abs(orbit)**2)
        shifted = orbit * np.exp(2j * np.pi * 2/3)
        real = _cube_path(orbitals, 2, 1, prefix="translated")
        _write_cube(real, shifted.real, CELL[0])
        _write_cube(_cube_path(orbitals, 2, 1, "_imag", "translated"), shifted.imag, CELL[0])
        native = validate_conditional_producer(run, orbitals_dir=orbitals)
        self.assertEqual(native["producer"], "fhiaims")
        self.assertLess(native["max_phase_relative_error"], 3e-5)
        _write_cube(real, -shifted.real, CELL[0])
        with self.assertRaisesRegex(ValueError, "Bloch phase error"):
            validate_conditional_producer(run, orbitals_dir=orbitals)

    def test_librpa_ks_validator_idle_mpi_ranks_soc_and_corrupt_rejection(self):
        run = self.root / "legacy"
        shutil.copytree(LIF, run)
        orbitals = run / "aims_export"
        binary = orbitals / "KS_eigenvector_0.dat"
        idle = orbitals / "KS_eigenvector_9.dat"
        nk, nband, nbasis = 8, 25, 25
        _ks_binary(idle, (), nband, nbasis)
        report = validate_conditional_producer(run, orbitals_dir=orbitals)
        self.assertIn("aims_export/KS_eigenvector_9.dat", report["provenance"])
        self.assertTrue(report["trim_mesh_phase_sign_ambiguous"])
        self.assertFalse(report["producer_binding"]["same_scf_phase_proven"])
        original = binary.read_bytes()
        missing_cube = next(orbitals.glob("*eigenstate_imag_00007_spin_1_k_point_0008.cube"))
        hidden = missing_cube.rename(missing_cube.with_suffix(".txt"))
        with self.assertRaisesRegex(ValueError, "Missing orbital cube"):
            validate_conditional_producer(run, orbitals_dir=orbitals)
        hidden.rename(missing_cube)

        for indices, bands, basis, offset, message in (
            (range(1, nk), nband, nbasis, 0, "Incomplete KS eigenvector"),
            ([*range(1, nk), 1], nband, nbasis, 0, "duplicate KS eigenvector"),
            (range(1, nk + 1), nband + 1, nbasis, 0, "header or dimensions"),
            (range(1, nk + 1), nband, nbasis, 16, "offset"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                _ks_binary(binary, indices, bands, basis, offset_error=offset)
                validate_conditional_producer(run, orbitals_dir=orbitals)
        binary.write_bytes(original[:-1])
        with self.assertRaisesRegex(ValueError, "byte size"):
            validate_conditional_producer(run, orbitals_dir=orbitals)
        binary.write_bytes(original)
        _ks_binary(idle, [1], nband, nbasis)
        with self.assertRaisesRegex(ValueError, "duplicate KS eigenvector"):
            validate_conditional_producer(run, orbitals_dir=orbitals)
        idle.unlink()

        legacy = orbitals / "KS_eigenvector_0.txt"
        legacy.write_text("0.5 0.0\n")
        with self.assertRaisesRegex(ValueError, "Cannot mix LibRPA"):
            validate_conditional_producer(run, orbitals_dir=orbitals)
        binary.unlink()
        with self.assertRaisesRegex(ValueError, "text KS eigenvector k-point header"):
            validate_conditional_producer(run, orbitals_dir=orbitals)
        block = " 0.5 -0.123456789012345678-105\n" * (nband * nbasis)
        legacy.write_text("".join(f"{k}\n" + block for k in range(1, nk + 1)))
        idle_text = idle.with_suffix(".txt")
        idle_text.touch()
        report = validate_conditional_producer(run, orbitals_dir=orbitals)
        self.assertEqual(report["provenance"]["aims_export/KS_eigenvector_0.txt"], sha256_file(legacy))
        self.assertIn("aims_export/KS_eigenvector_9.txt", report["provenance"])
        with self.assertRaisesRegex(ValueError, "Invalid text KS eigenvector payload"):
            legacy.write_text("1\nNaN 0.0\n")
            validate_conditional_producer(run, orbitals_dir=orbitals)
        legacy.unlink()
        idle_text.unlink()
        with self.assertRaisesRegex(ValueError, "No LibRPA KS_eigenvector"):
            validate_conditional_producer(run, orbitals_dir=orbitals)

        band_out = orbitals / "band_out"
        lines = band_out.read_text().splitlines()
        lines[3] = str(2 * nbasis)
        for i, line in enumerate(lines[5:], 5):
            fields = line.split()
            if len(fields) == 4 and float(fields[1]) == 2:
                fields[1] = "1.0"
                lines[i] = " ".join(fields)
        band_out.write_text("\n".join(lines) + "\n")
        _ks_binary(binary, range(1, nk + 1), nband, 2 * nbasis)
        with self.assertRaisesRegex(ValueError, "SOC spinor"):
            validate_conditional_producer(run, orbitals_dir=orbitals)
        with self.assertRaisesRegex(ValueError, "SOC spinor"):
            load_conditional_state(run, 0, orbitals=orbitals)

    def test_orbital_norm_guard_bohr_unit_validation_and_override(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            validate_conditional_producer(LIF, cube_unit="bohr^-3/2")
        state = load_conditional_state(LIF, 0)
        with self.assertRaisesRegex(ValueError, "outside"):
            compute_conditional_density(state, LIF_ORBITALS, atom_index=2, offset=(0.25, 0, 0),
                                        cube_unit="bohr^-3/2")
        _geometry(self.root, periodic=False)
        _librpa_metadata(self.root, (1, 1, 1))
        wave = _unit_orbitals(self._orbitals(1).real)
        bohr = wave * BOHR_TO_ANGSTROM**1.5
        _orbital_cubes(self.root, bohr, periodic=False)
        reference = _cube_path(self.root, None, 1, "_density")
        _write_cube(reference, bohr[0, 0]**2)
        output = self.root / "validation.json"
        report = validate_conditional_producer(self.root, cube_unit="bohr^-3/2", json_output=output)
        self.assertEqual(report["input_cube_unit"], "bohr^-3/2")
        self.assertTrue(report["orbital_norm_checked"])
        self.assertAlmostEqual(report["orbital_norm_min"], 1, delta=1e-11)
        self.assertLess(report["max_density_relative_error"], 1e-11)
        with self.assertRaisesRegex(ValueError, "outside"):
            validate_conditional_producer(self.root)
        with self.assertRaisesRegex(ValueError, "already exists"):
            validate_conditional_producer(self.root, cube_unit="bohr^-3/2", json_output=output)
        with self.assertRaisesRegex(ValueError, "overlaps an input file"):
            validate_conditional_producer(self.root, cube_unit="bohr^-3/2", json_output=reference, force=True)
        args = ["validate", str(self.root), "--no-check-orbital-norm", "--json", str(output), "--force"]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(conditional_main(args), 0)
        override = json.loads(output.read_text())
        self.assertFalse(override["orbital_norm_checked"])
        self.assertAlmostEqual(override["orbital_norm_max"], BOHR_TO_ANGSTROM**3, delta=1e-11)
        state = _state((1, 1, 1), np.ones((1, 1, 1)))
        state.wavefunction_gauge = "unknown"
        fixed = dict(position=(0.28, 0.17, 0.75))
        with self.assertRaisesRegex(ValueError, "Unverified orbital gauge"):
            compute_conditional_density(state, self.root, **fixed)
        result = compute_conditional_density(state, self.root, **fixed, check_orbital_norm=False,
                                             allow_unverified_gauge=True)
        self.assertEqual(result["document"]["gauge_verification_status"], "unverified_override")
        self.assertFalse(result["document"]["orbital_norm_checked"])
        archive = self.root / "gamma.npz"
        np.savez(archive, coefficients=state.coefficients[None], energies_ry=[1.0],
                 kpoints=[[0, 0, 0]], kmesh=[1, 1, 1], v_start=1, c_start=2)
        args = ["run", "--source", str(archive), "--orbitals", str(self.root), "--state", "0",
                "--position", "0.28", "0.17", "0.75", "--output-prefix", str(self.root / "coarse"),
                "--no-check-orbital-norm", "--allow-unverified-gauge"]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(conditional_main(args), 0)
        coarse = json.loads((self.root / "coarse.json").read_text())
        self.assertFalse(coarse["orbital_norm_checked"])
        self.assertEqual(coarse["gauge_verification_status"], "unverified_override")

    def test_non_trim_3x3x3_bloch_phase_sign_discrimination(self):
        _geometry(self.root)
        mesh = (3, 3, 3)
        points = _librpa_metadata(self.root, mesh)
        orbitals = self._orbitals(len(points), shape=(2, 2, 2))
        _orbital_cubes(self.root, orbitals)
        k = 10
        psi = orbitals[k - 1, 0]
        _write_cube(_cube_path(self.root, k, 1, "_density"), abs(psi)**2)
        for sign in (1, -1):
            shifted = psi * np.exp(sign * 2j * np.pi * points[k - 1, 0])
            for part, grid in (("", shifted.real), ("_imag", shifted.imag)):
                _write_cube(_cube_path(self.root, k, 1, part, "translated"), grid, CELL[0])
            if sign == 1:
                report = validate_conditional_producer(self.root)
                self.assertFalse(report["trim_mesh_phase_sign_ambiguous"])
                self.assertLess(report["max_phase_relative_error"], 1e-10)
            else:
                with self.assertRaisesRegex(ValueError, "Bloch phase error"):
                    validate_conditional_producer(self.root)

    def test_cube_geometry_atom_mismatch_rejected(self):
        for periodic in (False, True):
            run = self.root / str(periodic)
            run.mkdir()
            geometry = _geometry(run, periodic=periodic)
            grids = self._orbitals(1) if periodic else _unit_orbitals(self._orbitals(1).real)
            _orbital_cubes(run, grids, periodic=periodic)
            state = _state((1, 1, 1), np.ones((1, 1, 1)))
            original = geometry.read_text()
            geometry.write_text(original.replace("atom 0.5", "atom 2.5"))
            options = dict(position=(0.28, 0.17, 0.75))
            if periodic:
                compute_conditional_density(state, run, **options)
            else:
                with self.assertRaisesRegex(ValueError, "atom positions differ"):
                    compute_conditional_density(state, run, **options)
            geometry.write_text(original.replace("atom 0.5", "atom 0.51"))
            with self.assertRaisesRegex(ValueError, "atom positions differ"):
                compute_conditional_density(state, run, **options)
            geometry.write_text(original.replace("He", "H"))
            with self.assertRaisesRegex(ValueError, "atom species/order differ"):
                compute_conditional_density(state, run, **options)

    def test_band_sign_flip_changes_cube_provenance(self):
        _geometry(self.root)
        grids = self._orbitals(2)
        _orbital_cubes(self.root, grids)
        state = _state((2, 1, 1), np.full((2, 1, 1), np.sqrt(0.5)))
        options = dict(position=(0.28, 0.17, 0.75))
        before = compute_conditional_density(state, self.root, **options)
        flipped = {_cube_path(self.root, 2, 2, part) for part in ("", "_imag")}
        for part, component in (("", grids[1, 1].real), ("_imag", grids[1, 1].imag)):
            _write_cube(_cube_path(self.root, 2, 2, part), -component)
        after = compute_conditional_density(state, self.root, **options)
        old, new = [result["document"]["orbital_cube_provenance"] for result in (before, after)]
        self.assertEqual(set(new), set(old))
        self.assertEqual(len(new), 8)
        self.assertEqual({name for name in old if old[name] != new[name]}, {path.name for path in flipped})
        self.assertGreater(np.abs(before["arrays"]["density"] - after["arrays"]["density"]).max(), 1e-4)

    def test_crop_wraps_density_and_places_atoms_inside_output(self):
        density = np.arange(16).reshape(4, 2, 2)
        path = self.root / "crop.cube"
        numbers = np.array([3, 9])
        positions = np.array([[0.25, 0.25, 0.25], [2.25, 0.25, 0.25]])
        write_bvk_cube(path, density, np.zeros(3), np.eye(3), numbers, positions,
                       crop_cells=(1, 1, 1), kmesh=(2, 1, 1), fixed_position=(-0.1, 0, 0),
                       cube_output_unit="angstrom^-3")
        subgrid, header = read_cube_grid_fast(path)
        np.testing.assert_array_equal(subgrid, density[2:])
        np.testing.assert_allclose(header.origin_angstrom, [-2, 0, 0], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(header.atom_numbers, [9])
        np.testing.assert_allclose(header.atom_positions_angstrom, [[-1.75, 0.25, 0.25]], atol=1e-12)

        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            write_bvk_cube(path, density, np.zeros(3), np.eye(3), numbers, positions,
                           crop_cells=(3, 1, 1), kmesh=(2, 1, 1), fixed_position=(0, 0, 0))

    def test_crop_atoms_preserves_diamond_stoichiometry_near_relaxed_boundaries(self):
        prim_cell = (5.431 / 2) * (np.ones((3, 3)) - np.eye(3))
        ideal = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ prim_cell
        relaxed = ideal.copy()
        relaxed[0, 0] -= 1e-7
        requested_origin = np.array([0.1, 0.2, 0.3])
        rounded_origin = np.round(requested_origin / BOHR_TO_ANGSTROM, 6) * BOHR_TO_ANGSTROM
        primitive_numbers = np.array([14, 14])
        inverse = np.linalg.inv(prim_cell)

        def check_atoms(origin, crop, numbers, positions):
            self.assertEqual(len(numbers), 2 * math.prod(crop))
            np.testing.assert_array_equal(numbers, 14)
            fraction = (positions - origin) @ inverse
            # Quantize at the geometry's precision and identify opposite faces.
            sites = np.rint(fraction * 1e6).astype(int) % (crop * 1_000_000)
            self.assertEqual(len(np.unique(sites, axis=0)), len(numbers))

        for name, origin, primitive_positions in (
            ("relaxed", np.zeros(3), relaxed),
            ("rounded origin", rounded_origin, ideal + requested_origin),
        ):
            for size in (2, 4, 8):
                mesh = np.full(3, size)
                numbers, positions = replicated_cube_atoms(origin, prim_cell, mesh,
                                                           primitive_numbers, primitive_positions)
                for crop in (mesh // 2, mesh):
                    with self.subTest(case=name, mesh=size, crop=crop[0]):
                        cropped_numbers, cropped_positions = _crop_atoms(origin, prim_cell, mesh, crop,
                                                                          numbers, positions)
                        check_atoms(origin, crop, cropped_numbers, cropped_positions)
                        cube = self.root / "silicon.cube"
                        fixed = origin + ((crop - 1) / 2 + 0.25) @ prim_cell
                        write_bvk_cube(cube, np.ones(tuple(mesh)), origin, prim_cell, numbers, positions,
                                       kmesh=mesh, crop_cells=crop, fixed_position=fixed)
                        _, header = read_cube_grid_fast(cube)
                        check_atoms(header.origin_angstrom, crop, header.atom_numbers,
                                    header.atom_positions_angstrom)

    def test_crop_atoms_snaps_near_zero_and_supercell_boundaries(self):
        mesh = (4, 4, 4)
        for boundary in (-1e-17, np.nextafter(4.0, 0.0), np.nextafter(4.0, 5.0)):
            with self.subTest(boundary=boundary):
                positions = np.array([[boundary, 0.25, 0.5]])
                numbers, cropped = _crop_atoms(np.zeros(3), np.eye(3), mesh, mesh, np.array([14]), positions)
                np.testing.assert_array_equal(numbers, [14])
                np.testing.assert_array_equal(cropped, [[0.0, 0.25, 0.5]])
        mesh = (2**32, 1, 1)
        positions = np.array([[-1e-7, 0.25, 0.5]])
        numbers, cropped = _crop_atoms(np.zeros(3), np.eye(3), mesh, mesh, np.array([14]), positions)
        np.testing.assert_array_equal(numbers, [14])
        self.assertEqual(cropped[0, 0], np.nextafter(float(mesh[0]), 0.0))

    def test_cube_writer_keeps_seven_z_values_on_two_lines_per_row(self):
        density = np.arange(84, dtype=float).reshape(3, 4, 7) / 13
        path = self.root / "z-seven.cube"
        write_bvk_cube(path, density, np.zeros(3), np.eye(3), NUMBERS, ATOMS,
                       cube_output_unit="angstrom^-3")
        body = path.read_text().splitlines()[7:]
        self.assertEqual([len(line.split()) for line in body], [6, 1] * 12)
        np.testing.assert_array_equal(read_cube_grid_fast(path)[0], density)
        if find_spec("ase") is not None:
            from ase.io.cube import read_cube

            with path.open() as stream:
                np.testing.assert_array_equal(read_cube(stream)["data"], density)

    def test_cube_headers_load_lazily_and_unopened_inputs_are_protected(self):
        _geometry(self.root)
        _orbital_cubes(self.root, self._orbitals(1))
        unopened = _cube_path(self.root, 1, 9)
        unopened.write_text("unopened orbital cube")
        with patch("exciview.analysis.conditional.read_cube_origin_fast", wraps=read_cube_origin_fast) as reader:
            store = OrbitalCubeStore(self.root)
            reader.assert_not_called()
            state = _state((1, 1, 1), np.ones((1, 1, 1)))
            with self.assertRaisesRegex(ValueError, "overlaps an input file"):
                compute_conditional_density(state, store, atom_index=1, offset=(0.1, 0, 0),
                                            output_prefix=self.root / "out", write_cube=unopened, force=True)
            self.assertNotIn(unopened, store.headers)
            self.assertEqual(reader.call_count, 4)
        self.assertEqual(unopened.read_text(), "unopened orbital cube")

    def test_species_aliases_fortran_exponents_and_rounded_dense_voxels(self):
        shape = (400, 1, 1)
        edge = 400 * 0.00999951 * BOHR_TO_ANGSTROM
        cell = np.diag([edge, 3.0, 4.0])
        geometry = self.root / "geometry.in"
        geometry.write_text(f"lattice_vector {edge:.14e} 0d0 0D0\n"
                            "lattice_vector 0 3D0 0\nlattice_vector 0 0 4d0\n"
                            "atom 5D-1 0 0 O_surf\natom 1.0d0 1 1 Si_1\natom 0 1 0 Fe2+\n")
        numbers = np.array([8, 14, 26])
        positions = np.array([[0.5, 0, 0], [1, 1, 1], [0, 1, 0]])
        for band in (1, 2):
            for part, data in (("", np.full(shape, 1 / np.sqrt(np.linalg.det(cell)))),
                               ("_imag", np.zeros(shape))):
                path = _cube_path(self.root, 1, band, part)
                write_bvk_cube(path, data, np.zeros(3), cell / np.asarray(shape)[:, None], numbers,
                               positions, cube_output_unit="angstrom^-3")
                lines = path.read_text().splitlines(keepends=True)
                lines[3] = "400 0.010000 0.000000 0.000000\n"
                path.write_text("".join(lines))
        self.assertGreater(abs(400 * 0.01 * BOHR_TO_ANGSTROM - edge), 1e-4)
        state = _state((1, 1, 1), np.ones((1, 1, 1)))
        result = compute_conditional_density(state, self.root, position=(0.2, 0.3, 0.4))
        np.testing.assert_array_equal(result["arrays"]["atom_numbers"], numbers)
        self.assertAlmostEqual(result["document"]["orbital_norm_max"], 1.0, delta=1e-12)

    def test_full_libbse_run_and_force_input_protection(self):
        source = self.root / "full"
        shutil.copytree(LIF, source)
        prefix = self.root / "full-density"
        args = ["run", "--source", str(source), "--orbitals", str(source / "aims_export"),
                "--state", "0", "--bse-mode", "full", "--fix", "electron", "--atom", "1",
                "--output-prefix", str(prefix), "--save-wavefunction"]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(conditional_main(args), 0)
        self.assertEqual(json.loads(prefix.with_suffix(".json").read_text())["bse_approximation"], "full")
        with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as result:
            self.assertIn("amplitude", result.files)
            self.assertFalse(np.isrealobj(result["amplitude"]))
        control = source / "libbse.in"
        original = control.read_bytes()
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit):
            conditional_main([*args, "--write-cube", str(control), "--force"])
        self.assertIn("overlaps an input", stderr.getvalue())
        self.assertEqual(control.read_bytes(), original)

    def test_interactive_menus_six_and_seven(self):
        inputs = ["0", "singlet", "tda", "", "6", "", "8 8 8", "",
                  "7", str(LIF_ORBITALS), "hole", "2", "0.25 0 0",
                  str(self.root / "menu-density"), "yes", "n", "0"]
        original = prepare_conditional_cube_inputs

        def prepare(*args, **kwargs):
            return original(*args, **kwargs, output=self.root / "menu-cubes.in")

        stdout = io.StringIO()
        with patch("builtins.input", side_effect=inputs), redirect_stdout(stdout), patch(
            "exciview.main.conditional.prepare_conditional_cube_inputs", side_effect=prepare
        ):
            interactive_main([str(LIF)])
        self.assertIn("Generate Orbital Cube Inputs", stdout.getvalue())
        self.assertIn("Calculate Conditional Density", stdout.getvalue())
        self.assertIn(str(self.root / "menu-density.cube"), stdout.getvalue())
        for name in ("menu-cubes.in", "menu-density.json", "menu-density.npz", "menu-density.cube"):
            self.assertTrue((self.root / name).exists(), stdout.getvalue())

    def test_interactive_conditional_advanced_options(self):
        prefix = self.root / "advanced-density"
        inputs = ["0", "", "", "", "7", str(LIF_ORBITALS), "hole", "2", "0.25 0 0",
                  str(prefix), "yes", "y", str(LIF), "angstrom^-3/2", "1 1 1",
                  str(LIF / "geometry.in"), "0 1 2", "0"]
        stdout = io.StringIO()
        with patch("builtins.input", side_effect=inputs) as prompts, redirect_stdout(stdout):
            interactive_main([str(LIF)])
        prompts.assert_any_call("Configure advanced options (source_root/cube_unit/crop/geometry/states)? [y/N]: ")
        document = json.loads(prefix.with_suffix(".json").read_text())
        self.assertEqual(document["states"], [0, 1, 2])
        self.assertEqual(document["effective_crop_cells"], [1, 1, 1])
        self.assertEqual(document["input_cube_unit"], "angstrom^-3/2")
        self.assertAlmostEqual(document["descriptors"]["rms_radius_angstrom"], 2.018, delta=0.001)
