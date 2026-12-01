"""Independent references for coherent contractions, Bloch phases, and producer I/O."""

import errno
import io
import json
import math
import os
import shutil
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from ase.io.cube import read_cube
from ase.units import Bohr

from exciview.analysis.conditional import (
    _CUBE_NAME,
    OrbitalCubeStore,
    canonical_kpoints,
    compute_conditional_density,
    conditional_descriptors,
    expand_bvk_amplitude,
    interpolate_bloch_orbital,
    load_conditional_state,
    prepare_conditional_cube_inputs,
    validate_conditional_producer,
)
from exciview.conditional_cli import main as conditional_main
from exciview.data import ExcitonState, KPoint
from exciview.io.cube_tools import BOHR_TO_ANGSTROM, read_cube_grid_fast, read_cube_origin_fast, write_bvk_cube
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
        return self.rng.normal(size=dimensions) + 1j * self.rng.normal(size=dimensions)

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

    def test_03_parseval_normalization_cube_units_and_ase_parity(self):
        state = load_conditional_state(LIF, 0)
        options = dict(atom_index=2, offset=(0.25, 0, 0), write_cube=True, save_wavefunction=True)
        first, second = (compute_conditional_density(
            state, LIF_ORBITALS, output_prefix=self.root / name, cube_output_unit=unit,
            **options,
        ) for name, unit in (("bohr", "bohr^-3"), ("ang", "angstrom^-3")))
        report = first["document"]
        self.assertLess(report["parseval_relative_error"], 1e-12)
        arrays = first["arrays"]
        volume = abs(np.linalg.det(arrays["cell_angstrom"]))
        self.assertAlmostEqual(arrays["density"].mean() * volume, 1, delta=1e-12)
        data_bohr, header = read_cube_grid_fast(first["cube"])
        data_ang, _ = read_cube_grid_fast(second["cube"])
        self.assertEqual(BOHR_TO_ANGSTROM, Bohr)
        dv = abs(np.linalg.det(header.voxel_vectors_angstrom))
        self.assertAlmostEqual(float(data_bohr.sum() * dv / Bohr**3), 1, delta=1e-12)
        np.testing.assert_allclose(data_bohr, data_ang * Bohr**3, rtol=1e-15, atol=0)
        for result, unit in ((first, "bohr^-3"), (second, "angstrom^-3")):
            manifest = json.loads(result["json"].read_text())
            self.assertEqual(manifest["cube_density_unit"], unit)
            self.assertEqual(manifest["npz_density_unit"], "angstrom^-3")
            self.assertEqual(manifest["arrays"]["sha256"], sha256_file(result["npz"]))
            self.assertIn(f"density_unit={unit}", result["cube"].read_text().splitlines()[1])
        paths = [*(EXAMPLES / "average_density").rglob("*.cube"), *LIF_ORBITALS.glob("*.cube")]
        for cube in paths:
            with self.subTest(cube=cube.name), cube.open() as stream:
                ase = read_cube(stream)
                new, metadata = read_cube_grid_fast(cube)
                np.testing.assert_allclose(new, ase["data"], atol=1e-12, rtol=0)
                np.testing.assert_allclose(metadata.origin_angstrom, ase["origin"], atol=1e-12, rtol=0)
                np.testing.assert_allclose(metadata.voxel_vectors_angstrom, ase["spacing"], atol=1e-12, rtol=0)
                np.testing.assert_allclose(metadata.cell_angstrom, ase["atoms"].cell, atol=1e-12, rtol=0)
                np.testing.assert_allclose(metadata.atom_positions_angstrom, ase["atoms"].positions,
                                           atol=1e-12, rtol=0)
                np.testing.assert_array_equal(metadata.atom_numbers, ase["atoms"].numbers)
        header_only = self.root / "header.cube"
        header_only.write_text("\n".join(first["cube"].read_text().splitlines()[:6]) + "\n")
        np.testing.assert_array_equal(read_cube_origin_fast(header_only)[2], data_bohr.shape)
        with self.assertRaises(ValueError):
            read_cube_grid_fast(header_only)

    def test_04_libbse_gauge_in_memory_and_six_decimal_cubes(self):
        mesh = (2, 2, 1)
        orbitals = self._orbitals(4, 4)
        x, y = _coefficients(self.rng, 4, 2, 2, True)
        phase = np.exp(1j * self.rng.uniform(-np.pi, np.pi, (4, 4)))
        rotated = orbitals * phase[..., None, None, None]
        xy = phase[:, :2, None] * phase[:, None, 2:].conj()
        initial, gauged = _state(mesh, x, y), _state(mesh, x * xy, y * xy.conj())
        for fix in ("electron", "hole"):
            base = self._compute(initial, orbitals, fix_particle=fix)["arrays"]["density"]
            changed = self._compute(gauged, rotated, fix_particle=fix)["arrays"]["density"]
            np.testing.assert_allclose(base, changed, atol=1e-13, rtol=0)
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
        grid = np.arange(8, dtype=complex).reshape(2, 2, 2) + 1j
        f = np.array([0.85, 0.92, 0.72])
        w = 2*f - 1
        expected = sum(
            grid[tuple(1 - np.array(corner))] * math.prod(w[i] if bit else 1 - w[i]
            for i, bit in enumerate(corner)) * np.exp(2j * np.pi * k @ corner)
            for corner in product((0, 1), repeat=3)
        )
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
        grids = np.array([[v, c], [v, c]])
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
                 v_start=1, c_start=2, kpoints=[[0, 0, 0], [0.5, 0, 0]], energies_ry=[1])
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
        grids = self._orbitals(1).real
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

    def test_librpa_validator_accepts_legacy_vectors_and_rejects_mixed_or_missing_files(self):
        run = self.root / "legacy"
        shutil.copytree(LIF, run)
        orbitals = run / "aims_export"
        binary = orbitals / "KS_eigenvector_0.dat"
        legacy = orbitals / "KS_eigenvector_0.txt"
        legacy.write_text("0.5 0.0\n")
        with self.assertRaisesRegex(ValueError, "Cannot mix LibRPA"):
            validate_conditional_producer(run, orbitals_dir=orbitals)
        binary.unlink()
        report = validate_conditional_producer(run, orbitals_dir=orbitals)
        self.assertEqual(report["provenance"]["aims_export/KS_eigenvector_0.txt"], sha256_file(legacy))
        legacy.unlink()
        with self.assertRaisesRegex(ValueError, "No LibRPA KS_eigenvector"):
            validate_conditional_producer(run, orbitals_dir=orbitals)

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
                  str(self.root / "menu-density"), "yes", "0"]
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
