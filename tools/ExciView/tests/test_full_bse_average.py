"""Full-BSE diagonal attachment/detachment and independent marginal checks."""

import hashlib
import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from exciview.analysis import mulliken, reciprocal, volumetric
from exciview.analysis.conditional import OrbitalCubeStore, compute_conditional_density
from exciview.data import ExcitonState
from exciview.io.abacus_lr import read_abacus_lr
from exciview.io.aims_parser import parse_control_for_cubes, parse_mulliken_requests
from exciview.io.libbse import convert_libbse_to_npz
from exciview.main import main as interactive
from exciview.report_cli import main as report_main, write_exciton_report
from exciview.run import RunMetadata
from test_abacus_lr import write_run as write_abacus_run
from test_conditional import CELL, LIF, _MemoryStore, _state
from test_libbse_io import FIXTURE, write_libbse_run
from test_mulliken import write_mulliken
from test_volumetric import working_directory

EXAMPLES = LIF.parents[1]
DEFINITION = "unrelaxed_difference_density_attachment_detachment"


def strong_state():
    # Squared amplitudes with masses 4/3 and 1/3. At k=0, c=0 the signed
    # marginal is 0.02 - 0.0358, despite the unit total signed norm.
    x2 = np.array([[[.01, .35], [.01, .23]], [[.12, .18], [.2, 4/3 - 1.1]]])
    y2 = np.array([[[.021, .04], [.0148, .03]], [[.05, .05], [.04, 1/3 - .2458]]])
    phase = np.exp(1j * np.arange(8).reshape(x2.shape))
    return _state((2, 1, 1), np.sqrt(x2) * phase, np.sqrt(y2) * phase.conj())


def tda_limit():
    x = np.array([1, 1j, -1, -1j, 0, 0, 0, 0]).reshape(2, 2, 2) / 2
    tda = _state((2, 1, 1), x)
    tda.weights = abs(x)**2
    return tda, _state((2, 1, 1), x, np.zeros_like(x))


def lif_orbitals():
    store = OrbitalCubeStore(LIF / "aims_export", geometry=LIF / "geometry.in")
    store.select_grid([(k, b) for k in range(1, 9) for b in range(4, 8)])
    grids = np.array([[store.read_orbital(k, b)[0] for b in range(4, 8)] for k in range(1, 9)])
    return store, grids.reshape(8, 4, -1)


def lif_state(index, mode="full"):
    return ExcitonState.from_libbse(LIF, index, 4, 7, bse_mode=mode)


class FullBSEAverageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def assert_fields(self, doc, state):
        self.assertEqual(doc["bse_approximation"], "full")
        self.assertEqual(doc["full_bse_density_definition"], DEFINITION)
        self.assertEqual(doc["normalization"], "promotion_number")
        self.assertEqual(doc["relaxation"], "unrelaxed")
        self.assertIs(doc["not_marginal_of_conditional_intensity"], True)
        x, y = state.coefficients, state.coefficients_y
        self.assertAlmostEqual(doc["x_norm2"], np.vdot(x, x).real, delta=1e-12)
        self.assertAlmostEqual(doc["y_norm2"], np.vdot(y, y).real, delta=1e-12)
        self.assertAlmostEqual(doc["promotion_number"], doc["x_norm2"] + doc["y_norm2"],
                               delta=1e-12)

    def test_strong_y_conditional_marginal_is_d1(self):
        state = strong_state()
        x, y = state.coefficients, state.coefficients_y
        self.assertAlmostEqual(np.vdot(y, y).real / np.vdot(x, x).real, .25, delta=1e-15)
        rng = np.random.default_rng(3)
        shape = (6, 6, 6)
        dv = np.linalg.det(CELL) / np.prod(shape)
        matrix = rng.normal(size=(2, 216, 4)) + 1j * rng.normal(size=(2, 216, 4))
        psi = np.linalg.qr(matrix)[0].transpose(0, 2, 1) / np.sqrt(dv)
        store = _MemoryStore(psi.reshape(2, 4, *shape))
        raw = np.empty(shape)
        for idx in np.ndindex(shape):
            result = compute_conditional_density(
                state, store, position=(np.array(idx) / shape) @ CELL, fix_particle="hole",
                min_node_ratio=0,
            )
            raw[idx] = result["document"]["raw_integral_angstrom_inv3"]
        # Integrating orthonormal free orbitals removes cross terms. Keep
        # coherence on the fixed coordinate in BOTH candidate densities.
        v, c = psi[:, :2], psi[:, 2:]
        xh = (abs(x.transpose(0, 2, 1) @ v.conj())**2).sum((0, 1))
        d1 = xh + (abs(y @ c.conj())**2).sum((0, 1))
        d2 = xh + (abs(y.transpose(0, 2, 1) @ v)**2).sum((0, 1))
        np.testing.assert_allclose(raw.ravel(), state.nk * d1, rtol=1e-12, atol=0)
        self.assertAlmostEqual(raw.sum() * dv / state.nk, 5/3, delta=1e-12)
        self.assertGreater(abs(raw.ravel() - state.nk * d2).max() / raw.max(), .05)

    def test_lif_conditional_with_exact_discrete_overlaps(self):
        store, psi = lif_orbitals()
        overlap = psi.conj() @ psi.transpose(0, 2, 1) * store.voxel_volume
        for index in (0, 3, 23):
            state = lif_state(index)
            x, y = state.coefficients, state.coefficients_y
            for particle in ("hole", "electron"):
                result = compute_conditional_density(state, store, fix_particle=particle,
                                                     position=(.31, 1.27, .53))
                fixed = result["arrays"]["fixed_orbital_values"]
                total = 0
                for k, values in enumerate(fixed):
                    if particle == "hole":
                        a = np.r_[y[k] @ values[3:].conj(), values[:3].conj() @ x[k]]
                        gram = overlap[k]
                    else:
                        a = np.r_[x[k] @ values[:1], values[1:] @ y[k]]
                        gram = overlap[k].T  # free hole uses conjugated orbitals
                    total += np.vdot(a, gram @ a).real
                raw = result["document"]["raw_integral_angstrom_inv3"]
                self.assertLessEqual(abs(raw - state.nk * total) / raw, 1e-12)

    def test_band_charge_positivity_and_signed_counterexample(self):
        state = strong_state()
        x, y = state.coefficients, state.coefficients_y
        w = reciprocal._state_weights(state)
        self.assertTrue(np.all(w >= 0))
        attachment = x.conj().transpose(0, 2, 1) @ x + y.transpose(0, 2, 1) @ y.conj()
        detachment = x @ x.conj().transpose(0, 2, 1) + y.conj() @ y.transpose(0, 2, 1)
        for block, axis in ((attachment, 1), (detachment, 2)):
            diagonal = block.diagonal(axis1=1, axis2=2)
            np.testing.assert_allclose(w.sum(axis) * (5/3), diagonal, atol=1e-15, rtol=0)
            self.assertAlmostEqual(diagonal.sum(), 5/3, delta=1e-12)
        delta = np.concatenate((w.sum(1), -w.sum(2)), axis=1) * (5/3)
        np.testing.assert_allclose(delta.sum(1), 0, atol=1e-12)
        signed = (abs(x)**2 - abs(y)**2).sum(1)
        self.assertAlmostEqual(signed.min(), -.0158, delta=1e-15)

    def test_gauge_and_y_sign_invariance_and_invalid_states(self):
        state = strong_state()
        x, y = state.coefficients, state.coefficients_y
        w = reciprocal._state_weights(state)
        phases = np.exp(2j * np.pi * np.random.default_rng(10).random((2, 4)))
        p = phases[:, :2, None] * phases[:, None, 2:].conj()
        gauged = _state(state.nk_grid, x * p, y * p.conj())
        np.testing.assert_allclose(reciprocal._state_weights(gauged), w, atol=1e-15, rtol=0)
        state.coefficients_y = -y
        np.testing.assert_array_equal(reciprocal._state_weights(state), w)
        for bad_x, bad_y in ((y, x), (x, y[:-1]), (x, None), (x, y * .8)):
            state.coefficients, state.coefficients_y = bad_x, bad_y
            with self.assertRaisesRegex(ValueError, "symplectic norm|both X and Y"):
                reciprocal._state_weights(state)

    def test_lif_subspace_rotation_and_real_space_regression(self):
        states = [lif_state(i) for i in range(3)]
        x = np.stack([s.coefficients.ravel() for s in states])
        y = np.stack([s.coefficients_y.ravel() for s in states])
        gram = x.conj() @ x.T - y.conj() @ y.T
        np.testing.assert_allclose(gram, np.eye(3), atol=1e-8, rtol=0)
        rng = np.random.default_rng(7)
        u = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0]
        rotated = [_state((2, 2, 2), a.reshape(8, 3, 1), b.reshape(8, 3, 1))
                   for a, b in zip(u.T @ x, u.T @ y)]

        def unnormalized(state):
            n = reciprocal.full_bse_fields(state)["promotion_number"]
            return reciprocal._state_weights(state) * n

        weights = sum(map(unnormalized, states))
        np.testing.assert_allclose(sum(map(unnormalized, rotated)), weights, atol=1e-12, rtol=0)
        # Only the subspace sum is invariant under a change of degenerate basis.
        self.assertGreater(abs(unnormalized(states[0]) - unnormalized(rotated[0])).max(), .1)
        self.assertAlmostEqual(weights.sum(), 3.0013467, delta=1e-6)
        self.assertAlmostEqual(np.vdot(y, y).real, .00067, delta=1e-5)  # D1 hole on conduction
        tda = sum(lif_state(i, "tda").weights for i in range(3))
        store, psi = lif_orbitals()
        diff = weights / weights.sum() - tda / tda.sum()
        for axis, orbitals, expected in ((1, psi[:, 3:], 7.2e-5), (2, psi[:, :3], 5.9e-5)):
            field = np.einsum("kb,kbr->r", diff.sum(axis), abs(orbitals)**2)
            self.assertAlmostEqual(abs(field).sum() * store.voxel_volume, expected, delta=.2 * expected)

    def test_lif_report_and_interactive_directory(self):
        state = lif_state(0)
        prefix = self.root / "lif"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(report_main([str(LIF), "0", str(prefix), "--retained-mass", "1",
                                          "--bse-mode", "full"]), 0)
        doc = json.loads(prefix.with_suffix(".json").read_text())
        self.assert_fields(doc, state)
        self.assertFalse(doc["subspace_aggregation"])
        self.assertEqual(doc["near_degenerate_states"], [1, 2])
        with np.load(prefix.with_suffix(".npz")) as data:
            x, y = state.coefficients, state.coefficients_y
            np.testing.assert_array_equal(data["coefficients_y_real"] + 1j*data["coefficients_y_imag"], y)
            np.testing.assert_allclose(data["x_weights"], abs(x)**2, rtol=1e-14)
            np.testing.assert_allclose(data["y_weights"], abs(y)**2, rtol=1e-14)
            n = doc["promotion_number"]
            self.assertAlmostEqual(data["y_weights"].sum() / n, 2.243e-4, delta=1e-7)
            np.testing.assert_allclose(data["weights"], (abs(x)**2 + abs(y)**2) / n, rtol=1e-14)
            for entry in doc["dominant_transitions"]:
                idx = (entry["k_index"], entry["valence_band"] - 4, entry["conduction_band"] - 7)
                for key in ("x_weight", "y_weight", "weight"):
                    self.assertEqual(entry[key], data[key + "s"][idx])
        buffer = io.StringIO()
        with patch("builtins.input", side_effect=["0", "", "5", "0"]), redirect_stdout(buffer):
            interactive([str(LIF), "--bse-mode", "full", "--spin", "singlet"])
        self.assertIn("normalized by N+.", buffer.getvalue())
        self.assertIn("Total Norm: 1.000000", buffer.getvalue())
        self.assertNotIn("[Error]", buffer.getvalue())

    def test_abacus_full_bse_rejected_before_path_prompts(self):
        for orbital_format, option in [("abacus", "2"), ("abacus", "4"), ("abacus-nao", "4")]:
            with self.subTest(orbital_format=orbital_format, option=option):
                output = io.StringIO()
                with patch("builtins.input", side_effect=["0", "", option, "0"]) as prompts:
                    with redirect_stdout(output):
                        interactive([str(LIF), "--bse-mode", "full", "--spin", "singlet",
                                     "--orbital-format", orbital_format])
                self.assertIn("[Error] ABACUS projections and densities require TDA.", output.getvalue())
                self.assertNotIn("Full-BSE: unrelaxed difference", output.getvalue())
                self.assertEqual([call.args[0] for call in prompts.call_args_list[2:]],
                                 ["Select: ", "Select: "])

    def test_bad_sources_fail_closed(self):
        run = self.root / "run"
        output = write_libbse_run(run, [[1.25, 0]], [[0, .75]])
        archive = self.root / "input.npz"
        convert_libbse_to_npz(run, archive, 2, 3, bse_mode="full")
        with np.load(archive) as data:
            arrays = dict(data)
        bad = self.root / "bad.npz"
        np.savez(bad, **dict(arrays, bse_approximation="tda"))
        with self.assertRaisesRegex(ValueError, "X and Y"):
            write_exciton_report(bad, 0, self.root / "bad-report", 1)
        with self.assertRaisesRegex(ValueError, "does not match the source"):
            write_exciton_report(archive, 0, self.root / "bad-report", 1, bse_mode="tda")
        del arrays["coefficients_y"]
        np.savez(bad, **arrays)
        with self.assertRaisesRegex(ValueError, "missing Y"):
            write_exciton_report(bad, 0, self.root / "bad-report", 1)
        (output / "Excitation_Amplitude_full_Y_singlet_0.dat").unlink()
        with self.assertRaisesRegex(ValueError, "MPI rank"):
            write_exciton_report(run, 0, self.root / "bad-report", 1, bse_mode="full")
        tda = self.root / "tda"
        write_libbse_run(tda, [[1, 0]])
        with (tda / "libbse.in").open("a") as f:
            f.write("bse_tda tda\n")
        for source, reason in ((tda, "bse_tda"), (FIXTURE, "ELSI requires TDA")):
            errors = io.StringIO()
            with redirect_stderr(errors):
                self.assertEqual(report_main([str(source), "0", str(self.root / "bad-report"),
                                              "--retained-mass", "1", "--bse-mode", "full"]), 1)
            self.assertIn(reason, errors.getvalue())
        self.assertFalse(list(self.root.glob("bad-report.*")))

    def test_abacus_full_is_inspection_only(self):
        run = self.root / "OUT.test"
        write_abacus_run(run, bse=True, full=True)
        with self.assertRaisesRegex(ValueError, "ABACUS LR/BSE"):
            write_exciton_report(run, 0, self.root / "unsupported", 1, bse_mode="full")
        lr = strong_state()
        lr.run_metadata = SimpleNamespace(source_kind="abacus_lr")
        for state in (lr, read_abacus_lr(run, 0, mode="full")):
            source_kind = state.run_metadata.source_kind
            for fn in (reciprocal.exciton_statistics, reciprocal.full_bse_fields,
                       mulliken.generate_mulliken_inputs, volumetric.generate_cube_inputs):
                with self.subTest(source=source_kind, function=fn.__name__), working_directory(self.root):
                    with self.assertRaisesRegex(ValueError, "ABACUS Full-BSE/LR"):
                        fn(state)

    def test_band_pure_retained_requests(self):
        state = strong_state()
        snippet = self.root / "cube_snippet.in"
        volumetric.generate_cube_inputs(state, .7, snippet)
        text = snippet.read_text()
        self.assertIn(f"# bse_approximation=full; definition={DEFINITION}; promotion_number=", text)
        hole, electron = text.split("# Electron")

        def requests(section):
            return {(int(k), int(b)) for b, k in re.findall(
                r"eigenstate_density (\d+)\s+cube kpoint (\d+)", section)}

        # Independently rank the k/band marginal masses in the strong fixture.
        self.assertEqual(requests(hole), {(2, 2), (1, 1), (2, 1)})
        self.assertEqual(requests(electron), {(1, 4), (2, 4)})
        self.assertEqual(parse_control_for_cubes(snippet), requests(hole) | requests(electron))

    def test_mulliken_and_tda_limit(self):
        tda, limit = tda_limit()
        self.assertIsNone(reciprocal.full_bse_fields(tda))
        np.testing.assert_allclose(reciprocal._state_weights(limit), tda.weights, atol=1e-15, rtol=0)
        for name, state in (("tda", tda), ("limit", limit), ("strong", strong_state()),
                            ("lif", lif_state(0))):
            out = self.root / name
            out.mkdir()
            snippet = out / "mulliken_snippet.in"
            mulliken.generate_mulliken_inputs(state, 1, snippet)
            if name != "tda":
                self.assertIn(f"definition={DEFINITION}", snippet.read_text())
            # Project each (k, band) onto its own atom, exposing both marginals.
            nb = state.nv + state.nc
            for sequence, (k, point) in enumerate(parse_mulliken_requests(snippet)):
                rows = {}
                for b in range(nb):
                    row = np.eye(state.nk * nb)[k * nb + b]
                    rows[state.v_start + b] = {i: (v, [v]) for i, v in enumerate(row, 1)}
                write_mulliken(out / f"mlk{sequence}", point, rows)
            result = mulliken.analyze_mulliken_output(
                state, str(out / "mlk{}"), 0, snippet, output_file=out / "out.dat",
                bundle_prefix=out / "out",
            )
            if name == "tda":
                baseline = result
            else:
                self.assert_fields(result["bundle"]["document"], state)
            if name == "limit":
                for key in ("hole_atoms", "electron_atoms", "hole_orbitals", "electron_orbitals"):
                    np.testing.assert_allclose(result[key], baseline[key], atol=1e-15, rtol=0)
            if name in ("strong", "lif"):
                w = abs(state.coefficients)**2 + abs(state.coefficients_y)**2
                w /= w.sum()
                np.testing.assert_allclose(result["hole_atoms"].reshape(-1, nb)[:, :state.nv],
                                           w.sum(2), atol=1e-15, rtol=0)
                np.testing.assert_allclose(result["electron_atoms"].reshape(-1, nb)[:, state.nv:],
                                           w.sum(1), atol=1e-15, rtol=0)

    def test_unit_voxel_cubes_and_tda_limit(self):
        tda, limit = tda_limit()
        states = (tda, limit, strong_state())
        # Eight disjoint unit-volume voxels make the orbital densities exact.
        densities = np.eye(8).reshape(2, 4, 2, 2, 2)
        for state in states:
            w = reciprocal._state_weights(state)
            for marginal, grids in ((w.sum(2), densities[:, :2]), (w.sum(1), densities[:, 2:])):
                rho = np.einsum("kb,kbxyz->xyz", marginal, grids)
                self.assertAlmostEqual(rho.sum(), 1., delta=1e-12)
                self.assertTrue(np.all(rho >= 0))
        if not volumetric.ASE_AVAILABLE:
            return
        from ase import Atoms
        from ase.io.cube import write_cube
        from ase.units import Bohr

        atoms = Atoms("H", cell=np.eye(3) * (2 * Bohr), pbc=True)
        pattern = str(self.root / "band{}_k{}.cube")
        for k, b in np.ndindex(2, 4):
            with open(pattern.format(b + 1, k + 1), "w") as file:
                write_cube(file, atoms, data=densities[k, b])
        for name, state in zip(("tda", "limit", "strong"), states):
            out = self.root / name
            out.mkdir()
            snippet = out / "cube_snippet.in"
            volumetric.generate_cube_inputs(state, 1, snippet)
            result = volumetric.sum_average_density(state, pattern, snippet, out, out / "out", "bohr^-3")
            doc = result["bundle"]["document"]
            if name != "tda":
                self.assert_fields(doc, state)
            with np.load(out / "out.npz") as data:
                for label in ("hole", "electron"):
                    field = data[label + "_density"]
                    self.assertTrue(np.all(field >= 0))
                    self.assertAlmostEqual(doc["integrals"][label], 1., delta=1e-12)
                    if name != "tda":
                        header = result[label]["output"].read_text().splitlines()[0]
                        self.assertIn("; fullbse=unrelaxed_difference_density; promotion_number=", header)
                    if name == "limit":
                        with np.load(self.root / "tda" / "out.npz") as base:
                            np.testing.assert_allclose(field, base[label + "_density"], atol=1e-15, rtol=0)
                    if name == "strong":
                        w = abs(state.coefficients)**2 + abs(state.coefficients_y)**2
                        expected = np.zeros((2, 4))
                        if label == "hole":
                            expected[:, :2] = w.sum(2)
                        else:
                            expected[:, 2:] = w.sum(1)
                        np.testing.assert_allclose(field.reshape(2, 4), expected / (5/3),
                                                   atol=1e-15, rtol=0)
        Path(pattern.format(4, 2)).unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Missing cube for band 4"):
            volumetric.sum_average_density(state, pattern, snippet, self.root / "incomplete")

    def test_lif_archive_menu_workflow(self):
        archive = self.root / "lif.npz"
        convert_libbse_to_npz(LIF, archive, 4, 7, bse_mode="full", states=[0])
        state = lif_state(0)
        log = io.StringIO()
        with working_directory(self.root), redirect_stdout(log):
            with patch("builtins.input", side_effect=["0", "1", "100", "3", "100", "0"]):
                interactive([str(archive)])
            for i, (_, point) in enumerate(parse_mulliken_requests("mulliken_snippet.in")):
                rows = {b: {1: (1., [1.])} for b in range(4, 8)}
                write_mulliken(f"mlk{i}", point, rows)
            answers = ["0", "2", "mlk{}", "0"]
            if volumetric.ASE_AVAILABLE:
                from ase import Atoms
                from ase.io.cube import write_cube

                store, psi = lif_orbitals()
                atoms = Atoms(numbers=store.geometry_atoms[0], positions=store.geometry_atoms[1],
                              cell=store.cell, pbc=True)
                for k, b in parse_control_for_cubes("cube_snippet.in"):
                    density = abs(psi[k-1, b-4].reshape(store.shape))**2
                    with open(f"band{b}_k{k}.cube", "w") as f:
                        write_cube(f, atoms, data=density, origin=store.origin)
                answers += ["4", "band{}_k{}.cube", "angstrom^-3"]
            with patch("builtins.input", side_effect=answers + ["5", "0"]):
                interactive([str(archive)])
        self.assertNotIn("[Error]", log.getvalue())
        self.assertEqual(log.getvalue().count("normalized by N+."), 5 if volumetric.ASE_AVAILABLE else 4)
        self.assert_fields(json.loads((self.root / "mulliken_state_0.json").read_text()), state)
        if volumetric.ASE_AVAILABLE:
            self.assert_fields(json.loads((self.root / "average_density_state_0.json").read_text()), state)
            w = abs(state.coefficients)**2 + abs(state.coefficients_y)**2
            with np.load(self.root / "average_density_state_0.npz") as data:
                for label, axis, bands in (("hole", 2, psi[:, :3]), ("electron", 1, psi[:, 3:])):
                    expected = np.einsum("kb,kbr->r", w.sum(axis) / w.sum(), abs(bands)**2)
                    # ASE writes six decimal places in scientific notation.
                    np.testing.assert_allclose(data[label + "_density"].ravel(), expected,
                                               atol=1e-15, rtol=6e-7)

    def test_tda_example_bytes(self):
        for name in ("mulliken", "average_density"):
            if name == "average_density" and not volumetric.ASE_AVAILABLE:
                continue
            source = EXAMPLES / name / "input"
            state = ExcitonState.from_run(RunMetadata.from_directory(source), 0)
            out = self.root / name
            out.mkdir()
            if name == "mulliken":
                mulliken.analyze_mulliken_output(
                    state, str(source / "bandmlk{:04d}.out"), 1001, source / "mulliken_snippet.in",
                    output_file=out / "mulliken.dat", bundle_prefix=out / "mulliken",
                )
            else:
                volumetric.sum_average_density(
                    state, str(source / "cube_*_eigenstate_density_{:05d}_spin_1_k_point_{:04d}.cube"),
                    source / "cube_snippet.in", out, out / "average-density", "bohr^-3",
                )
            expected = source.parent / "expected"
            # Python versions differ in ZIP64 headers. Serialize the committed
            # arrays with this interpreter and account for the linked file hash.
            ref = next(expected.glob("*.npz"))
            stream = io.BytesIO()
            with np.load(ref) as data:
                np.savez_compressed(stream, **data)
            old = hashlib.sha256(ref.read_bytes()).hexdigest()
            new = hashlib.sha256(stream.getvalue()).hexdigest()
            for path in expected.iterdir():
                reference = (stream.getvalue() if path == ref else
                             path.read_bytes().replace(old.encode(), new.encode()))
                self.assertEqual((out / path.name).read_bytes(), reference, path.name)

    def test_tda_report_payload_bytes(self):
        result = write_exciton_report(FIXTURE, 0, self.root / "report", 1)
        # Baseline serialization from 54103ae, excluding environment versions,
        # ZIP headers and the corresponding archive digest.
        with ZipFile(result["npz"]) as z:
            payload = b"".join(z.read(key) for key in z.namelist())
        self.assertEqual(hashlib.sha256(payload).hexdigest(),
                         "77a86b1eb6b78f55c42811eb3437bb17e8877d18426afbcd494ad634605a39ff")
        doc = json.loads(result["json"].read_bytes())
        doc["software"] = {}
        doc["arrays"]["sha256"] = ""
        encoded = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode()
        self.assertEqual(hashlib.sha256(encoded).hexdigest(),
                         "ca68ac6473cbccd7b533088504ea15d722f9f6405faf79c87c76cc504616bbf8")
