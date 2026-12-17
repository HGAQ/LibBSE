import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from exciview.analysis.conditional import compute_conditional_density, load_conditional_state
from exciview.io.cube_tools import read_cube_grid, read_cube_grid_fast


ROOT = Path(__file__).resolve().parents[1]
LIF = ROOT / "examples" / "conditional_density"


class ExampleTests(unittest.TestCase):
    def assert_json_matches(self, actual, expected, path="$"):
        self.assertIs(type(actual), type(expected), path)
        if isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys(), path)
            for key, value in expected.items():
                self.assert_json_matches(actual[key], value, f"{path}.{key}")
        elif isinstance(expected, list):
            self.assertEqual(len(actual), len(expected), path)
            for index, value in enumerate(expected):
                self.assert_json_matches(actual[index], value, f"{path}[{index}]")
        elif isinstance(expected, float):
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12,
                                       equal_nan=False, err_msg=path)
        else:
            self.assertEqual(actual, expected, path)

    def test_json_comparison_tolerates_roundoff_and_checks_metadata(self):
        norm = 0.9248263245170716
        expected = {"orbital_norms": [norm], "states": [0, 1], "checked": True}
        for rounded in (math.nextafter(norm, -math.inf), 0.9248263245170714):
            with self.subTest(rounded=rounded):
                self.assert_json_matches({**expected, "orbital_norms": [rounded]}, expected)
        for changes in ({"orbital_norms": [norm + 1e-9]}, {"states": [1, 0]},
                        {"states": [0, True]}, {"states": [0, 1.0]}, {"checked": 1}):
            with self.subTest(changes=changes), self.assertRaises(AssertionError):
                self.assert_json_matches({**expected, **changes}, expected)

    def test_mgo_examples_match_expected_bundle_contracts(self):
        with tempfile.TemporaryDirectory() as temporary:
            for example, filename in (("mulliken", "mulliken"), ("average_density", "average-density")):
                with self.subTest(example=example):
                    if example == "average_density" and find_spec("ase") is None:
                        self.skipTest("ASE is required for average density")
                    source = ROOT / "examples" / example
                    run = Path(temporary) / example
                    result = subprocess.run([sys.executable, str(source / "run.py"), str(run)],
                                            env={**os.environ, "PYTHONPATH": str(ROOT)},
                                            capture_output=True, text=True, timeout=20)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    actual = run / filename
                    expected = source / "expected" / filename
                    new, old = (json.loads(path.with_suffix(".json").read_text())
                                for path in (actual, expected))
                    self.assertEqual(new["approximation"], "diagonal_band_approximation")
                    self.assertIs(new["incoherent_marginal"], True)
                    for document, path in ((new, actual), (old, expected)):
                        digest = hashlib.sha256(path.with_suffix(".npz").read_bytes()).hexdigest()
                        self.assertEqual(document["arrays"].pop("sha256"), digest)
                    self.assert_json_matches(new, old)
                    if example == "average_density":
                        for particle, integral in old["integrals"].items():
                            self.assertAlmostEqual(new["integrals"][particle], integral, delta=1e-12)
                        key = "voxel_volume_angstrom3"
                        self.assertAlmostEqual(new["grid"][key], old["grid"][key], delta=1e-12)
                    with np.load(actual.with_suffix(".npz")) as current, np.load(
                        expected.with_suffix(".npz")
                    ) as reference:
                        self.assertEqual(set(current.files), set(reference.files))
                        for key in reference.files:
                            np.testing.assert_allclose(current[key], reference[key], rtol=1e-12, atol=1e-12)

    @unittest.skipUnless(find_spec("ase"), "ASE is required for average density")
    def test_average_density_example_has_visible_normalized_fields(self):
        from ase.units import Bohr

        expected = ROOT / "examples" / "average_density" / "expected"
        fields = []
        for name in ("avg_hole_state_0.cube", "avg_elec_state_0.cube"):
            path = expected / name
            self.assertTrue(path.is_file(), f"Missing example output: {path}")
            data, atoms, origin, spacing = read_cube_grid(path)
            self.assertGreaterEqual(min(data.shape), 24)
            self.assertGreater(float(data.max()), 0.0)
            self.assertGreater(float(np.ptp(data)), 0.5 * float(data.max()))
            visible = data > 0.2 * data.max()
            self.assertGreater(int(visible.sum()), 8)
            self.assertLess(int(visible.sum()), data.size // 2)
            integral = float(data.sum() * abs(np.linalg.det(spacing)) / Bohr**3)
            self.assertAlmostEqual(integral, 1.0, places=4)
            atom_grid = np.rint(
                np.linalg.solve(spacing.T, (atoms.positions - origin).T).T
            ).astype(int) % np.array(data.shape)
            atom_values = np.array([data[tuple(index)] for index in atom_grid])
            mg = atom_values[atoms.numbers == 12].mean()
            oxygen = atom_values[atoms.numbers == 8].mean()
            if "hole" in name:
                self.assertGreater(oxygen, 100 * mg)
            else:
                self.assertGreater(mg, 100 * oxygen)
            fields.append(data)
        self.assertFalse(np.allclose(fields[0], fields[1]))

    def test_mulliken_example_is_mgo_and_closes(self):
        expected = ROOT / "examples" / "mulliken" / "expected" / "mulliken.npz"
        self.assertTrue(expected.is_file(), f"Missing example output: {expected}")
        with np.load(expected) as arrays:
            np.testing.assert_array_equal(arrays["atom_ids"], np.arange(1, 9))
            self.assertAlmostEqual(float(arrays["hole_atoms"].sum()), 1.0)
            self.assertAlmostEqual(float(arrays["electron_atoms"].sum()), 1.0)
            self.assertGreater(float(arrays["hole_atoms"][4:].sum()), 0.8)
            self.assertGreater(float(arrays["electron_atoms"][:4].sum()), 0.7)
            np.testing.assert_allclose(
                arrays["hole_orbitals"].sum(axis=1), arrays["hole_atoms"]
            )
            np.testing.assert_allclose(
                arrays["electron_orbitals"].sum(axis=1), arrays["electron_atoms"]
            )

    def test_conditional_density_example_matches_degenerate_lif_reference(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = subprocess.run(
                [sys.executable, str(LIF / "run.py"), temporary],
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(
                result.returncode, 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )
            actual = Path(temporary) / "conditional-density"
            expected = LIF / "expected" / "conditional-density"
            with np.load(actual.with_suffix(".npz"), allow_pickle=False) as new, np.load(
                expected.with_suffix(".npz"), allow_pickle=False
            ) as old:
                self.assertEqual(set(new.files), set(old.files))
                for key in old.files:
                    np.testing.assert_allclose(new[key], old[key], rtol=1e-12, atol=1e-12)
                integral = new["density"].mean() * abs(np.linalg.det(new["cell_angstrom"]))
                self.assertAlmostEqual(integral, 1, delta=1e-12)
                self.assertEqual(set(new["atom_numbers"]), {3, 9})
                np.testing.assert_array_equal(new["states"], [0, 1, 2])
                # Swapping the second and third primitive axes exchanges Cartesian y and z.
                np.testing.assert_allclose(new["density"], new["density"].swapaxes(1, 2),
                                           atol=1e-9, rtol=0)
            new_json, old_json = (json.loads(path.with_suffix(".json").read_text())
                                  for path in (actual, expected))
            self.assertLess(new_json["parseval_relative_error"], 1e-12)
            self.assertAlmostEqual(new_json["normalized_integral"], 1, delta=1e-12)
            self.assertEqual(new_json["states"], [0, 1, 2])
            self.assertAlmostEqual(new_json["descriptors"]["rms_radius_angstrom"], 2.018, delta=0.001)
            centroid = new_json["descriptors"]["centroid_shift_angstrom"]
            self.assertAlmostEqual(centroid[1], centroid[2], delta=1e-9)
            for manifest, prefix in ((new_json, actual), (old_json, expected)):
                self.assertEqual(manifest["arrays"].pop("sha256"), hashlib.sha256(
                    prefix.with_suffix(".npz").read_bytes()
                ).hexdigest())
            self.assert_json_matches(new_json, old_json)
            np.testing.assert_allclose(centroid, old_json["descriptors"]["centroid_shift_angstrom"],
                                       atol=1e-14, rtol=0)
            density, header = read_cube_grid_fast(actual.with_suffix(".cube"))
            old_density, old_header = read_cube_grid_fast(expected.with_suffix(".cube"))
            np.testing.assert_allclose(density, old_density, atol=1e-12, rtol=1e-12)
            for key in ("origin_angstrom", "voxel_vectors_angstrom", "atom_positions_angstrom"):
                np.testing.assert_allclose(getattr(header, key), getattr(old_header, key),
                                           atol=1e-12, rtol=1e-12)
            np.testing.assert_array_equal(header.atom_numbers, old_header.atom_numbers)
            self.assertEqual(density.shape, (16, 16, 16))
            self.assertIn("density_unit=bohr^-3", header.comments)
            self.assertLess(int(np.count_nonzero(density > 0.2 * density.max())), density.size // 8)

    def test_real_lif_nodal_guard_full_bse_and_fixed_electron(self):
        source = LIF / "input"
        orbitals = source / "aims_export"
        tda = load_conditional_state(source, 0, spin="singlet", bse_mode="tda", v_start=4, c_start=7)
        with self.assertRaisesRegex(ValueError, "Fixed position has negligible orbital weight"):
            compute_conditional_density(tda, orbitals, fix_particle="hole", atom_index=2)
        with self.assertWarnsRegex(RuntimeWarning, "near-degenerate companions"):
            single = compute_conditional_density(tda, orbitals, atom_index=2, offset=(0.25, 0, 0))
        single_report = single["document"]
        self.assertEqual((single_report["state"], single_report["states"]), (0, [0]))
        self.assertEqual(single_report["near_degenerate_states"], [1, 2])
        self.assertAlmostEqual(single_report["descriptors"]["rms_radius_angstrom"], 2.46157, delta=1e-5)
        self.assertAlmostEqual(single_report["raw_integral_angstrom_inv3"], 0.11317849, delta=1e-8)
        density = single["arrays"]["density"]
        self.assertGreater(np.max(np.abs(density - density.swapaxes(1, 2))), 0.08)
        full = load_conditional_state(source, 0, spin="singlet", bse_mode="full", v_start=4, c_start=7)
        for exciton, particle, atom, offset in ((full, "hole", 2, (0.25, 0, 0)),
                                                (tda, "electron", 1, None)):
            with self.subTest(mode=exciton.bse_approximation, particle=particle):
                result = compute_conditional_density(
                    exciton, orbitals, fix_particle=particle, atom_index=atom, offset=offset
                )
                report = result["document"]
                self.assertEqual(report["bse_approximation"], exciton.bse_approximation)
                self.assertEqual(report["fix_particle"], particle)
                self.assertLess(report["parseval_relative_error"], 1e-12)
                self.assertAlmostEqual(report["normalized_integral"], 1, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
