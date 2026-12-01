import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from ase.units import Bohr

from exciview.analysis.conditional import compute_conditional_density, load_conditional_state
from exciview.io.cube_tools import read_cube_grid, read_cube_grid_fast


ROOT = Path(__file__).resolve().parents[1]
LIF = ROOT / "examples" / "conditional_density"


class ExampleTests(unittest.TestCase):
    def test_average_density_example_has_visible_normalized_fields(self):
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

    def test_conditional_density_example_matches_localized_lif_reference(self):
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
            new_json, old_json = (json.loads(path.with_suffix(".json").read_text())
                                  for path in (actual, expected))
            self.assertLess(new_json["parseval_relative_error"], 1e-12)
            self.assertAlmostEqual(new_json["normalized_integral"], 1, delta=1e-12)
            self.assertAlmostEqual(new_json["descriptors"]["rms_radius_angstrom"], 2.46, delta=0.01)
            for manifest, prefix in ((new_json, actual), (old_json, expected)):
                self.assertEqual(manifest["arrays"].pop("sha256"), hashlib.sha256(
                    prefix.with_suffix(".npz").read_bytes()
                ).hexdigest())
            for key in ("raw_integral_angstrom_inv3", "normalized_integral", "node_relative_weight",
                        "parseval_relative_error", "cell_average_integral_angstrom_inv3"):
                np.testing.assert_allclose(new_json.pop(key), old_json.pop(key), atol=1e-12, rtol=1e-12)
            new_descriptors, old_descriptors = (doc.pop("descriptors") for doc in (new_json, old_json))
            centroid_key = "centroid_shift_angstrom"
            np.testing.assert_allclose(new_descriptors.pop(centroid_key), old_descriptors.pop(centroid_key),
                                       atol=1e-14, rtol=0)
            for key, value in old_descriptors.items():
                np.testing.assert_allclose(new_descriptors[key], value, rtol=1e-12, atol=1e-12)
            self.assertEqual(new_json, old_json)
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
