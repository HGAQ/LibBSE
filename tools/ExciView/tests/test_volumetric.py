import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from exciview.analysis.volumetric import generate_cube_inputs, sum_average_density
from exciview.data import Exciton
from exciview.io.aims_parser import parse_control_for_cubes
from exciview.io.cube_tools import _write_density_cube, read_cube_grid_fast


@contextmanager
def working_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def make_exciton():
    exciton = Exciton(4, nk=2, nv=1, nc=1, nk_grid=(2, 1, 1))
    exciton.v_start = 2
    exciton.c_start = 3
    exciton.weights = np.array([[[0.75]], [[0.25]]])
    return exciton


def write_density(
    path,
    value,
    origin=(0.1, 0.2, 0.3),
    shape=(2, 3, 4),
    cell=(4.0, 5.0, 6.0),
    position=(0.4, 0.5, 0.6),
):
    _write_density_cube(path, np.full(shape, value, dtype=float), np.array(origin),
                        np.diag(np.divide(cell, shape)), [1], np.array([position]), "synthetic")


def write_requested_cubes(directory):
    values = {(1, 2): 1.0, (2, 2): 3.0, (1, 3): 2.0, (2, 3): 6.0}
    for (kpoint, band), value in values.items():
        write_density(
            Path(directory) /
            f"cube_A_eigenstate_density_{band:05d}_spin_1_k_point_{kpoint:04d}.cube",
            value,
        )


class AverageDensityTests(unittest.TestCase):
    def test_maps_requests_conserves_weights_and_writes_expected_averages(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            exciton = make_exciton()
            snippet = directory / "cube_snippet.in"
            generation = generate_cube_inputs(exciton, 1.0, snippet)
            self.assertEqual(generation["hole_full_weight"], 1.0)
            self.assertEqual(generation["hole_retained_weight"], 1.0)
            self.assertEqual(generation["hole_omitted_weight"], 0.0)
            self.assertEqual(generation["electron_retained_weight"], 1.0)
            self.assertEqual(
                parse_control_for_cubes(snippet),
                {(1, 2), (2, 2), (1, 3), (2, 3)},
            )
            write_requested_cubes(directory)
            pattern = str(
                directory /
                "cube_*_eigenstate_density_{:05d}_spin_1_k_point_{:04d}.cube"
            )
            with working_directory(directory):
                report = sum_average_density(
                    exciton,
                    pattern,
                    snippet,
                    bundle_prefix=directory / "scan_0.5",
                    density_unit="angstrom^-3",
                )

            self.assertEqual(report["hole"]["full_weight"], 1.0)
            self.assertEqual(report["hole"]["retained_weight"], 1.0)
            self.assertEqual(report["hole"]["omitted_weight"], 0.0)
            self.assertEqual(report["electron"]["retained_weight"], 1.0)
            hole, header = read_cube_grid_fast(directory / "avg_hole_state_4.cube")
            electron, other = read_cube_grid_fast(
                directory / "avg_elec_state_4.cube"
            )
            np.testing.assert_allclose(hole, 1.5)
            np.testing.assert_allclose(electron, 3.0)
            np.testing.assert_allclose(header.origin_angstrom, [0.1, 0.2, 0.3], atol=1e-6)
            np.testing.assert_allclose(other.origin_angstrom, header.origin_angstrom)
            np.testing.assert_allclose(other.voxel_vectors_angstrom, header.voxel_vectors_angstrom)
            self.assertIn(
                "retained_weight=1",
                (directory / "avg_hole_state_4.cube").read_text().splitlines()[0],
            )
            bundle = report["bundle"]["document"]
            self.assertEqual(bundle["density_unit"], "angstrom^-3")
            self.assertAlmostEqual(bundle["integrals"]["hole"], 180.0, places=4)
            self.assertAlmostEqual(bundle["integrals"]["electron"], 360.0, places=4)
            self.assertEqual(report["bundle"]["json"].name, "scan_0.5.json")
            self.assertEqual(report["bundle"]["npz"].name, "scan_0.5.npz")
            with np.load(report["bundle"]["npz"]) as arrays:
                np.testing.assert_allclose(arrays["hole_density"], 1.5)
                np.testing.assert_allclose(arrays["electron_density"], 3.0)
            alias = directory / "scan_0.7.npz"
            alias.symlink_to(snippet)
            with self.assertRaisesRegex(ValueError, "overlaps an input"):
                sum_average_density(
                    exciton, pattern, snippet, output_directory=directory,
                    bundle_prefix=directory / "scan_0.7", density_unit="angstrom^-3", force=True,
                )
            self.assertTrue(alias.is_symlink())
            original = (directory / "avg_hole_state_4.cube").read_bytes()
            with self.assertRaisesRegex(ValueError, "output already exists"):
                sum_average_density(
                    exciton, pattern, snippet, output_directory=directory
                )
            self.assertEqual((directory / "avg_hole_state_4.cube").read_bytes(), original)

    def test_reports_truncated_weight_and_rejects_unnormalized_input(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            exciton = make_exciton()
            snippet = directory / "cube_snippet.in"
            report = generate_cube_inputs(exciton, 0.3, snippet)
            self.assertEqual(report["retained_mass_target"], 0.3)
            self.assertEqual(report["hole_full_weight"], 1.0)
            self.assertEqual(report["hole_retained_weight"], 0.75)
            self.assertEqual(report["hole_omitted_weight"], 0.25)
            self.assertEqual(report["electron_retained_weight"], 0.75)
            self.assertEqual(report["electron_omitted_weight"], 0.25)

            write_requested_cubes(directory)
            pattern = str(
                directory /
                "cube_*_eigenstate_density_{:05d}_spin_1_k_point_{:04d}.cube"
            )
            with working_directory(directory):
                summed = sum_average_density(exciton, pattern, snippet)
            self.assertEqual(summed["hole"]["full_weight"], 1.0)
            self.assertEqual(summed["hole"]["retained_weight"], 0.75)
            self.assertEqual(summed["hole"]["omitted_weight"], 0.25)

            exciton.weights *= 0.9
            with self.assertRaisesRegex(ValueError, "normalized"):
                generate_cube_inputs(exciton, 0.2, Path(directory) / "invalid.in")

    def test_missing_cube_fails_before_writing_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            exciton = make_exciton()
            snippet = directory / "cube_snippet.in"
            generate_cube_inputs(exciton, 1.0, snippet)
            write_requested_cubes(directory)
            missing = directory / "cube_A_eigenstate_density_00003_spin_1_k_point_0002.cube"
            missing.unlink()
            pattern = str(
                directory /
                "cube_*_eigenstate_density_{:05d}_spin_1_k_point_{:04d}.cube"
            )
            with working_directory(directory):
                with self.assertRaisesRegex(FileNotFoundError, "Missing cube"):
                    sum_average_density(exciton, pattern, snippet)
            self.assertFalse((directory / "avg_hole_state_4.cube").exists())
            self.assertFalse((directory / "avg_elec_state_4.cube").exists())

    def test_grid_mismatch_and_ambiguous_mapping_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            exciton = make_exciton()
            snippet = directory / "cube_snippet.in"
            generate_cube_inputs(exciton, 1.0, snippet)
            write_requested_cubes(directory)
            mismatched = directory / "cube_A_eigenstate_density_00003_spin_1_k_point_0002.cube"
            write_density(mismatched, 0.0)
            pattern = str(
                directory /
                "cube_*_eigenstate_density_{:05d}_spin_1_k_point_{:04d}.cube"
            )
            with working_directory(directory):
                with self.assertRaisesRegex(ValueError, "identically zero"):
                    sum_average_density(exciton, pattern, snippet)
            self.assertFalse((directory / "avg_hole_state_4.cube").exists())

            write_density(mismatched, -1.0)
            with working_directory(directory):
                with self.assertRaisesRegex(ValueError, "negative values"):
                    sum_average_density(exciton, pattern, snippet)
            self.assertFalse((directory / "avg_hole_state_4.cube").exists())

            for invalid_value in (np.nan, np.inf):
                with self.subTest(invalid_value=invalid_value):
                    write_density(mismatched, invalid_value)
                    with working_directory(directory):
                        with self.assertRaisesRegex(ValueError, "Invalid Gaussian cube data"):
                            sum_average_density(exciton, pattern, snippet)
                    self.assertFalse((directory / "avg_hole_state_4.cube").exists())

            mismatches = (
                {"origin": (0.2, 0.2, 0.3)},
                {"shape": (2, 3, 5)},
                {"cell": (4.1, 5.0, 6.0)},
                {"position": (0.5, 0.5, 0.6)},
            )
            for kwargs in mismatches:
                with self.subTest(kwargs=kwargs):
                    write_density(mismatched, 6.0, **kwargs)
                    with working_directory(directory):
                        with self.assertRaisesRegex(ValueError, "grid/atoms differ"):
                            sum_average_density(exciton, pattern, snippet)
                    self.assertFalse((directory / "avg_hole_state_4.cube").exists())

            write_density(mismatched, 6.0)
            duplicate = directory / "cube_B_eigenstate_density_00002_spin_1_k_point_0001.cube"
            write_density(duplicate, 1.0)
            with working_directory(directory):
                with self.assertRaisesRegex(ValueError, "Ambiguous cube mapping"):
                    sum_average_density(exciton, pattern, snippet)

    def test_rejects_duplicate_or_out_of_active_space_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            duplicate = directory / "duplicate.in"
            duplicate.write_text(
                "output cube eigenstate_density 2\n cube kpoint 1\n"
                "output cube eigenstate_density 2\n cube kpoint 1\n"
            )
            with self.assertRaisesRegex(ValueError, "duplicate"):
                parse_control_for_cubes(duplicate)

            orphan = directory / "orphan.in"
            orphan.write_text("cube kpoint 1\n")
            with self.assertRaisesRegex(ValueError, "Orphan"):
                parse_control_for_cubes(orphan)

            unpaired = directory / "unpaired.in"
            unpaired.write_text("output cube eigenstate_density 2\n")
            with self.assertRaisesRegex(ValueError, "missing its k-point"):
                parse_control_for_cubes(unpaired)

            snippet = directory / "unknown.in"
            snippet.write_text(
                "output cube eigenstate_density 99\n cube kpoint 1\n"
                "output cube eigenstate_density 3\n cube kpoint 1\n"
            )
            with self.assertRaisesRegex(ValueError, "active BSE space"):
                sum_average_density(make_exciton(), "unused_{}_{}.cube", snippet)

            overlapping = make_exciton()
            overlapping.c_start = overlapping.v_start
            with self.assertRaisesRegex(ValueError, "active band ranges overlap"):
                generate_cube_inputs(overlapping, 0.2, directory / "overlap.in")


if __name__ == "__main__":
    unittest.main()
