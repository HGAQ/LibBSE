import hashlib
import io
import json
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from exciview import __version__
from exciview._constants import BOHR_TO_ANGSTROM
from exciview.analysis.spectrum import (
    gaussian_absorption_spectrum,
    lorentzian_absorption_spectrum,
)
from exciview.analysis.volumetric import generate_cube_inputs
from exciview.data import Exciton, ExcitonState, KPoint
from exciview.io.cube_tools import _write_density_cube, read_cube_grid_fast
from exciview.main import main
from exciview.report_cli import main as report_main, write_exciton_report
from exciview.run import RunMetadata
from exciview.spectrum_cli import main as spectrum_main, write_spectrum_csv
from exciview.validate import main as validation_main, validate_run


CONTROL = """
xc pbe
k_grid 2 1 1
output bse_eigenvectors
neutral_excitation bse
bse_s_t singlet
state_lower_limit 2
state_upper_limit 3
"""

AIMS_OUTPUT = """
FHI-aims version      : 260824
Commit number         : abc123
Found k-point grid:         2         1         1
BSE eigenvectors will be saved.
calculating BSE singlet states
| Number of spin channels           :        1
The structure contains 2 atoms, and a total of 4.000 electrons.
| Number of k-points                             :       2
K-point: 1 at 0.000000 0.000000 0.000000 (in units of recip. lattice)
K-point: 2 at 0.500000 0.000000 0.000000 (in units of recip. lattice)
Periodic BSE calculation starts...
n_high_state= 3
n_low_state= 2
The volume of the cell is : 10.0
solve BSE matrix, dimension: 2
bse result TDA, lowest 20
Have a nice day.
"""

DIPOLES = """Eigenvalue(eV) Real(S_x) Imag(S_x) Abs(S_x) Real(S_y) Imag(S_y) Abs(S_y) Real(S_z) Imag(S_z) Abs(S_z)
2.0 1.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0
3.0 0.0 0.0 0.0 1.0 0.0 1.0 0.0 0.0 0.0
"""


def write_run(directory, aims_output=AIMS_OUTPUT):
    directory = Path(directory)
    (directory / "control.in").write_text(CONTROL)
    edge = np.cbrt(10.0) * BOHR_TO_ANGSTROM
    cell = "".join(f"lattice_vector {x} {y} {z}\n" for x, y, z in np.eye(3) * edge)
    (directory / "geometry.in").write_text(cell + "atom 0 0 0 Si\n")
    (directory / "aims.out").write_text(aims_output)
    (directory / "BSE_transition_dipole.dat").write_text(DIPOLES)
    header = [170915, -910910, 1, 2, 2, 2] + [0] * 10
    (directory / "bse_eigenvector.csc").write_bytes(
        struct.pack("<16q", *header)
        + struct.pack("<2q", 1, 2)
        + struct.pack("<2i", 1, 2)
        + struct.pack("<4d", 1.0, 0.0, 1.0, 0.0)
    )


def write_manifest(directory):
    directory = Path(directory)
    names = (
        "control.in", "geometry.in", "aims.out",
        "bse_eigenvector.csc", "BSE_transition_dipole.dat",
    )
    files = {}
    for name in names:
        data = (directory / name).read_bytes()
        files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    manifest = {
        "schema_version": 1,
        "name": "synthetic run",
        "metadata": {
            "aims_version": "260824", "k_grid": [2, 1, 1],
            "n_electrons": 4.0, "n_spin": 1,
            "valence_bands": [2], "conduction_bands": [3],
            "bse_channel": "singlet", "tda": True,
            "cell_volume_bohr3": 10.0, "dimension": 2,
        },
        "files": files,
        "eigenvector_norms": {"count": 2, "tolerance": 1e-12},
    }
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


class RunMetadataTests(unittest.TestCase):
    def test_reads_and_cross_checks_completed_run(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory)
            metadata = RunMetadata.from_directory(directory)
            self.assertEqual(metadata.aims_version, "260824")
            self.assertEqual(metadata.aims_commit, "abc123")
            self.assertEqual(metadata.k_grid, (2, 1, 1))
            self.assertEqual(metadata.k_points, ((0.0, 0.0, 0.0), (0.5, 0.0, 0.0)))
            self.assertEqual(metadata.k_weights, (0.5, 0.5))
            self.assertEqual(
                metadata.kpoint_records,
                (
                    KPoint(0, (0.0, 0.0, 0.0), 0.5),
                    KPoint(1, (0.5, 0.0, 0.0), 0.5),
                ),
            )
            state = ExcitonState.from_run(metadata, 0)
            self.assertEqual(state.get_k_coords(1), (0.5, 0.0, 0.0))
            self.assertEqual((state.v_start, state.c_start), (2, 3))
            self.assertEqual(float(state.weights.sum()), 1.0)
            self.assertEqual(metadata.valence_bands, (2,))
            self.assertEqual(metadata.conduction_bands, (3,))
            self.assertEqual((metadata.nk, metadata.nv, metadata.nc, metadata.dimension), (2, 1, 1, 2))
            self.assertEqual(metadata.cell_volume_bohr3, 10.0)

    def test_rejects_incomplete_or_shifted_run(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory, AIMS_OUTPUT.replace("Have a nice day.", ""))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                RunMetadata.from_directory(directory)

            write_run(directory, AIMS_OUTPUT.replace("0.500000", "0.250000"))
            with self.assertRaisesRegex(ValueError, "k-point order"):
                RunMetadata.from_directory(directory)

            write_run(directory)
            (Path(directory) / "geometry.in").unlink()
            with self.assertRaises(FileNotFoundError):
                RunMetadata.from_directory(directory)

    def test_cross_checks_native_channel_cell_volume_soc_and_tda_energies(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with_table = AIMS_OUTPUT.replace("lowest 20\n", "lowest 20\n ELSI_STDEVP\n 2.0000004D0\n 3.0\n *****\n")
            write_run(directory, with_table)
            control, output = directory / "control.in", directory / "aims.out"
            for flag in (".false.", "false"):
                control.write_text(CONTROL + f"include_spin_orbit {flag}\n")
                self.assertEqual(RunMetadata.from_directory(directory).bse_channel, "singlet")
            control.write_text(CONTROL + "include_spin_orbit .true.\n")
            with self.assertRaisesRegex(ValueError, "SOC"):
                RunMetadata.from_directory(directory)
            control.write_text(CONTROL)
            for changed, message in (
                (with_table.replace("calculating BSE singlet states", "calculating BSE triplet states"), "BSE channels"),
                (with_table.replace("cell is : 10.0", "cell is : 10.01"), "cell volumes"),
                (with_table.replace("2.0000004D0", "2.001D0"), "TDA eigenvalues"),
            ):
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    output.write_text(changed)
                    RunMetadata.from_directory(directory)

    def test_rejects_invalid_data_model_metadata(self):
        with self.assertRaisesRegex(ValueError, "positive integers"):
            ExcitonState(0, 2.0, 1, 1, (2, 1, 1))
        with self.assertRaisesRegex(ValueError, "k-point metadata"):
            ExcitonState(
                0,
                2,
                1,
                1,
                (2, 1, 1),
                (KPoint(1, (0.0, 0.0, 0.0), 0.5),
                 KPoint(0, (0.5, 0.0, 0.0), 0.5)),
            )

    def test_validates_golden_manifest_and_all_state_norms(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory)
            manifest = write_manifest(directory)
            result = validate_run(directory, manifest)
            self.assertEqual(result["dimension"], 2)
            self.assertEqual(result["max_norm_error"], 0.0)

            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(validation_main([directory, str(manifest)]), 0)
            self.assertIn("PASS: synthetic run", output.getvalue())

            geometry = Path(directory) / "geometry.in"
            geometry.write_text(geometry.read_text().replace("0 Si", "0 C "))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                validate_run(directory, manifest)

    def test_rejects_incomplete_manifest_and_external_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            write_run(directory)
            manifest_path = write_manifest(directory)
            manifest = json.loads(manifest_path.read_text())
            del manifest["metadata"]["k_grid"]
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Missing required metadata"):
                validate_run(directory, manifest_path)

            write_manifest(directory)
            outside = directory.parent / f"{directory.name}-external-geometry.in"
            try:
                outside.write_bytes((directory / "geometry.in").read_bytes())
                (directory / "geometry.in").unlink()
                (directory / "geometry.in").symlink_to(outside)
                with self.assertRaisesRegex(ValueError, "outside the run directory"):
                    validate_run(directory, manifest_path)
            finally:
                outside.unlink(missing_ok=True)

    def test_validates_average_density_golden_data_and_json_output(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            write_run(directory)
            manifest_path = write_manifest(directory)

            exciton = Exciton(0, 2, 1, 1, (2, 1, 1))
            exciton.v_start = 2
            exciton.c_start = 3
            exciton.load_from_aims(directory / "bse_eigenvector.csc")
            snippet = directory / "cube_snippet.in"
            generate_cube_inputs(exciton, 0.01, snippet)

            for index, (band, value) in enumerate(((2, 1.0), (3, 2.0)), start=1):
                path = directory / (
                    f"cube_{index:03d}_eigenstate_density_{band:05d}_"
                    "spin_1_k_point_0001.cube"
                )
                _write_density_cube(path, np.full((2, 2, 2), value), np.array([0.1, 0.2, 0.3]),
                                    np.eye(3), [1], np.array([[0.1, 0.2, 0.3]]), "synthetic")

            manifest = json.loads(manifest_path.read_text())
            for path in (snippet, *directory.glob("cube_*.cube")):
                data = path.read_bytes()
                manifest["files"][path.name] = {
                    "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()
                }
            _, header = read_cube_grid_fast(next(directory.glob("cube_*.cube")))
            manifest["average_density"] = {
                "state_index": 0,
                "retained_mass": 0.01,
                "density_unit": "angstrom^-3",
                "snippet": snippet.name,
                "cube_pattern": (
                    "cube_*_eigenstate_density_{:05d}_spin_1_k_point_{:04d}.cube"
                ),
                "expected": {
                    label: {
                        "full_weight": 1.0,
                        "retained_weight": 1.0,
                        "omitted_weight": 0.0,
                        "request_count": 1,
                        "shape": [2, 2, 2],
                        "origin": header.origin_angstrom.tolist(),
                        "spacing": header.voxel_vectors_angstrom.tolist(),
                        "data_sha256": hashlib.sha256(
                            np.full((2, 2, 2), value, dtype="<f8").tobytes()
                        ).hexdigest(),
                    }
                    for label, value in (("hole", 1.0), ("electron", 2.0))
                },
            }
            manifest_path.write_text(json.dumps(manifest))

            result = validate_run(directory, manifest_path)
            self.assertEqual(result["average_density"]["density_unit"], "angstrom^-3")
            self.assertEqual(result["average_density"]["hole"]["request_count"], 1)
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(
                    validation_main([str(directory), str(manifest_path), "--json"]), 0
                )
            json_result = json.loads(output.getvalue())
            self.assertEqual(json_result["schema_version"], 1)
            self.assertIn("average_density", json_result)

            cube_name = next(directory.glob("cube_*.cube")).name
            cube_record = manifest["files"].pop(cube_name)
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "not hash-pinned"):
                validate_run(directory, manifest_path)
            manifest["files"][cube_name] = cube_record

            manifest["average_densit"] = manifest["average_density"]
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Unsupported manifest field"):
                validate_run(directory, manifest_path)
            del manifest["average_densit"]

            manifest["average_density"]["unexpected"] = True
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "average-density manifest field"):
                validate_run(directory, manifest_path)
            del manifest["average_density"]["unexpected"]

            density_unit = manifest["average_density"].pop("density_unit")
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Missing required average-density"):
                validate_run(directory, manifest_path)
            manifest["average_density"]["density_unit"] = "electron_per_cell"
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "density_unit must be"):
                validate_run(directory, manifest_path)
            manifest["average_density"]["density_unit"] = density_unit

            manifest["average_density"]["expected"]["hole"]["data_sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "data SHA-256"):
                validate_run(directory, manifest_path)

    def test_golden_validation_checks_every_state_norm(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory)
            path = Path(directory) / "bse_eigenvector.csc"
            data = bytearray(path.read_bytes())
            data[-16:] = struct.pack("<2d", 0.5, 0.0)
            path.write_bytes(data)
            manifest = write_manifest(directory)
            with self.assertRaisesRegex(ValueError, "normalization"):
                validate_run(directory, manifest)

    def test_writes_gaussian_and_lorentzian_spectrum_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory)
            energies = np.array([2.0, 3.0])
            dipoles = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
            cases = (
                ("gaussian", "x", gaussian_absorption_spectrum, 0),
                ("lorentzian", "y", lorentzian_absorption_spectrum, 1),
            )
            for broadening, axis, function, axis_index in cases:
                with self.subTest(broadening=broadening, axis=axis):
                    output = Path(directory) / f"{broadening}.csv"
                    result = write_spectrum_csv(
                        directory, output, broadening, 0.2, 1.0, 3.0,
                        step_eV=1.0, axis=axis,
                    )
                    text = output.read_text()
                    rows = text.split("energy_eV,epsilon2\n", 1)[1]
                    data = np.loadtxt(io.StringIO(rows), delimiter=",")
                    np.testing.assert_allclose(data[:, 0], [1.0, 2.0, 3.0])
                    expected = function(
                        energies, dipoles, [1.0, 2.0, 3.0], 0.2,
                        n_kpoints=2, cell_volume_bohr3=10.0, axis=axis_index,
                    )
                    np.testing.assert_allclose(data[:, 1], expected, rtol=1e-13)
                    self.assertEqual(result["point_count"], 3)
                    self.assertIn("# schema_version=1", text)
                    self.assertIn(f"# exciview_version={__version__}\n", text)
                    self.assertIn(f"# broadening={broadening}", text)
                    self.assertIn("# energy_min_eV=1", text)
                    self.assertIn("# energy_max_eV=3", text)
                    self.assertIn("# step_eV=1", text)
                    self.assertIn(f"# axis={axis}", text)
                    self.assertIn("# transition_dipole_sha256=", text)
                    with self.assertRaisesRegex(ValueError, "already exists"):
                        write_spectrum_csv(
                            directory, output, broadening, 0.2, 1.0, 3.0,
                            step_eV=1.0, axis=axis,
                        )

    def test_writes_versioned_exciton_json_npz_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            write_run(directory)
            prefix = directory / "state-0"
            result = write_exciton_report(directory, 0, prefix, 0.9)
            document = json.loads(result["json"].read_text())
            self.assertEqual(document["schema_version"], 1)
            self.assertEqual(document["kind"], "periodic_bse_exciton")
            self.assertEqual(document["selection"]["count"], 1)
            self.assertEqual(document["selection"]["retained_mass"], 1.0)
            self.assertEqual(document["state"]["excitation_energy_eV"], 2.0)
            self.assertEqual(document["oscillator_strength"]["status"], "unavailable")
            with np.load(result["npz"]) as arrays:
                self.assertEqual(arrays["weights"].shape, (2, 1, 1))
                np.testing.assert_allclose(arrays["k_weights"], [1.0, 0.0])
                np.testing.assert_allclose(arrays["excitation_energies_eV"], [2.0, 3.0])
            with self.assertRaisesRegex(ValueError, "already exists"):
                write_exciton_report(directory, 0, prefix, 0.9)

            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(
                    report_main([
                        str(directory), "0", str(prefix),
                        "--retained-mass", "0.9", "--force",
                    ]),
                    0,
                )
            self.assertIn("retained 1", output.getvalue())

    def test_spectrum_force_protects_inputs_and_refuses_dangling_symlinks(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_run(directory)
            control = directory / "control.in"
            original = control.read_bytes()
            alias = directory / "control.csv"
            alias.symlink_to(control)
            dangling = directory / "dangling.csv"
            target = directory / "missing.csv"
            dangling.symlink_to(target)
            options = ["--broadening", "lorentzian", "--width", "0.2", "--energy-min", "1",
                       "--energy-max", "3", "--axis", "x", "--force"]
            for output, message in ((control, "overlaps an input"), (alias, "overlaps an input"),
                                    (dangling, "not a regular file")):
                with self.subTest(output=output.name), redirect_stderr(io.StringIO()) as error:
                    self.assertEqual(spectrum_main([str(directory), str(output), *options]), 1)
                    self.assertIn(message, error.getvalue())
            self.assertEqual(control.read_bytes(), original)
            self.assertTrue(dangling.is_symlink())
            self.assertFalse(target.exists())
            output = directory / "nested" / "spectra" / "spectrum.csv"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(spectrum_main([str(directory), str(output), *options]), 0)
            self.assertTrue(output.is_file())

    def test_spectrum_is_invariant_to_regular_k_point_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "spectrum.csv"
            args = (directory, path, "gaussian", 0.2, 1., 3.)
            write_run(directory)
            write_spectrum_csv(*args)
            expected = path.read_bytes()
            write_run(directory, AIMS_OUTPUT.replace("at 0.000000", "at -0.500000")
                      .replace("at 0.500000", "at 0.000000"))
            write_spectrum_csv(*args, force=True)
            self.assertEqual(path.read_bytes(), expected)

    def test_report_accepts_reordered_native_k_points_and_flags_degeneracy(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_run(directory, AIMS_OUTPUT.replace("at 0.000000", "at -0.500000")
                      .replace("at 0.500000", "at 0.000000"))
            (directory / "BSE_transition_dipole.dat").write_text(DIPOLES.replace("3.0 0.0", "2.00005 0.0"))
            report = write_exciton_report(directory, 0, directory / "nested" / "report", 1)
            document = report["document"]
            self.assertTrue(document["degeneracy_warning"])
            self.assertEqual(document["near_degenerate_states"], [1])
            self.assertFalse(document["subspace_aggregation"])
            with np.load(report["npz"]) as arrays:
                np.testing.assert_array_equal(arrays["kpoint_coordinates"][:, 0], [-0.5, 0.0])
                np.testing.assert_array_equal(arrays["k_weights"], [1.0, 0.0])

    def test_report_flags_degeneracy_from_native_log_without_dipoles(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_run(directory, AIMS_OUTPUT.replace("lowest 20\n", "lowest 20\n 2.0\n 2.00005\n"))
            (directory / "BSE_transition_dipole.dat").unlink()
            report = write_exciton_report(directory, 0, directory / "report", 1)
            self.assertEqual(report["document"]["near_degenerate_states"], [1])
            with np.load(report["npz"]) as arrays:
                np.testing.assert_array_equal(arrays["excitation_energies_eV"], [2.0, 2.00005])
                self.assertNotIn("transition_dipoles_real", arrays)

    def test_interactive_average_density_reports_missing_snippet(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory)
            inputs = ["0", "4", directory, "bohr^-3", "0"]
            output = io.StringIO()
            with patch("builtins.input", side_effect=inputs), redirect_stderr(output):
                main([directory])
            self.assertIn("[Error] Missing cube_snippet.in", output.getvalue())

    def test_report_rejects_transition_dipole_state_count_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            for rows in (DIPOLES.splitlines()[:2], DIPOLES.splitlines() + DIPOLES.splitlines()[1:2]):
                with self.subTest(state_rows=len(rows) - 1):
                    write_run(directory)
                    (directory / "BSE_transition_dipole.dat").write_text("\n".join(rows) + "\n")
                    with self.assertRaisesRegex(ValueError, "state count.*BSE dimension"):
                        write_exciton_report(directory, 0, directory / "state", 0.9)

    def test_spectrum_cli_exports_average_axis(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory)
            output_file = Path(directory) / "spectrum.csv"
            output = io.StringIO()
            arguments = [
                directory, str(output_file), "--broadening", "gaussian",
                "--width", "0.2", "--energy-min", "1", "--energy-max", "3",
                "--step", "1", "--axis", "average",
            ]
            with redirect_stdout(output):
                self.assertEqual(spectrum_main(arguments), 0)
            self.assertIn("Wrote 3 points", output.getvalue())
            self.assertIn("# axis=average", output_file.read_text())
            with self.assertRaisesRegex(ValueError, "energy-max"):
                write_spectrum_csv(
                    directory, Path(directory) / "invalid.csv", "gaussian",
                    0.2, 3.0, 3.0, axis="average",
                )
            with self.assertRaisesRegex(ValueError, "axis"):
                write_spectrum_csv(
                    directory, Path(directory) / "invalid.csv", "gaussian",
                    0.2, 1.0, 3.0, axis="diagonal",
                )

    def test_cli_uses_detected_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory)
            output = io.StringIO()
            with patch("builtins.input", side_effect=[directory, "0", "0"]), redirect_stdout(output):
                main([])
            self.assertIn("Detected (2, 1, 1) grid, 1 valence × 1 conduction", output.getvalue())


if __name__ == "__main__":
    unittest.main()
