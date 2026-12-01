import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from exciview.analysis import mulliken, reciprocal, volumetric
from exciview.data import ExcitonState
from exciview.io.libbse import (
    LibBSERunMetadata,
    basis_identifies_aims,
    convert_libbse_to_npz,
    read_libbse_amplitudes,
)
from exciview.main import main
from exciview.run import RunMetadata
from test_elsi import write_elsi


FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_periodic"
ROOT = Path(__file__).resolve().parents[1]


def write_amplitudes(directory, label, vectors, nranks=2):
    vectors = np.asarray(vectors, dtype=complex)
    for rank, chunk in enumerate(np.array_split(vectors, nranks, axis=1)):
        lines = [" ".join(f"({value.real:.8e},{value.imag:.8e})" for value in row)
                 for row in chunk]
        (directory / f"Excitation_Amplitude_{label}_{rank}.dat").write_text(
            "\n".join(lines) + "\n\n"
        )


def write_libbse_run(run, x, y=None, *, nranks=2, nv=1, nc=1):
    nk = len(x[0]) // (nv * nc)
    data = run / "aims"
    output = run / "bse_out"
    data.mkdir(parents=True)
    output.mkdir()
    (run / "libbse.in").write_text(
        f"nocc = {nv}\nnvirt {nc}\ninput_dir aims\noutput_dir bse_out\n"
        "input_format auto\nwavefunction_gauge auto\nqp_data energy_qp\n"
    )
    band_rows = "".join(f"{i + 2} {int(i < nv)} 0.1 0.1\n" for i in range(nv + nc))
    (run / "energy_qp").write_text("".join(f"K_point {i + 1}\n{band_rows}" for i in range(nk)))
    (data / "basis_out").write_text("1 4 8 aims\n")
    (data / "bz_sampling_out").write_text(
        f"{nk} 1 1\n{nk}\n"
        + "".join(f"{i + 1} {1 / nk:.12f} {i / nk:.12f} 0 0\n" for i in range(nk))
    )
    label = "singlet" if y is None else "full_singlet"
    (output / f"Excitation_Energy_{label}.dat").write_text(
        " ".join(f"{0.2 + 0.1 * i:.8e}" for i in range(len(x))) + "\n"
    )
    if y is None:
        write_amplitudes(output, "singlet", x, nranks)
    else:
        write_amplitudes(output, "full_X_singlet", x, nranks)
        write_amplitudes(output, "full_Y_singlet", y, nranks)
    return output


class LibBSEIOTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run = self.root / "run"

    def test_import_uneven_ranks_c_order_and_portable_provenance(self):
        x = np.array([[0.5, 0.5j, -0.5 + 0.5j], [0, 1j, 0]])
        write_libbse_run(self.run, x)
        metadata = LibBSERunMetadata.from_directory(self.run, 2, 3)
        parsed_x, parsed_y = read_libbse_amplitudes(metadata)
        self.assertIsNone(parsed_y)
        np.testing.assert_array_equal(parsed_x, x.reshape(2, 3, 1, 1))

        archive_dir = self.root / "results"
        archive_dir.mkdir()
        output = archive_dir / "excitons.npz"
        summary = convert_libbse_to_npz(self.run, output, 2, 3)
        self.assertEqual((summary["states"], summary["dimension"], summary["mpi_ranks"]), (2, 3, 2))
        with np.load(output, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["energies_ry"], [0.2, 0.3])
            np.testing.assert_array_equal(archive["energies_ha"], [0.1, 0.15])
            self.assertEqual(archive["source"].item(), "LibBSE TDA")
            self.assertEqual(archive["bse_approximation"].item(), "tda")

        with tempfile.TemporaryDirectory() as relocation:
            moved = Path(relocation) / "relocated"
            shutil.copytree(self.root, moved)
            imported = ExcitonState.from_npz(moved / "results" / output.name, 1)
            self.assertEqual(imported.energy_ry, 0.3)
            self.assertEqual(imported.amplitude_convention, "pv_pc_conj")
            self.assertIs(imported.canonical_x_coefficients(), imported.coefficients)
            self.assertIsNone(imported.canonical_y_coefficients())
            np.testing.assert_array_equal(imported.coefficients.ravel(), x[1])
            self.assertIn("../run/aims/basis_out", imported.provenance)
            for source, digest in imported.provenance.items():
                self.assertFalse(Path(source).is_absolute())
                source_file = imported.run_metadata.directory / source
                self.assertEqual(hashlib.sha256(source_file.read_bytes()).hexdigest(), digest)

    def test_basis_producer_resolves_auto_and_preserves_explicit_gauge(self):
        write_libbse_run(self.run, [[1]])
        basis = self.run / "aims" / "basis_out"
        control = self.run / "libbse.in"
        original = control.read_text()
        for header, identifies_aims in (
            ("1 4\n8 aims extra\n", True),
            ("1 4 8aims\n", True),
            ("1 4 8 aims_extra\n", False),
            ("1 unknown 8 aims\n", False),
            ("1 4 8 AIMS\n", False),
        ):
            with self.subTest(header=header):
                basis.write_text(header)
                self.assertEqual(basis_identifies_aims(basis.parent), identifies_aims)
                metadata = LibBSERunMetadata.from_directory(self.run, 2, 3)
                self.assertEqual(metadata.input_format, "fhi_aims" if identifies_aims else "librpa")
                self.assertEqual(metadata.wavefunction_gauge, "native" if identifies_aims else "first_k")
        basis.write_text("1 4 8 aims\n")
        control.write_text(original.replace("input_format auto\n", ""))
        self.assertEqual(ExcitonState.from_libbse(self.run, 0, 2, 3).wavefunction_gauge, "native")
        control.write_text(original.replace("wavefunction_gauge auto", "wavefunction_gauge first_k"))
        self.assertEqual(ExcitonState.from_libbse(self.run, 0, 2, 3).wavefunction_gauge, "first_k")
        basis.unlink()
        control.write_text(original.replace("input_format auto", "input_format fhi_aims"))
        with self.assertRaisesRegex(ValueError, "aims producer tag"):
            LibBSERunMetadata.from_directory(self.run, 2, 3)

    def test_import_five_and_ten_column_kpoint_records(self):
        write_libbse_run(self.run, [[1, 0]])
        bz = self.run / "aims" / "bz_sampling_out"
        header = "1 1 2\n2 2\n"
        rows = ("1 0.5 0 0 0", "2 0.5 0 0 0.5")
        for suffixes in (("", ""), (" 0 0 0 1 1", " 0.304951 0.304951 -0.304951 2 2")):
            with self.subTest(suffixes=suffixes):
                bz.write_text(header + "".join(row + suffix + "\n"
                                               for row, suffix in zip(rows, suffixes)))
                metadata = LibBSERunMetadata.from_directory(self.run, 2, 3)
                self.assertEqual(metadata.k_grid, (1, 1, 2))
                np.testing.assert_array_equal(metadata.k_points, [[0, 0, 0], [0, 0, 0.5]])
        bz.write_text(bz.read_text().replace("0.5 0 0 0.5", "0.5 0 0 nan"))
        with self.assertRaisesRegex(ValueError, "Invalid k-point coverage/order"):
            LibBSERunMetadata.from_directory(self.run, 2, 3)

    def test_qp_data_directory_resolves_energy_qp(self):
        write_libbse_run(self.run, [[1]])
        gw = self.run / "gw"
        gw.mkdir()
        qp_file = (self.run / "energy_qp").rename(gw / "energy_qp")
        control = self.run / "libbse.in"
        text = control.read_text().replace("qp_data energy_qp", "qp_data gw!GW data")
        for mode in ("energy_qp", "auto"):
            with self.subTest(mode=mode):
                control.write_text(text + f"qp_format {mode}\n")
                metadata = LibBSERunMetadata.from_directory(self.run, 2, 3)
                self.assertIn(qp_file.resolve(), metadata.source_files)
                with self.assertRaisesRegex(ValueError, "occupied bands"):
                    LibBSERunMetadata.from_directory(self.run, 3, 4)

    def test_auto_qp_validates_explicit_and_default_paths(self):
        write_libbse_run(self.run, [[1]])
        control = self.run / "libbse.in"
        explicit = control.read_text() + "qp_format auto\n"
        control.write_text(explicit)
        with self.assertRaisesRegex(ValueError, "occupied bands"):
            LibBSERunMetadata.from_directory(self.run, 3, 4)

        control.write_text(explicit.replace("qp_data energy_qp\n", ""))
        qp_file = (self.run / "energy_qp").rename(self.run / "aims" / "energy_qp")
        metadata = LibBSERunMetadata.from_directory(self.run, 2, 3)
        self.assertIn(qp_file.resolve(), metadata.source_files)
        with self.assertRaisesRegex(ValueError, "occupied bands"):
            LibBSERunMetadata.from_directory(self.run, 3, 4)

        qp_file.unlink()
        LibBSERunMetadata.from_directory(self.run, 2, 3)
        control.write_text(explicit)
        with self.assertRaises(FileNotFoundError):
            LibBSERunMetadata.from_directory(self.run, 2, 3)

    def test_headerless_energy_qp_fails(self):
        write_libbse_run(self.run, [[1]])
        qp_file = self.run / "energy_qp"
        qp_file.write_text("2 1 0.1 0.1\n3 0 0.2 0.2\n")
        with self.assertRaisesRegex(ValueError, "Missing K_point blocks"):
            LibBSERunMetadata.from_directory(self.run, 2, 3)

    def test_missing_ranks_and_extra_amplitudes_fail(self):
        directory = write_libbse_run(self.run, [[1, 0, 0]])
        file = directory / "Excitation_Amplitude_singlet_1.dat"
        file.rename(file.with_name("Excitation_Amplitude_singlet_2.dat"))
        with self.assertRaisesRegex(ValueError, "rank files"):
            ExcitonState.from_libbse(self.run, 0, 2, 3)
        write_amplitudes(directory, "singlet", [[1, 0, 0]], 3)
        file.write_text("(0,0) (0,0)\n")
        with self.assertRaisesRegex(ValueError, "expected 1 complex"):
            ExcitonState.from_libbse(self.run, 0, 2, 3)

    def test_empty_rank_partitions_are_valid(self):
        write_libbse_run(self.run, [[1j]], nranks=3)
        state = ExcitonState.from_libbse(self.run, 0, 2, 3)
        self.assertEqual(state.coefficients.item(), 1j)

    def test_pair_order_energy_units_and_occupied_band_window(self):
        x = np.zeros((1, 12), dtype=complex)
        x[0, 1] = 0.6
        x[0, 9] = 0.8j
        directory = write_libbse_run(self.run, x, nv=2, nc=3, nranks=5)
        optical = directory / "oscillator_strength_singlet_tda.dat"
        optical.write_text("# state energy_eV\n1 2.721138624599\n")
        state = ExcitonState.from_libbse(self.run, 0, 2, 4)
        self.assertEqual(state.coefficients.shape, (2, 2, 3))
        self.assertEqual(state.coefficients[0, 0, 1], 0.6)
        self.assertEqual(state.coefficients[1, 1, 0], 0.8j)
        with self.assertRaisesRegex(ValueError, "occupied bands"):
            ExcitonState.from_libbse(self.run, 0, 3, 5)
        optical.write_text("1 0.2\n")
        with self.assertRaisesRegex(ValueError, "units/order"):
            ExcitonState.from_libbse(self.run, 0, 2, 4)

    def test_full_bse_metric_and_fail_closed_analysis(self):
        x = [[0, (126.0 + 2e-5) ** 0.5, 0], [0, 0, 1j]]
        y = [[0, 0, 125.0 ** 0.5 * 1j], [0, 0, 0]]
        directory = write_libbse_run(self.run, x, y)
        state = ExcitonState.from_libbse(self.run, 0, 2, 3, bse_mode="full")
        error = abs(np.sum(abs(state.coefficients) ** 2 - abs(state.coefficients_y) ** 2) - 1)
        self.assertGreater(error, 2e-6)
        self.assertLess(error, 1e-6 * (126.0 + 125.0))
        self.assertEqual(state.bse_approximation, "full")
        self.assertIsNone(state.weights)
        self.assertIs(state.canonical_y_coefficients(), state.coefficients_y)
        output = self.root / "full.npz"
        convert_libbse_to_npz(self.run, output, 2, 3, bse_mode="full")
        imported = ExcitonState.from_npz(output, 0)
        np.testing.assert_array_equal(imported.canonical_x_coefficients(), state.coefficients)
        np.testing.assert_array_equal(imported.canonical_y_coefficients(), state.coefficients_y)
        with patch.object(imported, "amplitude_convention", None):
            with self.assertRaisesRegex(ValueError, "Unknown exciton amplitude convention"):
                imported.canonical_y_coefficients()
        for action, args in (
            (mulliken.generate_mulliken_inputs, ()),
            (mulliken.analyze_mulliken_output, ("missing", 0, "missing")),
            (volumetric.generate_cube_inputs, ()),
            (volumetric.sum_average_density, ("missing",)),
            (reciprocal.analyze_bz_and_bands, ()),
        ):
            with self.subTest(action=action.__name__), self.assertRaisesRegex(ValueError, "Full-BSE"):
                action(imported, *args)
        buffer = io.StringIO()
        with patch("builtins.input", side_effect=["0", "1", "2", "3", "4", "5", "0"]), redirect_stdout(buffer):
            main([str(output)])
        self.assertIn("Detected (3, 1, 1) grid, 1 valence × 1 conduction bands, singlet Full-BSE.",
                      buffer.getvalue())
        self.assertEqual(buffer.getvalue().count("[Error] This analysis requires TDA"), 5)

        write_amplitudes(directory, "full_Y_singlet", [[0, 0, 11j], [0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "symplectic norm"):
            convert_libbse_to_npz(self.run, output, 2, 3, bse_mode="full")
        np.testing.assert_array_equal(ExcitonState.from_npz(output, 0).coefficients_y, state.coefficients_y)

    def test_elsi_norm_precision_and_raw_conjugation(self):
        amount = (1 + 1e-6) ** 0.5
        directory = write_libbse_run(self.run, [[amount * 1j, 0]])
        ascii_state = ExcitonState.from_libbse(self.run, 0, 2, 3)
        self.assertEqual((ascii_state.norm_rtol, ascii_state.norm_atol), (0, 2e-6))
        self.assertGreater(reciprocal.exciton_statistics(ascii_state)["norm"], 1)
        volumetric.generate_cube_inputs(ascii_state, filename=self.root / "cube.in")

        aims = self.root / "native"
        shutil.copytree(FIXTURE, aims)
        csc = aims / "bse_eigenvector.csc"
        write_elsi(csc, [[(0, amount * 1j)], [(1, 1j)]])
        metadata = RunMetadata.from_directory(aims)
        with self.assertRaisesRegex(ValueError, "normalization"):
            ExcitonState.from_run(metadata, 0)
        native = ExcitonState.from_run(metadata, 1)
        self.assertEqual((native.norm_rtol, native.norm_atol), (1e-8, 1e-10))
        self.assertEqual(native.amplitude_convention, "pv_conj_pc")
        self.assertEqual(native.wavefunction_gauge, "native")
        np.testing.assert_array_equal(native.canonical_x_coefficients().ravel(), [0, -1j])
        np.testing.assert_array_equal(native.coefficients.ravel(), [0, 1j])
        self.assertIsNone(native.canonical_y_coefficients())

        write_amplitudes(directory, "singlet", [[(1 + 2.1e-6) ** 0.5, 0]])
        with self.assertRaisesRegex(ValueError, "norm differs"):
            ExcitonState.from_libbse(self.run, 0, 2, 3)

    def test_legacy_provenance_formats(self):
        path = self.root / "legacy.npz"
        source = (self.root / "original" / "libbse.in").as_posix()
        digest = "0" * 64
        for provenance_fields in (
            {"provenance": json.dumps({source: digest})},
            {"source_paths": [source], "source_sha256": [digest]},
        ):
            with self.subTest(fields=sorted(provenance_fields)):
                np.savez(path, coefficients=np.array([[[[1j]]]]), kmesh=[1, 1, 1],
                         kpoints=np.zeros((1, 3), dtype=np.float32),
                         v_start=2, c_start=3, energies_ry=[0.5],
                         source="LibBSE TDA", wavefunction_gauge="auto", **provenance_fields)
                state = ExcitonState.from_npz(path, 0)
                self.assertEqual(state.provenance, {source: digest})
                self.assertEqual(state.wavefunction_gauge, "unknown")
                self.assertEqual(state.bse_approximation, "tda")
                self.assertEqual(state.canonical_x_coefficients().item(), 1j)
                self.assertIs(type(state.get_k_coords(0)[0]), float)

    def test_mulliken_conversion_and_run_summary(self):
        write_libbse_run(self.run, [[1]])
        shutil.copy(FIXTURE / "bandmlk1001.out", self.run)
        output = self.root / "mulliken.npz"
        summary = convert_libbse_to_npz(self.run, output, 2, 3, mulliken_dir=self.run)
        self.assertEqual(summary["mulliken_kpoints"], 1)
        with np.load(output, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["mulliken_band_ids"], [2, 3])
            np.testing.assert_array_equal(archive["mulliken_populations"],
                                          [[[[1, 1, 0]], [[1, 0, 1]]]])
        state = ExcitonState.from_npz(output, 0)
        snippet = self.root / "mulliken.in"
        mulliken.generate_mulliken_inputs(state, filename=snippet)
        prefix = self.root / "analysis"
        mulliken.analyze_mulliken_output(
            state, str(self.run / "bandmlk{:04d}.out"), 1001, snippet,
            output_file=prefix.with_suffix(".dat"), bundle_prefix=prefix,
        )
        document = json.loads(prefix.with_suffix(".json").read_text())
        self.assertEqual(document["run"], state.run_metadata.to_run_summary())
        self.assertEqual(document["run"]["wavefunction_gauge"], "native")
        self.assertEqual(document["population_sums"], {"hole": 1.0, "electron": 1.0})

    def test_libbse_import_and_console_entry_point_without_scipy_or_ase(self):
        write_libbse_run(self.run, [[1j]])
        source = (ROOT / "pyproject.toml").read_text()
        entry = re.search(r'^exciview-import-libbse = "([^"]+)"$', source, flags=re.M)[1]
        script = textwrap.dedent("""
            import importlib
            import sys
            from pathlib import Path

            class RejectOptionalImports:
                def find_spec(self, name, path=None, target=None):
                    if name.partition(".")[0] in {"scipy", "ase"}:
                        raise AssertionError(f"Unexpected import of {name}")

            sys.meta_path.insert(0, RejectOptionalImports())
            from exciview.io.libbse import convert_libbse_to_npz
            from exciview import ExcitonState
            assert "scipy" not in sys.modules and "ase" not in sys.modules
            sys.modules["scipy"] = sys.modules["ase"] = None
            ran, entry = Path(sys.argv[1]), sys.argv[2]
            direct, console = ran / "direct.npz", ran / "console.npz"
            assert convert_libbse_to_npz(ran, direct, 2, 3)["states"] == 1
            module, function = entry.split(":")
            sys.argv = ["exciview-import-libbse", str(ran), "--v-start", "2",
                        "--c-start", "3", "-o", str(console)]
            assert getattr(importlib.import_module(module), function)() is None
            assert ExcitonState.from_npz(console, 0).coefficients.item() == 1j
        """)
        result = subprocess.run([sys.executable, "-c", script, str(self.run), entry],
                                cwd=ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["states"], 1)


if __name__ == "__main__":
    unittest.main()
