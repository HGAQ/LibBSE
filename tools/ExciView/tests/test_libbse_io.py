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
import warnings
import zlib
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from exciview.analysis import mulliken, reciprocal, volumetric
from exciview.data import ExcitonState
from exciview.io.libbse import (
    LibBSERunMetadata,
    _read_rank_amplitudes,
    basis_identifies_aims,
    convert_libbse_to_npz,
    main as import_main,
    read_libbse_amplitudes,
)
from exciview.main import main
from exciview.report_cli import main as report_main, write_exciton_report
from exciview.run import RunMetadata

if __package__:
    from .test_elsi import write_elsi
else:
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
        f"bse_use_fine_kgrid 0\nbse_nstates {len(x)}\n"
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

    def test_libbse_tda_report_parity_for_directory_and_subset_archive(self):
        source = Path(__file__).resolve().parents[1] / "examples" / "conditional_density" / "input"
        archive = self.root / "lithium-fluoride.npz"
        convert_libbse_to_npz(source, archive, 4, 7, states=[2, 0, 1])
        with redirect_stdout(io.StringIO()):
            self.assertEqual(report_main([
                str(source), "2", str(self.root / "directory"),
                "--spin", "singlet", "--v-start", "4", "--c-start", "7", "--retained-mass", "1",
            ]), 0)
        original = write_exciton_report(archive, 2, self.root / "archive", 1)
        document = original["document"]
        self.assertEqual(document["run"]["producer"], "LibBSE")
        self.assertEqual(document["run"]["input_sha256"], {
            archive.name: hashlib.sha256(archive.read_bytes()).hexdigest(),
        })
        self.assertEqual(document["state"]["index"], 2)
        self.assertEqual(document["near_degenerate_states"], [0, 1])
        self.assertTrue(document["degeneracy_warning"])
        self.assertFalse(document["subspace_aggregation"])
        with np.load(original["npz"]) as archived, np.load(self.root / "directory.npz") as direct:
            for name in ("coefficients_real", "coefficients_imag", "weights", "kpoint_coordinates"):
                np.testing.assert_array_equal(archived[name], direct[name])
            np.testing.assert_array_equal(archived["excitation_state_indices"], [2, 0, 1])
        with self.assertRaisesRegex(ValueError, "overlaps an input"):
            write_exciton_report(archive, 2, archive, 1, force=True)
        full = self.root / "full.npz"
        convert_libbse_to_npz(source, full, 4, 7, bse_mode="full", states=[0])
        report = write_exciton_report(full, 0, self.root / "full-report", 1)
        fields = reciprocal.full_bse_fields(ExcitonState.from_npz(full, 0))
        self.assertEqual({key: report["document"][key] for key in fields}, fields)
        with np.load(report["npz"]) as arrays:
            np.testing.assert_allclose(arrays["weights"], (arrays["x_weights"] + arrays["y_weights"])
                                       / fields["promotion_number"], rtol=0, atol=1e-15)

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
        header = "1 1 2\n2 1\n"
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
        for points in ((0.25, -0.25), (0, 1)):
            with self.subTest(points=points), self.assertRaisesRegex(ValueError, "Gamma-centered"):
                bz.write_text(header + f"1 0.5 0 0 {points[0]}\n2 0.5 0 0 {points[1]}\n")
                LibBSERunMetadata.from_directory(self.run, 2, 3)

    def test_libbse_input_requires_explicit_coarse_grid_and_matching_outputs(self):
        directory = write_libbse_run(self.run, [[1]])
        control = self.run / "libbse.in"
        original = control.read_text()
        control.write_text(original.replace("bse_use_fine_kgrid 0\n", ""))
        with self.assertRaisesRegex(ValueError, "bse_use_fine_kgrid 0"):
            LibBSERunMetadata.from_directory(self.run, 2, 3)
        for assignment, field in (
            ("bse_tda Full", "bse_tda"),
            ("bse_spin_types triplet", "bse_spin_types"),
            ("out_bse_eigenvectors = .FALSE.", "out_bse_eigenvectors"),
            ("out_bse_eigenvectors 0", "out_bse_eigenvectors"),
            ("out_bse_eigenvectors invalid", "out_bse_eigenvectors"),
        ):
            with self.subTest(assignment=assignment), self.assertRaisesRegex(ValueError, field):
                control.write_text(original + assignment + " ! stale outputs exist\n")
                LibBSERunMetadata.from_directory(self.run, 2, 3)
        for path in directory.glob("*.dat"):
            path.rename(path.with_name(path.name.replace("singlet", "triplet")))
        for channels in ("Singlet Triplet", "Singlet, Triplet"):
            with self.subTest(channels=channels):
                control.write_text(original + "INPUT_PARAMETERS\n"
                                   f"BSE_SPIN_TYPES={channels} # both channels\n"
                                   "out_bse_eigenvectors yes ! written\n")
                self.assertEqual(ExcitonState.from_libbse(self.run, 0, 2, 3, spin="triplet")
                                 .coefficients.item(), 1)

    def test_bse_nstates_matches_the_dimension_and_current_energy_table(self):
        write_libbse_run(self.run, [[1, 0]])
        control = self.run / "libbse.in"
        original = control.read_text()
        for nstates in (0, -2, 3):
            with self.subTest(nstates=nstates), self.assertRaisesRegex(ValueError, "bse_nstates must"):
                control.write_text(original.replace("bse_nstates 1", f"bse_nstates {nstates}"))
                LibBSERunMetadata.from_directory(self.run, 2, 3)
        for setting in ("bse_nstates -1\n", "bse_nstates 2\n", ""):
            with self.subTest(setting=setting), self.assertRaisesRegex(
                ValueError, "Expected 2 excitation energies"
            ):
                control.write_text(original.replace("bse_nstates 1\n", setting))
                LibBSERunMetadata.from_directory(self.run, 2, 3)

    def test_real_lif_full_dimension_energy_tables(self):
        run = ROOT / "examples" / "conditional_density" / "input"
        for mode in ("tda", "full"):
            with self.subTest(mode=mode):
                metadata = LibBSERunMetadata.from_directory(run, 4, 7, bse_mode=mode)
                self.assertEqual((metadata.nk, metadata.dimension, metadata.nstates), (8, 24, 24))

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

    def test_energy_qp_requires_unique_periodic_kpoint_coverage(self):
        write_libbse_run(self.run, [[1, 0]])
        qp_file = self.run / "energy_qp"
        rows = "\n2 1 0.1 0.1\n3 0 0.1 0.1\n"
        gamma = "K_point 1 : 1 0 -1" + rows
        boundary = "K_point 2 : -0.4999491 0 0" + rows
        qp_file.write_text(boundary + gamma)
        self.assertEqual(LibBSERunMetadata.from_directory(self.run, 2, 3).nk, 2)
        for table, message in (
            (gamma, "block count"),
            (gamma + gamma, "duplicate k-point coverage"),
            (gamma + boundary.replace("-0.4999491", "-0.4999489"), "coordinates"),
        ):
            with self.subTest(table=table), self.assertRaisesRegex(ValueError, message):
                qp_file.write_text(table)
                LibBSERunMetadata.from_directory(self.run, 2, 3)

    def test_energy_qp_requires_consecutive_bands_and_full_active_window(self):
        write_libbse_run(self.run, [[1, 0, 0, 0]], nv=2, nc=2)
        qp_file = self.run / "energy_qp"
        original = qp_file.read_text()
        for row, message in (("4 0", "consecutive"), ("2 1", "active band window"),
                             ("5 0", "active band window")):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, message):
                qp_file.write_text(original.replace(f"{row} 0.1 0.1\n", ""))
                LibBSERunMetadata.from_directory(self.run, 2, 4)

    def test_energy_qp_occupations_allow_tails_and_reject_fractional_or_gapped_bands(self):
        write_libbse_run(self.run, [[1, 0]], nc=2)
        qp_file = self.run / "energy_qp"
        for full in (1, 2):
            with self.subTest(full=full):
                qp_file.write_text(f"K_point 1\n2 {full} 0 0\n3 5e-5 0 0\n4 0.05 0 0\n")
                metadata = LibBSERunMetadata.from_directory(self.run, 2, 3)
                self.assertEqual((metadata.v_start, metadata.c_start), (2, 3))
        for occupations, message in (((1, 0.5, 0), "Fractional occupations"),
                                     ((1, 0, 1), "follow a virtual band")):
            with self.subTest(occupations=occupations), self.assertRaisesRegex(ValueError, message):
                qp_file.write_text("K_point 1\n" + "".join(
                    f"{band} {occupation} 0 0\n" for band, occupation in enumerate(occupations, 2)
                ))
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

    def test_rank_reader_preserves_real_lif_rows_and_rejects_malformed_structure(self):
        metadata = LibBSERunMetadata.from_directory(ROOT / "examples/conditional_density/input", 4, 7)
        expected = []
        for path in metadata.amplitude_files_x:
            expected.append([[complex(*map(float, token[1:-1].split(","))) for token in line.split()]
                             for line in path.read_text().splitlines()[:metadata.nstates]])
        expected = np.concatenate(expected, axis=1)
        parsed = _read_rank_amplitudes(metadata.amplitude_files_x, metadata.dimension, metadata.nstates, None)
        np.testing.assert_array_equal(parsed, expected)
        rank, idle = self.root / "rank.dat", self.root / "idle.dat"
        for states, truncated in ((1, ""), (2, "\n")):
            rank.write_text("(1,0)\n" * states)
            idle.write_text("\n\n")
            np.testing.assert_array_equal(_read_rank_amplitudes((rank, idle), 1, states, None),
                                          np.ones((states, 1)))
            for payload in (truncated, "(1,0)\n\n"):
                with self.subTest(states=states, payload=payload), self.assertRaises(ValueError):
                    idle.write_text(payload)
                    _read_rank_amplitudes((rank, idle), 1, states, 0)
        for payload in ("(1,2,3) (4)\n", "((0,0)) (1,0)\n", "(nan,0) (1,0)\n"):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                rank.write_text(payload)
                _read_rank_amplitudes((rank,), 2, 1, None)
        for payload in ("\n(1,0)\n", "(1,0)\n(1,0)\n(1,0)\n"):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                rank.write_text(payload)
                _read_rank_amplitudes((rank,), 1, 2, 1)
        rank.write_text("unparsed row\n(1,0)\n")
        self.assertEqual(_read_rank_amplitudes((rank,), 1, 2, 1).item(), 1)
        rank.write_text("(1+2,)\n")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            with self.assertRaisesRegex(ValueError, "invalid complex amplitudes"):
                _read_rank_amplitudes((rank,), 1, 1, None)
        self.assertFalse(any(issubclass(warning.category, DeprecationWarning) for warning in caught))

    def test_subset_archive_uses_original_state_indices_and_energies(self):
        vectors = np.diag([1, 1j, -1]).astype(complex)
        write_libbse_run(self.run, vectors)
        output = self.root / "subset.npz"
        with redirect_stdout(io.StringIO()) as buffer:
            import_main([str(self.run), "--v-start", "2", "--c-start", "3",
                         "--states", "2", "0", "-o", str(output)])
        self.assertEqual(json.loads(buffer.getvalue())["states"], 2)
        with np.load(output, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["state_ids"], [2, 0])
            np.testing.assert_array_equal(archive["coefficients"].reshape(2, 3), vectors[[2, 0]])
        state = ExcitonState.from_npz(output, 2)
        self.assertEqual((state.id, state.energy_ry), (2, 0.4))
        np.testing.assert_array_equal(state.coefficients.ravel(), vectors[2])
        with self.assertRaisesRegex(ValueError, "absent from this archive subset"):
            ExcitonState.from_npz(output, 1)
        for invalid in ((), (2, 2), (3,)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                convert_libbse_to_npz(self.run, output, 2, 3, states=invalid)

    def test_npz_streaming_formats_and_invalid_member_sizes(self):
        x = np.eye(4, dtype=np.complex128).reshape(4, 2, 1, 2) * 1j
        path = self.root / "streamed.npz"
        fields = dict(kmesh=[2, 1, 1], kpoints=[[0, 0, 0], [0.5, 0, 0]],
                      v_start=2, c_start=3, energies_ry=np.arange(4, dtype=float))
        np.savez_compressed(path, coefficients=x, **fields)
        original = path.read_bytes()
        self.assertFalse(x.flags.f_contiguous)
        np.testing.assert_array_equal(ExcitonState.from_npz(path, 2).coefficients, x[2])
        with patch("zipfile.ZipExtFile.read", side_effect=zlib.error("invalid deflate data")):
            with self.assertRaisesRegex(ValueError, "Invalid or truncated LibBSE archive"):
                ExcitonState.from_npz(path, 2)
        np.savez(path, coefficients=np.asfortranarray(x), **fields)
        np.testing.assert_array_equal(ExcitonState.from_npz(path, 2).coefficients, x[2])
        path.write_bytes(original[:-20])
        with self.assertRaisesRegex(ValueError, "truncated LibBSE archive"):
            ExcitonState.from_npz(path, 2)
        np.savez(path, coefficients=x.astype(object), **fields)
        with self.assertRaisesRegex(ValueError, "Expected numeric"):
            ExcitonState.from_npz(path, 2)
        for version in ((1, 0), (2, 0), (3, 0)):
            with self.subTest(version=version):
                vector = io.BytesIO()
                np.lib.format.write_array(vector, x, version=version, allow_pickle=False)
                with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
                    archive.writestr("coefficients.npy", vector.getvalue())
                    for key, value in fields.items():
                        field = io.BytesIO()
                        np.save(field, value)
                        archive.writestr(key + ".npy", field.getvalue())
                np.testing.assert_array_equal(ExcitonState.from_npz(path, 2).coefficients, x[2])
        bad_member = self.root / "short-member.npz"
        with ZipFile(path) as source, ZipFile(bad_member, "w") as archive:
            for name in source.namelist():
                data = source.read(name)
                archive.writestr(name, data[:-1] if name == "coefficients.npy" else data)
        with self.assertRaisesRegex(ValueError, "archive byte size"):
            ExcitonState.from_npz(bad_member, 0)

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
        with self.assertWarnsRegex(RuntimeWarning, "symplectic cancellation"):
            state = ExcitonState.from_libbse(self.run, 0, 2, 3, bse_mode="full")
        error = abs(np.sum(abs(state.coefficients) ** 2 - abs(state.coefficients_y) ** 2) - 1)
        self.assertGreater(error, 2e-6)
        self.assertLess(error, 1e-6 * (126.0 + 125.0))
        self.assertEqual(state.bse_approximation, "full")
        self.assertIsNone(state.weights)
        self.assertIs(state.canonical_y_coefficients(), state.coefficients_y)
        output = self.root / "full.npz"
        with self.assertWarns(RuntimeWarning):
            convert_libbse_to_npz(self.run, output, 2, 3, bse_mode="full")
        with self.assertWarns(RuntimeWarning):
            imported = ExcitonState.from_npz(output, 0)
        np.testing.assert_array_equal(imported.canonical_x_coefficients(), state.coefficients)
        np.testing.assert_array_equal(imported.canonical_y_coefficients(), state.coefficients_y)
        with patch.object(imported, "amplitude_convention", None):
            with self.assertRaisesRegex(ValueError, "Unknown exciton amplitude convention"):
                imported.canonical_y_coefficients()
        buffer = io.StringIO()
        cubes = self.root / "cube_snippet.in"
        projections = self.root / "mulliken_snippet.in"
        with redirect_stdout(buffer), self.assertWarns(RuntimeWarning):
            mulliken.generate_mulliken_inputs(imported, filename=projections)
            volumetric.generate_cube_inputs(imported, filename=cubes)
            result = reciprocal.analyze_bz_and_bands(imported)
            self.assertAlmostEqual(result["norm"], 1)
            self.assertAlmostEqual(result["full_bse_fields"]["promotion_number"], 251, places=4)
            with self.assertRaises(FileNotFoundError):
                mulliken.analyze_mulliken_output(imported, str(self.root / "missing{}"), 0,
                                                 projections, output_file=self.root / "out.dat")
            with self.assertRaises(FileNotFoundError if volumetric.ASE_AVAILABLE else ImportError):
                volumetric.sum_average_density(imported, "missing", cubes, self.root)
            with patch("builtins.input", side_effect=["0", "5", "0"]):
                main([str(output)])
        self.assertIn("Detected (3, 1, 1) grid, 1 valence × 1 conduction bands, singlet Full-BSE.",
                      buffer.getvalue())
        self.assertIn("Full-BSE: unrelaxed difference (attachment/detachment) densities, "
                      "normalized by N+.", buffer.getvalue())
        self.assertNotIn("[Error]", buffer.getvalue())

        write_amplitudes(directory, "full_Y_singlet", [[0, 0, 11j], [0, 0, 0]])
        with self.assertWarns(RuntimeWarning), self.assertRaisesRegex(ValueError, "symplectic norm"):
            convert_libbse_to_npz(self.run, output, 2, 3, bse_mode="full")
        with self.assertWarns(RuntimeWarning):
            reloaded = ExcitonState.from_npz(output, 0)
        np.testing.assert_array_equal(reloaded.coefficients_y, state.coefficients_y)

    def test_full_bse_rejects_cancellation_above_cap_and_nonpositive_norm(self):
        directory = write_libbse_run(self.run, [[1]], [[0]])
        for x_norm, y_norm in ((20001.02, 20000), (1e6, 1e6), (1e6 - 0.1, 1e6)):
            with self.subTest(x_norm=x_norm, y_norm=y_norm):
                write_amplitudes(directory, "full_X_singlet", [[x_norm**0.5]])
                write_amplitudes(directory, "full_Y_singlet", [[y_norm**0.5]])
                with self.assertWarnsRegex(RuntimeWarning, "symplectic cancellation"):
                    with self.assertRaisesRegex(ValueError, "symplectic norm"):
                        ExcitonState.from_libbse(self.run, 0, 2, 3, bse_mode="full")

    def test_libbse_ascii_norm_precision(self):
        amount = (1 + 1e-6) ** 0.5
        directory = write_libbse_run(self.run, [[amount * 1j, 0]])
        ascii_state = ExcitonState.from_libbse(self.run, 0, 2, 3)
        self.assertEqual((ascii_state.norm_rtol, ascii_state.norm_atol), (0, 2e-6))
        self.assertGreater(reciprocal.exciton_statistics(ascii_state)["norm"], 1)
        volumetric.generate_cube_inputs(ascii_state, filename=self.root / "cube.in")
        write_amplitudes(directory, "singlet", [[(1 + 2.1e-6) ** 0.5, 0]])
        with self.assertRaisesRegex(ValueError, "norm differs"):
            ExcitonState.from_libbse(self.run, 0, 2, 3)

    def test_elsi_norm_precision_and_raw_conjugation(self):
        amount = (1 + 1e-6) ** 0.5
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
        sibling = self.root / "DFT_mulliken"
        sibling.mkdir()
        shutil.copy(FIXTURE / "bandmlk1001.out", sibling)
        output = self.root / "mulliken.npz"
        summary = convert_libbse_to_npz(self.run, output, 2, 3)
        self.assertIsNone(summary["mulliken_dir"])
        self.assertEqual(summary["mulliken_kpoints"], 0)
        with np.load(output, allow_pickle=False) as archive:
            self.assertNotIn("mulliken_populations", archive.files)
            self.assertNotIn("DFT_mulliken/bandmlk1001.out", json.loads(archive["provenance"].item()))
        shutil.copy(FIXTURE / "bandmlk1001.out", self.run)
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
