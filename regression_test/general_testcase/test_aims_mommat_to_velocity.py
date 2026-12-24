#!/usr/bin/env python3
"""Regression tests for FHI-aims k-point binding and velocity binary output."""

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "Formats" / "aims_mommat_to_velocity.py"
SPEC = importlib.util.spec_from_file_location("aims_mommat_to_velocity", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
CONVERTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONVERTER)

MESH = (3, 1, 2)
NK = 6
NBANDS = 4
CELLS = [cell[::-1] for cell in np.ndindex(MESH)]


class MomentumConversionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="libbse_mommat_test_")
        self.addCleanup(temporary.cleanup)
        self.run_dir = Path(temporary.name)
        self.export = self.run_dir / "aims_export"
        self.export.mkdir()
        self.hdf5 = self.export / "mommat.h5"
        self.output = self.export / "velocity_matrix"
        self.band_file = self.export / "band_out"
        bands = [f"{NK}\n1\n{NBANDS}\n{NBANDS}\n0.0"]
        for ik in range(NK):
            bands.append(f"{ik + 1} 1")
            for band in range(1, NBANDS + 1):
                occupation = 2.0 if band <= 2 else 0.0
                bands.append(f"{band} {occupation} 0.0 0.0")
        self.band_file.write_text("\n".join(bands) + "\n")

    def write_momentum(self, window=(1, NBANDS), index_base=0, periodic_shift=False):
        nwindow = window[1] - window[0] + 1
        npairs = nwindow * (nwindow + 1) // 2
        k_points = np.zeros((*MESH[::-1], 4))
        momenta = np.zeros((*MESH[::-1], npairs, 6))
        records = [" ".join(map(str, MESH)), f"{NK} {NK}"]
        for ik, cell in enumerate(CELLS):
            coordinates = np.asarray(cell[::-1]) / MESH
            xyz = " ".join(map(str, coordinates))
            records.append(f"{ik + 1} {1 / NK} {xyz} {xyz} {ik + 1} {ik + 1}")
            if periodic_shift:
                coordinates += [1, 0, -1]
            k_points[cell] = (ik + index_base, *coordinates)
            for pair in range(npairs):
                for alpha in range(3):
                    base = 1000 * ik + 100 * alpha + pair + 1
                    momenta[cell + (pair, 2 * alpha)] = base
                    momenta[cell + (pair, 2 * alpha + 1)] = -base / 10
        (self.export / "bz_sampling_out").write_text("\n".join(records) + "\n")
        with h5py.File(self.hdf5, "w") as handle:
            handle["Energy_window"] = np.asarray(window, dtype=float).reshape(2, 1)
            handle["k_points"] = k_points
            handle["Momentummatrix"] = momenta

    def check_binary(self, window):
        block_size = 3 * NBANDS * NBANDS * 16
        payload_start = 28 + NK * 12
        expected = bytearray(struct.pack("<7i", -12345680, 29, NK, 1, NBANDS, NBANDS, 3))
        for ik in range(NK):
            expected.extend(struct.pack("<iq", ik + 1, payload_start + ik * block_size))
        for ik in range(NK):
            block = np.zeros((3, NBANDS, NBANDS), dtype="<c16")
            pair = 0
            for row in range(window[0] - 1, window[1]):
                for column in range(row, window[1]):
                    for alpha in range(3):
                        base = 1000 * ik + 100 * alpha + pair + 1
                        lower = complex(-base / 10, -base if row != column else 0)
                        block[alpha, row, column] = lower.conjugate() if row != column else lower
                        block[alpha, column, row] = lower
                    pair += 1
            expected.extend((block * CONVERTER.ATOMIC_TO_EV_ANGSTROM).tobytes())
        self.assertEqual(self.output.read_bytes(), expected)

    def cli(self, *options, error=None):
        stderr = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            result = CONVERTER.main([str(self.export), *options])
        self.assertEqual(result, int(error is not None), stderr.getvalue())
        if error:
            self.assertIn(error, stderr.getvalue())
        return stderr.getvalue()

    def test_streaming_binary_parity(self):
        read = h5py.Dataset.__getitem__
        for index_base in (0, 1):
            with self.subTest(index_base=index_base):
                self.write_momentum(index_base=index_base, periodic_shift=True)
                cells_read = []

                def read_one_cell(dataset, key):
                    if dataset.name == "/Momentummatrix":
                        self.assertEqual(key, (*CELLS[len(cells_read)], slice(None), slice(None)))
                        cells_read.append(key[:3])
                    return read(dataset, key)

                with patch.object(h5py.Dataset, "__getitem__", read_one_cell):
                    CONVERTER.convert(self.export, self.output)
                self.assertEqual(cells_read, CELLS)
                self.check_binary((1, NBANDS))

    def test_permuted_coordinates_rejected(self):
        self.write_momentum()
        with h5py.File(self.hdf5, "r+") as handle:
            points = handle["k_points"]
            first, last = CELLS[0], CELLS[-1]
            coordinates = points[(*first, slice(1, None))]
            points[(*first, slice(1, None))] = points[(*last, slice(1, None))]
            points[(*last, slice(1, None))] = coordinates
        self.cli(error="k-point 1 does not match bz_sampling_out")
        self.assertFalse(self.output.exists())

    def test_duplicate_k_index_rejected(self):
        self.write_momentum()
        with h5py.File(self.hdf5, "r+") as handle:
            handle["k_points"][(*CELLS[-1], 0)] = 0
        self.cli(error="invalid k-point index range")

    def test_partial_window_requires_proof_or_override(self):
        self.write_momentum(window=(2, 3))
        self.cli(error="partial Energy_window [2, 3] would zero-fill unsampled bands")
        self.assertFalse(self.output.exists())
        self.cli("--band-window", "1", "3", error="active band window [1, 3] is not contained")
        self.cli("--band-window", "3", "2", error="active band window [3, 2] is not contained")
        self.assertEqual(self.cli("--band-window", "2", "3"), "")
        self.check_binary((2, 3))
        warning = self.cli("--allow-partial-window")
        self.assertIn("Warning: partial Energy_window [2, 3]", warning)
        self.assertIn("zero-filled", warning)
        self.check_binary((2, 3))

    def test_explicit_libbse_input(self):
        self.write_momentum(window=(2, 3))
        config = self.run_dir / "custom.in"
        coarse = "bse_use_fine_kgrid 0\n"
        config.write_text(coarse + "INPUT_DIR = aims_export ! relative path\nnocc = 1\nnvirt 1\n")
        self.assertEqual(self.cli("--libbse-in", str(config)), "")
        self.check_binary((2, 3))
        config.write_text(coarse + "input_dir aims_export\nnocc 1\nnvirt 2\n")
        self.cli("--libbse-in", str(config), error="active band window [2, 4] is not contained")
        config.write_text(coarse + "input_dir other_export\nnocc 1\nnvirt 1\n")
        self.cli("--libbse-in", str(config), error="does not identify the FHI-aims export directory")
        config.write_text(coarse + "input_dir aims_export\nnocc\nnvirt 1\n")
        self.cli("--libbse-in", str(config), error="cannot infer active band window")

    def test_discovered_libbse_input(self):
        self.write_momentum(window=(2, 3))
        for config, assignment in (
            (self.run_dir / "libbse.in", "input_dir aims_export"),
            (self.run_dir / "libbse.in", "aims_output_dir aims_export"),
            (self.export / "libbse.in", "input_dir ."),
        ):
            with self.subTest(assignment=assignment):
                config.write_text(f"{assignment}\nbse_use_fine_kgrid 0\nnocc 1\nnvirt 1\n")
                self.assertEqual(self.cli(), "")
                self.check_binary((2, 3))
                config.write_text(f"{assignment}\nbse_use_fine_kgrid 0\nnocc 2\nnvirt 1\n")
                self.cli(error="active band window [1, 3] is not contained")
                config.unlink()
        (self.run_dir / "libbse.in").write_text("input_dir other_export\nnocc 1\nnvirt 1\n")
        self.cli(error="partial Energy_window [2, 3]")

    def test_inconsistent_occupied_bands_rejected(self):
        self.write_momentum(window=(2, 3))
        (self.run_dir / "libbse.in").write_text(
            "input_dir aims_export\nbse_use_fine_kgrid 0\nnocc 1\nnvirt 1\n"
        )
        text = self.band_file.read_text().replace("3 0.0 0.0 0.0", "3 0.2 0.0 0.0", 1)
        self.band_file.write_text(text)
        self.cli(error="highest occupied band differs across k points")

    def test_coarse_velocity_interpolation_requires_full_window(self):
        self.write_momentum(window=(2, 3))
        config = self.run_dir / "libbse.in"
        for fine_grid in ("", "bse_use_fine_kgrid 1\nvelocity_kgrid COARSE\n",
                          "bse_spin_types IPA\nbse_tda tda\n"):
            config.write_text("input_dir aims_export\nnocc 1\nnvirt 1\n" + fine_grid)
            for options in ((), ("--libbse-in", str(config)), ("--band-window", "2", "3")):
                with self.subTest(fine_grid=fine_grid, options=options):
                    self.cli(*options, error="bse_use_fine_kgrid=1) requires the full Energy_window [1, 4]")
                    self.assertFalse(self.output.exists())
        self.write_momentum()
        self.assertEqual(self.cli("--libbse-in", str(config)), "")
        self.check_binary((1, NBANDS))

    def test_fine_optics_file_cannot_be_overwritten_by_scf_conversion(self):
        config = self.run_dir / "libbse.in"
        settings = "input_dir aims_export\nvelocity_kgrid FINE\n"
        self.output.write_bytes(b"existing fine-grid velocity")
        for window in ((2, 3), (1, NBANDS)):
            self.write_momentum(window=window)
            for velocity_file in ("", "velocity_file aims_export/velocity_matrix\n"):
                with self.subTest(window=window, velocity_file=velocity_file):
                    config.write_text(settings + velocity_file)
                    self.cli("--allow-partial-window", error="is the fine-grid velocity_file")
                    self.assertEqual(self.output.read_bytes(), b"existing fine-grid velocity")

    def test_fine_optics_without_headwing_does_not_use_scf_velocity(self):
        self.write_momentum(window=(2, 3))
        config = self.run_dir / "libbse.in"
        fine_velocity = self.run_dir / "fine_velocity"
        fine_velocity.write_bytes(b"existing fine-grid velocity")
        settings = "input_dir aims_export\nvelocity_kgrid fine\nvelocity_file fine_velocity\n"
        for screening in ("", "screened_format librpa_chi0\nchi0_headwing no\n",
                          "screened_format fhi_aims_chi0\nbse_spin_types IPA\nbse_tda tda\n",
                          "screened_format fhi_aims_chi0\nbse_spin_types RPA, IPA\n",
                          "screened_format fhi_aims_chi0\nbse_solver SPECTRUM\n"):
            with self.subTest(screening=screening):
                config.write_text(settings + screening)
                self.cli(error="this LibBSE input does not use SCF-grid velocity")
                self.assertEqual(self.cli("--band-window", "2", "3"), "")
                self.check_binary((2, 3))
                self.assertEqual(fine_velocity.read_bytes(), b"existing fine-grid velocity")

    def test_fine_optics_with_headwing_requires_separate_velocity_and_full_scf_window(self):
        config = self.run_dir / "libbse.in"
        settings = ("input_dir aims_export\nvelocity_kgrid fine\n"
                    "screened_format librpa_chi0\nbse_spin_types IPA, TRIPLET\n")
        self.write_momentum(window=(2, 3))
        config.write_text(settings)
        self.cli(error="give the fine-grid one with velocity_file")
        config.write_text(settings + "bse_solver spectrum\n")
        self.cli(error="give the fine-grid one with velocity_file")
        config.write_text(settings + "velocity_file fine_velocity\n")
        self.cli(error="chi0_headwing screening requires the full Energy_window [1, 4]")
        self.assertFalse(self.output.exists())
        self.write_momentum()
        self.assertEqual(self.cli("--libbse-in", str(config)), "")
        self.check_binary((1, NBANDS))

    def test_chi0_headwing_requires_full_window(self):
        self.write_momentum(window=(2, 3))
        config = self.run_dir / "libbse.in"
        coarse_chi0 = (
            "input_dir aims_export\nnocc 1\nnvirt 1\n"
            "bse_use_fine_kgrid 0\nscreened_format FHI_AIMS_CHI0\n"
        )
        for headwing in ("", "true", "1", "t", ".TRUE.", "yes"):
            with self.subTest(headwing=headwing):
                assignment = f"chi0_headwing {headwing}\n" if headwing else ""
                config.write_text(coarse_chi0 + assignment)
                self.cli(error="chi0_headwing screening requires the full Energy_window [1, 4]")
                self.assertFalse(self.output.exists())
        for headwing in ("false", "0", "f", ".FALSE.", "no"):
            with self.subTest(headwing=headwing):
                config.write_text(coarse_chi0 + f"chi0_headwing {headwing}\n")
                self.assertEqual(self.cli(), "")
                self.check_binary((2, 3))
        for spin_types in ("IPA\nbse_tda tda", "RPA", "RPA, IPA"):
            with self.subTest(spin_types=spin_types):
                config.write_text(coarse_chi0 + f"bse_spin_types {spin_types}\n")
                self.assertEqual(self.cli(), "")
                self.check_binary((2, 3))

    def test_full_window_consumers_can_be_overridden_with_warning(self):
        self.write_momentum(window=(2, 3))
        config = self.run_dir / "libbse.in"
        for settings in ("bse_use_fine_kgrid 1\n",
                         "bse_use_fine_kgrid 0\nscreened_format fhi_aims_chi0\n"):
            config.write_text("input_dir aims_export\nnocc 1\nnvirt 1\n" + settings)
            for options in ((), ("--libbse-in", str(config))):
                with self.subTest(settings=settings, options=options):
                    warning = self.cli(*options, "--allow-partial-window")
                    self.assertIn("Warning: partial Energy_window [2, 3]", warning)
                    self.assertIn("zero-filled", warning)
                    self.check_binary((2, 3))

    def test_invalid_full_window_parameters(self):
        self.write_momentum(window=(2, 3))
        config = self.run_dir / "libbse.in"
        for assignment, error in (
            ("bse_use_fine_kgrid 2", "bse_use_fine_kgrid must be 0 or 1"),
            ("bse_use_fine_kgrid 1.0", "bse_use_fine_kgrid must be 0 or 1"),
            ("bse_use_fine_kgrid 0\nchi0_headwing maybe", "invalid boolean for chi0_headwing"),
            ("velocity_kgrid scf", "velocity_kgrid must be coarse or fine"),
            ("velocity_kgrid fine\nbse_use_fine_kgrid 0",
             "velocity_kgrid fine requires bse_use_fine_kgrid 1"),
            ("velocity_file fine_velocity", "velocity_file is only used with velocity_kgrid fine"),
        ):
            with self.subTest(assignment=assignment):
                config.write_text(f"input_dir aims_export\nnocc 1\nnvirt 1\n{assignment}\n")
                self.cli(error=error)

    def test_window_proofs_are_mutually_exclusive(self):
        self.write_momentum(window=(2, 3))
        self.cli("--band-window", "2", "3", "--libbse-in", str(self.run_dir / "custom.in"),
                 error="--band-window and --libbse-in are mutually exclusive")
        self.assertFalse(self.output.exists())

    def test_nonfinite_momentum_cannot_replace_output(self):
        self.write_momentum()
        self.output.write_bytes(b"existing velocity data")
        for value in (np.nan, np.inf):
            with self.subTest(value=value):
                with h5py.File(self.hdf5, "r+") as handle:
                    handle["Momentummatrix"][(*CELLS[1], 0, 0)] = value
                self.cli(error="non-finite Momentummatrix data at k-point 2")
                self.assertEqual(self.output.read_bytes(), b"existing velocity data")
                self.assertEqual(list(self.export.glob("velocity_matrix.*.tmp")), [])

    def test_input_cannot_be_overwritten(self):
        self.write_momentum()
        alias = self.run_dir / "momentum-alias"
        os.link(self.hdf5, alias)
        for target in (self.hdf5, self.band_file, self.export / "bz_sampling_out", alias):
            with self.subTest(target=target.name):
                before = target.read_bytes()
                with self.assertRaisesRegex(ValueError, "refusing to overwrite input file"):
                    CONVERTER.convert(self.export, target)
                self.assertEqual(target.read_bytes(), before)

    def write_band_gauge(self):
        """Band eigenvectors C_band (own overlap S_k per k) and SCF eigenvectors C_scf = U^T C_band.

        U mixes bands 2 and 3 (a degenerate pair) and changes the phases of bands 1 and 4.
        """
        random_generator = np.random.default_rng(7)
        band_gauge_dir = self.run_dir / "band_export"
        band_gauge_dir.mkdir()
        gauge_rotations = []
        scf_eigenvector_bytes = bytearray(struct.pack("<6i", -12345679, 28, NK, 1, NBANDS, NBANDS))
        payload_start = 24 + NK * 12
        for ik in range(NK):
            scf_eigenvector_bytes.extend(struct.pack("<iq", ik + 1, payload_start + ik * NBANDS * NBANDS * 16))
        for ik in range(NK):
            # Any invertible C_band defines S_k = (C_band^T conj(C_band))^-1.
            band_eigenvectors = (random_generator.normal(size=(NBANDS, NBANDS))
                                 + 1j * random_generator.normal(size=(NBANDS, NBANDS)))
            gauge_rotation = np.zeros((NBANDS, NBANDS), dtype=complex)
            gauge_rotation[0, 0] = np.exp(1j * (0.3 + ik))
            gauge_rotation[3, 3] = -1.0
            degenerate_pair_rotation, _ = np.linalg.qr(
                random_generator.normal(size=(2, 2)) + 1j * random_generator.normal(size=(2, 2)))
            gauge_rotation[1:3, 1:3] = degenerate_pair_rotation
            gauge_rotations.append(gauge_rotation)
            # psi_scf_n = sum_m U[m, n] psi_band_m  ->  C_scf = U^T C_band
            scf_eigenvectors = gauge_rotation.T @ band_eigenvectors
            band_eigenvectors.astype("<c16").tofile(band_gauge_dir / f"band_KS_eigenvector_k_{ik + 1:05d}.txt")
            scf_eigenvector_bytes.extend(scf_eigenvectors.astype("<c16").tobytes())
        (self.export / "KS_eigenvector_0.dat").write_bytes(scf_eigenvector_bytes)
        return band_gauge_dir, gauge_rotations

    def read_velocity_blocks(self):
        payload_start = 28 + NK * 12
        velocity_values = np.frombuffer(self.output.read_bytes()[payload_start:], dtype="<c16")
        return velocity_values.reshape(NK, 3, NBANDS, NBANDS)

    def test_band_gauge_rotation(self):
        self.write_momentum()
        band_gauge_dir, gauge_rotations = self.write_band_gauge()
        CONVERTER.convert(self.export, self.output)
        scf_gauge_blocks = self.read_velocity_blocks().copy()
        self.assertEqual(self.cli("--band-gauge-dir", str(band_gauge_dir)), "")
        band_gauge_blocks = self.read_velocity_blocks()
        for ik in range(NK):
            for alpha in range(3):
                # block = V^T, V_band = U V_scf U^H  ->  block_band = conj(U) block_scf U^T
                expected_block = (gauge_rotations[ik].conj() @ scf_gauge_blocks[ik, alpha]
                                  @ gauge_rotations[ik].T)
                np.testing.assert_allclose(band_gauge_blocks[ik, alpha], expected_block,
                                           rtol=0.0, atol=1.0e-9)

    def test_band_gauge_rejects_wrong_k_order(self):
        self.write_momentum()
        band_gauge_dir, _ = self.write_band_gauge()
        first_band_file = band_gauge_dir / "band_KS_eigenvector_k_00001.txt"
        second_band_file = band_gauge_dir / "band_KS_eigenvector_k_00002.txt"
        first_band_bytes = first_band_file.read_bytes()
        first_band_file.write_bytes(second_band_file.read_bytes())
        second_band_file.write_bytes(first_band_bytes)
        self.cli("--band-gauge-dir", str(band_gauge_dir), error="k-point 1: band and SCF eigenvectors")
        self.assertFalse(self.output.exists())

    def test_band_gauge_rejects_window_cutting_mixed_bands(self):
        band_gauge_dir, _ = self.write_band_gauge()
        self.write_momentum(window=(2, 3))
        self.cli("--allow-partial-window", "--band-gauge-dir", str(band_gauge_dir))
        self.write_momentum(window=(1, 2))
        self.cli("--allow-partial-window", "--band-gauge-dir", str(band_gauge_dir),
                 error="the Energy_window cuts a degenerate group")

    def test_failed_stream_keeps_existing_output(self):
        self.write_momentum()
        self.output.write_bytes(b"existing velocity data")
        read = h5py.Dataset.__getitem__

        def fail_on_second_cell(dataset, key):
            if dataset.name == "/Momentummatrix" and key[:3] == CELLS[1]:
                raise OSError("cannot read momentum cell")
            return read(dataset, key)

        with patch.object(h5py.Dataset, "__getitem__", fail_on_second_cell):
            self.cli(error="cannot read momentum cell")
        self.assertEqual(self.output.read_bytes(), b"existing velocity data")
        self.assertEqual(list(self.export.glob("velocity_matrix.*.tmp")), [])

    def write_ks_momentum(self, window=(1, NBANDS)):
        """mommat_ks_kpt_*.dat ('output librpa ... mommat') with the numbers of write_momentum()."""
        nwindow = window[1] - window[0] + 1
        npairs = nwindow * (nwindow + 1) // 2
        for ik in range(NK):
            # Fortran order [n_pairs, n_spin = 1, 3]: the pair index runs fastest.
            lower_gradients = np.zeros((3, npairs), dtype="<c16")
            for alpha in range(3):
                for pair in range(npairs):
                    base = 1000 * ik + 100 * alpha + pair + 1
                    upper_gradient = complex(base, -base / 10)
                    # The file stores <j|grad|i> = -conj(<i|grad|j>) for i <= j.
                    lower_gradients[alpha, pair] = -upper_gradient.conjugate()
            ks_momentum_header = struct.pack("<6i", ik + 1, window[0], window[1], npairs, 1, 3)
            (self.export / f"mommat_ks_kpt_{ik + 1:06d}.dat").write_bytes(
                ks_momentum_header + lower_gradients.tobytes())

    def write_nao_momentum(self):
        """mommat_nao_kpt_*.dat ('output librpa ... mommat:nao') and KS_eigenvector_0.dat.

        Returns the velocity blocks [k, direction, x, y] in atomic units expected from them.
        """
        random_generator = np.random.default_rng(11)
        expected_blocks = np.zeros((NK, 3, NBANDS, NBANDS), dtype=complex)
        scf_eigenvector_bytes = bytearray(struct.pack("<6i", -12345679, 28, NK, 1, NBANDS, NBANDS))
        payload_start = 24 + NK * 12
        for ik in range(NK):
            scf_eigenvector_bytes.extend(struct.pack("<iq", ik + 1, payload_start + ik * NBANDS * NBANDS * 16))
        for ik in range(NK):
            # M is deliberately not anti-Hermitian: only <n|grad|m> with n <= m may be used.
            nao_momenta = (random_generator.normal(size=(3, NBANDS, NBANDS))
                           + 1j * random_generator.normal(size=(3, NBANDS, NBANDS)))
            scf_eigenvectors = (random_generator.normal(size=(NBANDS, NBANDS))
                                + 1j * random_generator.normal(size=(NBANDS, NBANDS)))
            scf_eigenvector_bytes.extend(scf_eigenvectors.astype("<c16").tobytes())
            nao_momentum_bytes = bytearray(struct.pack("<4i", ik + 1, NBANDS, NBANDS * NBANDS, 3))
            for alpha in range(3):
                # FHI-aims writes each direction in Fortran (column-major) order.
                nao_momentum_bytes.extend(nao_momenta[alpha].astype("<c16").tobytes(order="F"))
                for row in range(NBANDS):
                    for column in range(row, NBANDS):
                        # <row|grad|column> = sum_ab conj(C[row, a]) M[a, b] C[column, b]
                        upper_gradient = np.vdot(scf_eigenvectors[row],
                                                 nao_momenta[alpha] @ scf_eigenvectors[column])
                        upper_velocity = -1j * upper_gradient
                        expected_blocks[ik, alpha, column, row] = upper_velocity
                        expected_blocks[ik, alpha, row, column] = upper_velocity.conjugate()
                    expected_blocks[ik, alpha, row, row] = expected_blocks[ik, alpha, row, row].real
            (self.export / f"mommat_nao_kpt_{ik + 1:06d}.dat").write_bytes(nao_momentum_bytes)
        (self.export / "KS_eigenvector_0.dat").write_bytes(scf_eigenvector_bytes)
        return expected_blocks

    def test_librpa_ks_momentum_source(self):
        self.write_ks_momentum()
        self.assertEqual(self.cli(), "")
        self.check_binary((1, NBANDS))
        # A partial state range follows the same rules as a partial mommat.h5 window.
        self.write_ks_momentum(window=(2, 3))
        self.cli(error="partial Energy_window [2, 3] would zero-fill unsampled bands")
        self.assertEqual(self.cli("--band-window", "2", "3"), "")
        self.check_binary((2, 3))

    def test_librpa_nao_momentum_source(self):
        expected_blocks = self.write_nao_momentum()
        self.assertEqual(self.cli(), "")
        np.testing.assert_allclose(self.read_velocity_blocks(),
                                   expected_blocks * CONVERTER.ATOMIC_TO_EV_ANGSTROM,
                                   rtol=0.0, atol=1.0e-9)
        with self.assertRaisesRegex(ValueError, "refusing to overwrite input file"):
            CONVERTER.convert(self.export, self.export / "mommat_nao_kpt_000001.dat")
        (self.export / "KS_eigenvector_0.dat").unlink()
        self.cli(error="mommat_nao_kpt_*.dat momentum source needs KS_eigenvector_*.dat")

    def test_momentum_source_selection(self):
        self.cli(error="no momentum matrix in")
        self.write_ks_momentum()
        self.assertEqual(CONVERTER.convert(self.export, self.output), "ks")
        # mommat_nao_kpt_*.dat gives the mommat.h5 numbers, so it comes before mommat_ks_kpt_*.dat.
        expected_nao_blocks = self.write_nao_momentum()
        self.assertEqual(CONVERTER.convert(self.export, self.output), "nao")
        np.testing.assert_allclose(self.read_velocity_blocks(),
                                   expected_nao_blocks * CONVERTER.ATOMIC_TO_EV_ANGSTROM,
                                   rtol=0.0, atol=1.0e-9)
        self.assertEqual(self.cli("--momentum-source", "ks"), "")
        self.check_binary((1, NBANDS))
        # An existing mommat.h5 keeps the earlier behaviour.
        self.write_momentum()
        self.assertEqual(CONVERTER.convert(self.export, self.output), "hdf5")
        self.check_binary((1, NBANDS))

    def test_librpa_sources_do_not_need_h5py(self):
        self.write_ks_momentum()
        self.write_momentum()
        with patch.object(CONVERTER, "h5py", None):
            self.cli(error="reading mommat.h5 requires the h5py package")
            self.assertEqual(self.cli("--momentum-source", "ks"), "")
        self.check_binary((1, NBANDS))

    def test_invalid_librpa_momentum_cannot_replace_output(self):
        self.write_ks_momentum()
        self.write_nao_momentum()
        self.output.write_bytes(b"existing velocity data")
        for momentum_source, file_stem, size_error in (
            ("ks", "mommat_ks_kpt", "does not hold 3 x 10 complex values"),
            ("nao", "mommat_nao_kpt", "does not hold 3 x 4 x 4 complex values"),
        ):
            with self.subTest(momentum_source=momentum_source):
                second_k_file = self.export / f"{file_stem}_000002.dat"
                valid_bytes = second_k_file.read_bytes()
                second_k_file.write_bytes(valid_bytes[:-16])
                self.cli("--momentum-source", momentum_source, error=size_error)
                # The header must carry the k index of the file name.
                second_k_file.write_bytes(struct.pack("<i", 3) + valid_bytes[4:])
                self.cli("--momentum-source", momentum_source, error="unsupported header")
                second_k_file.write_bytes(valid_bytes[:-8] + struct.pack("<d", np.nan))
                self.cli("--momentum-source", momentum_source,
                         error="non-finite momentum data at k-point 2")
                second_k_file.unlink()
                self.cli("--momentum-source", momentum_source, error=second_k_file.name)
                self.assertEqual(self.output.read_bytes(), b"existing velocity data")
                self.assertEqual(list(self.export.glob("velocity_matrix.*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
