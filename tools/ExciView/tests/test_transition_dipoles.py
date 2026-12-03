import tempfile
import unittest
from pathlib import Path

import numpy as np

from exciview._constants import HARTREE_TO_EV
from exciview.analysis.spectrum import (
    gaussian_absorption_spectrum,
    lorentzian_absorption_spectrum,
)
from exciview.io import parse_bse_transition_dipoles


HEADER = (
    "Eigenvalue(eV) Real(S_x) Imag(S_x) Abs(S_x) Real(S_y) Imag(S_y) "
    "Abs(S_y) Real(S_z) Imag(S_z) Abs(S_z)\n"
)


class TransitionDipoleTests(unittest.TestCase):
    def test_parses_fhi_aims_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "BSE_transition_dipole.dat"
            path.write_text(
                HEADER
                + "2.0 3.0 4.0 5.0 0.0 0.0 0.0 5.0 12.0 13.0\n"
                + "3.0 0.0 0.0 0.0 6.0 8.0 10.0 0.0 0.0 0.0\n"
            )
            energies, dipoles = parse_bse_transition_dipoles(path)
            np.testing.assert_allclose(energies, [2.0, 3.0])
            np.testing.assert_allclose(dipoles, [[3 + 4j, 0, 5 + 12j], [0, 6 + 8j, 0]])

    def test_parses_headerless_production_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "production.dat"
            path.write_text("2.0 3.0 4.0 5.0 0.0 0.0 0.0 5.0 12.0 13.0\n")
            energies, dipoles = parse_bse_transition_dipoles(path)
            np.testing.assert_allclose(energies, [2.0])
            np.testing.assert_allclose(dipoles, [[3 + 4j, 0, 5 + 12j]])

    def test_rejects_inconsistent_magnitudes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "BSE_transition_dipole.dat"
            path.write_text(HEADER + "2.0 3.0 4.0 6.0 0 0 0 0 0 0\n")
            with self.assertRaisesRegex(ValueError, "magnitudes"):
                parse_bse_transition_dipoles(path)

    def test_magnitude_tolerance_scales_for_large_dipoles(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dipoles.dat"
            path.write_text(HEADER + "2.0 600 800 1000.001 0 0 0 0 0 0\n")
            self.assertEqual(parse_bse_transition_dipoles(path)[1][0, 0], 600 + 800j)
            path.write_text(HEADER + "2.0 600 800 1000.1 0 0 0 0 0 0\n")
            with self.assertRaisesRegex(ValueError, "magnitudes"):
                parse_bse_transition_dipoles(path)

    def test_reproduces_the_tutorial_gaussian_formula(self):
        energy = 2.0
        width = 0.2
        spectrum = gaussian_absorption_spectrum(
            [energy], [[3 + 0j, 0, 0]], [energy], width, n_kpoints=5, cell_volume_bohr3=10
        )
        ev_to_hartree = 1.0 / HARTREE_TO_EV
        expected = (
            1.0 / (np.sqrt(2 * np.pi) * width * ev_to_hartree)
            * 4 * np.pi**2 / (5 * 10)
            * 9 / (energy * ev_to_hartree)**2
        )
        np.testing.assert_allclose(spectrum, [expected])

    def test_lorentzian_odd_symmetry_and_integrated_weight(self):
        energies = np.array([2.0, 3.5])
        dipoles = [[3 + 4j, 1, 0], [0, 1j, 2]]
        strengths = np.array([26, 5]) / 3
        nk, volume = 5, 10
        grid = np.linspace(0, 100, 50_001)
        gaussian_weights = (HARTREE_TO_EV * 4 * np.pi**2 / (nk * volume)
                            * strengths / (energies / HARTREE_TO_EV)**2)
        for width in (0.40, 0.20, 0.10, 0.05, 0.01):
            with self.subTest(width=width):
                spectrum = lorentzian_absorption_spectrum(
                    energies, dipoles, grid, width, nk, volume, axis=None
                )
                negative = lorentzian_absorption_spectrum(
                    energies, dipoles, -grid, width, nk, volume, axis=None
                )
                self.assertEqual(spectrum[0], 0.0)
                self.assertTrue(np.all(spectrum >= 0))
                np.testing.assert_allclose(negative, -spectrum, rtol=1e-14, atol=0)
                integrated = (grid[1] - grid[0]) * (spectrum.sum() - spectrum[-1] / 2)
                expected = gaussian_weights @ (2 / np.pi * np.arctan(energies / width))
                self.assertLess(abs(integrated / expected - 1), 1e-3)

    def test_lorentzian_and_gaussian_agree_in_the_narrow_peak_limit(self):
        width = 0.001
        grid = np.linspace(0, 100, 250_001)
        args = ([2], [[3 + 4j, 0, 0]], grid, width, 5, 10)
        lorentz = lorentzian_absorption_spectrum(*args)
        gaussian = gaussian_absorption_spectrum(*args)
        peak = 5000
        self.assertEqual(grid[peak], 2.0)
        self.assertAlmostEqual(lorentz[peak] / gaussian[peak], np.sqrt(2 / np.pi), delta=1e-7)
        lorentz_weight = lorentz.sum() - (lorentz[0] + lorentz[-1]) / 2
        gaussian_weight = gaussian.sum() - (gaussian[0] + gaussian[-1]) / 2
        self.assertLess(abs(lorentz_weight / gaussian_weight - 1), 1e-3)

    def test_rejects_invalid_spectrum_parameters(self):
        with self.assertRaises(ValueError):
            gaussian_absorption_spectrum([2], [[1, 0, 0]], [2], 0, 1, 1)
        with self.assertRaises(ValueError):
            gaussian_absorption_spectrum([2], [[1, 0, 0]], [2], np.nan, 1, 1)
        with self.assertRaises(ValueError):
            gaussian_absorption_spectrum([2], [[1, 0, 0]], [2], 0.1, 1.5, 1)
        with self.assertRaises(ValueError):
            gaussian_absorption_spectrum([2], [[1, 0, 0]], [2], 0.1, 1, np.inf)
        with self.assertRaises(ValueError):
            gaussian_absorption_spectrum([2], [[1, 0, 0]], [2], 0.1, 1, 1, axis=3)


if __name__ == "__main__":
    unittest.main()
