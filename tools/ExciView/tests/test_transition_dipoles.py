import tempfile
import unittest
from pathlib import Path

import numpy as np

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

    def test_reproduces_the_tutorial_gaussian_formula(self):
        energy = 2.0
        width = 0.2
        spectrum = gaussian_absorption_spectrum(
            [energy], [[3 + 0j, 0, 0]], [energy], width, n_kpoints=5, cell_volume_bohr3=10
        )
        ev_to_hartree = 1.0 / 27.2113845
        expected = (
            1.0 / (np.sqrt(2 * np.pi) * width * ev_to_hartree)
            * 4 * np.pi**2 / (5 * 10)
            * 9 / (energy * ev_to_hartree)**2
        )
        np.testing.assert_allclose(spectrum, [expected])

    def test_reproduces_the_reference_lorentzian_formula(self):
        energy = 2.0
        width = 0.2
        dipole = 3.0
        spectrum = lorentzian_absorption_spectrum(
            [energy], [[dipole, 0, 0]], [energy], width,
            n_kpoints=5, cell_volume_bohr3=10,
        )
        ev_to_hartree = 1.0 / 27.2113845
        tau = 1j * width
        response = dipole**2 / (energy * ev_to_hartree + width * ev_to_hartree)
        response *= 1 / (energy - energy + tau) + 1 / (energy + energy + tau)
        expected = (
            np.real(1j * response / (energy + tau))
            * 2 / (width * ev_to_hartree * np.pi)
            * 4 * np.pi / (5 * 10) / ev_to_hartree
        )
        np.testing.assert_allclose(spectrum, [expected])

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
