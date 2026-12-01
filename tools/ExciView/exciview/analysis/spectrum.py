"""Optical spectra derived from periodic BSE transition dipoles."""

import numpy as np


_HARTREE_EV = 27.2113845
_CHUNK_SIZE = 256


def _spectrum_inputs(energies_eV, dipoles, energy_grid_eV, width_eV, n_kpoints,
                     cell_volume_bohr3, axis):
    energies_eV = np.asarray(energies_eV, dtype=float)
    dipoles = np.asarray(dipoles, dtype=complex)
    energy_grid_eV = np.asarray(energy_grid_eV, dtype=float)
    if (energies_eV.ndim != 1 or dipoles.shape != (energies_eV.size, 3) or
            energy_grid_eV.ndim != 1 or not np.all(np.isfinite(energies_eV)) or
            not np.all(np.isfinite(dipoles)) or not np.all(np.isfinite(energy_grid_eV))):
        raise ValueError("Invalid transition-dipole arrays.")
    if (
        np.any(energies_eV <= 0)
        or not np.isfinite(width_eV)
        or width_eV <= 0
        or isinstance(n_kpoints, bool)
        or not isinstance(n_kpoints, (int, np.integer))
        or n_kpoints <= 0
        or not np.isfinite(cell_volume_bohr3)
        or cell_volume_bohr3 <= 0
    ):
        raise ValueError(
            "Energies, finite positive width/cell volume, and a positive integer "
            "k-point count are required."
        )
    if axis not in (None, 0, 1, 2):
        raise ValueError("axis must be None, 0, 1, or 2.")
    strengths = np.abs(dipoles)**2
    strengths = strengths.mean(axis=1) if axis is None else strengths[:, axis]
    return energies_eV, strengths, energy_grid_eV


def gaussian_absorption_spectrum(
    energies_eV,
    dipoles,
    energy_grid_eV,
    width_eV,
    n_kpoints,
    cell_volume_bohr3,
    axis=0,
):
    """Return Gaussian-broadened epsilon_2 from the FHI-aims tutorial formula."""
    energies_eV, strengths, energy_grid_eV = _spectrum_inputs(
        energies_eV, dipoles, energy_grid_eV, width_eV, n_kpoints,
        cell_volume_bohr3, axis,
    )
    ev_to_hartree = 1.0 / _HARTREE_EV
    result = np.zeros_like(energy_grid_eV)
    for start in range(0, energies_eV.size, _CHUNK_SIZE):
        energies = energies_eV[start:start + _CHUNK_SIZE]
        weights = strengths[start:start + _CHUNK_SIZE] / (energies * ev_to_hartree)**2
        gaussians = np.exp(
            -0.5 * ((energy_grid_eV[:, None] - energies[None, :]) / width_eV)**2
        )
        result += gaussians @ weights
    prefactor = (
        1.0 / (np.sqrt(2.0 * np.pi) * width_eV * ev_to_hartree)
        * 4.0 * np.pi**2 / (n_kpoints * cell_volume_bohr3)
    )
    return prefactor * result


def lorentzian_absorption_spectrum(
    energies_eV,
    dipoles,
    energy_grid_eV,
    width_eV,
    n_kpoints,
    cell_volume_bohr3,
    axis=0,
):
    """Return Lorentz-broadened epsilon_2 for the documented FHI-aims workflow."""
    energies_eV, strengths, energy_grid_eV = _spectrum_inputs(
        energies_eV, dipoles, energy_grid_eV, width_eV, n_kpoints,
        cell_volume_bohr3, axis,
    )
    ev_to_hartree = 1.0 / _HARTREE_EV
    width_hartree = width_eV * ev_to_hartree
    tau = 1j * width_eV
    grid = energy_grid_eV[:, None]
    result = np.zeros_like(energy_grid_eV)
    for start in range(0, energies_eV.size, _CHUNK_SIZE):
        energies = energies_eV[start:start + _CHUNK_SIZE]
        weights = strengths[start:start + _CHUNK_SIZE]
        response = (
            weights[None, :] / (energies[None, :] * ev_to_hartree + width_hartree)
            * (1.0 / (grid - energies[None, :] + tau)
               + 1.0 / (grid + energies[None, :] + tau))
        )
        result += np.real(1j * response / (grid + tau)).sum(axis=1)
    prefactor = (
        2.0 / (width_hartree * np.pi)
        * 4.0 * np.pi / (n_kpoints * cell_volume_bohr3)
        / ev_to_hartree
    )
    return prefactor * result
