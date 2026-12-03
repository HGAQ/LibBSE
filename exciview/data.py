"""Validated data structures for periodic BSE exciton states."""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np

from .io.elsi import read_elsi_state_dense


@dataclass(frozen=True)
class KPoint:
    """One zero-based full-grid k-point and its FHI-aims integration weight."""

    index: int
    fractional_coordinates: Tuple[float, float, float]
    weight: float

    def __post_init__(self):
        if (
            isinstance(self.index, bool)
            or not isinstance(self.index, (int, np.integer))
            or self.index < 0
            or len(self.fractional_coordinates) != 3
            or not np.all(np.isfinite(self.fractional_coordinates))
            or not np.isfinite(self.weight)
            or self.weight <= 0
        ):
            raise ValueError("Invalid k-point metadata.")

    @property
    def aims_index(self):
        """Return the corresponding one-based FHI-aims k-point index."""
        return self.index + 1


class ExcitonState:
    """One zero-based BSE state reshaped in C order as ``(k, valence, conduction)``."""

    def __init__(self, state_idx, nk, nv, nc, nk_grid=(1, 1, 1), k_points=None):
        integer_types = (int, np.integer)
        if any(
            isinstance(value, bool) or not isinstance(value, integer_types) or value <= 0
            for value in (nk, nv, nc)
        ):
            raise ValueError("Exciton dimensions must be positive integers.")
        if (
            len(nk_grid) != 3
            or any(
                isinstance(value, bool)
                or not isinstance(value, integer_types)
                or value <= 0
                for value in nk_grid
            )
            or np.prod(nk_grid) != nk
        ):
            raise ValueError("k-grid dimensions do not match the k-point count.")
        if (
            isinstance(state_idx, bool)
            or not isinstance(state_idx, integer_types)
            or state_idx < 0
        ):
            raise ValueError("State index must be zero-based and nonnegative.")
        if k_points is not None:
            if (
                len(k_points) != nk
                or any(not isinstance(point, KPoint) for point in k_points)
                or any(point.index != index for index, point in enumerate(k_points))
                or not np.isclose(sum(point.weight for point in k_points), 1.0,
                                  rtol=1e-10, atol=1e-12)
            ):
                raise ValueError("k-point metadata does not match the k-point count.")

        self.id = int(state_idx)
        self.nk = int(nk)
        self.nv = int(nv)
        self.nc = int(nc)
        self.nk_grid = tuple(int(value) for value in nk_grid)
        self.k_points = tuple(k_points) if k_points is not None else None
        self.run_metadata = None
        self.coefficients = None
        self.coefficients_y = None
        self.bse_approximation = "tda"
        self.amplitude_convention = None
        self.wavefunction_gauge = "unknown"
        self.norm_atol = 1e-10
        self.norm_rtol = 1e-8
        self.provenance = {}
        self.input_paths = ()
        self.energy_ry = None
        self.weights = None
        self.v_start = 0
        self.c_start = 0

    @classmethod
    def from_run(cls, metadata, state_idx):
        """Load one state using only validated :class:`RunMetadata`."""
        state = cls(
            state_idx,
            metadata.nk,
            metadata.nv,
            metadata.nc,
            metadata.k_grid,
            metadata.kpoint_records,
        )
        state.v_start = metadata.valence_bands[0]
        state.c_start = metadata.conduction_bands[0]
        state.run_metadata = metadata
        state.load_from_aims(metadata.eigenvector_file)
        state.input_paths = metadata.source_files
        return state

    @classmethod
    def from_libbse(cls, run_dir, state_idx, v_start, c_start, spin="singlet", bse_mode="tda"):
        """Load one state directly from LibBSE rank-local ASCII files."""
        from .io.libbse import (
            LibBSERunMetadata,
            _check_state_index,
            _relative_provenance,
            read_libbse_amplitudes,
        )

        metadata = LibBSERunMetadata.from_directory(run_dir, v_start, c_start, spin, bse_mode)
        _check_state_index(state_idx, metadata.nstates)
        x, y = read_libbse_amplitudes(metadata, state_idx=state_idx)
        provenance = _relative_provenance(metadata.source_files, metadata.directory)
        return cls._from_libbse_data(state_idx, metadata, x[0], None if y is None else y[0],
                                     "pv_pc_conj", provenance)

    @classmethod
    def from_npz(cls, filename, state_idx):
        """Load one state from a current or legacy LibBSE amplitude archive."""
        from .io.libbse import _read_npz

        state = cls._from_libbse_data(state_idx, *_read_npz(filename, state_idx))
        state.input_paths = (Path(filename).expanduser().resolve(),)
        return state

    @classmethod
    def _from_libbse_data(cls, state_idx, metadata, x, y, convention, provenance):
        from .io.libbse import ASCII_NORM_ATOL

        if convention not in ("pv_pc_conj", "pv_conj_pc"):
            raise ValueError("Unknown exciton amplitude convention.")
        state = cls(state_idx, metadata.nk, metadata.nv, metadata.nc, metadata.k_grid,
                    metadata.kpoint_records)
        state.run_metadata = metadata
        state.v_start = metadata.v_start
        state.c_start = metadata.c_start
        state.bse_approximation = metadata.bse_approximation
        state.amplitude_convention = convention
        state.wavefunction_gauge = metadata.wavefunction_gauge
        state.norm_atol = ASCII_NORM_ATOL
        state.norm_rtol = 0.0
        state.provenance = provenance
        state.input_paths = metadata.source_files
        state.energy_ry = float(metadata.energies_ry[metadata.state_row(state_idx)])
        state.coefficients = x
        state.coefficients_y = y
        state.weights = np.abs(x) ** 2 if y is None else None
        return state

    def load_from_aims(self, filename):
        """Load one ELSI CSC column and validate its dimensions and unit norm."""
        dense_vec = read_elsi_state_dense(filename, self.id)
        expected = self.nk * self.nv * self.nc
        if dense_vec.size != expected:
            raise ValueError(f"Dimension mismatch: expected {expected}, got {dense_vec.size}.")

        coefficients = dense_vec.reshape((self.nk, self.nv, self.nc))
        weights = np.abs(coefficients) ** 2
        norm = weights.sum()
        if not np.isfinite(norm) or not np.isclose(norm, 1.0, rtol=1e-8, atol=1e-10):
            raise ValueError(f"Invalid exciton normalization: {norm:.16g} (expected 1).")
        self.coefficients = coefficients
        self.coefficients_y = None
        self.bse_approximation = "tda"
        self.amplitude_convention = "pv_conj_pc"
        self.wavefunction_gauge = "native"
        self.norm_atol = 1e-10
        self.norm_rtol = 1e-8
        self.weights = weights
        self.input_paths = (Path(filename).expanduser().resolve(),)
        return self

    def canonical_x_coefficients(self):
        """Return X in the convention transforming as p_v times conj(p_c)."""
        if self.amplitude_convention == "pv_pc_conj":
            return self.coefficients
        if self.amplitude_convention == "pv_conj_pc":
            return np.conj(self.coefficients)
        raise ValueError("Unknown exciton amplitude convention.")

    def canonical_y_coefficients(self):
        """Return the canonical Full-BSE Y, or None for TDA."""
        if self.amplitude_convention == "pv_pc_conj":
            return self.coefficients_y
        if self.amplitude_convention == "pv_conj_pc":
            return None if self.coefficients_y is None else np.conj(self.coefficients_y)
        raise ValueError("Unknown exciton amplitude convention.")

    def require_tda(self):
        """Reject Full-BSE states in analyses based on TDA weights."""
        if self.bse_approximation != "tda":
            raise ValueError("This analysis requires TDA amplitudes. Full-BSE states are unsupported.")

    def get_hole_weights(self):
        """Return weights summed over conduction bands: ``W(k, v)``."""
        self.require_tda()
        return np.sum(self.weights, axis=2)

    def get_electron_weights(self):
        """Return weights summed over valence bands: ``W(k, c)``."""
        self.require_tda()
        return np.sum(self.weights, axis=1)

    def get_k_coords(self, k_linear_idx):
        """Return fractional coordinates for one zero-based k-point index."""
        if not 0 <= k_linear_idx < self.nk:
            raise ValueError(f"k-point index {k_linear_idx} is outside [0, {self.nk}).")
        if self.k_points is not None:
            return self.k_points[k_linear_idx].fractional_coordinates
        nkx, nky, nkz = self.nk_grid
        iz = k_linear_idx % nkz
        iy = (k_linear_idx // nkz) % nky
        ix = k_linear_idx // (nkz * nky)
        return (ix / nkx, iy / nky, iz / nkz)


# Backward-compatible name retained for existing callers.
Exciton = ExcitonState
