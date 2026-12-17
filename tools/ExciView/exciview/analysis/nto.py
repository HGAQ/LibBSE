"""Natural transition orbitals of scalar, q=0 transition matrices."""

from dataclasses import dataclass, replace
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class NTOResult:
    """Reduced ket columns in producer order, with raw squared singular values.

    Each tie is (k, first, stop), a half-open range of adjacent singular
    values separated by at most 32 eps max(nv, nc) sigma[k, 0], using
    double-precision machine epsilon. Only the joint subspace
    is defined in a tie. Zero-weight columns have no physical meaning.
    """

    sigma: np.ndarray
    weights: np.ndarray
    hole: np.ndarray
    electron: np.ndarray
    norm2: float
    participation: float
    k_indices: np.ndarray
    tie_groups: tuple
    tie_tolerance: np.ndarray
    reconstruction_error: float
    wavefunction_gauge: Optional[str] = None


def _matrix(x):
    x = np.asarray(x)
    if x.ndim not in (2, 3) or not x.size or x.dtype.kind not in "iufc":
        raise ValueError("Expected a nonempty numeric (nv,nc) or (nk,nv,nc) matrix.")
    x = x.astype(np.complex128 if np.iscomplexobj(x) else np.float64, copy=False)
    if not np.isfinite(x).all():
        raise ValueError("Transition amplitudes must be finite.")
    norm2 = float(np.vdot(x, x).real)
    if not np.isfinite(norm2) or norm2 <= 0:
        raise ValueError("Expected a finite, nonzero transition norm.")
    return (x[None] if x.ndim == 2 else x), norm2


def decompose(x):
    """Factor canonical X without any k weighting or block normalization."""
    x, norm2 = _matrix(x)
    nk, nv, nc = x.shape
    try:
        u, sigma, vh = np.linalg.svd(x, full_matrices=False)
    except np.linalg.LinAlgError as error:
        raise ValueError(f"NTO SVD failed for shape {x.shape}.") from error
    weights = sigma**2
    error = float(np.linalg.norm((u * sigma[:, None, :]) @ vh - x) / np.sqrt(norm2))
    tolerance = 32 * np.finfo(float).eps * max(nv, nc)
    if not error <= tolerance or not np.isclose(weights.sum(), norm2, atol=0, rtol=tolerance):
        raise ValueError("NTO reconstruction or weight trace failed.")
    # Resolve gaps only above the scale of the block's SVD roundoff.
    gaps = tolerance * sigma[:, 0]
    ties = []
    for k, row in enumerate(sigma):
        start = 0
        for stop in range(1, len(row) + 1):
            if stop == len(row) or row[stop-1] - row[stop] > gaps[k]:
                if stop - start > 1:
                    ties.append((k, start, stop))
                start = stop
    participation = float(1 / np.sum((weights / norm2)**2))
    # H enters the excitation as a bra, whereas E multiplies the ket.
    return NTOResult(sigma, weights, u.conj(), vh.swapaxes(-1, -2), norm2,
                     participation, np.arange(nk), tuple(ties), gaps, error)


def from_state(state):
    """Use the producer's canonical amplitude accessor exactly once."""
    state.require_tda()
    if getattr(state, "coefficients_y", None) is not None:
        raise ValueError("NTO analysis requires TDA without Y amplitudes.")
    x = state.canonical_x_coefficients()
    if np.shape(x) != (state.nk, state.nv, state.nc):
        raise ValueError("Transition shape does not match the state dimensions.")
    result = decompose(x)
    if not np.isclose(result.norm2, 1, atol=state.norm_atol, rtol=state.norm_rtol):
        raise ValueError(f"Invalid TDA state normalization: {result.norm2}.")
    return replace(result, wavefunction_gauge=getattr(state, "wavefunction_gauge", None) or "unknown")


def _select(provider, ks, v_start, c_start, nv, nc):
    if (any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
            for i in (v_start, c_start)) or v_start < 1 or c_start < v_start + nv):
        raise ValueError("Expected disjoint one-based band windows.")
    bands = (*range(v_start, v_start + nv), *range(c_start, c_start + nc))
    provider.select_grid([(k + 1, band) for k in ks for band in bands])


def _densities(provider, k, start, columns):
    """Accumulate a small batch of ket columns with one orbital grid in memory."""
    if hasattr(provider, "iter_linear_combinations"):
        densities = np.empty((columns.shape[1], *provider.shape))
        bands = range(start, start+len(columns))
        for ids, values in provider.iter_linear_combinations(k+1, bands, columns):
            densities.reshape(len(densities), -1)[:, ids] = np.abs(values.T)**2
        return densities
    fields = np.zeros((columns.shape[1], *provider.shape), dtype=np.complex128)
    for band, row in enumerate(columns, start):
        grid, _ = provider.read_orbital(k + 1, band)
        if grid.shape != tuple(provider.shape) or not np.isfinite(grid).all():
            raise ValueError(f"Invalid orbital grid at k={k+1}, band={band}.")
        for field, coefficient in zip(fields, row):
            field += coefficient * grid
    return np.abs(fields)**2


def _require_native(result):
    if result.wavefunction_gauge not in (None, "native"):
        raise ValueError("NTO fields require the native orbital gauge.")


def validate_pairs(result, pairs):
    """Validate requested nonzero pairs before any orbital I/O."""
    nk, r = result.sigma.shape
    for k, i in pairs:
        if (any(isinstance(j, bool) or not isinstance(j, (int, np.integer)) for j in (k, i))
                or not 0 <= k < nk or not 0 <= i < r or not result.weights[k, i]):
            raise ValueError(f"Invalid or zero-weight NTO pair ({k}, {i}).")


def iter_fields(result, provider, *, v_start, c_start, pairs=None):
    """Yield (k, i, |H|², |E|²) in Å⁻³ for zero-based pairs in request order.

    By default yield all nonzero pairs. For raw matrices the caller must
    ensure that the orbital basis matches the supplied coefficients.
    """
    _require_native(result)
    if pairs is None:
        pairs = zip(*np.nonzero(result.weights))
    pairs = list(pairs)
    validate_pairs(result, pairs)
    if not pairs:
        return
    _select(provider, dict.fromkeys(k for k, _ in pairs), v_start, c_start,
            result.hole.shape[1], result.electron.shape[1])
    for k, i in pairs:
        hole = _densities(provider, k, v_start, result.hole[k, :, i:i+1])
        electron = _densities(provider, k, c_start, result.electron[k, :, i:i+1])
        yield k, i, hole[0], electron[0]


def coherent_marginals(result_or_x, provider, *, v_start, c_start):
    """Return exact (hole, electron) folded densities in Å⁻³, including interference.

    For orthonormal orbitals each primitive integral is W. Divide the repeated
    density by nk on the BvK supercell. Raw canonical X must match the provider.
    """
    if isinstance(result_or_x, NTOResult):
        result = result_or_x
        _require_native(result)
        hole, electron = result.hole, result.electron
        sigma = result.sigma
    else:
        x, _ = _matrix(result_or_x)
        # Partner-band sums give the same marginals without computing an SVD.
        hole, electron = x.conj(), x.swapaxes(-1, -2)
        sigma = None
    nk = len(hole)
    _select(provider, range(nk), v_start, c_start, hole.shape[1], electron.shape[1])
    totals = []
    for start, coefficients in ((v_start, hole), (c_start, electron)):
        total = np.zeros(provider.shape, dtype=np.float64)
        for k, block in enumerate(coefficients):
            for i in range(0, block.shape[1], 8):
                batch = block[:, i:i+8]
                if sigma is not None:
                    batch = batch * sigma[k, i:i+8]
                if hasattr(provider, "iter_linear_combinations"):
                    bands = range(start, start+len(batch))
                    for ids, values in provider.iter_linear_combinations(k+1, bands, batch):
                        total.ravel()[ids] += (np.abs(values)**2).sum(axis=1)
                else:
                    total += _densities(provider, k, start, batch).sum(axis=0)
        totals.append(total)
    return tuple(totals)
