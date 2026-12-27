"""Dynamical transition orbitals for fixed occupied subspaces."""

import numpy as np


def _numeric(value, name, real=False):
    a = np.asarray(value)
    if not a.size or a.dtype.kind not in ("iuf" if real else "iufc") or not np.isfinite(a).all():
        raise ValueError(f"Expected finite numeric {name}.")
    return a.astype(complex if np.iscomplexobj(a) else float, copy=False)


def _trajectory(value):
    a = _numeric(value, "trajectory")
    if a.ndim not in (2, 3, 4):
        raise ValueError("Expected (frames,k,basis,occupied) with optional leading axes.")
    return a.reshape((1,) * (4 - a.ndim) + a.shape)


def _max(a):
    return np.max(np.abs(a))


def _match(score):
    """Maximum weight square assignment by shortest augmenting paths."""
    n = len(score)
    u, v = np.zeros((2, n + 1))
    row, parent = np.zeros((2, n + 1), dtype=int)
    for i in range(1, n + 1):
        row[0] = i
        j = 0
        used = np.zeros(n + 1, bool)
        cost = np.full(n + 1, np.inf)
        while row[j]:
            used[j] = True
            free = np.flatnonzero(~used)
            reduced = -score[row[j] - 1, free - 1] - u[row[j]] - v[free]
            better = reduced < cost[free]
            cost[free[better]] = reduced[better]
            parent[free[better]] = j
            next_j = free[cost[free].argmin()]
            step = cost[next_j]
            u[row[used]] += step
            v[used] -= step
            cost[free] -= step
            j = next_j
        while j:
            row[j] = row[parent[j]]
            j = parent[j]
    return np.argsort(row[1:])


def _repair_promotions(m, v, b, cosine, w, cos_tol):
    """Resolve near-unit weights inside their joint right singular subspace."""
    k = int(np.sum(w > 1 - 1e-4))
    # A user-supplied loose cutoff can include additional columns.
    k = max(k, int(np.sum(cosine <= cos_tol)))
    while 0 < k < len(w) and w[k - 1] - w[k] < 1e-3:
        k += 1
    if not k:
        raise ValueError("Inconsistent occupied subspaces.")
    rest = b[:, k:]
    mc = m @ v[:, :k]
    for _ in range(2):
        mc -= rest @ (rest.conj().T @ mc)
    # Work in complement coordinates so even zero singular vectors complete
    # the holes there. Keep both sides of each small nonzero pair aligned.
    basis = np.linalg.qr(rest, mode="complete")[0][:, len(w) - k :]
    uc, sc, vhc = np.linalg.svd(basis.conj().T @ mc, full_matrices=False)
    b[:, :k] = basis @ uc[:, ::-1]
    v[:, :k] = v[:, :k] @ vhc.conj().T[:, ::-1]
    cosine[:k] = sc[::-1]
    return k


def _pair(ref, td, apply, chol, tol, sin_tol, cos_tol):
    identity = np.eye(td.shape[1])
    ref_err = _max(ref.conj().T @ apply(ref) - identity)
    td_err = _max(td.conj().T @ apply(td) - identity)
    if not (ref_err <= tol and td_err <= tol):
        raise ValueError("Occupied orbitals are not S-orthonormal.")
    m = ref.conj().T @ apply(td)
    delta = td - ref @ m
    delta -= ref @ (ref.conj().T @ apply(delta))
    x = delta if chol is None else chol.conj().T @ delta
    u_x, sine, vh = np.linalg.svd(x, full_matrices=False)
    v = vh.conj().T
    b = m @ v
    cosine = np.linalg.norm(b, axis=0)
    regular = cosine > cos_tol
    b[:, regular] /= cosine[regular]
    if not regular.all() or _max(b.conj().T @ b - identity) > tol:
        k = _repair_promotions(m, v, b, cosine, sine**2, cos_tol)
        if _max(b.conj().T @ b - identity) > tol:
            raise ValueError("Unable to resolve orthonormal holes.")
        # Reconstruct only the rotated, well-conditioned residual columns.
        dc = delta @ v[:, :k]
        xc = dc if chol is None else chol.conj().T @ dc
        sine[:k] = np.linalg.norm(xc, axis=0)
        np.divide(xc, sine[:k], out=u_x[:, :k], where=sine[:k] > sin_tol)
    if not np.max(sine**2) <= 1 + tol:
        raise ValueError("Excitation weight exceeds one.")
    w = np.minimum(sine**2, 1)
    cosine = np.minimum(cosine, 1)
    hole = ref @ b
    active = sine > sin_tol
    electron = np.zeros_like(delta)
    if active.any():
        # Using the left singular vectors avoids amplification by 1/sine.
        e = u_x[:, active]
        if chol is not None:
            e = np.linalg.solve(chol.conj().T, e)
        for _ in range(2):
            e -= ref @ (ref.conj().T @ apply(e))
        # Removing reference leakage from several very weak columns can
        # couple them. Cholesky QR normalizes in order, strongest first.
        gram = e.conj().T @ apply(e)
        try:
            lower = np.linalg.cholesky(gram)
            electron[:, active] = np.linalg.solve(lower, e.conj().T).conj().T
        except np.linalg.LinAlgError as exc:
            raise ValueError("Unable to normalize active electron DTOs.") from exc
    return dict(
        weights=w,
        cos_theta=cosine,
        hole=hole,
        electron=electron,
        rotated_td=td @ v,
        max_ref_ortho_err=ref_err,
        max_td_ortho_err=td_err,
        max_he_overlap=_max(hole.conj().T @ apply(electron)),
    )


def _overlap(m, tol):
    cosine = np.linalg.svd(m, compute_uv=False)[::-1]
    if cosine[-1] > 1 + tol:
        raise ValueError("Occupied overlap is not a contraction.")
    cosine = np.minimum(cosine, 1)
    return dict(weights=1 - cosine**2, cos_theta=cosine)


def _participation(w, axis):
    total = w.sum(axis=axis)
    denom = (w**2).sum(axis=axis)
    return np.divide(total**2, denom, out=np.zeros_like(total), where=denom > 0)


def metrics(weights, spin_factor=2.0, k_weights=None):
    """Combine (frame,k,channel) weights using normalized k quadrature."""
    spin = _numeric(spin_factor, "spin factor", real=True)
    if spin.ndim or spin not in (1, 2):
        raise ValueError("spin_factor must be 1 or 2.")
    nk = weights.shape[1]
    k = np.ones(nk) if k_weights is None else _numeric(k_weights, "k weights", real=True)
    if k.shape != (nk,) or np.any(k < 0) or not 0 < k.sum() < np.inf:
        raise ValueError("Invalid k weights.")
    k = k / k.sum()
    weighted = weights * k[None, :, None]
    return dict(
        spin_factor=spin,
        k_weights=k,
        sin_theta=np.sqrt(weights),
        excited_electrons_per_k=spin * weights.sum(axis=-1),
        excited_electrons=spin * weighted.sum(axis=(1, 2)),
        participation_ratio_per_k=_participation(weights, -1),
        participation_ratio=_participation(weighted, (1, 2)),
    )


def analyze(
    c_ref=None,
    c_t=None,
    *,
    S=None,
    M=None,
    spin_factor=2.0,
    k_weights=None,
    ortho_tol=1e-10,
    sin_tol=1e-12,
    cos_tol=1e-12,
    track_modes=False,
):
    """Return arrays with explicit frame and k axes. Supply either orbitals or M."""
    for value in (ortho_tol, sin_tol, cos_tol):
        if _numeric(value, "tolerance", real=True).ndim or not 0 <= value < 1:
            raise ValueError("Tolerances must be scalars in [0,1).")
    trajectory = _trajectory(c_t if M is None else M)
    nf, nk, nb, no = trajectory.shape
    if M is not None:
        if any(x is not None for x in (c_ref, c_t, S)) or nb != no or track_modes:
            raise ValueError("Overlap-only mode requires square M alone and cannot track modes.")
    else:
        ref = _numeric(c_ref, "reference")
        if ref.ndim == 2 and nk == 1:
            ref = ref[None]
        if ref.shape != (nk, nb, no) or nb < no:
            raise ValueError("Reference and trajectory dimensions disagree.")
    if S is not None:
        S = _numeric(S, "basis overlap")
        if S.shape not in ((nb, nb), (nk, nb, nb)) or _max(S - S.conj().swapaxes(-1, -2)) > ortho_tol:
            raise ValueError("Expected Hermitian basis overlap with compatible shape.")
        S = (S + S.conj().swapaxes(-1, -2)) / 2
        try:
            chol = np.linalg.cholesky(S)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Basis overlap must be positive definite.") from exc
        if S.ndim == 2:
            S = np.broadcast_to(S, (nk, nb, nb))
            chol = np.broadcast_to(chol, S.shape)
    arrays = {}
    for k in range(nk):

        def apply(x):
            return x if S is None else S[k] @ x

        for f in range(nf):
            td = trajectory[f, k]
            if M is not None:
                pair = _overlap(td, ortho_tol)
            else:
                pair = _pair(
                    ref[k], td, apply, None if S is None else chol[k], ortho_tol, sin_tol, cos_tol
                )
            if track_modes and f:
                score = sum(
                    abs(arrays[key][f - 1, k].conj().T @ apply(pair[key])) ** 2
                    for key in ("hole", "electron")
                )
                order = _match(score)
                pair = {
                    key: value[..., order] if np.ndim(value) else value for key, value in pair.items()
                }
            for key, value in pair.items():
                if key not in arrays:
                    arrays[key] = np.empty((nf, nk) + value.shape, dtype=value.dtype)
                arrays[key][f, k] = value
    arrays.update(metrics(arrays["weights"], spin_factor, k_weights))
    arrays["active_mask"] = arrays["sin_theta"] > sin_tol
    arrays["theta"] = np.arctan2(arrays["sin_theta"], arrays["cos_theta"])
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("Nonfinite DTO result.")
    return arrays
