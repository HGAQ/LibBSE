"""Machine-readable reciprocal-space and band-transition statistics."""

from typing import Optional

import numpy as np

from exciview.io.libbse import _norm_errors


def _full_bse_components(exciton):
    """Validate the signed norm before forming the unsigned D2 weights."""
    if getattr(exciton.run_metadata, "source_kind", None) in ("abacus_lr", "abacus_bse"):
        raise ValueError("ABACUS Full-BSE/LR average analyses are not supported yet.")
    x = exciton.canonical_x_coefficients()
    y = exciton.canonical_y_coefficients()
    shape = (exciton.nk, exciton.nv, exciton.nc)
    if x is None or y is None or x.shape != shape or y.shape != shape:
        raise ValueError("Full-BSE requires both X and Y with shape (nk, nv, nc).")
    _norm_errors(x.reshape(1, -1), y.reshape(1, -1))
    x_weights, y_weights = np.abs(x)**2, np.abs(y)**2
    x_norm2, y_norm2 = float(x_weights.sum()), float(y_weights.sum())
    fields = {
        "bse_approximation": "full",
        "full_bse_density_definition": "unrelaxed_difference_density_attachment_detachment",
        "relaxation": "unrelaxed",
        "normalization": "promotion_number",
        "promotion_number": x_norm2 + y_norm2,
        "symplectic_norm": x_norm2 - y_norm2,
        "x_norm2": x_norm2,
        "y_norm2": y_norm2,
        "not_marginal_of_conditional_intensity": True,
    }
    return {
        "x_weights": x_weights,
        "y_weights": y_weights,
        "weights": (x_weights + y_weights) / fields["promotion_number"],
    }, fields


def full_bse_fields(exciton) -> Optional[dict]:
    """Metadata for promotion-normalized attachment and detachment densities."""
    if exciton.bse_approximation == "full":
        return _full_bse_components(exciton)[1]
    return None


def _full_bse_header(exciton):
    fields = full_bse_fields(exciton)
    if fields is None:
        return ""
    return (f"# bse_approximation=full; definition={fields['full_bse_density_definition']}; "
            f"promotion_number={fields['promotion_number']:.15g}\n")


def _state_weights(exciton, *, amplitudes=False):
    if exciton.bse_approximation == "full":
        return _full_bse_components(exciton)[0]["weights"]
    exciton.require_tda()
    weights = np.abs(exciton.coefficients)**2 if amplitudes else np.asarray(exciton.weights)
    expected = (exciton.nk, exciton.nv, exciton.nc)
    if (
        weights.shape != expected
        or not np.isrealobj(weights)
        or not np.all(np.isfinite(weights))
        or np.any(weights < 0)
        or not np.isclose(weights.sum(), 1.0, rtol=exciton.norm_rtol, atol=exciton.norm_atol)
    ):
        raise ValueError("Exciton weights must be real, finite, nonnegative, and normalized.")
    return weights


def select_probability_mass(values, retained_mass):
    """Select the fewest positive entries whose sum reaches a target mass fraction."""
    values = np.asarray(values)
    if (
        not np.isrealobj(values)
        or not np.all(np.isfinite(values))
        or np.any(values < 0)
        or not np.isfinite(retained_mass)
        or retained_mass <= 0
        or retained_mass > 1
    ):
        raise ValueError("Values must be finite/nonnegative and retained_mass in (0, 1].")
    full_mass = float(values.sum())
    if full_mass <= 0:
        raise ValueError("Cannot select probability mass from an empty distribution.")

    flat = values.ravel()
    order = np.argsort(-flat, kind="stable")
    positive = order[flat[order] > 0]
    cumulative = np.cumsum(flat[positive])
    count = min(int(np.searchsorted(cumulative, retained_mass * full_mass, side="left")) + 1,
                positive.size)
    selected_indices = positive[:count]
    mask = np.zeros(flat.size, dtype=bool)
    mask[selected_indices] = True
    retained = float(flat[selected_indices].sum())
    return mask.reshape(values.shape), {
        "full_mass": full_mass,
        "target_mass": float(retained_mass),
        "retained_mass": retained,
        "omitted_mass": full_mass - retained,
        "count": count,
    }


def exciton_statistics(exciton, retained_mass=0.99):
    """Return normalized marginals and transitions, with raw |X|² and |Y|² for Full-BSE."""
    full = exciton.bse_approximation == "full"
    if full:
        components, fields = _full_bse_components(exciton)
        weights = components["weights"]
    else:
        weights = _state_weights(exciton)
    selected_mask, selection = select_probability_mass(weights, retained_mass)
    k_weights = weights.sum(axis=(1, 2))
    transition_weights = weights.sum(axis=0)
    hole_band_weights = transition_weights.sum(axis=1)
    electron_band_weights = transition_weights.sum(axis=0)

    selected = []
    for flat_index in np.flatnonzero(selected_mask):
        k, v, c = np.unravel_index(flat_index, weights.shape)
        transition = {
            "k_index": int(k),
            "aims_kpoint": int(k + 1),
            "fractional_coordinates": list(exciton.get_k_coords(k)),
            "valence_band": int(exciton.v_start + v),
            "conduction_band": int(exciton.c_start + c),
            "weight": float(weights[k, v, c]),
        }
        if full:
            transition.update(x_weight=float(components["x_weights"][k, v, c]),
                              y_weight=float(components["y_weights"][k, v, c]))
        selected.append(transition)
    selected.sort(key=lambda item: (-item["weight"], item["k_index"],
                                    item["valence_band"], item["conduction_band"]))
    result = {
        "norm": float(weights.sum()),
        "selection": selection,
        "k_weights": k_weights,
        "hole_band_weights": hole_band_weights,
        "electron_band_weights": electron_band_weights,
        "transition_weights": transition_weights,
        "selected_transitions": selected,
    }
    if full:
        result.update(full_bse_fields=fields, **components)
    return result


def analyze_bz_and_bands(exciton, retained_mass=0.99):
    """Print a text view derived from :func:`exciton_statistics`."""
    result = exciton_statistics(exciton, retained_mass)
    k_weights = result["k_weights"]
    dominant_k = int(np.argmax(k_weights))
    coordinates = exciton.get_k_coords(dominant_k)
    print("\n" + "=" * 40 + "\n       RECIPROCAL & BAND ANALYSIS\n" + "=" * 40)
    print(f"Total Norm: {result['norm']:.6f}")
    print(
        f"Dominant K: Index {dominant_k} ({k_weights[dominant_k]:.2%}) -> "
        f"({coordinates[0]:.3f}, {coordinates[1]:.3f}, {coordinates[2]:.3f})"
    )
    print(
        f"Retained {result['selection']['retained_mass']:.6f} with "
        f"{result['selection']['count']} coefficient transitions "
        f"(target {retained_mass:.2%})."
    )
    for label, values, start in (
        ("Hole Bands", result["hole_band_weights"], exciton.v_start),
        ("Electron Bands", result["electron_band_weights"], exciton.c_start),
    ):
        print(f"\n[{label}]")
        for index in np.argsort(values)[::-1][:5]:
            if values[index] >= 0.001:
                print(f"  band {start + index:<4} {values[index]:.2%}")
    return result
