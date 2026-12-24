"""Export a machine-readable reciprocal-space exciton result bundle."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__
from ._constants import RYDBERG_TO_EV
from .analysis.conditional import (
    is_abacus_lr_source, load_conditional_state, resolve_degenerate_states,
)
from .analysis.reciprocal import exciton_statistics
from .data import ExcitonState
from .io import parse_bse_transition_dipoles
from .results import (
    ensure_outputs_do_not_overlap_inputs, optional_package_version, sha256_file, write_result_bundle,
)
from .run import RunMetadata


def write_exciton_report(run_directory, state_index, output_prefix, retained_mass, force=False,
                         *, spin=None, bse_mode=None, v_start=None, c_start=None):
    """Write a single-state reciprocal-space bundle from native TDA or LibBSE data."""
    source = Path(run_directory).expanduser()
    if is_abacus_lr_source(source):
        raise ValueError("ABACUS LR/BSE reports are unsupported. Use native TDA or LibBSE.")
    if source.is_file() or (source / "libbse.in").is_file():
        state = load_conditional_state(
            source, state_index, producer="libbse", spin=spin, bse_mode=bse_mode,
            v_start=v_start, c_start=c_start,
        )
    else:
        if bse_mode not in (None, "tda"):
            raise ValueError("Native FHI-aims ELSI requires TDA. Full-BSE reports require LibBSE.")
        run = RunMetadata.from_directory(source, allow_kpoint_reordering=True)
        if any(value is not None for value in (spin, v_start, c_start)):
            raise ValueError("--spin, --v-start and --c-start apply to LibBSE inputs.")
        state = ExcitonState.from_run(run, state_index)
    prefix = Path(output_prefix).expanduser()
    ensure_outputs_do_not_overlap_inputs(
        [prefix.with_suffix(".json"), prefix.with_suffix(".npz")], state.input_paths,
    )
    run = state.run_metadata
    native = isinstance(run, RunMetadata)
    valence = list(range(state.v_start, state.v_start + state.nv))
    conduction = list(range(state.c_start, state.c_start + state.nc))
    statistics = exciton_statistics(state, retained_mass)
    fields = statistics.get("full_bse_fields")
    arrays = {
        "coefficients_real": state.coefficients.real,
        "coefficients_imag": state.coefficients.imag,
        "weights": statistics.get("weights", state.weights),
        "kpoint_coordinates": np.asarray([point.fractional_coordinates for point in state.k_points]),
        "kpoint_integration_weights": np.asarray([point.weight for point in state.k_points]),
        "k_weights": statistics["k_weights"],
        "hole_band_weights": statistics["hole_band_weights"],
        "electron_band_weights": statistics["electron_band_weights"],
        "transition_weights": statistics["transition_weights"],
        "valence_bands": np.asarray(valence),
        "conduction_bands": np.asarray(conduction),
    }
    if fields:
        arrays.update(
            coefficients_y_real=state.coefficients_y.real,
            coefficients_y_imag=state.coefficients_y.imag,
            x_weights=statistics["x_weights"],
            y_weights=statistics["y_weights"],
        )
    state_record = {"index": state.id}
    run_record = {
        **run.to_run_summary(),
        "n_kpoints": run.nk,
        "valence_bands": valence,
        "conduction_bands": conduction,
        "input_sha256": state.provenance if not native and run.source_files else {
            path.name: sha256_file(path) for path in state.input_paths
        },
    }
    if native:
        run_record["cell_volume_bohr3"] = run.cell_volume_bohr3
        if run.transition_dipole_file is None and run.excitation_energies_eV:
            arrays["excitation_energies_eV"] = np.asarray(run.excitation_energies_eV)
            arrays["excitation_state_indices"] = np.arange(len(run.excitation_energies_eV))
            if state.id < len(run.excitation_energies_eV):
                state_record["excitation_energy_eV"] = run.excitation_energies_eV[state.id]
    else:
        arrays["excitation_energies_eV"] = run.energies_ry * RYDBERG_TO_EV
        arrays["excitation_state_indices"] = np.asarray(
            range(run.nstates) if run.state_ids is None else run.state_ids
        )
        state_record["excitation_energy_eV"] = state.energy_ry * RYDBERG_TO_EV
    if native and run.transition_dipole_file is not None:
        energies, dipoles = parse_bse_transition_dipoles(run.transition_dipole_file)
        if energies.shape != (run.dimension,) or dipoles.shape != (run.dimension, 3):
            raise ValueError("Transition-dipole arrays do not match the BSE dimension.")
        dipole_magnitude_squared = np.abs(dipoles) ** 2
        arrays.update({
            "excitation_energies_eV": energies,
            "transition_dipoles_real": dipoles.real,
            "transition_dipoles_imag": dipoles.imag,
            "transition_dipole_S_squared": dipole_magnitude_squared,
        })
        selected_dipole = dipoles[state.id]
        state_record.update({
            "excitation_energy_eV": float(energies[state.id]),
            "transition_dipole_S": [
                {"real": float(value.real), "imag": float(value.imag),
                 "magnitude": float(abs(value))}
                for value in selected_dipole
            ],
            "transition_dipole_S_squared": dipole_magnitude_squared[state.id].tolist(),
        })

    document = {
        "schema_version": 1,
        "kind": "periodic_bse_exciton",
        "software": {
            "exciview": __version__,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": optional_package_version("scipy"),
            "ase": optional_package_version("ase"),
        },
        "run": run_record,
        "state": state_record,
        "subspace_aggregation": False,
        "selection": statistics["selection"],
        "dominant_transitions": statistics["selected_transitions"],
        "oscillator_strength": {
            "status": "unavailable",
            "reason": (
                "Primary FHI-aims periodic-BSE sources do not define the physical "
                "units/normalization needed to derive a dimensionless oscillator strength "
                "from BSE_transition_dipole.dat. The report exports raw |S|^2 when available."
            ) if native else "The LibBSE report exports energies and coefficient weights.",
        },
    }
    document.update(fields or {})
    companions = [index for index in resolve_degenerate_states(state) if index != state.id]
    if companions:
        document.update(
            near_degenerate_states=companions,
            degeneracy_warning=True,
            degeneracy_note="This report covers the selected state only. Use exciview-conditional "
                            "--states for a combined conditional intensity.",
        )
    return write_result_bundle(prefix, document, arrays, force=force)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", help="Native FHI-aims directory, LibBSE directory or NPZ")
    parser.add_argument("state_index", type=int)
    parser.add_argument("output_prefix")
    parser.add_argument("--spin", choices=("singlet", "triplet"))
    parser.add_argument("--bse-mode", choices=("tda", "full"),
                        help="Defaults to TDA for directories and the stored mode for NPZ")
    parser.add_argument("--v-start", type=int)
    parser.add_argument("--c-start", type=int)
    parser.add_argument(
        "--retained-mass", type=float, required=True,
        help="Minimum coefficient probability mass to retain (0 < value <= 1)",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = write_exciton_report(
            args.run_directory,
            args.state_index,
            args.output_prefix,
            args.retained_mass,
            force=args.force,
            spin=args.spin,
            bse_mode=args.bse_mode,
            v_start=args.v_start,
            c_start=args.c_start,
        )
    except (FileNotFoundError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    selection = result["document"]["selection"]
    print(
        f"Wrote {result['json']} and {result['npz']} — retained "
        f"{selection['retained_mass']:.6g} in {selection['count']} transitions"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
