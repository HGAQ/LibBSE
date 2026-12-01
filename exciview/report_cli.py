"""Export a machine-readable reciprocal-space exciton result bundle."""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

from . import __version__
from .analysis.reciprocal import exciton_statistics
from .data import ExcitonState
from .io import parse_bse_transition_dipoles
from .results import sha256_file, write_result_bundle
from .run import RunMetadata


def write_exciton_report(run_directory, state_index, output_prefix, retained_mass, force=False):
    """Validate one run/state and write its JSON + NPZ reciprocal-space bundle."""
    run = RunMetadata.from_directory(run_directory)
    if not 0 <= state_index < run.dimension:
        raise ValueError(f"State index must be in [0, {run.dimension}).")
    state = ExcitonState.from_run(run, state_index)
    statistics = exciton_statistics(state, retained_mass)
    arrays = {
        "coefficients_real": state.coefficients.real,
        "coefficients_imag": state.coefficients.imag,
        "weights": state.weights,
        "kpoint_coordinates": np.asarray(run.k_points),
        "kpoint_integration_weights": np.asarray(run.k_weights),
        "k_weights": statistics["k_weights"],
        "hole_band_weights": statistics["hole_band_weights"],
        "electron_band_weights": statistics["electron_band_weights"],
        "transition_weights": statistics["transition_weights"],
        "valence_bands": np.asarray(run.valence_bands),
        "conduction_bands": np.asarray(run.conduction_bands),
    }
    state_record = {"index": state_index}
    input_files = {
        "bse_eigenvector.csc": sha256_file(run.eigenvector_file),
        "control.in": sha256_file(Path(run.directory) / "control.in"),
        "geometry.in": sha256_file(Path(run.directory) / "geometry.in"),
        "aims.out": sha256_file(Path(run.directory) / "aims.out"),
    }
    if run.transition_dipole_file is not None:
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
        selected_dipole = dipoles[state_index]
        state_record.update({
            "excitation_energy_eV": float(energies[state_index]),
            "transition_dipole_S": [
                {"real": float(value.real), "imag": float(value.imag),
                 "magnitude": float(abs(value))}
                for value in selected_dipole
            ],
            "transition_dipole_S_squared": dipole_magnitude_squared[state_index].tolist(),
        })
        input_files[run.transition_dipole_file.name] = sha256_file(run.transition_dipole_file)

    document = {
        "schema_version": 1,
        "kind": "periodic_bse_exciton",
        "software": {
            "exciview": __version__,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": version("scipy"),
            "ase": version("ase"),
        },
        "run": {
            "fhi_aims_version": run.aims_version,
            "fhi_aims_commit": run.aims_commit,
            "k_grid": list(run.k_grid),
            "n_kpoints": run.nk,
            "valence_bands": list(run.valence_bands),
            "conduction_bands": list(run.conduction_bands),
            "bse_channel": run.bse_channel,
            "tda": run.tda,
            "cell_volume_bohr3": run.cell_volume_bohr3,
            "input_sha256": input_files,
        },
        "state": state_record,
        "selection": statistics["selection"],
        "dominant_transitions": statistics["selected_transitions"],
        "oscillator_strength": {
            "status": "unavailable",
            "reason": (
                "Primary FHI-aims periodic-BSE sources do not define the physical "
                "units/normalization needed to derive a dimensionless oscillator strength "
                "from BSE_transition_dipole.dat. Raw |S|^2 is exported instead."
            ),
        },
    }
    return write_result_bundle(output_prefix, document, arrays, force=force)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory")
    parser.add_argument("state_index", type=int)
    parser.add_argument("output_prefix")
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
