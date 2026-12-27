"""Command-line CSV export for periodic BSE optical spectra."""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import __version__
from .analysis.spectrum import (
    gaussian_absorption_spectrum,
    lorentzian_absorption_spectrum,
)
from .io import parse_bse_transition_dipoles
from .results import (
    _publish_files,
    ensure_outputs_do_not_overlap_inputs,
    optional_package_version,
    sha256_file,
)
from .run import RunMetadata


_BROADENING = {
    "gaussian": gaussian_absorption_spectrum,
    "lorentzian": lorentzian_absorption_spectrum,
}
_AXIS = {"x": 0, "y": 1, "z": 2, "average": None}


def write_spectrum_csv(
    run_directory,
    output_file,
    broadening,
    width_eV,
    energy_min_eV,
    energy_max_eV,
    step_eV=0.01,
    axis="average",
    force=False,
):
    """Calculate a periodic BSE spectrum and write a self-describing CSV file."""
    output_file = Path(output_file).expanduser().absolute()
    if broadening not in _BROADENING:
        raise ValueError("broadening must be gaussian or lorentzian.")
    if axis not in _AXIS:
        raise ValueError("axis must be x, y, z, or average.")
    values = (width_eV, energy_min_eV, energy_max_eV, step_eV)
    if not np.all(np.isfinite(values)) or width_eV <= 0 or step_eV <= 0:
        raise ValueError("Width and energy-grid values must be finite; width and step must be positive.")
    if energy_max_eV <= energy_min_eV:
        raise ValueError("energy-max must be greater than energy-min.")

    run = RunMetadata.from_directory(run_directory, allow_kpoint_reordering=True)
    if run.transition_dipole_file is None:
        raise FileNotFoundError(Path(run.directory) / "BSE_transition_dipole.dat")
    ensure_outputs_do_not_overlap_inputs([output_file], run.source_files)
    energies_eV, dipoles = parse_bse_transition_dipoles(run.transition_dipole_file)
    point_count = int(np.floor((energy_max_eV - energy_min_eV) / step_eV + 1e-12)) + 1
    energy_grid_eV = energy_min_eV + step_eV * np.arange(point_count)
    epsilon2 = _BROADENING[broadening](
        energies_eV,
        dipoles,
        energy_grid_eV,
        width_eV=width_eV,
        n_kpoints=run.nk,
        cell_volume_bohr3=run.cell_volume_bohr3,
        axis=_AXIS[axis],
    )
    transition_hash = sha256_file(run.transition_dipole_file)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_file.parent) as directory:
        temporary = Path(directory) / "spectrum.csv"
        with temporary.open("w") as file:
            file.write("# ExciView periodic BSE optical spectrum\n")
            file.write("# schema_version=1\n")
            file.write(f"# exciview_version={__version__}\n")
            file.write(f"# python_version={sys.version.split()[0]}\n")
            file.write(f"# numpy_version={np.__version__}\n")
            file.write(f"# scipy_version={optional_package_version('scipy')}\n")
            file.write(f"# ase_version={optional_package_version('ase')}\n")
            file.write(f"# broadening={broadening}\n")
            file.write(f"# width_eV={width_eV:.15g}\n")
            file.write(f"# energy_min_eV={energy_min_eV:.15g}\n")
            file.write(f"# energy_max_eV={energy_max_eV:.15g}\n")
            file.write(f"# step_eV={step_eV:.15g}\n")
            file.write(f"# axis={axis}\n")
            file.write(f"# n_kpoints={run.nk}\n")
            file.write(f"# cell_volume_bohr3={run.cell_volume_bohr3:.15g}\n")
            file.write(f"# fhi_aims_version={run.aims_version}\n")
            file.write(f"# fhi_aims_commit={run.aims_commit or 'unknown'}\n")
            file.write(f"# transition_dipole_sha256={transition_hash}\n")
            file.write("energy_eV,epsilon2\n")
            np.savetxt(
                file, np.column_stack((energy_grid_eV, epsilon2)), delimiter=",", fmt="%.15g"
            )
        _publish_files([(temporary, output_file)], force=force)

    peak_index = int(np.argmax(epsilon2))
    return {
        "output_file": output_file,
        "point_count": point_count,
        "peak_energy_eV": float(energy_grid_eV[peak_index]),
        "peak_epsilon2": float(epsilon2[peak_index]),
    }


def main(argv=None, *, prog="exciview-spectrum"):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("run_directory")
    parser.add_argument("output_csv")
    parser.add_argument("--broadening", choices=tuple(_BROADENING), required=True)
    parser.add_argument("--width", type=float, required=True, help="Broadening width in eV")
    parser.add_argument("--energy-min", type=float, required=True, help="First grid energy in eV")
    parser.add_argument("--energy-max", type=float, required=True, help="Maximum grid energy in eV")
    parser.add_argument("--step", type=float, default=0.01, help="Grid spacing in eV (default: 0.01)")
    parser.add_argument("--axis", choices=tuple(_AXIS), required=True)
    parser.add_argument("--force", action="store_true", help="Replace an existing output file")
    args = parser.parse_args(argv)
    try:
        result = write_spectrum_csv(
            args.run_directory,
            args.output_csv,
            args.broadening,
            args.width,
            args.energy_min,
            args.energy_max,
            step_eV=args.step,
            axis=args.axis,
            force=args.force,
        )
    except (FileNotFoundError, OSError, TypeError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(
        f"Wrote {result['point_count']} points to {result['output_file']} — "
        f"peak {result['peak_energy_eV']:.6g} eV, epsilon2 {result['peak_epsilon2']:.6g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
