"""Validated metadata for one completed periodic FHI-aims BSE run."""

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from ._constants import BOHR_TO_ANGSTROM
from .data import KPoint
from .io.aims_parser import parse_bse_transition_dipoles
from .io.elsi import read_elsi_dimension


@dataclass(frozen=True)
class RunMetadata:
    """Physical indexing and files for a full-grid, spin-unpolarized BSE run."""

    directory: Path
    aims_version: str
    aims_commit: Optional[str]
    k_grid: Tuple[int, int, int]
    k_points: Tuple[Tuple[float, float, float], ...]
    k_weights: Tuple[float, ...]
    n_electrons: float
    n_spin: int
    valence_bands: Tuple[int, ...]
    conduction_bands: Tuple[int, ...]
    bse_channel: str
    tda: bool
    cell_volume_bohr3: float
    eigenvector_file: Path
    transition_dipole_file: Optional[Path]
    excitation_energies_eV: Tuple[float, ...] = ()

    @property
    def nk(self):
        return len(self.k_points)

    @property
    def nv(self):
        return len(self.valence_bands)

    @property
    def nc(self):
        return len(self.conduction_bands)

    @property
    def dimension(self):
        return self.nk * self.nv * self.nc

    @property
    def source_files(self):
        files = tuple(self.directory / name for name in ("control.in", "geometry.in", "aims.out"))
        files += (self.eigenvector_file,)
        return files if self.transition_dipole_file is None else (*files, self.transition_dipole_file)

    @property
    def kpoint_records(self):
        """Return validated zero-based k-point records in ELSI row order."""
        return tuple(
            KPoint(index, coordinates, weight)
            for index, (coordinates, weight) in enumerate(zip(self.k_points, self.k_weights))
        )

    def to_run_summary(self):
        """Return the run fields used by the analysis header and bundles."""
        return {
            "fhi_aims_version": self.aims_version,
            "fhi_aims_commit": self.aims_commit,
            "k_grid": list(self.k_grid),
            "bse_channel": self.bse_channel,
            "tda": self.tda,
        }

    @classmethod
    def from_directory(cls, directory, *, allow_kpoint_reordering=False):
        directory = Path(directory).expanduser().resolve()
        control_file = directory / "control.in"
        geometry_file = directory / "geometry.in"
        output_file = directory / "aims.out"
        eigenvector_file = directory / "bse_eigenvector.csc"
        for path in (control_file, geometry_file, output_file, eigenvector_file):
            if not path.is_file():
                raise FileNotFoundError(path)

        control = _read_control(control_file)
        if control.get("neutral_excitation") != ["bse"]:
            raise ValueError("control.in does not request periodic BSE.")
        if control.get("output_bse_eigenvectors") != ["true"]:
            raise ValueError("control.in does not request BSE eigenvectors.")
        if control.get("include_spin_orbit", ["false"]) not in ([".false."], ["false"]):
            raise ValueError("SOC BSE runs are not supported.")

        try:
            k_grid = tuple(int(value) for value in control["k_grid"])
            state_lower = int(control["state_lower_limit"][0])
            state_upper = int(control["state_upper_limit"][0])
            bse_channel = control["bse_s_t"][0]
        except (KeyError, ValueError, IndexError) as error:
            raise ValueError("Missing or invalid periodic BSE control keywords.") from error
        if len(k_grid) != 3 or any(value <= 0 for value in k_grid):
            raise ValueError("k_grid must contain three positive integers.")
        if state_lower <= 0 or state_upper < state_lower:
            raise ValueError("Active-state limits must be positive and ordered.")
        if bse_channel not in ("singlet", "triplet"):
            raise ValueError("bse_s_t must be singlet or triplet.")

        output = _read_aims_output(output_file)
        required = (
            "aims_version", "k_grid", "n_kpoints", "n_electrons", "n_spin",
            "state_lower", "state_upper", "cell_volume", "bse_dimension",
        )
        missing = [key for key in required if key not in output]
        if not output["completed"]:
            missing.append("successful termination marker")
        if missing:
            raise ValueError(f"Incomplete FHI-aims output; missing: {missing}.")
        if output.get("inconsistent_k_points"):
            raise ValueError("Repeated k-point coordinates differ in aims.out.")
        if output["k_grid"] != k_grid:
            raise ValueError("control.in and aims.out k_grid differ.")
        if (output["state_lower"], output["state_upper"]) != (state_lower, state_upper):
            raise ValueError("control.in and aims.out active spaces differ.")
        if output["bse_channels"] and output["bse_channels"] != {bse_channel}:
            raise ValueError("control.in and aims.out BSE channels differ.")
        if (
            not math.isfinite(output["n_electrons"])
            or output["n_electrons"] <= 0
            or not math.isfinite(output["cell_volume"])
            or output["cell_volume"] <= 0
        ):
            raise ValueError("Electron count and cell volume must be finite and positive.")
        if not math.isclose(_geometry_volume_bohr3(geometry_file), output["cell_volume"], rel_tol=1e-4):
            raise ValueError("geometry.in and aims.out cell volumes differ.")
        if output["n_spin"] != 1:
            raise ValueError("Only spin-unpolarized periodic BSE runs are supported.")
        if not output["tda"]:
            raise ValueError("Only periodic TDA eigenvectors are supported.")

        occupied = round(output["n_electrons"] / 2)
        if (not math.isclose(output["n_electrons"] / 2, occupied, abs_tol=1e-8) or
                not state_lower <= occupied < state_upper):
            raise ValueError("Active space does not straddle the occupied-band edge.")
        valence_bands = tuple(range(state_lower, occupied + 1))
        conduction_bands = tuple(range(occupied + 1, state_upper + 1))

        nk = math.prod(k_grid)
        if output["n_kpoints"] != nk or set(output["k_points"]) != set(range(1, nk + 1)):
            raise ValueError("Only full regular k-point grids are supported.")
        k_points = tuple(output["k_points"][index] for index in range(1, nk + 1))
        expected_points = tuple(
            (ix / k_grid[0], iy / k_grid[1], iz / k_grid[2])
            for ix in range(k_grid[0])
            for iy in range(k_grid[1])
            for iz in range(k_grid[2])
        )
        if allow_kpoint_reordering:
            from .analysis.conditional import canonical_kpoints

            canonical_kpoints(k_points, k_grid)
        elif any(
            any(abs(actual - expected) > 5e-6 for actual, expected in zip(point, expected))
            for point, expected in zip(k_points, expected_points)
        ):
            raise ValueError("FHI-aims k-point order is not the supported z-fastest grid.")

        dimension = nk * len(valence_bands) * len(conduction_bands)
        if output["bse_dimension"] != dimension:
            raise ValueError("BSE dimension does not match k-point and active-space metadata.")
        if read_elsi_dimension(eigenvector_file) != dimension:
            raise ValueError("ELSI eigenvector dimension does not match aims.out.")

        logged = output["tda_energies"]
        if len(logged) > dimension or not np.all(np.isfinite(logged)):
            raise ValueError("Invalid aims.out TDA eigenvalues.")
        transition_dipole_file = directory / "BSE_transition_dipole.dat"
        if transition_dipole_file.is_file():
            energies, _ = parse_bse_transition_dipoles(transition_dipole_file)
            if energies.size != dimension:
                raise ValueError("Transition-dipole state count does not match BSE dimension.")
            if not np.allclose(logged, energies[:len(logged)], atol=1e-6, rtol=0):
                raise ValueError("aims.out TDA eigenvalues disagree with BSE_transition_dipole.dat.")
        else:
            transition_dipole_file = None
            energies = logged

        commit = output.get("aims_commit")
        if commit == "GITDIR-NOTFOUND":
            commit = None
        return cls(
            directory=directory,
            aims_version=output["aims_version"],
            aims_commit=commit,
            k_grid=k_grid,
            k_points=k_points,
            k_weights=(1.0 / nk,) * nk,
            n_electrons=output["n_electrons"],
            n_spin=output["n_spin"],
            valence_bands=valence_bands,
            conduction_bands=conduction_bands,
            bse_channel=bse_channel,
            tda=True,
            cell_volume_bohr3=output["cell_volume"],
            eigenvector_file=eigenvector_file,
            transition_dipole_file=transition_dipole_file,
            excitation_energies_eV=tuple(energies),
        )


def _geometry_volume_bohr3(path):
    vectors = []
    for line in path.read_text().splitlines():
        fields = line.partition("#")[0].split()
        if fields[:1] == ["lattice_vector"]:
            if len(fields) != 4:
                raise ValueError("Each geometry.in lattice vector requires three coordinates.")
            vectors.append([float(value.replace("D", "E").replace("d", "e")) for value in fields[1:]])
    if len(vectors) != 3 or not np.isfinite(vectors).all():
        raise ValueError("Periodic BSE requires three finite lattice vectors in geometry.in.")
    return abs(float(np.linalg.det(vectors))) / BOHR_TO_ANGSTROM**3


def _read_control(path):
    values = {}
    for line in path.read_text(errors="replace").splitlines():
        parts = line.split("#", 1)[0].split()
        if not parts:
            continue
        key = parts[0].lower()
        if key == "output" and len(parts) > 1 and parts[1].lower() == "bse_eigenvectors":
            values["output_bse_eigenvectors"] = ["true"]
        elif key in {
            "neutral_excitation", "k_grid", "state_lower_limit",
            "state_upper_limit", "bse_s_t", "include_spin_orbit",
        }:
            values[key] = [value.lower() for value in parts[1:]]
    return values


def _read_aims_output(path):
    output = {"k_points": {}, "completed": False, "tda": False, "bse_channels": set(), "tda_energies": []}
    patterns = {
        "aims_version": re.compile(r"FHI-aims version\s*:\s*(\S+)"),
        "aims_commit": re.compile(r"Commit number\s*:\s*(\S+)"),
        "n_spin": re.compile(r"Number of spin channels\s*:\s*(\d+)"),
        "n_kpoints": re.compile(r"Number of k-points\s*:\s*(\d+)"),
        "n_electrons": re.compile(r"total of\s+([-+0-9.Ee]+)\s+electrons"),
        "state_lower": re.compile(r"n_low_state=\s*(\d+)"),
        "state_upper": re.compile(r"n_high_state=\s*(\d+)"),
        "cell_volume": re.compile(r"volume of the cell is\s*:\s*([-+0-9.Ee]+)", re.I),
        "bse_dimension": re.compile(r"solve BSE matrix, dimension:\s*(\d+)"),
    }
    k_grid_pattern = re.compile(r"Found k-point grid:\s*(\d+)\s+(\d+)\s+(\d+)")
    k_point_pattern = re.compile(
        r"^\s*K-point:\s*(\d+)\s+at\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)"
    )
    channel_pattern = re.compile(r"calculating BSE (singlet|triplet) states", re.I)
    reading_tda = False
    for line in path.read_text(errors="replace").splitlines():
        if "Have a nice day." in line:
            output["completed"] = True
        if "bse result TDA" in line:
            output["tda"] = True
            output["tda_energies"] = []
            reading_tda = True
            continue
        if reading_tda:
            token = line.strip()
            if not token or token == "ELSI_STDEVP":
                continue
            try:
                energy = float(token.replace("D", "E").replace("d", "e"))
            except ValueError:
                reading_tda = False
            else:
                output["tda_energies"].append(energy)
                continue
        channel = channel_pattern.search(line)
        if channel:
            output["bse_channels"].add(channel[1].lower())
        match = k_grid_pattern.search(line)
        if match:
            output["k_grid"] = tuple(int(value) for value in match.groups())
        match = k_point_pattern.match(line)
        if match:
            index = int(match.group(1))
            point = tuple(float(value) for value in match.groups()[1:])
            previous = output["k_points"].setdefault(index, point)
            if any(abs(left - right) > 5e-6 for left, right in zip(previous, point)):
                output["inconsistent_k_points"] = True
        for key, pattern in patterns.items():
            match = pattern.search(line)
            if match:
                value = match.group(1)
                if key in {"n_spin", "n_kpoints", "state_lower", "state_upper", "bse_dimension"}:
                    value = int(value)
                elif key in {"n_electrons", "cell_volume"}:
                    value = float(value)
                output[key] = value
    return output
