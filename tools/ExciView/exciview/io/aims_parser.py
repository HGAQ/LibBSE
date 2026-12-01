"""Parsers for FHI-aims Mulliken output and generated input snippets."""

import numpy as np
import re

def parse_bse_transition_dipoles(filename):
    """Return excitation energies in eV and complex Cartesian dipoles."""
    with open(filename, "r") as f:
        first_line = f.readline()
        rows = [line for line in f if line.strip()]

    if first_line.strip() and ("Eigenvalue" not in first_line or "Real(S_x)" not in first_line):
        rows.insert(0, first_line)
    if not rows:
        raise ValueError("BSE transition-dipole file contains no states.")

    data = np.loadtxt(rows, ndmin=2)
    if data.shape[1] != 10 or not np.all(np.isfinite(data)):
        raise ValueError("Invalid BSE transition-dipole data.")

    energies_eV = data[:, 0]
    dipoles = data[:, [1, 4, 7]] + 1j * data[:, [2, 5, 8]]
    if not np.allclose(np.abs(dipoles), data[:, [3, 6, 9]], rtol=0, atol=2e-6):
        raise ValueError("Inconsistent BSE transition-dipole magnitudes.")
    return energies_eV, dipoles


def parse_mulliken_kpoint(filename):
    """Return the fractional k-point recorded by one ``band_mulliken`` file."""
    pattern = re.compile(
        r"^\s*k point number:\s*\d+:\s*\(\s*([-+0-9.Ee]+)\s+"
        r"([-+0-9.Ee]+)\s+([-+0-9.Ee]+)\s*\)"
    )
    points = []
    with open(filename, "r") as file:
        for line in file:
            match = pattern.match(line)
            if match:
                point = tuple(float(value) for value in match.groups())
                if not np.all(np.isfinite(point)):
                    raise ValueError(f"Nonfinite Mulliken k-point header: {filename}")
                points.append(point)
    if not points or any(
        not np.allclose(point, points[0], rtol=0, atol=5e-8) for point in points[1:]
    ):
        raise ValueError(f"Mulliken file has inconsistent k-point headers: {filename}")
    return points[0]


def parse_mulliken_file(filename):
    """Parse one spin-unpolarized FHI-aims ``band_mulliken`` output strictly."""
    mulliken_data = {}
    current_band = None
    orbital_count = None
    with open(filename, "r") as file:
        for line_number, line in enumerate(file, 1):
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "State" and len(parts) == 2:
                try:
                    current_band = int(parts[1])
                except ValueError as error:
                    raise ValueError(f"Invalid Mulliken state at line {line_number}.") from error
                if current_band <= 0:
                    raise ValueError(f"Invalid Mulliken state at line {line_number}.")
                mulliken_data.setdefault(current_band, {})
                continue
            if current_band is None or not parts[0].lstrip("+-").isdigit():
                continue
            try:
                band = int(parts[0])
                atom = int(parts[3])
                total = float(parts[4])
                orbitals = np.asarray([float(value) for value in parts[5:]], dtype=float)
            except (IndexError, ValueError) as error:
                raise ValueError(f"Invalid Mulliken row at line {line_number}.") from error
            if band != current_band or atom <= 0:
                raise ValueError(f"Inconsistent Mulliken row at line {line_number}.")
            if orbitals.size == 0 or not np.isfinite(total) or not np.all(np.isfinite(orbitals)):
                raise ValueError(f"Nonfinite or empty Mulliken row at line {line_number}.")
            if orbital_count is None:
                orbital_count = orbitals.size
            elif orbitals.size != orbital_count:
                raise ValueError(f"Inconsistent Mulliken orbital columns at line {line_number}.")
            previous = mulliken_data[current_band].get(atom)
            if previous is not None:
                if (
                    not np.isclose(total, previous["total"], rtol=0, atol=1e-10)
                    or not np.allclose(orbitals, previous["orbitals"], rtol=0, atol=1e-10)
                ):
                    raise ValueError(f"Conflicting duplicate Mulliken row at line {line_number}.")
            else:
                mulliken_data[current_band][atom] = {"total": total, "orbitals": orbitals}
    if not mulliken_data or any(not atoms for atoms in mulliken_data.values()):
        raise ValueError(f"Mulliken file contains no complete states: {filename}")
    atom_sets = {tuple(sorted(atoms)) for atoms in mulliken_data.values()}
    if len(atom_sets) != 1:
        raise ValueError(f"Mulliken atom sets differ between states: {filename}")
    return mulliken_data

def parse_control_for_cubes(control_file="cube_snippet.in"):
    """Return unique ``(k-point, band)`` density requests from a snippet."""
    requests = set()
    pending_band = None
    with open(control_file, "r") as f:
        for line_number, line in enumerate(f, 1):
            parts = line.split("#", 1)[0].split()
            if not parts:
                continue
            if parts[:3] == ["output", "cube", "eigenstate_density"]:
                if pending_band is not None or len(parts) != 4:
                    raise ValueError(f"Invalid cube request at line {line_number}.")
                try:
                    pending_band = int(parts[3])
                except ValueError as error:
                    raise ValueError(f"Invalid cube band at line {line_number}.") from error
                if pending_band <= 0:
                    raise ValueError(f"Invalid cube band at line {line_number}.")
            elif parts[:2] == ["cube", "kpoint"]:
                if pending_band is None or len(parts) != 3:
                    raise ValueError(f"Orphan cube k-point at line {line_number}.")
                try:
                    kpoint = int(parts[2])
                except ValueError as error:
                    raise ValueError(f"Invalid cube k-point at line {line_number}.") from error
                request = (kpoint, pending_band)
                if kpoint <= 0 or request in requests:
                    raise ValueError(f"Invalid or duplicate cube request at line {line_number}.")
                requests.add(request)
                pending_band = None
    if pending_band is not None:
        raise ValueError("Cube request is missing its k-point modifier.")
    if not requests:
        raise ValueError("Cube snippet contains no eigenstate-density requests.")
    return requests

def parse_mulliken_requests(filename):
    """Extract unique ``(zero-based index, fractional coordinates)`` requests."""
    requests = []
    seen = set()
    with open(filename, "r") as file:
        for line_number, line in enumerate(file, 1):
            parts = line.split("#", 1)[0].split()
            if not parts:
                continue
            if parts[:2] != ["output", "band_mulliken"] or len(parts) != 11:
                raise ValueError(f"Invalid Mulliken request at line {line_number}.")
            labels = (parts[-2], parts[-1])
            matches = [re.fullmatch(r"K_(\d+)", label) for label in labels]
            if not all(matches) or labels[0] != labels[1]:
                raise ValueError(f"Invalid Mulliken k-point label at line {line_number}.")
            index = int(matches[0].group(1))
            if index in seen:
                raise ValueError(f"Duplicate Mulliken request at line {line_number}.")
            try:
                coordinates = tuple(float(value) for value in parts[2:8])
                point_count = int(parts[8])
            except ValueError as error:
                raise ValueError(f"Invalid Mulliken request at line {line_number}.") from error
            if (
                not np.all(np.isfinite(coordinates))
                or coordinates[:3] != coordinates[3:]
                or point_count != 2
            ):
                raise ValueError(f"Invalid Mulliken point request at line {line_number}.")
            seen.add(index)
            requests.append((index, coordinates[:3]))
    if not requests:
        raise ValueError("Mulliken snippet contains no requests.")
    return requests


def parse_snippet_for_mapping(filename):
    """Extract unique zero-based k-point labels from a Mulliken snippet."""
    return [index for index, _ in parse_mulliken_requests(filename)]
