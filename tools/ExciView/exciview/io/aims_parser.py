"""Parsers for FHI-aims Mulliken output and generated input snippets."""

import re

import numpy as np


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
    if not np.allclose(np.abs(dipoles), data[:, [3, 6, 9]], rtol=1e-5, atol=2e-6):
        raise ValueError("Inconsistent BSE transition-dipole magnitudes.")
    return energies_eV, dipoles


_MULLIKEN_KPOINT = re.compile(r"\s*k point number:\s*\d+:\s*\(([^)]+)\)\s*")


def _mulliken_float(value):
    return float(value.replace("D", "E").replace("d", "e"))


def _mulliken_kpoint(line, filename):
    match = _MULLIKEN_KPOINT.fullmatch(line)
    if match is None:
        raise ValueError(f"Invalid Mulliken k-point header: {filename}")
    coordinates = tuple(_mulliken_float(value) for value in match[1].split())
    if len(coordinates) != 3 or not np.all(np.isfinite(coordinates)):
        raise ValueError(f"Invalid Mulliken k-point coordinates: {filename}")
    return coordinates


def parse_mulliken_kpoint(filename):
    """Return the fractional k-point recorded by one ``band_mulliken`` file."""
    with open(filename) as file:
        points = [_mulliken_kpoint(line, filename) for line in file
                  if line.lstrip().startswith("k point number:")]
    if not points:
        raise ValueError(f"Mulliken file has no k-point header: {filename}")
    delta = np.asarray(points) - points[0]
    if np.max(np.abs(delta - np.rint(delta))) >= 5e-8:
        raise ValueError(f"Mulliken file has inconsistent k-point headers: {filename}")
    return points[0]


def _parse_mulliken_block_lines(lines, filename):
    """Parse the scalar state and atom rows for a single k-point."""
    populations = {}
    current_band = None
    orbital_count = None
    for line_number, line in enumerate(lines, 1):
        parts = line.split()
        if not parts:
            continue
        location = f"{filename}, line {line_number}"
        if parts[0] == "State" and len(parts) == 2:
            try:
                current_band = int(parts[1])
            except ValueError as error:
                raise ValueError(f"Invalid Mulliken state at {location}.") from error
            if current_band <= 0:
                raise ValueError(f"Invalid Mulliken state at {location}.")
            populations.setdefault(current_band, {})
            continue
        if not parts[0].lstrip("+-").isdigit():
            continue
        try:
            band, atom = int(parts[0]), int(parts[3])
            energy, occupation, total = map(_mulliken_float, (*parts[1:3], parts[4]))
            orbitals = np.array([_mulliken_float(value) for value in parts[5:]])
        except (IndexError, ValueError) as error:
            raise ValueError(f"Invalid Mulliken row at {location}.") from error
        if band != current_band or atom <= 0:
            raise ValueError(f"Inconsistent Mulliken row at {location}.")
        if (orbitals.size == 0 or not np.isfinite([energy, occupation, total]).all()
                or not np.isfinite(orbitals).all()):
            raise ValueError(f"Nonfinite or empty Mulliken row at {location}.")
        if orbital_count is None:
            orbital_count = orbitals.size
        elif orbitals.size != orbital_count:
            raise ValueError(f"Inconsistent Mulliken orbital columns at {location}.")
        previous = populations[band].get(atom)
        if previous is not None and (
            not np.isclose(total, previous["total"], rtol=0, atol=1e-10)
            or not np.allclose(orbitals, previous["orbitals"], rtol=0, atol=1e-10)
        ):
            raise ValueError(f"Conflicting duplicate Mulliken row at {location}.")
        if previous is None:
            populations[band][atom] = {"total": total, "orbitals": orbitals}
    if not populations or any(not atoms for atoms in populations.values()):
        raise ValueError(f"Mulliken file contains no complete states: {filename}")
    if len({tuple(sorted(atoms)) for atoms in populations.values()}) != 1:
        raise ValueError(f"Mulliken atom sets differ between states: {filename}")
    return populations


def parse_mulliken_file(filename):
    """Parse one spin-unpolarized FHI-aims ``band_mulliken`` output strictly."""
    with open(filename) as file:
        return _parse_mulliken_block_lines(file, filename)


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
