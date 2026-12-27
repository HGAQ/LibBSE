"""Read chrsshpr/QBACH DTO stdout and orbital modulus cubes."""

import re
import warnings
from pathlib import Path

import numpy as np

from .._constants import BOHR_TO_ANGSTROM

_SET = re.compile(r'<(nto_set|sorted_hole) size="([0-9]+)">')
_PROJECTION = re.compile(r'<(hole|elec|electron)_projection index="([0-9]+(?:[ \t]+[0-9]+)*)(">)?')
_TAG = re.compile(r"</?(?:nto_set|sorted_hole|occupancy|population|(?:hole|elec|electron)_projection)")


def _rows(lines, start, name):
    pattern = re.compile(rf'<{name}="([^"]+)"/>')
    rows = []
    while start < len(lines):
        match = pattern.fullmatch(lines[start])
        if not match:
            break
        row = [float(x) for x in match[1].split()]
        if not row or not np.isfinite(row).all() or min(row) < -1e-10:
            raise ValueError(f"Invalid {name} at line {start+1}.")
        rows.append(row)
        start += 1
    if not rows:
        raise ValueError(f"Missing {name} rows.")
    return start, rows


def parse_qbach_log(path):
    """Read producer order, preserving unlabelled frames and optional projections."""
    lines = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    frames = []
    iteration = frame = None
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        step = re.fullmatch(r'<iteration count="([0-9]+)">', line)
        block = _SET.fullmatch(line)
        projection = _PROJECTION.fullmatch(line)
        if step or line == "</iteration>":
            iteration = int(step[1]) if step else None
            frame = None
        elif block:
            tag, count = block[1], int(block[2])
            name = "occupancy" if tag == "nto_set" else "population"
            i, rows = _rows(lines, i, name)
            if (
                len(rows) != count
                or any(len(r) != 1 for r in rows)
                or i == len(lines)
                or lines[i] != f"</{tag}>"
            ):
                raise ValueError(f"Invalid {tag} size or closing tag.")
            i += 1
            values = [row[0] for row in rows]
            if max(values) > 1 + 1e-10:
                raise ValueError(f"Out-of-range {tag}.")
            if tag == "nto_set":
                if frames and count != len(frames[0]["cos2_theta"]):
                    raise ValueError("Inconsistent occupied count.")
                frame = dict(iteration=iteration, cos2_theta=values)
                frames.append(frame)
            elif frame is None or tag in frame or count > len(frame["cos2_theta"]):
                raise ValueError("Unexpected sorted_hole.")
            else:
                frame[tag] = values
        elif projection:
            kind, labels, closed = projection.groups()
            key = "hole_projection" if kind == "hole" else "elec_projection"
            indices = list(map(int, labels.split()))
            if frame is None or key in frame or len(set(indices)) != len(indices):
                raise ValueError(f"Unexpected {key}.")
            n = len(frame["cos2_theta"])
            i, rows = _rows(lines, i, "population")
            if any(len(r) != len(indices) for r in rows) or max(indices) >= n:
                raise ValueError("Invalid projection columns.")
            if kind == "hole" and (
                len(rows) != n or ("sorted_hole" in frame and len(frame["sorted_hole"]) != len(indices))
            ):
                raise ValueError("Invalid hole projection dimensions.")
            if closed:
                # QBACH opens electron_projection and closes elec_projection.
                if i == len(lines) or lines[i] not in (f"</{key}>", f"</{kind}_projection>"):
                    raise ValueError(f"Missing {key} closing tag.")
                i += 1
            elif i == len(lines):
                raise ValueError("Unterminated projection table at EOF.")
            frame[key] = dict(indices=indices, populations=rows)
        elif _TAG.match(line) or line.startswith("<iteration count"):
            raise ValueError(f"Malformed QBACH tag: {line}")
    if not frames:
        raise ValueError("No QBACH nto_set found.")
    sizes = {len(f["elec_projection"]["populations"]) for f in frames if "elec_projection" in f}
    if len(sizes) > 1:
        raise ValueError("Inconsistent virtual projection count.")
    raw = np.array([f.pop("cos2_theta") for f in frames])[:, None, :]
    if np.any(raw >= 1 - 1e-10):
        warnings.warn("QBACH cos² near unity: ten-decimal output can erase weak excitations.")
    return dict(frames=frames, cos2_theta=raw, weights=np.clip(1 - raw, 0, 1))


def qbach_amplitude_cube_to_density(path, output=None, *, cos2_theta=None, normalize=False):
    """Convert a QBACH FFT modulus to bohr⁻³, optionally normalizing a hole."""
    from .cube_tools import read_cube_grid_fast

    values, header = read_cube_grid_fast(path)
    if np.any(values < 0) or "ExciView QBACH density" in header.comments[0]:
        raise ValueError("Expected a QBACH orbital modulus.")
    dv = abs(np.linalg.det(header.voxel_vectors_angstrom / BOHR_TO_ANGSTROM))
    # QBACH writes the unscaled inverse FFT, sqrt(cell volume) * |psi|.
    omega = dv * values.size
    if not 0 < omega < np.inf:
        raise ValueError("Invalid QBACH cell volume.")
    density = values**2 / omega
    integral = float(density.sum() * dv)
    if not np.isfinite(integral) or (normalize and cos2_theta is not None):
        raise ValueError("Invalid density integral or conflicting normalization.")
    divisor = integral if normalize else 1.0
    if cos2_theta is not None:
        if not 0 < cos2_theta <= 1:
            raise ValueError("Expected positive hole cos² <= 1.")
        divisor = cos2_theta
    if divisor <= 0:
        raise ValueError("Cannot normalize a zero field.")
    density /= divisor
    if not np.isfinite(density).all():
        raise ValueError("Nonfinite density.")
    if output is not None:
        with Path(path).open() as source, Path(output).open("x") as stream:
            next(source)
            next(source)
            stream.write(
                "ExciView QBACH density (bohr^-3)\nSquared FFT modulus divided by cell volume\n"
            )
            for _ in range(4 + header.n_atoms):
                stream.write(next(source))
            for row in density.reshape(-1, density.shape[-1]):
                for j in range(0, len(row), 6):
                    stream.write(" ".join(f"{x:.12e}" for x in row[j : j + 6]) + "\n")
    return density, dict(
        field_representation="modulus",
        cell_volume_bohr3=float(omega),
        raw_squared_integral=integral,
        density_integral=integral / divisor,
        normalization_divisor=divisor,
    )
