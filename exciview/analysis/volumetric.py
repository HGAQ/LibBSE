"""Generate cube requests and form weighted average electron/hole densities."""

import glob
import tempfile
from pathlib import Path

import numpy as np

from exciview._constants import BOHR_TO_ANGSTROM
from exciview.analysis.reciprocal import (
    _full_bse_header, _state_weights, full_bse_fields, select_probability_mass,
)
from exciview.io.abacus import AbacusCubeProvider
from exciview.io.abacus_nao import NaoProvider
from exciview.io.abacus_binding import validate_route
from exciview.io.aims_cubes import _CUBE_NAME
from exciview.io.aims_parser import parse_control_for_cubes
from exciview.io.cube_tools import _write_density_cube, read_cube_grid_fast, write_bvk_cube
from exciview.results import (
    _publish_files, _verified_provenance, ensure_outputs_do_not_overlap_inputs, output_path, sha256_file, write_result_bundle,
)


def _marginal_weights(exciton):
    weights = _state_weights(exciton)
    return weights.sum(axis=2), weights.sum(axis=1)


def _active_band_ranges(exciton):
    starts = (exciton.v_start, exciton.c_start)
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value <= 0
        for value in starts
    ):
        raise ValueError("Hole and electron active-band starts must be positive integers.")
    hole_bands = set(range(exciton.v_start, exciton.v_start + exciton.nv))
    electron_bands = set(range(exciton.c_start, exciton.c_start + exciton.nc))
    if hole_bands & electron_bands:
        raise ValueError("Hole and electron active band ranges overlap.")
    return hole_bands, electron_bands


def generate_cube_inputs(exciton, retained_mass=0.99, filename="cube_snippet.in"):
    """Request the fewest hole/electron cubes reaching a probability-mass target."""
    hole_weights, electron_weights = _marginal_weights(exciton)
    _active_band_ranges(exciton)
    selected_hole, hole_report = select_probability_mass(hole_weights, retained_mass)
    selected_electron, electron_report = select_probability_mass(
        electron_weights, retained_mass
    )
    hole_full = hole_report["full_mass"]
    electron_full = electron_report["full_mass"]
    hole_mass = hole_report["retained_mass"]
    electron_mass = electron_report["retained_mass"]
    hole_omitted = hole_report["omitted_mass"]
    electron_omitted = electron_report["omitted_mass"]

    ensure_outputs_do_not_overlap_inputs([filename], exciton.input_paths)
    with open(filename, "w") as f:
        f.write(f"# ExciView average-density cube requests | state {exciton.id}\n")
        f.write(_full_bse_header(exciton))
        f.write(f"# retained_mass_target={retained_mass:.15g}\n")
        f.write(f"# hole_full_weight={hole_full:.15g}\n")
        f.write(f"# hole_retained_weight={hole_mass:.15g}\n")
        f.write(f"# hole_omitted_weight={hole_omitted:.15g}\n")
        f.write(f"# electron_full_weight={electron_full:.15g}\n")
        f.write(f"# electron_retained_weight={electron_mass:.15g}\n")
        f.write(f"# electron_omitted_weight={electron_omitted:.15g}\n")
        f.write("\n# Hole\n")
        for k, v in zip(*np.nonzero(selected_hole)):
            f.write(f"output cube eigenstate_density {exciton.v_start + v}\n")
            f.write(f"   cube kpoint {k + 1}\n")

        f.write("\n# Electron\n")
        for k, c in zip(*np.nonzero(selected_electron)):
            f.write(f"output cube eigenstate_density {exciton.c_start + c}\n")
            f.write(f"   cube kpoint {k + 1}\n")
    print(
        f"Requests written to {filename} "
        f"(retained/omitted hole={hole_mass:.6g}/{hole_omitted:.6g}, "
        f"electron={electron_mass:.6g}/{electron_omitted:.6g})"
    )
    return {
        "retained_mass_target": float(retained_mass),
        "hole_full_weight": hole_full,
        "hole_retained_weight": hole_mass,
        "hole_omitted_weight": hole_omitted,
        "electron_full_weight": electron_full,
        "electron_retained_weight": electron_mass,
        "electron_omitted_weight": electron_omitted,
    }


def _same_grid(reference, candidate):
    return (
        reference.shape == candidate.shape
        and np.allclose(reference.origin_angstrom, candidate.origin_angstrom, rtol=0, atol=1e-8)
        and np.allclose(reference.voxel_vectors_angstrom, candidate.voxel_vectors_angstrom,
                        rtol=1e-10, atol=1e-8)
        and np.allclose(reference.cell_angstrom, candidate.cell_angstrom, rtol=1e-10, atol=1e-8)
        and np.array_equal(reference.atom_numbers, candidate.atom_numbers)
        and np.allclose(reference.atom_positions_angstrom, candidate.atom_positions_angstrom,
                        rtol=1e-10, atol=1e-8)
    )


def sum_average_density(
    exciton,
    pattern,
    control_file="cube_snippet.in",
    output_directory=".",
    bundle_prefix=None,
    density_unit=None,
    force=False,
):
    """Validate requested cubes and write retained-weight-normalized averages."""
    hole_weights, electron_weights = _marginal_weights(exciton)
    valid_density_units = ("bohr^-3", "angstrom^-3")
    if density_unit is not None and density_unit not in valid_density_units:
        raise ValueError("density_unit must be bohr^-3 or angstrom^-3.")
    if bundle_prefix is not None and density_unit is None:
        raise ValueError(
            "density_unit must be explicitly set to bohr^-3 or angstrom^-3 for a bundle (--cube-unit)."
        )
    output_paths, outputs = _average_paths(
        exciton, output_directory, bundle_prefix, force,
    )
    requests = parse_control_for_cubes(control_file)
    _active_band_ranges(exciton)
    hole_map = {
        (k + 1, exciton.v_start + v): float(hole_weights[k, v])
        for k in range(exciton.nk) for v in range(exciton.nv)
    }
    electron_map = {
        (k + 1, exciton.c_start + c): float(electron_weights[k, c])
        for k in range(exciton.nk) for c in range(exciton.nc)
    }
    if set(hole_map) & set(electron_map):
        raise ValueError("Hole and electron cube mappings overlap.")
    unknown = requests - set(hole_map) - set(electron_map)
    if unknown:
        raise ValueError(f"Cube requests do not map to the active BSE space: {sorted(unknown)}")

    selected_hole = {key: hole_map[key] for key in requests & set(hole_map)}
    selected_electron = {key: electron_map[key] for key in requests & set(electron_map)}
    if (not selected_hole or not selected_electron or
            any(weight <= 0 for weight in (*selected_hole.values(), *selected_electron.values()))):
        raise ValueError("Cube snippet must select positive hole and electron weights.")

    used_files = {}
    reference = None
    reference_name = None
    hole_sum = None
    electron_sum = None
    directory = Path(pattern)
    files = None
    if directory.is_dir():
        files = {}
        for path in directory.glob("*.cube"):
            match = _CUBE_NAME.search(path.name)
            if match and match["part"] == "_density" and int(match["spin"] or 1) == 1:
                key = int(match["k"] or 1), int(match["band"])
                files.setdefault(key, []).append(path)
    for kpoint, band in sorted(requests):
        matches = (files.get((kpoint, band), []) if files is not None
                   else sorted(set(glob.glob(pattern.format(band, kpoint)))))
        if not matches:
            raise FileNotFoundError(
                f"Missing cube for band {band}, k-point {kpoint}: "
                f"{pattern.format(band, kpoint)}"
            )
        if len(matches) != 1:
            raise ValueError(f"Ambiguous cube mapping for band {band}, k-point {kpoint}: {matches}")
        path = Path(matches[0]).resolve()
        if path in used_files:
            raise ValueError(f"Cube file {path} maps to both {used_files[path]} and {(kpoint, band)}.")
        used_files[path] = (kpoint, band)
        data, header = read_cube_grid_fast(path)
        if np.any(data < 0):
            raise ValueError(f"Cube density contains negative values: {path}.")
        if not np.any(data):
            raise ValueError(f"Cube density is identically zero: {path}.")
        if reference is None:
            reference = header
            reference_name = path
            hole_sum = np.zeros(data.shape, dtype=float)
            electron_sum = np.zeros(data.shape, dtype=float)
        elif not _same_grid(reference, header):
            raise ValueError(f"Cube grid/atoms differ between {reference_name} and {path}.")
        key = (kpoint, band)
        if key in selected_hole:
            hole_sum += selected_hole[key] * data
        else:
            electron_sum += selected_electron[key] * data

    ensure_outputs_do_not_overlap_inputs(outputs, [control_file, *used_files, *exciton.input_paths])
    averages = {}
    report = {
        "source_files": tuple(sorted(used_files)),
        "density_unit": density_unit,
    }
    for label, total, selected, full_weight in (
        ("hole", hole_sum, selected_hole, float(hole_weights.sum())),
        ("electron", electron_sum, selected_electron, float(electron_weights.sum())),
    ):
        retained_weight = float(sum(selected.values()))
        omitted_weight = full_weight - retained_weight
        if (retained_weight <= 0 or retained_weight > full_weight + 1e-10 or
                omitted_weight < -1e-10):
            raise ValueError(f"Invalid retained {label} weight: {retained_weight}.")
        averages[label] = total / retained_weight
        report[label] = {
            "output": output_paths[label],
            "full_weight": full_weight,
            "retained_weight": retained_weight,
            "omitted_weight": omitted_weight,
            "request_count": len(selected),
        }

    return _write_average(
        exciton, averages, report, used_files, bundle_prefix, force,
        grid=(reference.origin_angstrom, reference.voxel_vectors_angstrom, reference.cell_angstrom,
              reference.atom_numbers, reference.atom_positions_angstrom),
    )


def _average_paths(exciton, output_directory, bundle_prefix, force):
    output_directory = Path(output_directory).expanduser().absolute()
    output_paths = {
        "hole": output_directory / f"avg_hole_state_{exciton.id}.cube",
        "electron": output_directory / f"avg_elec_state_{exciton.id}.cube",
    }
    outputs = list(output_paths.values())
    if bundle_prefix is not None:
        prefix = Path(bundle_prefix).expanduser()
        outputs.extend((output_path(prefix, ".json"), output_path(prefix, ".npz")))
    if not force:
        existing = [str(path) for path in output_paths.values() if path.exists()]
        if existing:
            raise ValueError(f"Average-density output already exists: {existing}")

    return output_paths, outputs


def sum_abacus_average_density(exciton, provider, *, output_directory=".", bundle_prefix=None,
                               density_unit="bohr^-3", force=False, source_root=None):
    """Average all active native Bloch orbitals on the primitive-cell grid."""
    if not isinstance(provider, (AbacusCubeProvider, NaoProvider)):
        raise TypeError("Expected an ABACUS orbital provider.")
    if density_unit not in ("bohr^-3", "angstrom^-3"):
        raise ValueError("density_unit must be bohr^-3 or angstrom^-3.")
    weights = _state_weights(exciton, amplitudes=True)
    _active_band_ranges(exciton)
    points = np.array([exciton.get_k_coords(k) for k in range(exciton.nk)])
    _, inputs = _verified_provenance(exciton, source_root, dict(exciton.provenance))
    binding = validate_route(provider, exciton, points, inputs)
    bundle_prefix = bundle_prefix or Path(output_directory)/f"average_density_state_{exciton.id}"
    paths, outputs = _average_paths(exciton, output_directory, bundle_prefix, force)
    cubes = {path: (k, b) for (k, b, _), (path,) in getattr(provider, "files", {}).items()
             if exciton.v_start <= b < exciton.c_start+exciton.nc}
    sources = {*inputs, *exciton.input_paths, *provider.used_files}
    ensure_outputs_do_not_overlap_inputs(outputs, [*sources, *cubes])
    averages, norms = {}, {}
    report = {"source_files": tuple(sorted(cubes)), "density_unit": density_unit}
    for label, start, marginal in (("hole", exciton.v_start, weights.sum(axis=2)),
                                   ("electron", exciton.c_start, weights.sum(axis=1))):
        total = np.zeros(provider.shape)
        for k, row in enumerate(marginal, 1):
            if isinstance(provider, NaoProvider):
                band_norms = np.zeros(len(row))
                bands = range(start, start+len(row))
                for ids, xyz in provider.tiles():
                    rho = np.abs(provider.evaluate(xyz, k, bands))**2
                    band_norms += rho.sum(0)*provider.voxel_volume
                    total.ravel()[ids] += rho @ row
            else:
                band_norms = []
                for band, weight in enumerate(row, start):
                    psi, norm = provider.read_orbital(k, band)
                    band_norms.append(norm)
                    total += weight * np.abs(psi)**2
            for band, norm in enumerate(band_norms, start):
                if not abs(norm-1) <= 1e-3:
                    raise ValueError(f"Invalid orbital norm {norm} at k={k}, band={band}.")
                norms[f"{k},{band}"] = float(norm)
        mass = float(marginal.sum())
        averages[label] = total / mass
        report[label] = dict(output=paths[label], full_weight=mass, retained_weight=mass,
                             omitted_weight=0., request_count=marginal.size)
    extra = dict(producer="abacus", abacus_binding=binding, orbital_norms=norms,
                 source_sha256={str(p): sha256_file(p) for p in sorted(sources-set(cubes))})
    if exciton.run_metadata is not None:
        extra["run"] = exciton.run_metadata.to_run_summary()
    return _write_average(
        exciton, averages, report, cubes, bundle_prefix, force,
        grid=(provider.origin, provider.spacing, provider.cell, *provider.atoms),
        from_orbitals=True, extra=extra,
    )


def _write_average(exciton, averages, report, used_files, bundle_prefix, force, *,
                   grid, from_orbitals=False, extra=None):
    fields = full_bse_fields(exciton)
    ref_origin, ref_spacing, cell, numbers, positions = grid
    output_directory = report["hole"]["output"].parent
    density_unit = report["density_unit"]
    output_directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_directory) as temporary_directory:
        temporary_directory = Path(temporary_directory)
        staged_cubes = []
        for label in ("hole", "electron"):
            output = report[label]["output"]
            temporary_output = temporary_directory / output.name
            comment = (
                f"ExciView average {label} density; state={exciton.id}; "
                f"retained_weight={report[label]['retained_weight']:.15g}; "
                f"omitted_weight={report[label]['omitted_weight']:.15g}"
            )
            if fields:
                comment += ("; fullbse=unrelaxed_difference_density; "
                            f"promotion_number={fields['promotion_number']:.15g}")
            if from_orbitals:
                write_bvk_cube(temporary_output, averages[label], ref_origin, ref_spacing,
                               numbers, positions, cube_output_unit=density_unit, comment=comment)
                if density_unit == "bohr^-3":
                    averages[label] *= BOHR_TO_ANGSTROM**3
            else:
                _write_density_cube(temporary_output, averages[label], ref_origin, ref_spacing,
                                    numbers, positions, comment)
            staged_cubes.append((temporary_output, output))

        if bundle_prefix is None:
            _publish_files(staged_cubes, force=force)
        else:
            voxel_volume = abs(np.linalg.det(ref_spacing))
            integration_volume = (
                voxel_volume / BOHR_TO_ANGSTROM**3 if density_unit == "bohr^-3" else voxel_volume
            )
            document = {
                "schema_version": 1,
                "kind": "periodic_bse_average_density",
                "approximation": "diagonal_band_approximation",
                "incoherent_marginal": True,
                "state_index": exciton.id,
                "density_unit": density_unit,
                "grid": {
                    "shape": list(averages["hole"].shape),
                    "origin_angstrom": ref_origin.tolist(),
                    "spacing_angstrom": ref_spacing.tolist(),
                    "voxel_volume_angstrom3": voxel_volume,
                },
                "weights": {
                    label: {
                        "full": report[label]["full_weight"],
                        "retained": report[label]["retained_weight"],
                        "omitted": report[label]["omitted_weight"],
                        "request_count": report[label]["request_count"],
                    }
                    for label in ("hole", "electron")
                },
                "integrals": {
                    label: float(averages[label].sum() * integration_volume)
                    for label in ("hole", "electron")
                },
                "cube_files": [
                    {
                        "file": path.name,
                        "sha256": sha256_file(path),
                        "kpoint": used_files[path][0],
                        "band": used_files[path][1],
                    }
                    for path in sorted(used_files)
                ],
            }
            document.update(extra or {})
            document.update(fields or {})
            report["bundle"] = write_result_bundle(
                bundle_prefix,
                document,
                {
                    "hole_density": averages["hole"],
                    "electron_density": averages["electron"],
                    "origin_angstrom": ref_origin,
                    "spacing_angstrom": ref_spacing,
                    "cell_angstrom": np.asarray(cell),
                    "atomic_numbers": numbers,
                    "positions_angstrom": positions,
                },
                force=force,
                staged_files=staged_cubes,
            )
    print(
        f"Saved {report['hole']['output']} and {report['electron']['output']} "
        f"(retained/omitted hole={report['hole']['retained_weight']:.6g}/"
        f"{report['hole']['omitted_weight']:.6g}, "
        f"electron={report['electron']['retained_weight']:.6g}/"
        f"{report['electron']['omitted_weight']:.6g})"
    )
    return report
