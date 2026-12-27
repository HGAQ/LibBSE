"""Aggregate FHI-aims and ABACUS Mulliken projections."""

import glob
import tempfile
from pathlib import Path

import numpy as np

from exciview.analysis.reciprocal import (
    _full_bse_header, _state_weights, full_bse_fields, select_probability_mass,
)
from exciview.io.abacus import read_pbands, read_stru_out
from exciview.io.abacus_binding import read_band_out, validate_state_binding
from exciview.io.aims_parser import (
    parse_mulliken_file,
    parse_mulliken_kpoint,
    parse_mulliken_requests,
)
from exciview.results import (
    _publish_files, _verified_provenance, ensure_outputs_do_not_overlap_inputs, output_path, sha256_file, write_result_bundle,
)


def generate_mulliken_inputs(exciton, retained_mass=0.99, filename="mulliken_snippet.in"):
    """Request the fewest k-points reaching a retained probability-mass target."""
    k_weights = _state_weights(exciton).sum(axis=(1, 2))
    selected, report = select_probability_mass(k_weights, retained_mass)
    ensure_outputs_do_not_overlap_inputs([filename], exciton.input_paths)
    with open(filename, "w") as file:
        file.write(f"# ExciView Mulliken requests | state {exciton.id}\n")
        file.write(_full_bse_header(exciton))
        file.write(f"# retained_mass_target={retained_mass:.15g}\n")
        file.write(f"# full_weight={report['full_mass']:.15g}\n")
        file.write(f"# retained_weight={report['retained_mass']:.15g}\n")
        file.write(f"# omitted_weight={report['omitted_mass']:.15g}\n")
        for index in np.flatnonzero(selected):
            kx, ky, kz = exciton.get_k_coords(int(index))
            label = f"K_{index}"
            file.write(
                f"output band_mulliken {kx:.8f} {ky:.8f} {kz:.8f} "
                f"{kx:.8f} {ky:.8f} {kz:.8f} 2 {label} {label}\n"
            )
    print(
        f"Generated {report['count']} requests in {filename} "
        f"(retained/omitted={report['retained_mass']:.6g}/{report['omitted_mass']:.6g})"
    )
    return report


def analyze_mulliken_output(
    exciton,
    pattern,
    offset,
    snippet_file,
    v_start=None,
    c_start=None,
    output_file=None,
    bundle_prefix=None,
    force=False,
):
    """Validate all requested files, then form retained-mass-normalized populations."""
    weights = _state_weights(exciton)
    output = Path(output_file or f"exciton_analysis_state_{exciton.id}.dat").expanduser().absolute()
    if not force and output.exists():
        raise ValueError(f"Mulliken output already exists: {output}")
    outputs = [output]
    if bundle_prefix is not None:
        prefix = Path(bundle_prefix).expanduser()
        outputs.extend((output_path(prefix, ".json"), output_path(prefix, ".npz")))

    snippet_requests = parse_mulliken_requests(snippet_file)
    requests = [index for index, _ in snippet_requests]
    if any(index < 0 or index >= exciton.nk for index in requests):
        raise ValueError("Mulliken request is outside the active k-point space.")
    for index, coordinates in snippet_requests:
        delta = np.asarray(coordinates) - exciton.get_k_coords(index)
        if not np.max(np.abs(delta - np.rint(delta))) < 5e-8:
            raise ValueError(f"Mulliken snippet coordinates do not match K_{index}.")
    v_start = exciton.v_start if v_start is None else v_start
    c_start = exciton.c_start if c_start is None else c_start
    if (
        isinstance(v_start, bool)
        or isinstance(c_start, bool)
        or not isinstance(v_start, (int, np.integer))
        or not isinstance(c_start, (int, np.integer))
        or v_start <= 0
        or c_start <= 0
    ):
        raise ValueError("Mulliken active-band starts must be positive integers.")
    valence_bands = set(range(v_start, v_start + exciton.nv))
    conduction_bands = set(range(c_start, c_start + exciton.nc))
    if valence_bands & conduction_bands:
        raise ValueError("Hole and electron active band ranges overlap.")
    expected_bands = valence_bands | conduction_bands

    matched = {}
    if offset is None:
        points = np.array([exciton.get_k_coords(k) for k in requests])
        for filename in sorted(glob.glob(pattern)):
            delta = points - parse_mulliken_kpoint(filename)
            for row in np.flatnonzero(np.max(abs(delta - np.rint(delta)), axis=1) < 5e-6):
                index = requests[row]
                if index in matched:
                    raise ValueError(f"Ambiguous Mulliken files for K_{index}. Narrow --files.")
                matched[index] = filename
        missing = set(requests) - matched.keys()
        if missing:
            raise FileNotFoundError(f"No Mulliken file in {pattern} for k indices {sorted(missing)}.")

    parsed = []
    used_files = set()
    reference_atoms = None
    orbital_count = None
    for sequence, k_index in enumerate(requests):
        filename = matched[k_index] if offset is None else pattern.format(offset + sequence)
        path = Path(filename).expanduser().resolve()
        if path in used_files:
            raise ValueError(f"Mulliken file maps to multiple requests: {path}")
        used_files.add(path)
        data = parse_mulliken_file(path)
        missing_bands = expected_bands - set(data)
        if missing_bands:
            raise ValueError(f"Mulliken file {path} is missing bands {sorted(missing_bands)}.")
        point = parse_mulliken_kpoint(path)
        delta = np.asarray(point) - exciton.get_k_coords(k_index)
        if not np.max(np.abs(delta - np.rint(delta))) < 5e-6:
            raise ValueError(f"Mulliken k-point does not match request K_{k_index}: {path}")
        atoms = tuple(sorted(data[next(iter(expected_bands))]))
        columns = data[next(iter(expected_bands))][atoms[0]]["orbitals"].size
        if reference_atoms is None:
            reference_atoms = atoms
            orbital_count = columns
        if atoms != reference_atoms or columns != orbital_count:
            raise ValueError(f"Mulliken atom/orbital layout differs: {path}")
        for band in expected_bands:
            if tuple(sorted(data[band])) != reference_atoms:
                raise ValueError(f"Mulliken atom layout differs for band {band}: {path}")
            if any(data[band][atom]["orbitals"].size != orbital_count for atom in atoms):
                raise ValueError(f"Mulliken orbital layout differs for band {band}: {path}")
            totals = np.asarray([data[band][atom]["total"] for atom in atoms])
            # FHI-aims writes seven decimal places for each population.
            if not np.isclose(totals.sum(), 1.0, rtol=0, atol=max(1e-5, 5e-8 * len(atoms))):
                raise ValueError(f"Mulliken populations do not sum to one for band {band}: {path}")
            for atom in atoms:
                row = data[band][atom]
                if not np.isclose(row["orbitals"].sum(), row["total"], rtol=0,
                                  atol=max(5e-6, 5e-8 * (orbital_count + 1))):
                    raise ValueError(
                        f"Mulliken orbital populations do not match the total for "
                        f"band {band}, atom {atom}: {path}"
                    )
        parsed.append((k_index, path, data))

    ensure_outputs_do_not_overlap_inputs(outputs, [snippet_file, *used_files, *exciton.input_paths])
    hole_weights = weights.sum(axis=2)
    electron_weights = weights.sum(axis=1)
    atom_count = len(reference_atoms)
    hole_atoms = np.zeros(atom_count)
    electron_atoms = np.zeros(atom_count)
    hole_orbitals = np.zeros((atom_count, orbital_count))
    electron_orbitals = np.zeros((atom_count, orbital_count))
    atom_positions = {atom: index for index, atom in enumerate(reference_atoms)}
    for k_index, _, data in parsed:
        for v in range(exciton.nv):
            weight = float(hole_weights[k_index, v])
            band = v_start + v
            for atom in reference_atoms:
                position = atom_positions[atom]
                hole_atoms[position] += weight * data[band][atom]["total"]
                hole_orbitals[position] += weight * data[band][atom]["orbitals"]
        for c in range(exciton.nc):
            weight = float(electron_weights[k_index, c])
            band = c_start + c
            for atom in reference_atoms:
                position = atom_positions[atom]
                electron_atoms[position] += weight * data[band][atom]["total"]
                electron_orbitals[position] += weight * data[band][atom]["orbitals"]

    return _write_populations(
        exciton, output, bundle_prefix, force, requests, reference_atoms,
        tuple(path for _, path, _ in parsed),
        hole=(v_start, hole_weights, hole_atoms, hole_orbitals),
        electron=(c_start, electron_weights, electron_atoms, electron_orbitals),
    )


def analyze_abacus_mulliken(exciton, pbands, stru_out, band_out, *, output_file=None,
                            bundle_prefix=None, force=False, source_root=None):
    """Contract the complete scalar SCF projection table with diagonal band marginals."""
    weights = _state_weights(exciton, amplitudes=True)
    pbands, stru_out, band_out = (Path(p).expanduser().resolve()
                                  for p in (pbands, stru_out, band_out))
    structure = read_stru_out(stru_out)
    points = np.array([exciton.get_k_coords(k) for k in range(exciton.nk)])
    _, inputs = _verified_provenance(exciton, source_root, dict(exciton.provenance))
    sources = {pbands, stru_out, band_out, *inputs, *exciton.input_paths}
    _, staged, _ = validate_state_binding(structure, stru_out, exciton, points, inputs, sources)
    if staged is not None and sha256_file(staged) != sha256_file(band_out):
        raise ValueError("Supplied band_out differs from the staged analysis.")
    bands = read_band_out(band_out)
    if bands.h+1 != exciton.c_start or bands.h+exciton.nc > bands.energies.shape[1]:
        raise ValueError("Active bands disagree with band_out.")
    _, groups = read_pbands(pbands, structure, bands)

    atoms = tuple(range(1, len(structure.types)+1))
    species = [None]*len(atoms)
    shape = len(atoms), 1 + max(l for _, _, l in groups)
    hole, electron = np.zeros(shape), np.zeros(shape)
    hw, ew = weights.sum(axis=2), weights.sum(axis=1)
    for (atom, label, l), population in groups.items():
        species[atom-1] = label
        hole[atom-1, l] = np.sum(hw * population[:, exciton.v_start-1:bands.h])
        electron[atom-1, l] = np.sum(ew * population[:, bands.h:bands.h+exciton.nc])

    output = Path(output_file or f"exciton_analysis_state_{exciton.id}.dat").expanduser().absolute()
    prefix = Path(bundle_prefix or output.parent/f"mulliken_state_{exciton.id}").expanduser()
    ensure_outputs_do_not_overlap_inputs(
        [output, output_path(prefix, ".json"), output_path(prefix, ".npz")], sources,
    )
    return _write_populations(
        exciton, output, prefix, force, list(range(exciton.nk)), atoms, tuple(sorted(sources)),
        hole=(exciton.v_start, hw, hole.sum(axis=1), hole),
        electron=(exciton.c_start, ew, electron.sum(axis=1), electron),
        species=species, points=points,
    )


def _write_populations(exciton, output, bundle_prefix, force, requests, reference_atoms,
                       sources, *, hole, electron, species=None, points=None):
    v_start, hole_weights, hole_atoms, hole_orbitals = hole
    c_start, electron_weights, electron_atoms, electron_orbitals = electron
    orbital_count = hole_orbitals.shape[1]
    retained_hole = float(hole_weights[requests].sum())
    retained_electron = float(electron_weights[requests].sum())
    if retained_hole <= 0 or retained_electron <= 0:
        raise ValueError("Mulliken requests retain no positive hole/electron weight.")
    hole_atoms /= retained_hole
    hole_orbitals /= retained_hole
    electron_atoms /= retained_electron
    electron_orbitals /= retained_electron
    report = {
        "output": output,
        "source_files": sources,
        "k_indices": tuple(requests),
        "atom_ids": reference_atoms,
        "hole_retained_weight": retained_hole,
        "hole_omitted_weight": float(hole_weights.sum() - retained_hole),
        "electron_retained_weight": retained_electron,
        "electron_omitted_weight": float(electron_weights.sum() - retained_electron),
        "hole_population_sum": float(hole_atoms.sum()),
        "electron_population_sum": float(electron_atoms.sum()),
        "hole_atoms": hole_atoms,
        "electron_atoms": electron_atoms,
        "hole_orbitals": hole_orbitals,
        "electron_orbitals": electron_orbitals,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary_directory:
        temporary_output = Path(temporary_directory) / output.name
        labels = ("s", "p", "d", "f", "g", "h")
        with temporary_output.open("w") as file:
            file.write(
                f"# ExciView Mulliken analysis; state={exciton.id}; "
                f"retained_hole={retained_hole:.15g}; "
                f"retained_electron={retained_electron:.15g}\n"
            )
            file.write(_full_bse_header(exciton))
            for position, atom in enumerate(reference_atoms):
                file.write(
                    f"Atom: {atom:<4} H: {hole_atoms[position]:.8f} "
                    f"E: {electron_atoms[position]:.8f}\n"
                )
                for column in range(orbital_count):
                    label = labels[column] if column < len(labels) else f"l={column}"
                    file.write(
                        f"  {label}: H {hole_orbitals[position, column]:.8f} "
                        f"E {electron_orbitals[position, column]:.8f}\n"
                    )

        staged_output = [(temporary_output, output)]
        if bundle_prefix is None:
            _publish_files(staged_output, force=force)
        else:
            metadata = exciton.run_metadata
            document = {
                "schema_version": 1,
                "kind": "periodic_bse_mulliken",
                "approximation": "diagonal_band_approximation",
                "incoherent_marginal": True,
                "state_index": exciton.id,
                "active_bands": {
                    "valence": list(range(v_start, v_start + exciton.nv)),
                    "conduction": list(range(c_start, c_start + exciton.nc)),
                },
                "weights": {
                    "hole_retained": retained_hole,
                    "hole_omitted": report["hole_omitted_weight"],
                    "electron_retained": retained_electron,
                    "electron_omitted": report["electron_omitted_weight"],
                },
                "population_sums": {
                    "hole": report["hole_population_sum"],
                    "electron": report["electron_population_sum"],
                },
            }
            document.update(full_bse_fields(exciton) or {})
            if species is None:
                document["kpoint_files"] = [
                    {"k_index": int(k), "aims_kpoint": int(k+1), "file": path.name,
                     "sha256": sha256_file(path)}
                    for k, path in zip(requests, sources)
                ]
            else:
                report["species"] = species
                document.update(producer="abacus", species=species, kpoints=points.tolist(),
                                source_sha256={str(p): sha256_file(p) for p in sources})
            if metadata is not None:
                document["run"] = metadata.to_run_summary()
            report["bundle"] = write_result_bundle(
                bundle_prefix,
                document,
                {
                    "atom_ids": np.asarray(reference_atoms),
                    "hole_atoms": hole_atoms,
                    "electron_atoms": electron_atoms,
                    "hole_orbitals": hole_orbitals,
                    "electron_orbitals": electron_orbitals,
                },
                force=force,
                staged_files=staged_output,
            )
    print(
        f"Results written to {output} "
        f"(population sums hole/electron={report['hole_population_sum']:.8f}/"
        f"{report['electron_population_sum']:.8f})"
    )
    return report
