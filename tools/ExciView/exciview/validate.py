"""Golden-artifact validation for periodic FHI-aims BSE runs."""

import argparse
import hashlib
import io
import json
import math
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from .analysis.mulliken import analyze_mulliken_output
from .analysis.volumetric import generate_cube_inputs, sum_average_density
from .data import ExcitonState
from .io.cube_tools import read_cube_grid
from .io.elsi import read_elsi_state_norms
from .run import RunMetadata


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _density_sha256(data):
    canonical = np.ascontiguousarray(data, dtype="<f8")
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def _reject_unknown_fields(mapping, allowed, context):
    unknown = set(mapping) - set(allowed)
    if unknown:
        raise ValueError(f"Unsupported {context} field(s): {sorted(unknown)}.")


def _require_fields(mapping, required, context):
    missing = set(required) - set(mapping)
    if missing:
        raise ValueError(f"Missing required {context} field(s): {sorted(missing)}.")


def _resolve_inside(directory, relative, context):
    path = (directory / relative).resolve()
    try:
        path.relative_to(directory)
    except ValueError as error:
        raise ValueError(f"{context} resolves outside the run directory.") from error
    return path


def _validate_average_density(directory, metadata, config, hashed_files):
    fields = {
        "state_index", "retained_mass", "density_unit", "snippet", "cube_pattern", "expected"
    }
    _reject_unknown_fields(config, fields, "average-density manifest")
    _require_fields(config, fields, "average-density manifest")
    _reject_unknown_fields(config["expected"], {"hole", "electron"}, "expected density")
    _require_fields(config["expected"], {"hole", "electron"}, "expected density")
    density_fields = {
        "full_weight", "retained_weight", "omitted_weight", "request_count",
        "shape", "origin", "spacing", "data_sha256",
    }
    for label in ("hole", "electron"):
        _reject_unknown_fields(
            config["expected"][label], density_fields, f"expected {label} density"
        )
        _require_fields(
            config["expected"][label], density_fields, f"expected {label} density"
        )
    state_index = config["state_index"]
    retained_mass = config["retained_mass"]
    snippet_name = config["snippet"]
    cube_pattern = config["cube_pattern"]
    if Path(snippet_name).name != snippet_name:
        raise ValueError("Average-density snippet must be a basename.")
    if Path(cube_pattern).name != cube_pattern:
        raise ValueError("Average-density cube pattern must be a basename.")

    with redirect_stdout(io.StringIO()):
        exciton = ExcitonState.from_run(metadata, state_index)

    snippet = directory / snippet_name
    with tempfile.TemporaryDirectory() as temporary_directory:
        generated_snippet = Path(temporary_directory) / snippet_name
        with redirect_stdout(io.StringIO()):
            generate_cube_inputs(exciton, retained_mass, generated_snippet)
        if generated_snippet.read_bytes() != snippet.read_bytes():
            raise ValueError("Average-density cube snippet does not match state/retained mass.")
        with redirect_stdout(io.StringIO()):
            report = sum_average_density(
                exciton,
                str(directory / cube_pattern),
                control_file=snippet,
                output_directory=temporary_directory,
                density_unit=config["density_unit"],
            )
        for source_file in report["source_files"]:
            try:
                relative = source_file.relative_to(directory)
            except ValueError as error:
                raise ValueError("Average-density cube resolves outside the run directory.") from error
            if len(relative.parts) != 1 or relative.name not in hashed_files:
                raise ValueError(
                    f"Average-density source cube is not hash-pinned: {relative}."
                )

        result = {"density_unit": report["density_unit"]}
        for label in ("hole", "electron"):
            expected = config["expected"][label]
            actual_report = report[label]
            for key in ("full_weight", "retained_weight", "omitted_weight"):
                if not math.isclose(
                    actual_report[key], expected[key], rel_tol=1e-12, abs_tol=1e-12
                ):
                    raise ValueError(f"Average-density {label} {key} mismatch.")
            if actual_report["request_count"] != expected["request_count"]:
                raise ValueError(f"Average-density {label} request count mismatch.")
            data, _, origin, spacing = read_cube_grid(actual_report["output"])
            if list(data.shape) != expected["shape"]:
                raise ValueError(f"Average-density {label} shape mismatch.")
            digest = _density_sha256(data)
            if digest != expected["data_sha256"]:
                raise ValueError(f"Average-density {label} data SHA-256 mismatch.")
            if not np.allclose(origin, expected["origin"], rtol=0, atol=1e-10):
                raise ValueError(f"Average-density {label} origin mismatch.")
            if not np.allclose(spacing, expected["spacing"], rtol=0, atol=1e-10):
                raise ValueError(f"Average-density {label} spacing mismatch.")
            result[label] = {
                "request_count": actual_report["request_count"],
                "retained_weight": actual_report["retained_weight"],
                "data_sha256": digest,
            }
    return result


def _validate_mulliken(directory, metadata, config, hashed_files):
    fields = {"state_index", "snippet", "file_pattern", "offset", "expected"}
    _reject_unknown_fields(config, fields, "Mulliken manifest")
    _require_fields(config, fields, "Mulliken manifest")
    expected_fields = {
        "atom_ids", "hole_retained_weight", "hole_omitted_weight",
        "electron_retained_weight", "electron_omitted_weight",
        "hole_population_sum", "electron_population_sum", "array_sha256",
    }
    _reject_unknown_fields(config["expected"], expected_fields, "expected Mulliken")
    _require_fields(config["expected"], expected_fields, "expected Mulliken")
    array_fields = {"hole_atoms", "electron_atoms", "hole_orbitals", "electron_orbitals"}
    _reject_unknown_fields(
        config["expected"]["array_sha256"], array_fields, "Mulliken array SHA-256"
    )
    _require_fields(
        config["expected"]["array_sha256"], array_fields, "Mulliken array SHA-256"
    )
    snippet_name = config["snippet"]
    file_pattern = config["file_pattern"]
    if Path(snippet_name).name != snippet_name:
        raise ValueError("Mulliken snippet must be a basename.")
    if Path(file_pattern).name != file_pattern:
        raise ValueError("Mulliken file pattern must be a basename.")
    state = ExcitonState.from_run(metadata, config["state_index"])
    with tempfile.TemporaryDirectory() as temporary_directory, redirect_stdout(io.StringIO()):
        report = analyze_mulliken_output(
            state,
            str(directory / file_pattern),
            config["offset"],
            directory / snippet_name,
            output_file=Path(temporary_directory) / "mulliken.dat",
        )
    for source_file in report["source_files"]:
        try:
            relative = source_file.relative_to(directory)
        except ValueError as error:
            raise ValueError("Mulliken file resolves outside the run directory.") from error
        if len(relative.parts) != 1 or relative.name not in hashed_files:
            raise ValueError(f"Mulliken source file is not hash-pinned: {relative}.")

    expected = config["expected"]
    if list(report["atom_ids"]) != expected["atom_ids"]:
        raise ValueError("Mulliken atom IDs mismatch.")
    scalar_fields = (
        "hole_retained_weight", "hole_omitted_weight",
        "electron_retained_weight", "electron_omitted_weight",
        "hole_population_sum", "electron_population_sum",
    )
    for field in scalar_fields:
        if not math.isclose(report[field], expected[field], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Mulliken {field} mismatch.")
    hashes = {}
    for field in ("hole_atoms", "electron_atoms", "hole_orbitals", "electron_orbitals"):
        digest = _density_sha256(report[field])
        if digest != expected["array_sha256"][field]:
            raise ValueError(f"Mulliken {field} SHA-256 mismatch.")
        hashes[field] = digest
    return {
        "request_count": len(report["k_indices"]),
        "hole_retained_weight": report["hole_retained_weight"],
        "electron_retained_weight": report["electron_retained_weight"],
        "array_sha256": hashes,
    }


def validate_run(directory, manifest_file):
    """Validate a run directory against one versioned golden manifest."""
    directory = Path(directory).expanduser().resolve()
    manifest = json.loads(Path(manifest_file).read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported validation manifest schema.")
    allowed_keys = {
        "schema_version", "name", "provenance", "metadata", "files",
        "eigenvector_norms", "average_density", "mulliken",
    }
    _reject_unknown_fields(manifest, allowed_keys, "manifest")
    _require_fields(
        manifest,
        {"schema_version", "name", "metadata", "files", "eigenvector_norms"},
        "manifest",
    )
    metadata_fields = {
        "aims_version", "aims_commit", "k_grid", "n_electrons", "n_spin",
        "valence_bands", "conduction_bands", "bse_channel", "tda",
        "cell_volume_bohr3", "dimension",
    }
    _reject_unknown_fields(manifest["metadata"], metadata_fields, "metadata")
    _require_fields(
        manifest["metadata"], metadata_fields - {"aims_commit"}, "metadata"
    )
    norm_fields = {"count", "tolerance", "observed_max_abs_error"}
    _reject_unknown_fields(manifest["eigenvector_norms"], norm_fields, "eigenvector-norm")
    _require_fields(
        manifest["eigenvector_norms"], {"count", "tolerance"}, "eigenvector-norm"
    )
    for name, file_record in manifest["files"].items():
        _reject_unknown_fields(file_record, {"bytes", "sha256"}, f"file {name!r}")
        _require_fields(file_record, {"bytes", "sha256"}, f"file {name!r}")
    core_files = {"control.in", "geometry.in", "aims.out", "bse_eigenvector.csc"}
    missing_core_files = core_files - set(manifest["files"])
    if missing_core_files:
        raise ValueError(
            f"Manifest does not hash required run file(s): {sorted(missing_core_files)}."
        )

    for name, expected_file in manifest["files"].items():
        if Path(name).name != name:
            raise ValueError(f"Manifest file name must be a basename: {name!r}.")
        path = _resolve_inside(directory, name, f"Manifest file {name!r}")
        if not path.is_file():
            raise FileNotFoundError(path)
        size = path.stat().st_size
        if size != expected_file["bytes"]:
            raise ValueError(
                f"File-size mismatch for {name}: expected {expected_file['bytes']}, got {size}."
            )
        digest = _sha256(path)
        if digest != expected_file["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {name}.")

    metadata = RunMetadata.from_directory(directory)
    expected = manifest["metadata"]
    actual = {
        "aims_version": metadata.aims_version,
        "aims_commit": metadata.aims_commit,
        "k_grid": list(metadata.k_grid),
        "n_electrons": metadata.n_electrons,
        "n_spin": metadata.n_spin,
        "valence_bands": list(metadata.valence_bands),
        "conduction_bands": list(metadata.conduction_bands),
        "bse_channel": metadata.bse_channel,
        "tda": metadata.tda,
        "cell_volume_bohr3": metadata.cell_volume_bohr3,
        "dimension": metadata.dimension,
    }
    for key, expected_value in expected.items():
        if key not in actual:
            raise ValueError(f"Unsupported manifest metadata field: {key!r}.")
        actual_value = actual[key]
        if isinstance(expected_value, float):
            matches = math.isclose(actual_value, expected_value, rel_tol=0, abs_tol=1e-10)
        else:
            matches = actual_value == expected_value
        if not matches:
            raise ValueError(
                f"Metadata mismatch for {key}: expected {expected_value!r}, got {actual_value!r}."
            )

    norms = read_elsi_state_norms(metadata.eigenvector_file)
    expected_norms = manifest["eigenvector_norms"]
    if norms.size != expected_norms["count"]:
        raise ValueError("Eigenvector norm count does not match the manifest.")
    max_norm_error = float(np.max(np.abs(norms - 1.0)))
    if max_norm_error > expected_norms["tolerance"]:
        raise ValueError(
            f"Eigenvector normalization error {max_norm_error:.3e} exceeds "
            f"{expected_norms['tolerance']:.3e}."
        )
    result = {
        "schema_version": 1,
        "name": manifest["name"],
        "dimension": metadata.dimension,
        "max_norm_error": max_norm_error,
    }
    if "average_density" in manifest:
        result["average_density"] = _validate_average_density(
            directory, metadata, manifest["average_density"], set(manifest["files"])
        )
    if "mulliken" in manifest:
        result["mulliken"] = _validate_mulliken(
            directory, metadata, manifest["mulliken"], set(manifest["files"])
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory")
    parser.add_argument("manifest")
    parser.add_argument("--json", action="store_true", help="Write the result as JSON")
    args = parser.parse_args(argv)
    try:
        result = validate_run(args.run_directory, args.manifest)
    except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, sort_keys=True))
    else:
        verified = [
            label for key, label in (
                ("average_density", "average density"), ("mulliken", "Mulliken")
            ) if key in result
        ]
        suffix = f", {', '.join(verified)} verified" if verified else ""
        print(
            f"PASS: {result['name']} — {result['dimension']} states, "
            f"max norm error {result['max_norm_error']:.3e}{suffix}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
