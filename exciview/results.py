"""Versioned JSON + NPZ result bundles."""

import hashlib
import json
import os
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np


def optional_package_version(name):
    """Return the installed distribution version without importing the package."""
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def ensure_outputs_do_not_overlap_inputs(outputs, inputs):
    """Reject output paths that resolve to any input, including symlink aliases."""
    input_paths = {Path(path).expanduser().resolve() for path in inputs}
    for output in outputs:
        if Path(output).expanduser().resolve() in input_paths:
            raise ValueError(f"Output overlaps an input file: {output}")


def sha256_file(path):
    """Return a streaming SHA-256 digest for one file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path_exists(path):
    return path.exists() or path.is_symlink()


def _publish_files(staged_files, force=False):
    """Publish staged files as one rollback-protected transaction."""
    staged_files = [(Path(source), Path(destination)) for source, destination in staged_files]
    sources = [source.resolve() for source, _ in staged_files]
    destinations = [destination.resolve() for _, destination in staged_files]
    if len(set(destinations)) != len(destinations):
        raise ValueError("A transaction cannot publish the same output path twice.")
    if len(set(sources)) != len(sources):
        raise ValueError("A transaction cannot consume the same staged file twice.")
    if set(sources) & set(destinations):
        raise ValueError("Transaction source and output paths must not overlap.")
    invalid_sources = [
        source for source, _ in staged_files
        if source.is_symlink() or not source.is_file()
    ]
    if invalid_sources:
        raise ValueError(f"Transaction source is not a regular file: {invalid_sources[0]}")

    existing = [path for _, path in staged_files if _path_exists(path)]
    if existing and not force:
        raise ValueError(f"Output already exists: {existing[0]}")
    invalid = [path for path in existing if path.is_symlink() or not path.is_file()]
    if invalid:
        raise ValueError(f"Existing output is not a regular file: {invalid[0]}")

    backups = {}
    published = []
    try:
        for destination in existing:
            descriptor, backup_name = tempfile.mkstemp(
                dir=destination.parent, prefix=f".{destination.name}.backup."
            )
            os.close(descriptor)
            backup = Path(backup_name)
            backup.unlink()
            backups[destination] = backup
            os.replace(destination, backup)
        for source, destination in staged_files:
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, destination)
            published.append(destination)
    except BaseException:
        for destination in reversed(published):
            destination.unlink(missing_ok=True)
        for destination, backup in backups.items():
            if backup.exists():
                os.replace(backup, destination)
        raise
    else:
        for backup in backups.values():
            backup.unlink(missing_ok=True)


def write_result_bundle(prefix, document, arrays, force=False, staged_files=()):
    """Atomically publish staged outputs and a hash-linked JSON+NPZ bundle."""
    prefix = Path(prefix).expanduser().absolute()
    json_path = prefix.with_suffix(".json")
    npz_path = prefix.with_suffix(".npz")
    if not force and (_path_exists(json_path) or _path_exists(npz_path)):
        raise ValueError(f"Result bundle already exists for prefix: {prefix}")
    if document.get("schema_version") != 1:
        raise ValueError("Result bundle schema_version must be 1.")
    checked_arrays = {}
    for name, value in arrays.items():
        array = np.asarray(value)
        if array.dtype == object or not np.all(np.isfinite(array)):
            raise ValueError(f"Result array {name!r} must be finite and non-object.")
        checked_arrays[name] = array

    prefix.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=prefix.parent) as temporary_directory:
        temporary = Path(temporary_directory)
        temporary_npz = temporary / npz_path.name
        temporary_json = temporary / json_path.name
        np.savez_compressed(temporary_npz, **checked_arrays)
        output_document = dict(document)
        output_document["arrays"] = {
            "file": npz_path.name,
            "sha256": sha256_file(temporary_npz),
            "keys": sorted(checked_arrays),
        }
        temporary_json.write_text(
            json.dumps(output_document, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        _publish_files(
            [*staged_files, (temporary_npz, npz_path), (temporary_json, json_path)],
            force=force,
        )
    return {"json": json_path, "npz": npz_path, "document": output_document}
