"""Analyze real-time dynamical transition orbitals or import QBACH output."""

import argparse
import tempfile
from pathlib import Path
from zipfile import BadZipFile, is_zipfile

import numpy as np

from . import __version__
from .analysis import dto
from .io.qbach import parse_qbach_log, qbach_amplitude_cube_to_density
from .results import ensure_outputs_do_not_overlap_inputs, output_path, sha256_file, write_result_bundle


def _run(args, source, document):
    if not is_zipfile(source):
        raise ValueError("Expected a DTO input NPZ.")
    with np.load(source, allow_pickle=False) as archive:
        data = dict(archive)
        if len(data) != len(archive.files):
            raise ValueError("Duplicate NPZ keys.")
    version = np.asarray(data.pop("schema_version"))
    if version.ndim or version.dtype.kind not in "iu" or version != 1:
        raise ValueError("Expected integer scalar schema_version=1.")
    overlap = "M" in data
    key = "M" if overlap else "C_t"
    allowed = {"M"} if overlap else {"C_ref", "C_t", "S"}
    if data.keys() - allowed - {"spin_factor", "k_weights", "times", "kpoints"}:
        raise ValueError("Unknown or incompatible DTO input fields.")
    trajectory = dto._trajectory(data[key])
    nf, nk = trajectory.shape[:2]
    frames = np.asarray(args.frames) if args.frames is not None else np.arange(nf)
    if frames[0] < 0 or frames[-1] >= nf or np.any(np.diff(frames) <= 0):
        raise ValueError("Expected increasing, in-range frame indices.")
    options = dict(
        track_modes=args.track_modes,
        sin_tol=args.sin_tol,
        cos_tol=args.cos_tol,
        ortho_tol=args.ortho_tol,
    )
    document.update(precision_mode="overlap_only" if overlap else "residual_exact", **options)
    data[key] = trajectory if args.frames is None else trajectory[frames]
    arrays = dto.analyze(
        data.get("C_ref"),
        data.get("C_t"),
        M=data.get("M"),
        S=data.get("S"),
        spin_factor=data.get("spin_factor", 2.0),
        k_weights=data.get("k_weights"),
        **options,
    )
    arrays["frame_indices"] = frames
    for field, shape in (("kpoints", (nk, 3)), ("times", (nf,))):
        if field in data:
            value = dto._numeric(data[field], field, real=True)
            if value.shape != shape:
                raise ValueError(f"Invalid {field} shape.")
            arrays[field] = value[frames] if field == "times" else value
    return arrays


def _import(args, source, document, prefix, temporary, inputs, staged):
    parsed = parse_qbach_log(source)
    document.update(precision_mode="qbach_cos2", frames=parsed.pop("frames"), cubes=[])
    w = parsed["weights"]
    parsed.update(
        dto.metrics(w, args.spin_factor),
        cos_theta=np.sqrt(np.clip(parsed["cos2_theta"], 0, 1)),
        frame_indices=np.arange(len(w)),
    )
    parsed["theta"] = np.arctan2(parsed["sin_theta"], parsed["cos_theta"])
    if args.write_density_cubes and not args.cubes_dir:
        raise ValueError("--write-density-cubes requires --cubes-dir.")
    if args.cubes_dir:
        paths = sorted(Path(args.cubes_dir).expanduser().glob("*.cube"))
        if not paths:
            raise ValueError("No QBACH amplitude cubes found.")
        for path in paths:
            inputs.append(path)
            output = temporary / path.name if args.write_density_cubes else None
            _, info = qbach_amplitude_cube_to_density(path, output)
            info["file"] = str(path)
            if output:
                destination = output_path(prefix, f".{path.stem}.density.cube")
                staged.append((output, destination))
                info["output"] = dict(
                    file=destination.name, field_representation="density", sha256=sha256_file(output)
                )
            document["cubes"].append(info)
    return parsed


def _bundle(args):
    source = Path(args.source).expanduser().absolute()
    inputs = [source]
    prefix = Path(args.output_prefix).expanduser().absolute()
    document = dict(
        kind="dynamical_transition_orbitals", schema_version=1, exciview_version=__version__
    )
    # Stage on the destination filesystem. Only publication creates missing directories.
    parent = prefix.parent
    while not parent.exists():
        parent = parent.parent
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        staged = []
        if args.command == "run":
            arrays = _run(args, source, document)
        else:
            arrays = _import(args, source, document, prefix, Path(tmp), inputs, staged)
        outputs = [output_path(prefix, s) for s in (".json", ".npz")]
        ensure_outputs_do_not_overlap_inputs(outputs + [p for _, p in staged], inputs)
        document.update({key: value.tolist() for key, value in arrays.items() if value.ndim <= 2})
        hashes = {str(path): sha256_file(path) for path in inputs}
        document["source_sha256"] = hashes
        document["source_order"] = list(hashes)
        arrays["source_sha256"] = np.array(
            [list(bytes.fromhex(h)) for h in hashes.values()], dtype=np.uint8
        )
        return write_result_bundle(prefix, document, arrays, force=args.force, staged_files=staged)


def main(argv=None, *, prog="exciview-dto"):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Analyze occupied orbitals or occupied overlaps.")
    run.add_argument("--source", required=True)
    run.add_argument("--frames", nargs="+", type=int, help="Increasing zero-based frame indices")
    run.add_argument("--track-modes", action="store_true")
    run.add_argument("--sin-tol", type=float, default=1e-12)
    run.add_argument("--cos-tol", type=float, default=1e-12)
    run.add_argument("--ortho-tol", type=float, default=1e-10)
    qb = commands.add_parser("import-qbach", help="Import a QBACH log and optional modulus cubes.")
    qb.add_argument("--log", dest="source", required=True)
    qb.add_argument("--cubes-dir")
    qb.add_argument("--write-density-cubes", action="store_true")
    qb.add_argument("--spin-factor", type=float, default=2.0)
    for command in (run, qb):
        command.add_argument("--output-prefix", required=True)
        command.add_argument("--force", action="store_true")
    try:
        result = _bundle(parser.parse_args(argv))
    except (ValueError, OSError, KeyError, BadZipFile, np.linalg.LinAlgError, OverflowError) as error:
        parser.error(str(error))
    print(f"Wrote {result['json']} and {result['npz']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
