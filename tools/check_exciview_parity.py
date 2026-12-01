#!/usr/bin/env python3
"""Verify the vendored ExciView tree against its pinned manifest."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "tools" / "ExciView"
MANIFEST = VENDOR / ".exciview-upstream.json"
EXAMPLE = ROOT / "examples" / "09_libbse_exciview_analysis"
REPOSITORY = "https://github.com/ruiyiQM/ExciView"
MAX_FILE_BYTES = 512_000
MAX_TREE_BYTES = 2_621_440
MAX_EXAMPLE_BYTES = 50 * 1024


def ignored(name):
    return name in {".git", "__pycache__", "build", "dist"} or name.endswith((".pyc", ".egg-info"))


def file_paths(root):
    for directory, subdirs, names in os.walk(root):
        subdirs[:] = [name for name in subdirs if not ignored(name)]
        for name in subdirs:
            path = Path(directory) / name
            if path.is_symlink():
                raise ValueError(f"Expected a regular directory: {path}")
        for name in names:
            if not ignored(name):
                yield (Path(directory) / name).relative_to(root)


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def read_tree(root, paths):
    if not root.is_dir():
        raise ValueError(f"Missing directory: {root}")
    hashes, sizes = {}, {}
    for relative in paths:
        if relative == Path(MANIFEST.name) or any(map(ignored, relative.parts)):
            continue
        path = root / relative
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Expected a regular file: {path}")
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            raise ValueError(f"{path} exceeds {MAX_FILE_BYTES} bytes ({size} bytes)")
        sizes[relative.as_posix()] = size
        hashes[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes, sizes


def compare_canonical(vendored, canonical):
    if (canonical / ".git").exists():
        records = git(canonical, "ls-files", "-z").split(b"\0")
        paths = (Path(os.fsdecode(name)) for name in records if name)
    else:
        paths = file_paths(canonical)
    upstream, _ = read_tree(canonical, paths)
    missing = sorted(upstream.keys() - vendored.keys())
    extra = sorted(vendored.keys() - upstream.keys())
    changed = sorted(name for name in upstream.keys() & vendored.keys()
                     if upstream[name] != vendored[name])
    if missing or extra or changed:
        raise ValueError(f"Canonical diff: missing={missing}, extra={extra}, changed={changed}")
    print(f"Canonical comparison: zero diff across {len(upstream)} files")


def package_version():
    pyproject = (VENDOR / "pyproject.toml").read_text(encoding="utf-8")
    try:
        import tomllib
    except ImportError:  # Python 3.9 and 3.10
        project = re.search(r"^[ \t]*\[project\][^\n]*\n(.*?)(?=^[ \t]*\[|\Z)",
                            pyproject, re.M | re.S)
        pattern = r"""^[ \t]*version[ \t]*=[ \t]*["']([^"']+)["']"""
        version = re.search(pattern, project[1], re.M) if project else None
        if not version:
            raise ValueError("Missing [project] version in pyproject.toml")
        pyproject_version = version[1]
    else:
        pyproject_version = tomllib.loads(pyproject)["project"]["version"]
    init = (VENDOR / "exciview" / "__init__.py").read_text(encoding="utf-8")
    package = re.search(r"""^__version__\s*=\s*["']([^"']+)["']""", init, re.M)
    if not package or package[1] != pyproject_version:
        raise ValueError("pyproject.toml and exciview.__version__ disagree")
    return pyproject_version


def check(canonical, write_manifest):
    hashes, sizes = read_tree(VENDOR, file_paths(VENDOR))
    records = "".join(f"{name}:{hashes[name]}\n" for name in sorted(hashes))
    tree_hash = hashlib.sha256(records.encode("utf-8")).hexdigest()
    version = package_version()
    license_text = (VENDOR / "LICENSE").read_text(encoding="utf-8")
    if not all(clause in license_text for clause in (
        "BSD 3-Clause License", "Redistributions of source code",
        "Redistributions in binary form", "Neither the name of the copyright holder",
    )):
        raise ValueError("Missing BSD 3-Clause license clauses")
    if canonical is not None:
        compare_canonical(hashes, canonical)
    expected = {
        "repository": REPOSITORY,
        "version": version,
        "tag": f"v{version}",
        "file_count": len(hashes),
        "tree_manifest_sha256": tree_hash,
        "max_file_bytes": MAX_FILE_BYTES,
        "max_tree_bytes": MAX_TREE_BYTES,
    }
    if write_manifest:
        git(canonical, "diff", "--quiet", "HEAD", "--")
        commit = git(canonical, "rev-parse", "HEAD").decode().strip()
        manifest = {**expected, "commit_sha": commit}
        manifest_text = json.dumps(manifest, indent=2) + "\n"
    else:
        if MANIFEST.is_symlink():
            raise ValueError("Expected a regular ExciView manifest")
        manifest_text = MANIFEST.read_text(encoding="utf-8")
        manifest = json.loads(manifest_text)
        for key, value in expected.items():
            if manifest[key] != value:
                raise ValueError(f"Manifest {key}: expected {value}, found {manifest[key]}")
        if not re.fullmatch(r"[a-f0-9]{40}", manifest["commit_sha"]):
            raise ValueError("Manifest commit_sha must be a full Git SHA")
    tree_bytes = sum(sizes.values()) + len(manifest_text.encode("utf-8"))
    largest = max(max(sizes.values()), len(manifest_text.encode("utf-8")))
    if tree_bytes > MAX_TREE_BYTES:
        raise ValueError(f"ExciView tree exceeds {MAX_TREE_BYTES} bytes ({tree_bytes} bytes)")
    if EXAMPLE.exists():
        _, example_sizes = read_tree(EXAMPLE, file_paths(EXAMPLE))
        example_bytes = sum(example_sizes.values())
        if example_bytes > MAX_EXAMPLE_BYTES:
            raise ValueError(f"Example exceeds {MAX_EXAMPLE_BYTES} bytes ({example_bytes} bytes)")
        print(f"LibBSE example: {example_bytes} bytes")
    if write_manifest:
        MANIFEST.write_text(manifest_text, encoding="utf-8")
    print(f"ExciView {version}: {len(hashes)} canonical files, {sum(sizes.values())} canonical bytes, "
          f"{tree_bytes} bytes with manifest, largest file {largest} bytes")
    print(f"Tree SHA-256: {tree_hash}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--against", type=Path, help="Compare with a canonical checkout or source tree")
    parser.add_argument("--write-manifest", action="store_true",
                        help="Pin the matching canonical Git checkout from --against")
    args = parser.parse_args()
    if args.write_manifest and (args.against is None or not (args.against / ".git").exists()):
        parser.error("--write-manifest requires --against pointing to a canonical Git checkout")
    try:
        check(args.against, args.write_manifest)
    except (KeyError, OSError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"ExciView parity check failed: {error}\n")


if __name__ == "__main__":
    main()
