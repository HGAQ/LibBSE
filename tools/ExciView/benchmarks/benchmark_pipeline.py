"""Reproducible synthetic I/O benchmark for ExciView's release checks."""

import argparse
import json
import platform
import random
import struct
import sys
import tempfile
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io.cube import write_cube

from exciview import __version__
from exciview.analysis.volumetric import generate_cube_inputs, sum_average_density
from exciview.data import Exciton
from exciview.io.elsi import read_elsi_state, read_elsi_state_norms


def write_sparse_elsi(path, states, nonzeros):
    count = states * nonzeros
    header = [170915, -910910, 0, states, states, count] + [0] * 10
    pointers = 1 + np.arange(states, dtype="<i8") * nonzeros
    rows = np.tile(np.arange(1, nonzeros + 1, dtype="<i4"), states)
    values = np.full(count, 1.0 / np.sqrt(nonzeros), dtype="<f8")
    with path.open("wb") as file:
        file.write(struct.pack("<16q", *header))
        file.write(pointers.tobytes())
        file.write(rows.tobytes())
        file.write(values.tobytes())


def run_benchmark(states, nonzeros, reads, kpoints, cube_size):
    if not (states >= nonzeros > 0 and reads > 0 and kpoints > 0 and cube_size > 0):
        raise ValueError("Benchmark dimensions must be positive and states >= nonzeros.")
    with tempfile.TemporaryDirectory() as directory_name:
        directory = Path(directory_name)
        elsi = directory / "large.csc"
        write_sparse_elsi(elsi, states, nonzeros)

        indices = random.Random(0).sample(range(states), min(reads, states))
        start = time.perf_counter()
        for index in indices:
            read_elsi_state(elsi, index)
        random_read_seconds = time.perf_counter() - start

        start = time.perf_counter()
        norms = read_elsi_state_norms(elsi)
        norm_scan_seconds = time.perf_counter() - start
        if not np.allclose(norms, 1.0, rtol=0, atol=1e-12):
            raise RuntimeError("Synthetic ELSI norm check failed.")

        exciton = Exciton(0, kpoints, 1, 1, (kpoints, 1, 1))
        exciton.v_start = 1
        exciton.c_start = 2
        exciton.weights = np.full((kpoints, 1, 1), 1.0 / kpoints)
        snippet = directory / "cube_snippet.in"
        with redirect_stdout(sys.stderr):
            generate_cube_inputs(exciton, retained_mass=1.0, filename=snippet)
        atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=np.eye(3) * 5, pbc=True)
        for kpoint in range(1, kpoints + 1):
            for sequence, band in enumerate((1, 2), start=1):
                path = directory / (
                    f"cube_{sequence:03d}_eigenstate_density_{band:05d}_"
                    f"spin_1_k_point_{kpoint:04d}.cube"
                )
                data = np.full((cube_size,) * 3, band + kpoint / 1000)
                with path.open("w") as file:
                    write_cube(file, atoms, data=data, comment="benchmark density")
        pattern = str(
            directory / "cube_*_eigenstate_density_{:05d}_spin_1_k_point_{:04d}.cube"
        )
        start = time.perf_counter()
        with redirect_stdout(sys.stderr):
            sum_average_density(exciton, pattern, snippet, output_directory=directory)
        cube_sum_seconds = time.perf_counter() - start

        return {
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "exciview_version": __version__,
            "environment": {
                "python_version": sys.version.split()[0],
                "platform": platform.platform(),
                "numpy_version": np.__version__,
                "scipy_version": version("scipy"),
                "ase_version": version("ase"),
            },
            "parameters": {
                "states": states,
                "nonzeros_per_state": nonzeros,
                "random_reads": len(indices),
                "cube_count": 2 * kpoints,
                "cube_shape": [cube_size] * 3,
            },
            "results": {
                "elsi_file_bytes": elsi.stat().st_size,
                "random_state_read_seconds": random_read_seconds,
                "all_state_norm_scan_seconds": norm_scan_seconds,
                "cube_streaming_sum_seconds": cube_sum_seconds,
            },
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=int, default=100000)
    parser.add_argument("--nonzeros", type=int, default=16)
    parser.add_argument("--reads", type=int, default=100)
    parser.add_argument("--kpoints", type=int, default=8)
    parser.add_argument("--cube-size", type=int, default=24)
    args = parser.parse_args(argv)
    result = run_benchmark(
        args.states, args.nonzeros, args.reads, args.kpoints, args.cube_size
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
