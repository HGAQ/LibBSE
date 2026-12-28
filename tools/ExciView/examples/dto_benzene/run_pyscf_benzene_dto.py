"""Small fixed-basis RT-PBE checks. Run from the repository root."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pyscf
from pyscf import dft, gto, lib
from pyscf.tools import cubegen
from scipy.linalg import expm

from exciview.analysis.dto import analyze
from exciview.dto_cli import main
from exciview.results import sha256_file


def require(condition, label):
    if not condition:
        raise ValueError(f"Verification failed for {label}")


def evolve(h, c, dt):
    energy, u = np.linalg.eigh(h)
    return u @ (np.exp(-1j * dt * energy)[:, None] * (u.conj().T @ c))


def benzene():
    atoms = [
        (symbol, (r * np.cos(phi), r * np.sin(phi), 0.0))
        for phi in np.arange(6) * np.pi / 3
        for symbol, r in [("C", 1.397), ("H", 2.481)]
    ]
    mol = gto.M(atom=atoms, basis="6-31g*", unit="Angstrom", verbose=0, max_memory=1800)
    mf = dft.RKS(mol, xc="pbe").density_fit()
    mf.grids.level = 0
    mf.conv_tol = 1e-10
    mf.kernel()
    require(mf.converged, "ground state")
    return mf


def propagate(mf, c, steps, dt, proton=False):
    mol = mf.mol
    mo = mf.mo_coeff
    core = mf.get_hcore()

    def h(t, state):
        ao = mo @ state
        dm = 2 * (ao @ ao.conj().T).real
        h = core + mf.get_veff(mol, dm)
        if proton:
            with mol.with_rinv_origin((2.0, 0.0, t - 4.0)):
                h -= mol.intor("int1e_rinv")
        return mo.T @ h @ mo

    frames = [c]
    for i in range(steps):
        t = i * dt
        half = evolve(h(t, c), c, dt / 2)
        c = evolve(h(t + dt / 2, half), c, dt)
        frames.append(c)
    return np.array(frames)[:, None]


def check(mf, ref, frames):
    result = analyze(ref, frames)
    n = ref.shape[1]
    # Independent trace in the ground-state virtual block.
    trace = 2 * (abs(frames[:, 0, n:]) ** 2).sum(axis=(1, 2))
    q, _ = np.linalg.qr(
        np.random.default_rng(42).normal(size=(n, n))
        + 1j * np.random.default_rng(43).normal(size=(n, n))
    )
    rotated = analyze(ref @ q.conj(), frames @ q)
    # Independently re-evaluate the overlaps after mapping back to the AO basis.
    mo = mf.mo_coeff
    metric = mf.get_ovlp()
    holes = mo @ result["hole"]
    electrons = mo @ result["electron"]
    ao_td = mo @ frames
    ao_he = holes.conj().swapaxes(-1, -2) @ (metric @ electrons)
    ao_gram = ao_td.conj().swapaxes(-1, -2) @ (metric @ ao_td)
    ao_ee = electrons.conj().swapaxes(-1, -2) @ (metric @ electrons)
    target = np.eye(n) * result["active_mask"][..., None, :]
    data = dict(
        ao_electron_ortho=float(abs(ao_ee - target).max()),
        ao_he_overlap=float(abs(ao_he).max()),
        ao_ortho_err=float(abs(ao_gram - np.eye(n)).max()),
        excited_electrons=result["excited_electrons"].tolist(),
        ortho_err=float(result["max_td_ortho_err"].max()),
        he_overlap=float(result["max_he_overlap"].max()),
        sum_err=float(abs(trace - result["excited_electrons"]).max()),
        gauge_err=float(abs(rotated["weights"] - result["weights"]).max()),
    )
    require(data["ao_electron_ortho"] <= 1e-13, "active electron AO orthonormality")
    require(data["ao_ortho_err"] < 1e-12 and data["ao_he_overlap"] < 1e-13, "AO orthogonality")
    require(data["ortho_err"] < 1e-12 and data["he_overlap"] < 1e-13, "orthogonality")
    require(max(data["sum_err"], data["gauge_err"]) < 1e-12, "trace and gauge")
    return result, data


def cubes(mf, result, directory):
    # Integrate complex ket densities on the same grid published to disk.
    grid = cubegen.Cube(mf.mol, nx=101, ny=101, nz=81, margin=6)
    coords = grid.get_coords()
    dv = abs(np.linalg.det(grid.box)) / np.prod(np.array([grid.nx, grid.ny, grid.nz]) - 1)
    names = ["hole", "electron"]
    coeff = mf.mo_coeff @ np.column_stack([result[key][-1, 0, :, 0] for key in names])
    rho = np.empty((len(coords), 2))
    for i, j in lib.prange(0, len(coords), 8000):
        rho[i:j] = abs(mf.mol.eval_gto("GTOval_sph", coords[i:j]) @ coeff) ** 2
    integrals = {}
    for i, key in enumerate(names):
        path = directory / f"{key}.cube"
        grid.write(rho[:, i].reshape(grid.nx, grid.ny, grid.nz), str(path), comment=key + " density")
        with path.open() as stream:
            for _ in range(6 + mf.mol.natm):
                next(stream)
            values = np.fromstring(stream.read(), sep=" ")
        require(len(values) == len(coords), "cube size")
        integrals[key] = float(values.sum() * dv)
        require(abs(integrals[key] - 1) < 0.02, key + " cube")
    return integrals


def run(directory):
    start = time.perf_counter()
    mf = benzene()
    mo = mf.mo_coeff
    n = mf.mol.nelectron // 2
    ref = np.eye(len(mo), n)
    x = mo.T @ mf.mol.intor("int1e_r", comp=3)[0] @ mo
    report = dict(
        pyscf=pyscf.__version__,
        numpy=np.__version__,
        omp_num_threads=os.getenv("OMP_NUM_THREADS"),
        pyscf_threads=lib.num_threads(),
        ground_energy_ha=mf.e_tot,
        python_sha256=sha256_file(sys.executable),
        dto_sha256=sha256_file(Path(__file__).resolve().parents[2] / "exciview/analysis/dto.py"),
        script_sha256=sha256_file(__file__),
    )
    print("SCF", mf.e_tot, flush=True)
    for kick in (1e-3, 1e-7):
        c = expm(-1j * kick * x) @ ref
        frames = propagate(mf, c, 4, 0.1)
        result, data = check(mf, ref, frames)
        exact = np.linalg.svd(c[n:], compute_uv=False) ** 2
        naive = analyze(M=c[:n])["weights"][0, 0]
        denominator = np.linalg.norm(exact)
        data.update(
            residual_relative_error=float(
                np.linalg.norm(result["weights"][0, 0] - exact) / denominator
            ),
            overlap_relative_error=float(np.linalg.norm(naive - exact) / denominator),
        )
        require(data["residual_relative_error"] < 1e-12, "kick spectrum")
        if kick == 1e-7:
            require(data["overlap_relative_error"] > 1e-4, "cancellation")
        report[str(kick)] = data
        print(kick, data, flush=True)
    frames = propagate(mf, ref, 40, 0.2, True)
    result, data = check(mf, ref, frames)
    report["proton"] = data
    print("proton", data, flush=True)
    # Reflection in the ring plane distinguishes odd pi from even sigma holes.
    odd = np.array([s.split()[-1].endswith(("pz", "dxz", "dyz")) for s in mf.mol.ao_labels()])
    holes = mo @ result["hole"][-1, 0]
    pi = (holes[odd].conj() * (mf.get_ovlp() @ holes)[odd]).sum(axis=0).real
    w = result["weights"][-1, 0]
    data.update(pi_electrons=float(2 * pi @ w), sigma_electrons=float(2 * (1 - pi) @ w))
    require(
        min(data["pi_electrons"], data["sigma_electrons"]) > 0.01 and w[1] > 0.01, "multiple channels"
    )
    source = directory / "proton.npz"
    np.savez_compressed(source, schema_version=1, C_ref=ref, C_t=frames, times=np.arange(41) * 0.2)
    main(["run", "--source", str(source), "--output-prefix", str(directory / "dto")])
    with np.load(directory / "dto.npz") as archive:
        np.testing.assert_allclose(archive["weights"], result["weights"], rtol=1e-12, atol=1e-15)
    report.update(
        source_sha256=sha256_file(source),
        cube_integrals=cubes(mf, result, directory),
        wall_seconds=time.perf_counter() - start,
    )
    (directory / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["cube_integrals"], report["wall_seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    run(args.output)
