# Benzene real-time DTO check

Run from the repository root in a Python environment containing PySCF, SciPy and NumPy. The [local record](../../validation/dto-benzene.json) used Python 3.11, PySCF 2.15.0, NumPy 2.4.6 and SciPy 1.17.1. PySCF is an example-only dependency. Choose a new output directory on each run.

```sh
OMP_NUM_THREADS=4 PYTHONPATH=. python examples/dto_benzene/run_pyscf_benzene_dto.py --output build/benzene
# With ExciView installed, reanalyze the initial, ring-plane and final frames
exciview-dto run --source build/benzene/proton.npz --frames 0 20 40 --output-prefix build/benzene/selected
```

The calculation uses a regular planar hexagon with C–C and C–H distances of 1.397 and 1.084 Å. It starts from a converged density-fitted RKS PBE/6-31G* ground state (grid level 0). A unitary half-step predicts the midpoint density. A full exponential with the midpoint Hamiltonian advances the original state. The orthonormal ground-state MO basis stays fixed throughout.

- **Optical kick.** Apply exp(−i E₀ x) in the ring plane for E₀ = 10⁻³ and 10⁻⁷ a.u., then take four 0.1 a.u. steps. At the kick the squared singular values of the occupied-to-virtual block give an independent reference. The relative 2-norm weight error must be below 10⁻¹². At 10⁻⁷ the overlap subtraction error must exceed 10⁻⁴ to demonstrate cancellation.
- **Bare proton.** Add the attractive one-electron potential from `int1e_rinv` at (2, 0, t − 4) bohr, starting from the unperturbed ground state at t = 0. Take 40 steps of 0.2 a.u. at speed 1 a.u. The final two leading weights must exceed 0.01. Reflection through the molecular plane partitions the hole population into odd π and even σ components, each required to exceed 0.01 electrons.
- **Invariants.** Check occupied orthonormality below 10⁻¹² and hole–electron overlap below 10⁻¹³ in MO and AO coordinates. The active electron Gram matrix in the AO metric must agree with the identity to 10⁻¹³ (`ao_electron_ortho`). Compare the spin-doubled virtual population and the DTO count, then rotate occupied columns with seeded complex unitaries. Absolute count and weight changes must stay below 10⁻¹².

The script writes `proton.npz`, runs the [DTO CLI](../../docs/dto.md) and compares the archived weights with the direct calculation. It writes and rereads the final leading pair densities in `hole.cube` and `electron.cube` on a 101 × 101 × 81 grid with 6 bohr margins. Integrals must be within 0.02 of unity. Compare `metrics.json` numerically across systems. Binary hashes and wall time are run-specific. The recorded Mac build lacks OpenMP and reported one PySCF thread despite the four-thread request.

These short demonstrations exercise the optical and electronic-stopping scenarios of Zhou and Kanai. They test DTO analysis in a finite GTO basis suitable for low- and mid-energy excitations. The coarse grid, finite starting distance and time steps have no convergence study. Quantitative high-velocity continuum stopping requires a plane-wave calculation. See the [DTO tutorial](../../docs/tutorials/dto.md) for plane-wave QBACH log and cube import.
