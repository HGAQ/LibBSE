# Periodic FHI-aims & LibBSE workflow

End-to-end periodic analysis for native **FHI-aims ELSI (TDA)** and **HGAQ/LibBSE (TDA and Full-BSE)** on a spin-unpolarized, full unshifted $\Gamma$-centered k-mesh. For ABACUS orbitals or native ABACUS LR, see [abacus.md](abacus.md). For equations and units, see [theory.md](theory.md).

## 1. Prepare one complete run directory

Keep inputs and outputs from the same run together: `control.in`, `geometry.in`, normally completed `aims.out`, `bse_eigenvector.csc` (`output bse_eigenvectors`), and `BSE_transition_dipole.dat` (for spectra). Match active-space keywords (`k_grid`, `collect_eigenvectors .true.`, `neutral_excitation bse`, `bse_s_t`, `state_lower_limit`, `state_upper_limit`) to your FHI-aims revision.

Verify metadata, k-mesh, and eigenvector dimensions before downstream steps:

```sh
exciview inspect RUN_DIRECTORY [--bse-mode full]
```

## 2. Export a spectrum

Native FHI-aims ELSI TDA runs with `BSE_transition_dipole.dat`:

```sh
exciview spectrum RUN_DIRECTORY spectrum.csv \
  --broadening lorentzian --width 0.20 --energy-min 0 --energy-max 10 --step 0.01 --axis x
```

Writes a self-describing CSV with broadening settings, cell volume, and dipole SHA-256 (`--force` to overwrite).

## 3. Export an exciton result

```sh
exciview report RUN_DIRECTORY 0 out/state-0 --retained-mass 0.99
# Bundled LibBSE Full-BSE example:
exciview report examples/conditional_density/input 0 out/lif-full --bse-mode full --retained-mass 1
```

Writes `.json` and `.npz` with amplitudes, k/band marginals, dominant transitions, energies, and input hashes. Native FHI-aims includes raw dipoles and $|S|^2$ (oscillator strength is unavailable; see [data-contract.md](data-contract.md)). Pass `--spin`, `--v-start`, or `--c-start` for LibBSE directories as needed. Reports keep producer k-order, flag near-degenerate companions ($\Delta E \le 10^{-4}\text{ eV}$), and use [unrelaxed D2 weights](data-contract.md#libbse-full-bse-averages) for Full-BSE.

## 4. Generate and analyze Mulliken requests

```sh
exciview mulliken prepare --source RUN --state 0 --retained-mass 0.99
# Run FHI-aims with mulliken_snippet.in, then:
exciview mulliken run --source RUN --state 0 --files 'RUN/bandmlk*.out' --output-prefix out/mlk
```

Files match by periodic fractional k-coordinates (one per requested k-point) and write `.dat`, `.json`, and `.npz`. See the [MgO Mulliken example](../examples/mulliken/README.md).

## 5. Generate average-density requests

```sh
exciview average prepare --source RUN --state 0 --retained-mass 0.99
```

Writes `cube_snippet.in` (1-based FHI-aims `cube kpoint` indices). Append it to a matching `control.in` with one identical grid block per request (`cube origin` is the **grid center** in Å, `cube edge` is in Å, `cube_content_unit bohr` writes $\mathrm{bohr}^{-3}$). Regenerate the snippet if the BSE state changes. See the [average-density tutorial](tutorials/average-density.md) for `control.in` syntax and VESTA steps.

## 6. Build average electron and hole densities

```sh
exciview average run --source RUN --state 0 --orbitals CUBES --cube-unit bohr^-3 --output-prefix out/avg
```

FHI-aims **requires** explicit `--cube-unit` (`bohr^-3` or `angstrom^-3`). ExciView checks finite, nonnegative, nonzero cubes on one identical grid and writes `out/avg_hole_state_0.cube`, `out/avg_elec_state_0.cube`, `out/avg.json`, and `out/avg.npz` (divided by retained mass; `incoherent_marginal=true`).

## 7. Compute a conditional density

Prepare FHI-aims complex Bloch orbital cube requests:

```sh
exciview conditional prepare --geometry geometry.in --kmesh 2 2 1 \
  --nv 1 --nc 1 --v-start 6 --c-start 7 --grid 24 24 24
```

Insert `cube_cond_snippet.in` before `species` in a matching `control.in`. `--origin` sets the first voxel in Å; ExciView converts it to FHI-aims's grid-center convention ([data-contract.md](data-contract.md#coherent-conditional-probability)) and adds `force_complex_eigenvectors .true.` for $\le 2$ points/axis (default verification cubes assume 1-based z-fastest k-points). For LibBSE from FHI-aims, export with `output librpa version:1` and solve with `wavefunction_gauge native` and `bse_use_fine_kgrid 0`.

Validate cubes, then compute the coherent conditional density:

```sh
exciview conditional validate RUN_DIRECTORY --orbitals ORBITAL_DIRECTORY --json
exciview conditional run --source RUN_DIRECTORY --orbitals ORBITAL_DIRECTORY \
  --states 0 1 2 --fix hole --atom 2 --offset 0.25 0 0 \
  --output-prefix out/conditional --write-cube --crop-cells 1 1 1
```

- `--states` sums $|\Psi_S|^2$ across a degenerate subspace before normalizing; `--fix electron` samples the hole density; `--position X Y Z` sets an Å coordinate.
- `--bse-mode full` evaluates Full-BSE conditional intensity; `--cube-unit bohr^-3/2` matches `cube_content_unit bohr` (default `angstrom^-3/2`); `--source-root DIR` relocates hashed NPZ paths.
- `--write-cube` defaults to `bohr^-3`; `--crop-cells` crops the cube (requires `--write-cube` or `--crop-only`, and crop counts cannot exceed the k-mesh; `--crop-only` also crops single-state NPZ output while preserving full-BvK normalization).

## 8. Record a reproducible golden artifact

Keep large binary runs in controlled storage and pin commits, byte sizes, SHA-256 digests, and norm tolerances in a schema-v1 manifest ([data-contract.md](data-contract.md)):

```sh
exciview validate RUN_DIRECTORY validation/MANIFEST.json --json
```

## Common failures

| Symptom | Fix |
| --- | --- |
| `Incomplete FHI-aims output` | Use a normally completed `aims.out`; do not mix partial outputs. |
| k-point order/mesh error | Use a full, unshifted $\Gamma$-centered mesh; match average cubes to the run's k-list. |
| ELSI dimension/norm error | Verify `bse_eigenvector.csc` matches the active space and exporter. |
| `Missing cube` / `Ambiguous cube mapping` | Export every requested `(band, k)` cube and keep one run per folder. |
| `identically zero` / `grid/atoms differ` | Re-export all cubes with one identical grid block and structure. |
| Snippet / state / cutoff mismatch | Regenerate `mulliken_snippet.in` or `cube_snippet.in` for the current state. |
| `Fixed position has negligible orbital weight` | Move `--position` or add `--offset` away from the nodal plane (e.g., off an F nucleus). |
