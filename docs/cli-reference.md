# CLI Reference

ExciView installs **7 command-line entry points** (defined in [`pyproject.toml`](../pyproject.toml)). All state, k-point, and NTO pair indices are **zero-based** unless explicitly noted as one-based (atom indices and `--v-start`/`--c-start` band indices).

## Command overview

| Command | Purpose | Backends | Outputs |
| --- | --- | --- | --- |
| [`exciview`](#1-exciview) | Interactive menu-driven analysis | FHI-aims, LibBSE, ABACUS LR | Snippets, `.dat`, `.json`/`.npz`, `.cube` |
| [`exciview-conditional`](#2-exciview-conditional) | Prepare, validate, and compute coherent conditional densities | FHI-aims, LibBSE (TDA & Full-BSE), ABACUS | `.json`, `.npz`, optional `.cube` |
| [`exciview-nto`](#3-exciview-nto) | Per-k natural transition orbitals & coherent marginals | FHI-aims, LibBSE, ABACUS LR (TDA) | `.json`, `.npz`, optional `.cube` |
| [`exciview-report`](#4-exciview-report) | Single-state reciprocal-space weights & transitions | FHI-aims (TDA), LibBSE (TDA & Full-BSE) | `.json`, `.npz` |
| [`exciview-spectrum`](#5-exciview-spectrum) | Broadened optical absorption spectrum $\varepsilon_2(\omega)$ | FHI-aims ELSI (TDA) | `.csv` |
| [`exciview-import-libbse`](#6-exciview-import-libbse) | Gather LibBSE MPI rank shards into one NPZ archive | HGAQ/LibBSE (TDA & Full-BSE) | `.npz` |
| [`exciview-validate`](#7-exciview-validate) | Verify a run directory against a manifest | FHI-aims golden / fixture runs | Text summary or JSON |

---

## 1. `exciview`

Interactive entry point for single-state analysis.

```sh
exciview [run_directory] \
  [--orbital-format {aims,abacus,abacus-nao}] \
  [--producer {auto,fhiaims,libbse,abacus-lr}] \
  [--lr-layout FILE] [--lr-step N] [--ks-dir DIR] [--kmesh NX NY NZ] \
  [--spin {singlet,triplet}] [--bse-mode {tda,full}] [--version]
```

**Interactive menu options:**
- `1` — `[Mulliken] Generate Inputs` (FHI-aims or LibBSE)
- `2` — `[Mulliken] Analyze Output` (FHI-aims, LibBSE, or ABACUS TDA)
- `3` — `[Volumetric] Generate Inputs (Avg)` (FHI-aims or LibBSE)
- `4` — `[Volumetric] Sum Cubes (Avg)` / `Average NAO densities` (ABACUS requires TDA)
- `5` — `[Reciprocal] Band/BZ Analysis` (FHI-aims, LibBSE, or ABACUS LR TDA)
- `6` — `[Conditional] Generate Orbital Cube Inputs` (FHI-aims/LibBSE)
- `7` — `[Conditional] Calculate Conditional Density` (FHI-aims/LibBSE TDA & Full-BSE)
- `0` — Exit

*Note:* `--lr-layout`, `--lr-step`, `--ks-dir`, and `--kmesh` apply to ABACUS LR sources only.
LibBSE also accepts `--spin` and `--bse-mode`. Menus 1–5 support LibBSE
Full-BSE with [unrelaxed attachment and detachment weights](data-contract.md#libbse-full-bse-averages)
for reciprocal statistics and FHI-aims projections and cubes.

---

## 2. `exciview-conditional`

Subcommand-based CLI for coherent fixed-hole or fixed-electron conditional densities.

### `exciview-conditional prepare`

Generate FHI-aims orbital cube request snippets (`cube_cond_snippet.in`).

```sh
exciview-conditional prepare \
  --geometry GEOMETRY_IN --kmesh NX NY NZ \
  --nv NV --nc NC --v-start V_START --c-start C_START \
  [--grid GX GY GZ] [--origin X Y Z] [--output FILE] \
  [--charge Q] [--no-validation-cubes]
```

- Defaults: `--grid 24 24 24`, `--output cube_cond_snippet.in`, `--charge 0`.

### `exciview-conditional validate`

Verify orbital density closure and translated Bloch phases for a producer run.

```sh
exciview-conditional validate RUN_OR_ORBITAL_DIR \
  [--orbitals DIR] [--producer {auto,libbse,fhiaims}] \
  [--cube-unit {angstrom^-3/2,bohr^-3/2}] [--no-check-orbital-norm] \
  [--json [PATH]] [--force]
```

- Default `--cube-unit`: `angstrom^-3/2`.

### `exciview-conditional run`

Compute a conditional density for one exciton state or a degenerate subspace.

```sh
exciview-conditional run \
  --source SOURCE --orbitals ORBITALS \
  (--state S | --states S0 S1 ...) \
  (--position X Y Z | --atom INDEX [--offset DX DY DZ]) \
  [--fix {hole,electron}] \
  [--producer {auto,fhiaims,libbse,abacus-lr}] \
  [--orbital-format {aims,abacus,abacus-nao}] \
  [--spin {singlet,triplet,rpa,ipa}] [--bse-mode {tda,full}] \
  [--v-start V] [--c-start C] [--geometry FILE] \
  [--cube-unit {angstrom^-3/2,bohr^-3/2}] [--no-check-orbital-norm] \
  [--allow-unverified-gauge] [--degeneracy-tol EV] \
  [--output-prefix PREFIX] [--write-cube [PATH]] \
  [--cube-output-unit {bohr^-3,angstrom^-3}] \
  [--crop-cells CX CY CZ] [--crop-only] \
  [--save-wavefunction] [--legacy-npz-only] \
  [--source-root DIR] [--min-node-ratio R] [--force]
```

**ABACUS-specific flags (also shared by `exciview-nto run`):**
- Producer options: `--lr-layout FILE`, `--lr-step N`, `--ks-dir DIR`, `--kmesh NX NY NZ`.
- Orbital options: `--stru-out FILE`, `--binding-manifest FILE`, `--stru FILE`, `--grid NX NY NZ`, `--band-out FILE`, `--orb SPECIES FILE` (repeatable), `--nao-source {ks,dat,txt,gamma-dat,gamma-txt}`, `--overlaps FILE`.

**Key defaults:** `--fix hole`, `--producer auto`, `--orbital-format aims`, `--cube-unit` defaults to `angstrom^-3/2` for aims and `bohr^-3/2` for ABACUS cubes, `--output-prefix conditional_density`, `--cube-output-unit bohr^-3`, `--min-node-ratio 1e-8`.

---

## 3. `exciview-nto`

### `exciview-nto run`

Compute per-k natural transition orbitals (scalar TDA states) and optionally write coherent marginal and unweighted pair `.cube` densities.

```sh
exciview-nto run \
  --source SOURCE --state S --output-prefix PREFIX \
  [--producer {auto,fhiaims,libbse,abacus-lr}] \
  [--spin {singlet,triplet,rpa,ipa}] [--bse-mode {tda,full}] \
  [--v-start V] [--c-start C] [--source-root DIR] \
  [--orbitals DIR] [--orbital-format {aims,abacus,abacus-nao}] \
  [--cube-unit {angstrom^-3/2,bohr^-3/2}] \
  [--cube-output-unit {angstrom^-3,bohr^-3}] \
  [--pair K I] ... [--force]
```

- `--pair K I` is zero-based and repeatable; requires `--orbitals`.
- Accepts the same ABACUS producer and orbital flags listed under `exciview-conditional run`.
- Default `--cube-output-unit`: `bohr^-3`. See [nto.md](nto.md) for output schema and tie-group conventions.

---

## 4. `exciview-report`

Export a single-state reciprocal-space JSON + NPZ result bundle.

```sh
exciview-report RUN_DIRECTORY STATE_INDEX OUTPUT_PREFIX \
  --retained-mass FRACTION \
  [--spin {singlet,triplet}] [--bse-mode {tda,full}] [--v-start V] [--c-start C] [--force]
```

- `RUN_DIRECTORY`: native FHI-aims TDA directory, LibBSE directory, or LibBSE NPZ archive.
- `--bse-mode` defaults to `tda` for directories and the stored mode for archives. Use `full` for LibBSE Full-BSE.
- `--retained-mass`: required float in `(0, 1]`.
- `--spin`, `--v-start`, and `--c-start` apply to LibBSE inputs only.

---

## 5. `exciview-spectrum`

Compute a broadened $\varepsilon_2(\omega)$ optical absorption spectrum CSV from FHI-aims `BSE_transition_dipole.dat`.

```sh
exciview-spectrum RUN_DIRECTORY OUTPUT_CSV \
  --broadening {gaussian,lorentzian} \
  --width EV \
  --energy-min EV --energy-max EV [--step EV] \
  --axis {x,y,z,average} [--force]
```

- Required flags: `--broadening`, `--width`, `--energy-min`, `--energy-max`, `--axis`.
- Default `--step`: `0.01` eV.

---

## 6. `exciview-import-libbse`

Gather LibBSE rank-local MPI excitation shards into a single self-contained NPZ archive.

```sh
exciview-import-libbse RUN_DIR \
  --v-start V_START --c-start C_START \
  [--spin {singlet,triplet,rpa,ipa}] [--bse-mode {tda,full}] \
  [-o OUTPUT | --output OUTPUT] \
  [--mulliken-dir DIR] [--states S0 S1 ...]
```

- `--v-start` and `--c-start` are required one-based band starts.
- Defaults: `--spin singlet`, `--bse-mode tda`, `-o/--output excitons.npz`.
- `--states` exports a subset of original zero-based state indices (preserving original IDs inside the NPZ).

---

## 7. `exciview-validate`

Validate a run directory against a schema-versioned manifest (e.g., under `validation/` or `examples/*/input/manifest.json`).

```sh
exciview-validate RUN_DIRECTORY MANIFEST [--json]
```

- Returns exit code `0` (`PASS`) on full verification and `1` (`FAIL`) on any mismatch.
