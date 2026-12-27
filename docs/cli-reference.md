# CLI Reference

ExciView provides **11 unified subcommands** (`exciview <cmd>` or `python -m exciview <cmd>`), an interactive 0–7 menu, and **8 permanent console scripts** (`exciview` plus 7 `exciview-*` aliases in `pyproject.toml`) without deprecation warnings.

**Global rules:**
- **Indices:** states, k-points, and NTO pairs are **0-based**; atoms (`--atom`) and band starts (`--v-start`, `--c-start`) are **1-based**.
- **Output prefixes:** dots in labels stay intact (`scan_0.5` → `scan_0.5.json`, `scan_0.5.npz`); only `.json`, `.npz`, `.cube`, `.dat`, and `.csv` are replaced. Existing outputs require `--force` (except `import`, which overwrites after warning on stderr).
- **Menu vs. subcommand:** `exciview run` opens the menu on a directory named `run`. Prefix directories sharing a subcommand name as `./report`.
- **Shared source flags** (`[SRC]` below, accepted by `inspect`, `mulliken`, `average`, `conditional run`, `nto run`, and the menu): `--spin {singlet,triplet,rpa,ipa}`, `--bse-mode {tda,full}`, `--v-start V`, `--c-start C` (not accepted by the interactive menu), `--producer {auto,fhiaims,libbse,abacus-lr}`, and ABACUS-LR-only `--lr-layout FILE`, `--lr-step N`, `--ks-dir DIR`, `--kmesh NX NY NZ`.
- **Shared ABACUS orbital flags** (`[ABACUS]` below, on `average run`, `conditional run`, `nto run`): `--orbital-format/--format {aims,abacus,abacus-nao}` (`abacus` requires `--stru-out`; `abacus-nao` requires `--stru` and `--grid`), `--stru-out FILE`, `--binding-manifest FILE`, `--stru FILE`, `--grid NX NY NZ`, `--band-out FILE`, `--orb SPECIES FILE` (repeatable), `--nao-source {ks,dat,txt,gamma-dat,gamma-txt}`, `--overlaps FILE`.

## Command overview

| Subcommand | Alias | Purpose | Outputs |
| --- | --- | --- | --- |
| [`exciview inspect`](#exciview-inspect) | — | Summarize states, mesh, degeneracies, local files | Text |
| [`exciview stage`](#exciview-stage) | `tools/stage_abacus_librpa.py` | Stage ABACUS `solver` and `analysis` views | Staged dirs |
| [`exciview report`](#4-exciview-report) | `exciview-report` | Single-state reciprocal weights & transitions | `.json`, `.npz` |
| [`exciview mulliken`](#exciview-mulliken) | — | Prepare FHI-aims requests or run Mulliken analysis | Snippet; `.dat/.json/.npz` |
| [`exciview average`](#exciview-average) | — | Prepare FHI-aims requests or sum average densities | Snippet; `.cube/.json/.npz` |
| [`exciview conditional`](#2-exciview-conditional) | `exciview-conditional` | Prepare, validate, compute conditional densities | Snippet; `.json/.npz/.cube` |
| [`exciview nto`](#3-exciview-nto) | `exciview-nto` | Per-k NTOs & coherent marginals (**TDA only**) | `.json/.npz/.cube` |
| [`exciview dto`](#8-exciview-dto) | `exciview-dto` | Real-time DTOs (NPZ) & QBACH import | `.json/.npz/.cube` |
| [`exciview import`](#6-exciview-import-libbse) | `exciview-import-libbse` | Gather LibBSE MPI shards into one archive | `.npz` |
| [`exciview spectrum`](#5-exciview-spectrum) | `exciview-spectrum` | Broadened $\varepsilon_2(\omega)$ from FHI-aims ELSI | `.csv` |
| [`exciview validate`](#7-exciview-validate) | `exciview-validate` | Check run directory against golden manifest | PASS/FAIL |
| [`exciview [RUN]`](#1-exciview) | `exciview` | Interactive 0–7 menu (prints batch command) | Delegates |

---

## `exciview inspect`

```sh
exciview inspect [RUN | --source RUN] [--state S] [SRC]
```

Prints producer, spin, k-grid, bands, lowest energies (eV), near-degenerate groups ($\Delta E \le 10^{-4}\text{ eV}$), and detected local files. `--state S` adds reciprocal band/k statistics.

## `exciview stage`

```sh
exciview stage --scf OUT.scf --librpa OUT.librpa --solver solver --analysis analysis
```

Creates new `solver` and `analysis` directories from upstream ABACUS exports ([abacus.md](abacus.md#stage-a-solver-view-and-an-analysis-view)).

## `exciview mulliken`

```sh
exciview mulliken prepare --source RUN [--state S] [--retained-mass 0.99] [--output mulliken_snippet.in] [SRC] [--force]
exciview mulliken run --source RUN [--state S] [--files DIR_OR_GLOB] [--offset N] [--snippet PATH] [--output-prefix PREFIX] [SRC] [--force]
exciview mulliken run --source RUN [--state S] --pbands FILE --stru-out FILE --band-out FILE [--source-root DIR] [--output-prefix PREFIX] [SRC] [--force]
```

- `--state` defaults to `0` (or first archived ID); `--output-prefix` defaults to `mulliken_state_<S>` (`.dat`, `.json`, `.npz`).
- FHI-aims `run` auto-locates `mulliken_snippet.in` beside `--files`, in `--source`, then cwd; use `--files 'DIR/bandmlk{:04d}.out' --offset 1001` for numbered files.
- `--pbands` implies `--orbital-format abacus`. `prepare` rejects `abacus-lr`.

## `exciview average`

```sh
exciview average prepare --source RUN [--state S] [--retained-mass 0.99] [--output cube_snippet.in] [SRC] [--force]
exciview average run --source RUN --orbitals DIR_OR_PATTERN --cube-unit {bohr^-3,angstrom^-3} [--state S] [--snippet PATH] [--output-prefix PREFIX] [SRC] [--force]
exciview average run --source RUN --orbital-format {abacus,abacus-nao} --orbitals DIR [--cube-unit {bohr^-3,angstrom^-3}] [--orbital-unit bohr^-3/2] [--source-root DIR] [ABACUS] [SRC] [--output-prefix PREFIX] [--force]
```

- **Unit rule:** FHI-aims `average run` **requires** explicit `--cube-unit` (`bohr^-3` or `angstrom^-3`). ABACUS defaults output `--cube-unit` to `bohr^-3`, uses all active bands, and rejects `--snippet`; ABACUS cube amplitudes are fixed at `bohr^-3/2` (`--orbital-unit` rejects `angstrom^-3/2` and must be omitted for `abacus-nao`).
- Writes `<prefix>.json`, `<prefix>.npz` (default `average_density_state_<S>`), plus `avg_hole_state_<S>.cube` and `avg_elec_state_<S>.cube` in `<prefix>`'s directory (use separate directories for multiple grids of the same state).

---

<a id="1-exciview"></a>
## 1. Interactive menu (`exciview`)

```sh
exciview [run_directory] [--orbital-format {aims,abacus,abacus-nao}] [SRC] [--version]
```

Prompts for a 0-based state index and prints `Running: exciview ...` before each action: `1`/`2` Mulliken, `3`/`4` Average density, `5` Reciprocal (`inspect --state`), `6`/`7` Conditional density (aims/LibBSE), `0` Exit. ABACUS formats show options `2`, `4`, `5`, `0`.

<a id="2-exciview-conditional"></a>
## 2. `exciview conditional` (`exciview-conditional`)

```sh
exciview conditional prepare --geometry FILE --kmesh NX NY NZ --nv NV --nc NC \
  --v-start V --c-start C [--grid 24 24 24] [--origin X Y Z] [--output cube_cond_snippet.in] \
  [--charge 0] [--no-validation-cubes] [--force]

exciview conditional validate RUN_OR_ORBITAL_DIR [--orbitals DIR] [--producer {auto,libbse,fhiaims}] \
  [--cube-unit {angstrom^-3/2,bohr^-3/2}] [--no-check-orbital-norm] [--json [PATH]] [--force]

exciview conditional run --source SOURCE --orbitals DIR (--state S | --states S0 S1 ...) \
  (--position X Y Z | --atom IDX [--offset DX DY DZ]) [--fix {hole,electron}] \
  [--geometry FILE] [--cube-unit {angstrom^-3/2,bohr^-3/2}] [--no-check-orbital-norm] \
  [--allow-unverified-gauge] [--degeneracy-tol EV] [--output-prefix conditional_density] \
  [--write-cube [PATH]] [--cube-output-unit {bohr^-3,angstrom^-3}] \
  [--crop-cells CX CY CZ] [--crop-only] [--save-wavefunction] [--legacy-npz-only] \
  [--source-root DIR] [--min-node-ratio 1e-8] [SRC] [ABACUS] [--force]
```

Defaults: `--fix hole`, `--cube-unit` = `angstrom^-3/2` (aims / `validate`) or fixed `bohr^-3/2` (ABACUS cubes; omit `--cube-unit` for `abacus-nao`), `--cube-output-unit bohr^-3`, `--min-node-ratio 1e-8`. In `prepare`, `--origin` is the first voxel in Å (converted to FHI-aims's grid center). `--crop-cells` requires `--write-cube` or `--crop-only` and cannot exceed the k-mesh. `--allow-unverified-gauge` is rejected for ABACUS.

<a id="3-exciview-nto"></a>
## 3. `exciview nto` (`exciview-nto`)

```sh
exciview nto run --source SOURCE --state S --output-prefix PREFIX \
  [--orbitals DIR] [--cube-unit {angstrom^-3/2,bohr^-3/2}] \
  [--cube-output-unit {bohr^-3,angstrom^-3}] [--pair K I]... [--source-root DIR] [SRC] [ABACUS] [--force]
```

**Scalar TDA only** (Full-BSE rejected). `--pair K I` is 0-based, repeatable, and requires `--orbitals`. Same `--cube-unit` rules as `conditional run` (`bohr^-3/2` only for ABACUS cubes; omit for `abacus-nao`). See [nto.md](nto.md).

<a id="4-exciview-report"></a>
## 4. `exciview report` (`exciview-report`)

```sh
exciview report RUN_DIRECTORY STATE_INDEX OUTPUT_PREFIX [--retained-mass 0.99] \
  [--spin ...] [--bse-mode {tda,full}] [--v-start V] [--c-start C] [--force]
```

Supports FHI-aims ELSI (TDA) and LibBSE (TDA & Full-BSE); rejects `abacus-lr`. `--spin`, `--v-start`, and `--c-start` apply to LibBSE inputs only; directories default to `tda` and archives use their stored mode.

<a id="5-exciview-spectrum"></a>
## 5. `exciview spectrum` (`exciview-spectrum`)

```sh
exciview spectrum RUN_DIRECTORY OUTPUT_CSV --broadening {gaussian,lorentzian} \
  --width EV --energy-min EV --energy-max EV [--step 0.01] --axis {x,y,z,average} [--force]
```

Writes broadened $\varepsilon_2(\omega)$ CSV from FHI-aims `BSE_transition_dipole.dat`.

<a id="6-exciview-import-libbse"></a>
## 6. `exciview import` (`exciview-import-libbse`)

```sh
exciview import RUN_DIR --v-start V --c-start C [--spin singlet] [--bse-mode tda] \
  [-o/--output excitons.npz] [--mulliken-dir DIR] [--states S0 S1 ...]
```

Gathers LibBSE MPI shards into one `.npz` (preserving original 0-based `--states` IDs; warns to stderr before overwriting an existing regular file).

<a id="7-exciview-validate"></a>
## 7. `exciview validate` (`exciview-validate`)

```sh
exciview validate RUN_DIRECTORY MANIFEST [--json]
```

Validates a run against a schema-v1 golden manifest (exit `0` PASS, `1` FAIL).

<a id="8-exciview-dto"></a>
## 8. `exciview dto` (`exciview-dto`)

```sh
exciview dto run --source dto_input.npz --output-prefix out/dto [--frames 0 1 2] \
  [--track-modes] [--sin-tol 1e-12] [--cos-tol 1e-12] [--ortho-tol 1e-10] [--force]

exciview dto import-qbach --log qbach.out --output-prefix out/qbach \
  [--spin-factor 2] [--cubes-dir DIR] [--write-density-cubes] [--force]
```

`--frames` takes strictly increasing 0-based indices. See [dto.md](dto.md) for Input NPZ v1 schemas, mode tracking, and QBACH normalization.
