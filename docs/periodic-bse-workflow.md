# Periodic FHI-aims BSE workflow

The native FHI-aims workflow uses spin-unpolarized TDA BSE on a full, unshifted regular k-grid. LibBSE TDA and Full-BSE directories and NPZ archives support reports, FHI-aims Mulliken projections, average densities and conditional densities. For native LR shards, internal BSE and direct orbital evaluation, see the [ABACUS workflow](abacus.md).

## 1. Prepare one complete run directory

Keep the scientific inputs and outputs together. At minimum ExciView requires:

- `control.in` and `geometry.in`;
- a completed `aims.out` ending in the normal FHI-aims completion marker;
- `bse_eigenvector.csc`, requested with `output bse_eigenvectors`;
- `BSE_transition_dipole.dat` for optical spectra.

The BSE active band window in `control.in` must match the run. A representative periodic setup contains `k_grid`, `collect_eigenvectors .true.`, `output bse_eigenvectors`, `neutral_excitation bse`, `bse_s_t`, `state_lower_limit`, and `state_upper_limit`. Obtain the exact syntax and scientifically converged settings from the documentation for the FHI-aims revision being used. Do not infer a grid, band window, phase convention, or normalization from filenames.

Immediately check the directory:

```sh
exciview RUN_DIRECTORY
```

ExciView cross-checks the control file, output metadata, k-point sequence, active space, and ELSI dimension before loading a state. State indices shown by ExciView are zero-based.

## 2. Export a spectrum

```sh
exciview-spectrum RUN_DIRECTORY spectrum.csv \
  --broadening lorentzian --width 0.20 \
  --energy-min 0 --energy-max 10 --step 0.01 --axis x
```

The CSV header records schema and software versions, all spectrum parameters, FHI-aims provenance, the k-point count and cell volume, and the transition-dipole SHA-256. Existing output is protected unless `--force` is supplied.

## 3. Export an exciton result

```sh
exciview-report RUN_DIRECTORY STATE_INDEX state-result --retained-mass 0.99
```

The report writes `state-result.json` and `state-result.npz` with complex
coefficients, k-point and band marginals, dominant transitions, energies,
software versions, and input hashes. Native FHI-aims reports read one ELSI
CSC column with NumPy and include raw dipoles and `|S|²` when available.
The JSON records dimensionless oscillator strength as unavailable.

To report a LibBSE state, pass a directory containing `libbse.in` or a
LibBSE NPZ in place of the FHI-aims directory. Use `--spin`, `--v-start`,
or `--c-start` to specify the channel and one-based active-band starts
when needed. Reports keep the producer's k-point order. The JSON flags
near-degenerate companions while keeping all observables scoped to the
selected state. Use `exciview-conditional run --states` for a combined
subspace conditional intensity.

Directories default to TDA. For the committed LiF Full-BSE example, run

```sh
exciview-report examples/conditional_density/input 0 lif-full --bse-mode full --retained-mass 1
exciview examples/conditional_density/input --bse-mode full
```

For a LibBSE NPZ, omit `--bse-mode` to read the stored approximation.
An explicit mode must match the archive. Option 5 prints the reciprocal
statistics. Options 1–4 use the same [Full-BSE weights](data-contract.md#libbse-full-bse-averages)
for FHI-aims Mulliken populations and average densities. The snippet headers
record the definition and promotion number. Use matching `band_mulliken`
outputs or `eigenstate_density` cubes, with valence bands for the hole and
conduction bands for the electron.

## 4. Generate and analyze Mulliken requests

Select interactive option 1 and enter a retained probability-mass percentage. ExciView selects the fewest k-points reaching that target and writes `mulliken_snippet.in`. Run those `band_mulliken` requests with a matching calculation, then select option 2 and provide the output pattern and starting sequence number.

ExciView rejects missing/duplicate files, snippet-label/coordinate mismatches, mismatched file k-point headers, absent or overlapping active bands, inconsistent atoms/orbital columns, conflicting duplicate rows, nonfinite values, and failed population closure before output. Successful analysis writes `exciton_analysis_state_X.dat`, `mulliken_state_X.json`, and `mulliken_state_X.npz` with source hashes and retained/omitted mass.

## 5. Generate average-density requests

In the same session select option 3 and enter the retained probability-mass target as a percentage. ExciView writes `cube_snippet.in` and reports:

- full probability mass;
- retained probability mass;
- omitted probability mass.

Inspect the snippet. Append it to a control file with an explicit, scientifically chosen cube origin, voxel vectors, and dimensions for every request. ExciView does not guess cube geometry. In FHI-aims 260824, `cube origin` is the **grid center** (not the first cube-file point), edge vectors are entered in Å, and `cube_content_unit bohr` selects consistent density/voxel units. Check these semantics for the exact FHI-aims revision in use; a wrong center can generate nonfinite values and will be rejected.

Run FHI-aims with the same geometry, electronic settings, BSE active space, and quasiparticle input. Keep the resulting `control.in`, `aims.out`, ELSI or LibBSE source, snippet, and cubes together. If the BSE result changes, regenerate the snippet from the final state before summing.

## 6. Build average electron and hole densities

Run `exciview` on the final directory, load the same state, and choose option 4. Supply the cube content unit explicitly (`bohr^-3` or `angstrom^-3`) and a Python format pattern with band first and k-point second, for example:

```text
/path/to/run/cube_*_eigenstate_density_{:05d}_spin_1_k_point_{:04d}.cube
```

Before either output is written, ExciView requires exactly one finite, nonnegative, nonzero cube per request and identical shape, origin, voxel vectors, cell/PBC, atomic numbers, and positions. It writes:

- `avg_hole_state_X.cube` and `avg_elec_state_X.cube`;
- `average_density_state_X.json` and `average_density_state_X.npz`, including explicit units and density integrals.

Each density is divided by its retained probability mass. The Mulliken and
average-density bundles identify their incoherent marginals with
`approximation="diagonal_band_approximation"` and `incoherent_marginal=true`.
Average-density cube I/O requires ASE.

## 7. Compute a conditional density

Prepare scalar Bloch orbital cube requests using the same bands and k points
as the exciton source. This example selects one occupied band and one virtual
band in LiF.

```sh
exciview-conditional prepare --geometry geometry.in --kmesh 2 2 1 \
  --nv 1 --nc 1 --v-start 6 --c-start 7 --grid 24 24 24
```

Insert `cube_cond_snippet.in` before the `species` defaults section of the
matching FHI-aims `control.in`. The snippet uses the primitive lattice to set
voxel vectors and includes `force_complex_eigenvectors .true.` for small
periodic meshes. Pass `--charge` for a charged closed-shell system. The
optional `--origin` sets the first voxel in Å. For voxel counts `N` and
voxel vectors `d₁, d₂, d₃`, the snippet sets Cartesian component `j` of
`cube origin` to `first[j] + (N[j] - 1) * (d₁[j] + d₂[j] + d₃[j]) / 2`.
This is the componentwise offset in FHI-aims
`src/output_cube_files_p2.f90`, including for non-orthogonal anisotropic grids.
The default verification requests sample the first k-point step along each
active axis using one-based z-fastest k-point indices. Check those indices
against the producer's k-point list when it uses a different order.

Use `output librpa version:1` for LibBSE inputs from the supported FHI-aims
producer. In LibBSE set `wavefunction_gauge native` and
`bse_use_fine_kgrid 0`. Keep the FHI-aims orbitals in their native gauge and
match the cubes to the same calculation. Choose `--cube-unit bohr^-3/2`
when FHI-aims was run with `cube_content_unit bohr`.

```sh
exciview-conditional validate RUN_DIRECTORY --orbitals ORBITAL_DIRECTORY --json
exciview-conditional run --source RUN_DIRECTORY --orbitals ORBITAL_DIRECTORY \
  --states 0 1 2 --fix hole --atom 2 --offset 0.28 0 0 \
  --output-prefix conditional --write-cube --crop-cells 1 1 1
```

The validator compares the orbital density and translated Bloch phases.
LibBSE/LibRPA validation also records SHA-256 hashes of the KS eigenvector
files. Use `--fix electron` for conditional hole density or
`--position X Y Z` for a fixed Cartesian position in Å. Use
`--bse-mode full` for a LibBSE Full-BSE directory. Its JSON observable is
`conditional_transition_density_intensity`. With `--save-wavefunction`, the
raw amplitude has units Å⁻³. Division by `sqrt(raw_integral_angstrom_inv3)`
gives a normalized conditional amplitude in Å⁻³ᐟ². For a portable LibBSE NPZ,
`--source-root` points to the relocated root of the hashed input paths.
The JSON and NPZ describe the full BvK density. `--write-cube` defaults
to bohr⁻³ and `--crop-cells` shows only the requested region. For a single
state, `--crop-only` also stores that region in the NPZ while preserving
full-BvK normalization and descriptors.

## 8. Record a reproducible golden artifact

Large run files should remain in controlled storage. Commit a small schema-versioned manifest containing exact FHI-aims commits, scientific parameters, file byte sizes and SHA-256 hashes, expected ELSI norms, and—when applicable—average-density grid/data hashes. Validate an exact artifact copy with:

```sh
exciview-validate RUN_DIRECTORY validation/MANIFEST.json --json
```

Replace `validation/MANIFEST.json` with the manifest for that exact run.
The [data contract](data-contract.md) links the version 1 schemas and Si examples.
The JSON result uses schema version 1. The machine-only contract fixture is in
`tests/fixtures/synthetic_periodic/`. The runnable examples cover synthetic MgO
Mulliken populations and average densities, and conditional electron density
from a rock-salt LiF calculation on ETH Euler. [Examples](../examples/)

## Common failures

| Message or symptom | Meaning and action |
| --- | --- |
| `Incomplete FHI-aims run` | Use a normally completed run; do not mix partial outputs. |
| k-point order/grid error | Check mesh completeness and Γ centering. Report, spectrum, and average-density workflows use the native z-fastest order. |
| ELSI dimension or normalization error | The binary does not belong to the detected active space/run, or the exporter is invalid. |
| `Missing cube` | Generate the exact `(band, k-point)` request from the snippet. |
| `Ambiguous cube mapping` | Tighten the glob or remove duplicate artifacts. |
| `identically zero` | The cube is not a valid eigenstate density; rerun FHI-aims. |
| `grid/atoms differ` | Regenerate all requested cubes with one explicit grid and structure. |
| snippet/state/retained-mass mismatch | Do not reuse a snippet from another eigenvector, state, or retained-mass target. |
| Fixed position has negligible orbital weight | Move `--position` or use `--atom INDEX --offset DX DY DZ` to sample away from the node. |
