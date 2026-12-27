# ExciView periodic BSE data contract

Schema version: **1**. ExciView fails closed on missing or inconsistent metadata, dimensions, hashes, or norms. Core analyses use **Python ≥ 3.9 and NumPy only** (no ASE; `scipy` extra is only for standalone `read_elsi_state`).

Schemas: [manifest-v1.schema.json](../validation/manifest-v1.schema.json) · [result-v1.schema.json](../validation/result-v1.schema.json).

## Supported calculation

- Spin-unpolarized periodic BSE on a full, unshifted $\Gamma$-centered regular k-mesh (z-fastest default; reports/spectra accept reordered grids) with contiguous valence and conduction bands straddling the gap. Shifted/irreducible meshes, SOC, and spin polarization are rejected.
- **Indices:** 0-based states, k-points, and NTO pairs; 1-based bands and atoms.
- **Native FHI-aims ELSI:** periodic TDA (real/complex, little/big-endian CSC); molecular $\Gamma$-only conditional density with cubes. FHI-aims uses `.cube` files only (no direct NAO provider).
- **LibBSE (FHI-aims & periodic ABACUS):** TDA & Full-BSE across reports, Mulliken, average densities, and conditional densities (cubes and `abacus-nao` $+Y$).
- **NTOs:** scalar **TDA only**.
- **ABACUS LR / internal BSE ([abacus.md](abacus.md#native-lr-tddft-and-internal-bse)):** raw Full-BSE `(X, Y)` is **inspection-only**; internal BSE TDA requires `first_k` → `native` conversion; ordinary LR uses native phase convention (synthetic coverage only).

## Required run files

`RunMetadata.from_directory()` requires `control.in`, `geometry.in`, completed `aims.out`, and `bse_eigenvector.csc` in one directory (plus `BSE_transition_dipole.dat` for spectra; reports fall back to `aims.out` energies). The parser cross-checks k-grid, k-points, spin/electron counts, bands, channel, TDA marker, volume, and ELSI dimension.

## ELSI CSC layout used by FHI-aims

128-byte header (`16 × int64`), then `n_basis` 1-based `int64` column pointers bounded by `nnz + 1` (final column end `nnz + 1` is implicit), `nnz` 1-based `int32` row indices, and `nnz` real or interleaved complex `float64` values. Validated for exact size, monotone bounded pointers, unique rows per column, and finite entries.

- `read_elsi_state_dense` (NumPy) returns a 1D array; `read_elsi_state` returns a SciPy CSC column (`scipy` extra).
- FHI-aims exporter `7eb777bb2cd6dd89d266972d4711740847015974` orders rows `(k, v, c)` with `c` fastest; ExciView reshapes C-order `(Nk, Nv, Nc)` and checks $\sum |A|^2 = 1$ within `rtol=1e-8, atol=1e-10`.
- Pinned ELSI refs: [elsi_constant.f90](https://github.com/ElectronicStructureLibrary/elsi-interface/blob/e27b7c925f30bc4486340e3cb6a32ffa4adc3de8/src/elsi_constant.f90) · [elsi_rw.f90](https://github.com/ElectronicStructureLibrary/elsi-interface/blob/e27b7c925f30bc4486340e3cb6a32ffa4adc3de8/src/elsi_rw.f90).

## Transition dipoles and spectra

`BSE_transition_dipole.dat` has 10 columns (`E_eV`, then `Re, Im, |S|` for `x, y, z`). ExciView validates magnitudes and exports raw $S$ and $|S|^2$. See [theory.md](theory.md#5-optical-absorption-spectra-varepsilon_2omega) for $\varepsilon_2(\omega)$; the Gaussian prefactor matches the official [FHI-aims tutorial](https://fhi-aims-club.gitlab.io/tutorials/rpa-and-gw-for-molecules-and-solids/Tutorials/Part-3/) script ([repo](https://gitlab.com/FHI-aims-club/tutorials/rpa-and-gw-for-molecules-and-solids), whose displayed equation differs by 4×). Oscillator strength is always marked `"unavailable"`.

## Probability-mass selection

All selection APIs take `retained_mass` $\in (0, 1]$, keeping the minimum descending subset (stable C-order tie-breaking) and recording full, target, retained, and omitted mass plus count. Per-entry cutoffs are not exposed.

## LibBSE Full-BSE averages

Checks symplectic norm $\|X\|^2 - \|Y\|^2 = 1$, then forms unrelaxed difference-density (D2) weights:

```text
N_+ = ‖X‖² + ‖Y‖²
w(k,v,c) = (|X(k,v,c)|² + |Y(k,v,c)|²) / N_+
```

Summing over conduction bands gives hole detachment on valence bands; summing over valence bands gives electron attachment on conduction bands (pre-normalization mass $N_+$, charge-conserving, insensitive to $Y$ sign; basis-dependent within degeneracies). Integrating coherent Full-BSE conditional intensity instead gives $N_k \times$ D1 (mixing $v/c$ via $Y$); D1 = D2 when $Y = 0$.

Full-BSE JSON adds `bse_approximation="full"`, `full_bse_density_definition="unrelaxed_difference_density_attachment_detachment"`, `relaxation="unrelaxed"`, `normalization="promotion_number"`, `promotion_number`, `x_norm2`, `y_norm2`, `symplectic_norm`, and `not_marginal_of_conditional_intensity=true`. Report NPZ adds `coefficients_y_{real,imag}` and raw squared `{x,y}_weights` (and JSON transition fields `x_weight`/`y_weight`; `weights = (x_weights + y_weights) / N_+`). Reports always record `subspace_aggregation=false` and, when companions lie within `0.0001 eV`, `near_degenerate_states` and `degeneracy_warning=true`.

## Mulliken and cube handoff

Snippets store 0-based `K_i` internally and write 1-based FHI-aims `cube kpoint` indices; inputs validate before writing.

- **Mulliken:** checks exact cardinality, k-coordinates, disjoint active bands, atoms, orbital columns, unit closure, and orbital-to-total sums; divides by retained mass without silent Mulliken renormalization.
- **Average density:** requires one finite, nonnegative, nonzero cube per request on identical grid/cell/atoms. FHI-aims requires explicit `--cube-unit` (`bohr^-3` or `angstrom^-3`); ABACUS defaults output to `bohr^-3` and requires input cubes in `bohr^-3/2`.
- Both set `approximation="diagonal_band_approximation"` and `incoherent_marginal=true`.

## Coherent conditional probability

- **Convention & gauge:** canonical `pv_pc_conj` ($X$ on $\psi_c(\mathbf{r}_e)\psi_v^*(\mathbf{r}_h)$, $Y$ on $\psi_v(\mathbf{r}_e)\psi_c^*(\mathbf{r}_h)$); FHI-aims ELSI (`pv_conj_pc`) is conjugated on load. Requires `wavefunction_gauge native` (`--allow-unverified-gauge` is FHI-aims-only, rejected for ABACUS).
- **Grid center & checks:** voxel vectors `d_i = a_i / N_i`; FHI-aims `output_cube_files_p2.f90` uses `cube_origin[j] = first_voxel[j] + (N_j - 1) * sum_i(d_i[j]) / 2`. Verification cubes use 1-based z-fastest indices (`1 + m_y*m_z`, `1 + m_z`, `2`). Orbital norms check `[0.5, 1.5]` unless `--no-check-orbital-norm`.
- **Evaluation:** periodic interpolation (or direct `abacus-nao`), BvK 3D FFT, `--states` subspace sum before normalizing (state aggregation applies only to conditional densities), Minkowski-reduced 27-neighbor minimum-image distances (analytic for orthogonal cells), Parseval closure, nodal guard (`--min-node-ratio`), and `0.0001 eV` near-degeneracy warning (`--degeneracy-tol`).
- **Outputs:** JSON logs `observable` (`conditional_probability_density` for TDA; `conditional_transition_density_intensity` for Full-BSE), integrals, Parseval error, node ratio, descriptors, units, and relative input SHA-256s. NPZ stores `states`, `density`, `origin_angstrom`, `cell_angstrom`, `fixed_position_angstrom`, `fixed_orbital_values`, `kpoints`, `atom_positions_angstrom`, `atom_numbers`, plus optional unnormalized `amplitude`/`amplitudes` (`amplitude_unit="angstrom^-3"`, `amplitude_normalization="unnormalized_raw"`; divide by `sqrt(raw_integral_angstrom_inv3)` for $\mathrm{Å}^{-3/2}$). `--crop-only` (single state, no `--save-wavefunction`, `--crop-cells` within the k-mesh) crops NPZ/cube to `--crop-cells` while retaining full-BvK normalization and `cropped_density_integral`. `exciview import --states` preserves original 0-based `state_ids`.

## Real-time occupied subspaces

See [DTO NPZ v1](dto.md#input-npz-v1) and [Read-only QBACH import](dto.md#read-only-qbach-import).

## Result serialization

Analyses write atomic, hash-linked schema-v1 `.json` + compressed `.npz` bundles (finite non-object arrays). Prefixes preserve dots (`scan_0.5` → `scan_0.5.json`, `scan_0.5.npz`), replacing only `.json`, `.npz`, `.cube`, `.dat`, or `.csv`. Input files and output symlinks are protected even under `--force`.

## Migration from LibBSE's legacy ExciView submodule

LibBSE now embeds ExciView as a release-pinned subtree (replacing `HGAQ/ExciView@4350c760`):

| Legacy task | Current command |
| --- | --- |
| Reciprocal analysis | `exciview report RUN STATE PREFIX --retained-mass 1` (`--bse-mode full`, `--spin`, `--v-start`, `--c-start`) |
| Archive MPI shards | `exciview import RUN --v-start V --c-start C` (optional `--states`) |
| Mulliken / average density | `exciview mulliken prepare\|run` and `exciview average prepare\|run` |
| Conditional density | `exciview conditional run` (cubes or `abacus-nao`; `--states`, `--bse-mode full`) |

## Fixture and redistribution tiers

- `tests/fixtures/synthetic_periodic/`: minimal machine-only contract fixture (BSD 3-Clause).
- `examples/mulliken/`, `examples/average_density/`: independently authored synthetic MgO examples (BSD 3-Clause; not FHI-aims output or benchmarks).
- `examples/conditional_density/`: $2\times 2\times 2$ ETH Euler rock-salt LiF calculation ([README](../examples/conditional_density/README.md)).
- [Si ELSI](../validation/si-777-1v1c.json) & [Si average-density](../validation/si-777-1v1c-average-density.json) manifests: hash-pin controlled Euler artifacts.

BSD 3-Clause covers ExciView code, `tests/fixtures/synthetic_periodic/`, and the synthetic MgO examples; it does not relicense FHI-aims, LibBSE, or their generated artifacts (including `examples/conditional_density/input/`).
