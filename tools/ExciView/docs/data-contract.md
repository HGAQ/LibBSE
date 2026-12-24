# ExciView periodic BSE data contract

Schema version: **1**. ExciView fails closed when a required fact is absent or inconsistent.

See the [validation manifest schema](../validation/manifest-v1.schema.json)
and [result schema](../validation/result-v1.schema.json).

## Supported calculation

- periodic, spin-unpolarized, Tamm--Dancoff BSE;
- one full, unshifted regular k-grid in FHI-aims z-fastest order;
- contiguous active valence and conduction bands straddling the occupied-band edge;
- ELSI CSC BSE eigenvectors, real or complex, little- or big-endian;
- zero-based ExciView state/k-point indices and one-based FHI-aims band/k-point indices.

These requirements apply to the native FHI-aims TDA workflow. LibBSE sources also
accept Full-BSE for reports, FHI-aims Mulliken projections, average densities and
conditional densities; conditional analysis also accepts molecular Γ-only sources.
Both workflows reject shifted or irreducible meshes, SOC, and spin polarization.

For [ABACUS LR-TDDFT and internal BSE](abacus.md#native-lr-tddft-and-internal-bse),
raw Full-BSE X/Y amplitudes are available for inspection only. Internal BSE
TDA projections and fields require a separate `first_k` → `native` conversion
with matching KS coefficients. Ordinary LR uses the native phase convention,
which has synthetic test coverage only.

## Required run files

`RunMetadata.from_directory()` requires one directory containing `control.in`, `geometry.in`, completed `aims.out`, and `bse_eigenvector.csc`. Spectra require `BSE_transition_dipole.dat`. State reports also accept the energies printed in `aims.out` when the dipole file is absent.

The parser cross-checks k-grid, every k-point coordinate and ordering, spin count, electron count, active bands, BSE channel, TDA marker, cell volume, BSE dimension and ELSI dimension.

## ELSI CSC layout used by FHI-aims

The file is a 128-byte header (`16 × int64`), followed by:

1. `n_basis` column pointers (`int64`);
2. `nnz` row indices (`int32`);
3. `nnz` real `float64` values, or interleaved real/imaginary `float64` pairs.

For the pinned ELSI dense-matrix writer used by the validated exporter, column pointers and row indices are one-based on disk. The last column end is `nnz + 1`. ExciView validates the exact file size, monotone/bounded pointers, bounded unique rows per column, and finite values before returning a state. `read_elsi_state_dense` returns a one-dimensional NumPy array. `read_elsi_dimension` reads the validated layout. The existing `read_elsi_state` returns a SciPy CSC column and requires the `scipy` extra.

FHI-aims periodic BSE exporter commit `7eb777bb2cd6dd89d266972d4711740847015974` constructs each basis row in nested `(k, valence, conduction)` loops with conduction fastest. ExciView therefore uses C-order `reshape((Nk, Nv, Nc))` and validates `Nk × Nv × Nc` against both `aims.out` and ELSI.

Every native TDA state must satisfy `sum(abs(A_kvc)**2) = 1` within `rtol=1e-8, atol=1e-10`. Golden validation scans every column with a tighter manifest tolerance.

Primary implementation references:

- [ELSI constants at pinned revision](https://github.com/ElectronicStructureLibrary/elsi-interface/blob/e27b7c925f30bc4486340e3cb6a32ffa4adc3de8/src/elsi_constant.f90)
- [ELSI read/write implementation at pinned revision](https://github.com/ElectronicStructureLibrary/elsi-interface/blob/e27b7c925f30bc4486340e3cb6a32ffa4adc3de8/src/elsi_rw.f90)

## Transition dipoles and spectra

`BSE_transition_dipole.dat` has ten columns:

`Eigenvalue(eV), Real(S_x), Imag(S_x), Abs(S_x), ... y ..., ... z ...`.

ExciView validates every magnitude against the complex components and exports the raw complex `S` and `|S|²`. The dielectric spectrum uses explicit broadening, width, axis, k-point count and cell volume. Gaussian broadening follows the official periodic-BSE tutorial.

The dielectric prefactor follows the tutorial’s Python implementation.
Its displayed equation differs by a factor of four, so the code convention
does not establish a unique absolute normalization.

Lorentz broadening uses a causal, odd-symmetric kernel. For each positive excitation energy `E`, it subtracts the Lorentzian centered at `−E` from the one centered at `+E`, with half-width `γ`. The spectrum vanishes at zero frequency and is nonnegative at positive frequencies. Each transition retains a fraction `(2/π) arctan(E/γ)` of its Gaussian spectral weight when integrated over positive frequencies. This tends to unity as `γ` tends to zero and removes the historical tutorial formula's `1/γ` divergence in integrated weight.

The available primary sources do **not** define the physical dimensions/gauge/normalization required to convert `S` into a unique per-state dimensionless oscillator strength. ExciView therefore reports oscillator strength as unavailable and never invents a formula.

- [Official FHI-aims GW/BSE tutorial repository](https://gitlab.com/FHI-aims-club/tutorials/rpa-and-gw-for-molecules-and-solids)
- [Periodic BSE tutorial](https://fhi-aims-club.gitlab.io/tutorials/rpa-and-gw-for-molecules-and-solids/Tutorials/Part-3/)

## Probability-mass selection

All public selection interfaces take `retained_mass` in `(0, 1]`. ExciView sorts positive contributions descending with stable C-order tie-breaking and selects the fewest entries whose cumulative probability reaches the requested fraction. Reports always include full, target, retained and omitted mass plus request count.

A per-entry cutoff is not a retained-mass guarantee and is no longer a public scientific input.

## LibBSE Full-BSE averages

ExciView checks the symplectic norm `‖X‖² − ‖Y‖² = 1` before computing the
unrelaxed excited-state difference density (D2). In the diagonal-band
approximation the transition weights are

```text
N_+ = ‖X‖² + ‖Y‖²
w(k,v,c) = (|X(k,v,c)|² + |Y(k,v,c)|²) / N_+
```

Sum over valence bands for electron attachment on conduction bands and over
conduction bands for hole detachment on valence bands. Before normalization
each block has mass `N_+`, the promotion number, so their difference conserves
charge. This calculation omits orbital relaxation. The weights are insensitive
to the overall sign of Y. Individual states in a degenerate subspace can give
different weights under a change of basis.

For orthonormal orbitals, integrating the raw Full-BSE transition intensity
from `exciview-conditional` over the free particle gives `N_k` times the
transition-intensity marginal (D1). In D1 the Y term places hole weight on
conduction bands and electron weight on valence bands. D2 keeps each particle
in its own band sector. The two definitions coincide when Y vanishes.

Full-BSE report, Mulliken and average-density JSON records add
`bse_approximation="full"`,
`full_bse_density_definition="unrelaxed_difference_density_attachment_detachment"`,
`relaxation="unrelaxed"`, `normalization="promotion_number"`, `promotion_number`,
`x_norm2`, `y_norm2` and `not_marginal_of_conditional_intensity=true`.
The report NPZ adds `coefficients_y_real`, `coefficients_y_imag`, `x_weights`
and `y_weights`. The last two arrays and the JSON transition fields `x_weight`
and `y_weight` contain raw squared magnitudes. Only their sum divided by
`N_+` gives the reported `weights` array and transition `weight`.

## Mulliken and cube handoff

Mulliken and cube snippets carry zero-based `K_i` labels internally but write one-based FHI-aims cube k-points. Analysis validates every requested file before writing any derived result.

Mulliken analysis requires exact request/file cardinality, snippet-label/coordinate agreement, matching file k-point headers, disjoint active bands, atoms, orbital columns, per-state unit population and orbital-to-total closure. Missing or conflicting rows fail. Populations are divided by retained exciton mass, never silently renormalized by observed Mulliken totals; reported population sums expose numerical closure.

Average-density analysis requires exactly one finite, nonnegative, nonzero cube per request and identical shape, origin, voxel vectors, cell/PBC, atoms and positions. Density integration requires an explicit `bohr^-3` or `angstrom^-3` content unit because the cube format does not encode it reliably.

Both analyses write `approximation="diagonal_band_approximation"` and
`incoherent_marginal=true`. They form sums of orbital populations or densities
with diagonal band weights. Coherences between bands and two-particle
charge-transfer observables are outside this approximation.

## Coherent conditional probability

LibBSE uses the `pv_pc_conj` X convention. Native FHI-aims ELSI uses
`pv_conj_pc`, so ExciView conjugates its X coefficients before contraction.
Full-BSE uses canonical X with `ψ_c(r_e) ψ_v*(r_h)` and canonical Y with
`ψ_v(r_e) ψ_c*(r_h)`. The scalar orbital cubes and amplitudes must share the
native band phases. Use `wavefunction_gauge native` when running LibBSE.

The periodic engine accepts a complete unshifted mesh in producer order,
including wrapped coordinates and six-decimal output rounding. Each
`eigenstate`/`eigenstate_imag` pair uses the primitive geometry and voxel
grid. Molecular Γ-only inputs can use real `eigenstate` cubes and place the
fixed coordinate within the sampled box. `--cube-unit angstrom^-3/2` is the
default orbital unit. Use `bohr^-3/2` for `cube_content_unit bohr`.
For a periodic input with cell vectors `a_i` and voxel counts `N_i`,
`prepare_conditional_cube_inputs` writes voxel vectors `d_i = a_i / N_i`.
For Cartesian component `j`, the producer's center convention is
`cube_origin[j] = first_voxel[j] + (N_j - 1) * sum_i(d_i[j]) / 2`, as in
FHI-aims `src/output_cube_files_p2.f90`. The verification requests assume
z-fastest k-point numbering. For a mesh `(m_x, m_y, m_z)`, the first step
along an active axis uses index `1 + m_y*m_z`, `1 + m_z`, or `2`, respectively.
The run and producer validator check primitive orbital norms against
`[0.5, 1.5]` by default and report the observed range. For coarse grids,
`--no-check-orbital-norm` records an explicit override. Producer validation
checks the orbital cubes and KS file coverage. Binding their phases to the
BSE amplitudes requires the native gauge declared by the producer.
`--allow-unverified-gauge` records an explicit override for unknown gauge.

ExciView interpolates the cell-periodic part of each orbital before restoring
its Bloch phase. `--states` sums the selected states' squared two-particle
amplitudes before division by their combined BvK integral. This sum is
invariant under unitary rotations of a degenerate subspace. ExciView verifies
discrete Parseval closure and compares the raw integral to the sum of
cell-average weights for the nodal guard. Periodic distances use a
Minkowski-reduced basis and a 27-neighbor Euclidean minimum-image search,
with an analytic path for orthogonal cells. State aggregation applies to
conditional densities. Reports, Mulliken and average-density analyses use
single states. A report with near-degenerate companions records
`near_degenerate_states`, `degeneracy_warning=true`, and
`subspace_aggregation=false` while retaining the selected state's weights.
When the excitation energy table is available, single-state conditional runs
warn about companions within 0.0001 eV by default. `--degeneracy-tol` sets
that tolerance and requires the energy table.

The conditional JSON identifies the source format and amplitude convention
and records the raw and normalized integrals, node-relative weight, Parseval
error, descriptors, units, and relative source and orbital-cube SHA-256 hashes.
The `observable` field is `conditional_probability_density` for TDA and
`conditional_transition_density_intensity` for Full-BSE. The NPZ contains `states`,
`density`, `origin_angstrom`, `cell_angstrom`, `fixed_position_angstrom`,
`fixed_orbital_values`, `kpoints`, `atom_positions_angstrom`, `atom_numbers`,
and optional raw `amplitude` for one state or `amplitudes` for multiple states.
Each raw two-particle amplitude is a contraction of two orbitals and has
`amplitude_unit="angstrom^-3"` and `amplitude_normalization="unnormalized_raw"`.
Integrating the sum of the squared magnitudes over the free coordinate gives
`raw_integral_angstrom_inv3`. Divide the raw amplitude or each subspace
amplitude by `sqrt(raw_integral_angstrom_inv3)` to obtain a normalized
conditional amplitude in `angstrom^-3/2`.
The optional Gaussian cube always uses Bohr geometry and labels its density
unit in the header. The default is `bohr^-3`. Cropping preserves the density scale.
`--crop-only` stores the `--crop-cells` window in the NPZ and the optional
cube. It accepts a single state with wavefunction saving disabled. The
window cannot exceed the BvK grid. The JSON reports its integrated weight as
`cropped_density_integral`, with normalization and descriptors evaluated over
the full BvK grid.

`exciview-import-libbse --states` writes a subset of the original zero-based
state indices. Use those original indices when loading the NPZ.

## Result serialization

Reciprocal-state, Mulliken, average-density and conditional-density analyses write a schema-versioned JSON commit record plus a compressed NPZ array payload. The JSON records the NPZ basename, keys and SHA-256 digest. Arrays must be finite and non-object. Explicit replacement applies to regular output files. Resolved input paths and output symlinks are protected even under `--force`. Optical spectra use atomic, self-describing CSV output.

## Migration from LibBSE's legacy ExciView submodule

The old LibBSE gitlink pinned `HGAQ/ExciView@4350c760`. The maintained LibBSE
integration uses an ExciView subtree. Use these interfaces to reproduce work
that previously used the old pin.

| Legacy workflow | Current interface |
| --- | --- |
| Load one LibBSE exciton for reciprocal analysis | `exciview-report RUN STATE PREFIX --retained-mass 1` for TDA, with `--spin`, `--v-start` and `--c-start` as needed. Add `--bse-mode full` for a Full-BSE directory. NPZ archives supply their own mode. |
| Archive distributed amplitudes | `exciview-import-libbse` with one-based band starts. Supply `--states` to export selected original zero-based state indices. |
| Map `bandmlk*.out` or density cubes to a state | Regenerate the request snippet and supply the complete matching files. Matching uses periodic k-point coordinates and resolves path aliases. Outputs record retained mass and the diagonal-band approximation. |
| Compute a coherent density with one particle fixed | Use `exciview-conditional run` with native-gauge scalar orbital cubes. Pass `--states` for a degenerate subspace or `--bse-mode full` for a Full-BSE directory. |

## Fixture and redistribution tiers

- `tests/fixtures/synthetic_periodic/` is the tiny machine-only format/indexing/fail-closed fixture; its constant cube fields are not visualization examples.
- `examples/mulliken/` and `examples/average_density/` are independently authored synthetic MgO workflow examples with expected outputs. They are redistributable but are not FHI-aims output or physical benchmark data.
- `examples/conditional_density/` contains the committed 2 × 2 × 2 ETH Euler rock-salt LiF calculation (FHI-aims `libBSE_develop` native G₀W₀ exports and complex Bloch orbital cubes, upstream `HGAQ/LibBSE` TDA and Full-BSE amplitudes, and ExciView fixed-hole conditional-density reference outputs; see [examples/conditional_density/README.md](../examples/conditional_density/README.md)).
- The [Si ELSI manifest](../validation/si-777-1v1c.json) checks indexing and normalization for a separate run.
- The [Si average-density manifest](../validation/si-777-1v1c-average-density.json) hash-pins the real Euler BSE/cube/Mulliken golden artifact. The artifact remains controlled storage because the FHI-aims academic agreement does not expressly grant redistribution rights for generated outputs.

ExciView code, the machine-only synthetic fixture (`tests/fixtures/synthetic_periodic/`), and the independently authored synthetic MgO examples (`examples/mulliken/`, `examples/average_density/`) use the OSI-approved BSD 3-Clause License; that license does not relicense FHI-aims, LibBSE, or their generated artifacts (including the committed `examples/conditional_density/input/` calculation files). No FHI-aims-derived raw artifact is labeled publicly redistributable under the BSD 3-Clause License without written licensor guidance.
