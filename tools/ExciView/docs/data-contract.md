# ExciView periodic BSE data contract

Schema version: **1**. ExciView fails closed when a required fact is absent or inconsistent.

## Supported calculation

- periodic, spin-unpolarized, Tamm--Dancoff BSE;
- one full, unshifted regular k-grid in FHI-aims z-fastest order;
- contiguous active valence and conduction bands straddling the occupied-band edge;
- ELSI CSC BSE eigenvectors, real or complex, little- or big-endian;
- zero-based ExciView state/k-point indices and one-based FHI-aims band/k-point indices.

These requirements apply to the native FHI-aims TDA workflow. The conditional
analysis also accepts LibBSE Full-BSE and molecular Γ-only sources. Both
workflows reject shifted or irreducible meshes, SOC, and spin polarization.

## Required run files

`RunMetadata.from_directory()` requires one directory containing `control.in`, `geometry.in`, completed `aims.out`, and `bse_eigenvector.csc`. `BSE_transition_dipole.dat` is optional unless spectrum or state-report data are requested.

The parser cross-checks k-grid, every k-point coordinate and ordering, spin count, electron count, active bands, BSE channel, TDA marker, cell volume, BSE dimension and ELSI dimension.

## ELSI CSC layout used by FHI-aims

The file is a 128-byte header (`16 × int64`), followed by:

1. `n_basis` column pointers (`int64`);
2. `nnz` row indices (`int32`);
3. `nnz` real `float64` values, or interleaved real/imaginary `float64` pairs.

For the pinned ELSI dense-matrix writer used by the validated exporter, column pointers and row indices are one-based on disk. The last column end is `nnz + 1`. ExciView validates the exact file size, monotone/bounded pointers, bounded unique rows per column, and finite values before returning a sparse column.

FHI-aims periodic BSE exporter commit `7eb777bb2cd6dd89d266972d4711740847015974` constructs each basis row in nested `(k, valence, conduction)` loops with conduction fastest. ExciView therefore uses C-order `reshape((Nk, Nv, Nc))` and validates `Nk × Nv × Nc` against both `aims.out` and ELSI.

Every loaded exciton state must satisfy `sum(abs(A_kvc)**2) = 1` within `rtol=1e-8, atol=1e-10`. Golden validation scans every column with a tighter manifest tolerance.

Primary implementation references:

- [ELSI constants at pinned revision](https://github.com/ElectronicStructureLibrary/elsi-interface/blob/e27b7c925f30bc4486340e3cb6a32ffa4adc3de8/src/elsi_constant.f90)
- [ELSI read/write implementation at pinned revision](https://github.com/ElectronicStructureLibrary/elsi-interface/blob/e27b7c925f30bc4486340e3cb6a32ffa4adc3de8/src/elsi_rw.f90)

## Transition dipoles and spectra

`BSE_transition_dipole.dat` has ten columns:

`Eigenvalue(eV), Real(S_x), Imag(S_x), Abs(S_x), ... y ..., ... z ...`.

ExciView validates every magnitude against the complex components and exports the raw complex `S` and `|S|²`. The official periodic-BSE tutorial uses these values in its dielectric-spectrum implementation, which ExciView reproduces with explicit broadening, width, axis, k-point count and cell volume.

The available primary sources do **not** define the physical dimensions/gauge/normalization required to convert `S` into a unique per-state dimensionless oscillator strength. ExciView therefore reports oscillator strength as unavailable and never invents a formula.

- [Official FHI-aims GW/BSE tutorial repository](https://gitlab.com/FHI-aims-club/tutorials/rpa-and-gw-for-molecules-and-solids)
- [Periodic BSE tutorial](https://fhi-aims-club.gitlab.io/tutorials/rpa-and-gw-for-molecules-and-solids/Tutorials/Part-3/)

## Probability-mass selection

All public selection interfaces take `retained_mass` in `(0, 1]`. ExciView sorts positive contributions descending with stable C-order tie-breaking and selects the fewest entries whose cumulative probability reaches the requested fraction. Reports always include full, target, retained and omitted mass plus request count.

A per-entry cutoff is not a retained-mass guarantee and is no longer a public scientific input.

## Mulliken and cube handoff

Mulliken and cube snippets carry zero-based `K_i` labels internally but write one-based FHI-aims cube k-points. Analysis validates every requested file before writing any derived result.

Mulliken analysis requires exact request/file cardinality, snippet-label/coordinate agreement, matching file k-point headers, disjoint active bands, atoms, orbital columns, per-state unit population and orbital-to-total closure. Missing or conflicting rows fail. Populations are divided by retained exciton mass, never silently renormalized by observed Mulliken totals; reported population sums expose numerical closure.

Average-density analysis requires exactly one finite, nonnegative, nonzero cube per request and identical shape, origin, voxel vectors, cell/PBC, atoms and positions. Density integration requires an explicit `bohr^-3` or `angstrom^-3` content unit because the cube format does not encode it reliably.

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

ExciView verifies discrete Parseval closure and divides the squared
two-particle amplitude by its BvK integral. The nodal guard compares that
integral to a cell average constructed from the orbital norms. Periodic
distance descriptors use a 27-neighbor Euclidean minimum-image search.

The conditional JSON identifies the source format and amplitude convention
and records the raw and normalized integrals, node-relative weight, Parseval
error, descriptors, units, and relative source SHA-256 hashes. The NPZ contains
`density`, `origin_angstrom`, `cell_angstrom`, `fixed_position_angstrom`,
`fixed_orbital_values`, `kpoints`, `atom_positions_angstrom`, `atom_numbers`,
and optional `amplitude` for the unnormalized contracted wavefunction.
The optional Gaussian cube always uses Bohr geometry and labels its density
unit in the header. The default is `bohr^-3`. Cropping preserves the density scale.

## Result serialization

Reciprocal-state, Mulliken, average-density and conditional-density analyses write a schema-versioned JSON commit record plus a compressed NPZ array payload. The JSON records the NPZ basename, keys and SHA-256 digest. Arrays must be finite and non-object. Existing outputs are protected unless replacement is explicitly requested. Optical spectra use atomic, self-describing CSV output.

## Fixture and redistribution tiers

- `tests/fixtures/synthetic_periodic/` is the tiny machine-only format/indexing/fail-closed fixture; its constant cube fields are not visualization examples.
- `examples/mulliken/` and `examples/average_density/` are independently authored synthetic MgO workflow examples with expected outputs. They are redistributable but are not FHI-aims output or physical benchmark data.
- `examples/conditional_density/` uses independently authored synthetic rock-salt LiF with complex Bloch cubes and a fixed-hole density.
- `validation/si-777-1v1c-average-density.json` hash-pins the real Euler BSE/cube/Mulliken golden artifact. The artifact remains controlled storage because the FHI-aims academic agreement does not expressly grant redistribution rights for generated outputs.

No FHI-aims-derived raw artifact is labeled publicly redistributable without written licensor guidance. ExciView code and the independently authored synthetic fixture use the OSI-approved BSD 3-Clause License; that license does not relicense FHI-aims or its generated artifacts.
