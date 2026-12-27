# Changelog

## [0.6.1] - 2026-12-26

- Limit the source distribution to the package and build metadata. Update
  PyPI project links, installation instructions and absolute README links
  for documentation, examples and images.
- Add OIDC Trusted Publishing to PyPI for stable GitHub releases, with
  manual runs for TestPyPI or PyPI.
- Update the showcase references to include [arXiv:2406.11122](https://arxiv.org/abs/2406.11122)
  for periodic BSE@GW and remove the Dynamical BSE entry.

## [0.6.0] - 2026-12-25

### Added

- Inspect runs with `exciview inspect`, stage ABACUS exports with
  `exciview stage`, and prepare or run `exciview mulliken` and
  `exciview average`. The interactive menu prints reusable batch commands.
- Match FHI-aims Mulliken files by k-point and density cubes by filename.
  Snippet commands now require `--force` to replace existing files.
- Analyze periodic LibBSE Full-BSE states with ABACUS orbitals. Export
  reciprocal-space reports, project Mulliken populations and compute average
  and conditional densities from complex cubes or `NaoProvider`. NTOs require
  TDA. Full-BSE amplitudes from `abacus_lr` remain inspection-only.
- Analyze real-time dynamical transition orbitals with `exciview-dto`,
  including a QBACH adapter for plane-wave runs.
- Run report, conditional, nto, dto, import, spectrum and validate through
  `exciview` or `python -m exciview`. All existing scripts remain available.
- Expose `load`, `load_states`, `reciprocal`, `conditional_density`, `nto`
  and `dto` directly from Python's `exciview` package on demand.

### Changed

- Run every analysis on Python and NumPy alone. The optional SciPy extra
  provides the sparse ELSI reader. Average-density grid geometry now uses
  CODATA 2018. The bundled cube files retain their original bytes.
- Replace the ASE-based cube helpers (`read_cube_grid`, `safe_read_cube`,
  `read_cube_data`, `write_cube`) with `read_cube_grid_fast` and
  `write_bvk_cube`. The reader returns the array and a `CubeHeader`.
- Default report retained mass to 0.99 and warn before overwriting an
  imported LibBSE archive.
- Ship the DTO tutorial figures as WebP with lossless population plots.

### Fixed

- Preserve dotted output prefixes such as `scan_0.5` across result bundles.
- Return a failure status for a missing run or invalid state in the menu
  and exit cleanly on end of input.
- Accept reordered regular k-point lists for spectra.

## [0.5.0] - 2026-12-17

### Added

- Compute LibBSE Full-BSE average densities and FHI-aims Mulliken projections
  using the D2 unrelaxed difference density (attachment and detachment)
  normalized by the promotion number.
- Run `exciview-report --bse-mode full` for LibBSE states to export
  `x_weights`, `y_weights`, `coefficients_y_*` and provenance metadata.
- Pre-fill the LibBSE prompts in `exciview` with `--spin` and `--bse-mode`.

### Changed

- Interactive menus 1–5 now accept LibBSE Full-BSE states alongside TDA.
  ABACUS projections, densities and reports explicitly reject Full-BSE/LR
  states with X/Y amplitudes.
- Adopt PEP 639 package metadata with `license = "BSD-3-Clause"`,
  `license-files = ["LICENSE"]` and `setuptools>=77`.

### Documentation

- Add a [user manual](docs/README.md) covering [theory](docs/theory.md),
  the [CLI](docs/cli-reference.md) and [natural transition orbitals](docs/nto.md).
- Redesign the README and Pages showcase with a custom SVG wordmark and
  data-flow diagrams.

## [0.4.0] - 2026-12-17

### Added

- Read native ABACUS complex orbital cubes, stage and validate LibRPA v0
  inputs, and compute Mulliken populations and diagonal average densities.
- Reassemble native ABACUS LR-TDDFT and internal BSE shards with layout,
  energy and norm checks. Internal BSE fields require conversion from
  `first_k` to native gauge. Full LR X/Y are for inspection only.
  The ordinary LR phase convention has synthetic test coverage only.
- Use `exciview-nto` across scalar TDA sources for per-k pair weights,
  coherent marginals and pair densities. Compare tied pairs as a subspace.
- Evaluate ABACUS numerical atomic orbitals directly from KS coefficients
  and radial tables (Route 2) for scalar TDA on a full, unshifted uniform
  k-mesh. This avoids exporting orbital cubes.

### Fixed

- Honor reduced ABACUS orbital headers, check restart sizes before
  loading coefficients and account for rounding in text restarts.
- Run example subprocesses against the checkout. Exercise dense ELSI
  loading without SciPy and test k-point indexing and band marginals.
- Exclude incomplete tests from the source distribution. CI checks both
  archives, installs a wheel rebuilt from source outside the checkout,
  verifies its version and checks all seven CLI entry points.

### Removed

- Retire the obsolete benchmark snapshot and research notes. The
  [data contract](docs/data-contract.md) records the spectrum convention.

## [0.3.1]

### Fixed

- Allow floating-point roundoff across architectures in the MgO and LiF
  example JSON regression tests. Keep exact checks for metadata and checksums.
- Pin Python 3.9 CI to Ubuntu 24.04.

## [0.3.0]

### Changed

- Use NumPy for native ELSI state loading and all core CLIs. Install the
  `ase` or `scipy` extras for average-density cube tools or the sparse ELSI API.
- Report reciprocal-space weights from native FHI-aims runs, LibBSE TDA
  directories, and LibBSE TDA archives. Flag near-degenerate companions.
  Label Mulliken and average-density bundles as diagonal-band approximations.
- Sum conditional intensities over selected degenerate states. The LiF
  example uses its three-state T1u subspace. Full-BSE bundles identify the
  transition-density intensity and record raw amplitude units.
- Use sliced FFTs to reduce peak BvK grid memory, stream selected NPZ states,
  and support state-subset imports and single-state cropped NPZ output.

### Fixed

- Use the causal, odd-symmetric Lorentzian absorption kernel. The positive
  energy spectral weight stays finite as the width goes to zero and agrees
  with the Gaussian kernel in that limit. Recompute spectra made with the
  earlier Lorentzian formula.
- Align the LibBSE reader with producer defaults, occupied-band and regular
  grid metadata, rank-file dimensions, and Full-BSE symplectic normalization.
- Restore the target Bloch phase after interpolation, compute Euclidean
  minimum images in skewed cells, and preserve atom counts at crop boundaries.
- Validate orbital norms, cube geometry, and scalar KS exports. Refuse to
  overwrite inputs even when replacing output files, and publish output
  bundles atomically.

## [0.2.1] - 2026-12-01

### Fixed

- Run GitHub Actions CI with Python 3.10–3.12 on Ubuntu 26.04 runners.
- Use `retained_mass=1.0` in the performance benchmark to include all cubes.

## [0.2.0] - 2026-12-01

### Added

- Import LibBSE runs with the NumPy-only `exciview.io.libbse` adapter and
  `exciview-import-libbse` CLI. The adapter handles TDA and full BSE
  (`X` and `Y`) amplitudes and uses `basis_identifies_aims` to resolve the
  native FHI-aims wavefunction gauge automatically.
- Compute coherent conditional densities with `exciview.analysis.conditional`,
  the `exciview-conditional` CLI, and interactive menus 6 and 7. The engine
  supports fixed-hole and fixed-electron modes, scattered 3D FFTs on the
  Born–von Karman grid, and real orbitals for molecular and Γ-only runs.
  It reconciles the complex-conjugate amplitude conventions of FHI-aims ELSI
  and LibBSE and uses a closed-form nodal guard with an `--offset` option to
  move the fixed point off a nodal plane.
- Compute periodic distance and centroid descriptors with a 27-neighbor
  Euclidean minimum-image search that preserves symmetry at Voronoi boundaries.
  Read and write `.cube` files with vectorized NumPy I/O, with `bohr^-3`
  as the default output density unit. Use `--source-root` to resolve and
  verify hashed inputs after relocating an archive.
- Run the rock-salt LiF conditional-density example offline using real
  2 × 2 × 2 data from ETH Euler. The dataset combines FHI-aims
  `libBSE_develop` with native `G0W0` and upstream `HGAQ/LibBSE` results.

### Changed

- The TDA-only analyses in interactive menus 1–5 reject full BSE inputs.

Thanks to Songrui Liu (HGAQ) for the upstream LibBSE producer interface and
conditional-density workflow contributions.

## [0.1.0]

### Added

- Analyze periodic FHI-aims BSE wavefunctions from ELSI inputs. Workflows
  include reciprocal-space weights, Mulliken populations, average exciton
  densities, optical spectra, and validation against hash-pinned manifests.
