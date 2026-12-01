# Changelog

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
