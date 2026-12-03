# Phase 0–3 primary-source findings

Researched 2026-09-18 to constrain ExciView interfaces without guessing scientific semantics.

## Established

1. The official periodic-BSE tutorial names the ten transition file columns as excitation energy in eV plus real, imaginary and magnitude values for `S_x`, `S_y`, and `S_z`. Its plotting script uses the complex strengths to form a broadened dielectric response.
2. The pinned ELSI implementation defines the 16-word header and stream layout used by ExciView. Its dense sparse-file writer stores Fortran one-based column pointers and row indices; the paired reader indexes dense matrices directly with those values.
3. ELSI itself is BSD-3-Clause licensed.
4. The current FHI-aims academic agreement grants use rights under its terms but does not expressly grant redistribution rights for generated numeric outputs or species defaults.
5. JOSS requires open-source software under the OSI definition, and the OSI lists BSD-3-Clause as an approved license. ExciView therefore adopts BSD-3-Clause for its own code and independently authored fixture without relicensing FHI-aims materials.

## Not established

1. No located FHI-aims primary source states the dimensions, gauge and normalization of `S` sufficiently to derive a unique dimensionless per-state oscillator strength.
2. The tutorial's displayed analytic dielectric prefactor and accompanying Python implementation differ by a factor of four. ExciView retains the tested tutorial-code formula but does not describe it as the uniquely authoritative normalization.
3. No exact machine-readable official broadened Si spectrum or peak table was found for a strict physical golden tolerance.
4. The FHI-aims academic agreement does not expressly state generated-output redistribution rights. Written confirmation from the licensors is pending for the real LiF fixture.

## Design consequences

- Export raw complex `S` and `|S|²`; mark oscillator strength unavailable instead of inventing it.
- Keep spectrum parameters and normalization inputs explicit and record them in every result.
- Use an independently authored public contract fixture plus a hash-pinned private real golden artifact.
- Keep the real Si scissor-QP run labeled as a pipeline/indexing golden, not a published physical benchmark.
- Temporarily retain the 94 ETH Euler LiF calculation files in
  `examples/conditional_density/input/` pending written confirmation from
  the FHI-aims licensors. These are real calculation outputs. The LibBSE
  Stage 5 integration will correct its stale synthetic-data label.

## Primary sources

- [FHI-aims GW/BSE tutorial repository](https://gitlab.com/FHI-aims-club/tutorials/rpa-and-gw-for-molecules-and-solids)
- [FHI-aims Club periodic BSE tutorial](https://fhi-aims-club.gitlab.io/tutorials/rpa-and-gw-for-molecules-and-solids/Tutorials/Part-3/)
- [FHI-aims manual](https://fhi-aims.org/uploads/manual/index.html)
- [FHI-aims license portal](https://fhi-aims.org/get-the-code-menu/get-the-code)
- [ELSI source](https://github.com/ElectronicStructureLibrary/elsi-interface)
- [Pinned ELSI read/write source](https://github.com/ElectronicStructureLibrary/elsi-interface/blob/e27b7c925f30bc4486340e3cb6a32ffa4adc3de8/src/elsi_rw.f90)
- [Pinned ELSI constants](https://github.com/ElectronicStructureLibrary/elsi-interface/blob/e27b7c925f30bc4486340e3cb6a32ffa4adc3de8/src/elsi_constant.f90)
- [ELSI BSD-3-Clause license](https://github.com/ElectronicStructureLibrary/elsi-interface/blob/master/LICENSE)
- [JOSS submission requirements](https://joss.readthedocs.io/en/latest/submitting.html)
- [OSI BSD 3-Clause license](https://opensource.org/license/BSD-3-clause)
