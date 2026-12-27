# Natural transition orbitals (NTOs)

For a scalar **TDA** exciton state, `exciview nto` (alias `exciview-nto`) performs a per-k reduced SVD of the canonical transition matrix. **NTOs require TDA**; Full-BSE is rejected. State, k-point, and pair indices are **0-based**. Sources: FHI-aims ELSI, LibBSE directories/NPZ archives, and [native ABACUS LR/internal BSE](abacus.md#native-lr-tddft-and-internal-bse) (`--producer abacus-lr`).

## CLI usage

```sh
exciview nto run --source RUN --state 0 --output-prefix out/s0
exciview nto run --source RUN --state 0 --orbitals CUBES --pair 0 0 --output-prefix out/fields
```

For the first command, replace `RUN` with `examples/conditional_density/input`. The bundled LiF cubes are too coarse for the NTO orbital norm check. For the second command, supply a TDA run and matching native-gauge cubes on a finer grid.

## Outputs & conventions

- **NPZ:** ket coefficients, singular values $\sigma$, weights $\lambda = \sigma^2$, fractions $\lambda/W$.
- **JSON:** $W = \sum\lambda$, participation ratio $W^2/\sum\lambda^2$, gauge, SHA-256 digests, and half-open degenerate tie groups `[k, first, stop]` (only the joint subspace is invariant; degenerate exciton rotations change single-state NTOs).
- **Fields (`--orbitals`):** weights accept any gauge; fields require `native` gauge with orbital norms within `1e-3` of unity and write coherent primitive-cell marginals (`*.coherent.{hole,electron}.cube`). Repeatable `--pair K I` adds unweighted pair cubes without altering marginals.
- **Units:** cubes default to `bohr^-3`; `exciview.analysis.nto` returns $\mathrm{Å}^{-3}$.

See [Theory](theory.md#3-natural-transition-orbitals-ntos), [ABACUS NTOs](abacus.md#coherent-marginals-and-nto-pairs), and [Data contract](data-contract.md).
