# Natural transition orbitals (NTOs)

For a scalar TDA state, `exciview-nto` factors the canonical transition matrix at each k-point. State, k-point, and pair indices start at zero. Supported sources include an FHI-aims ELSI run, a LibBSE directory or NPZ archive, and [native ABACUS LR-TDDFT or internal BSE output](abacus.md#native-lr-tddft-and-internal-bse) with `--producer abacus-lr`.

## CLI usage

```sh
exciview-nto run --source RUN --state 1 --output-prefix out/s1
exciview-nto run --source RUN --state 1 --orbitals CUBES --pair 0 0 --output-prefix out/fields
```

## Outputs & conventions

- **NPZ archive:** stores ket coefficients, singular values $\sigma$, weights $\lambda = \sigma^2$, and weight fractions $\lambda / W$.
- **JSON summary:** records $W = \sum \lambda$, participation ratio $W^2 / \sum \lambda^2$, gauge, input hashes, and tied pairs as `[k, first, stop]` with exclusive `stop`. Compare the joint subspace within a tie. Zero-weight vectors are undefined, and rotating degenerate exciton states can change the NTOs of the selected state.
- **Gauge & real-space fields:** weights work with native, `first_k`, or unknown gauge. Real-space fields require matching native orbitals with norms within `0.001` of unity. With `--orbitals`, both `*.coherent.hole.cube` and `*.coherent.electron.cube` include interference between bands. Repeat `--pair K I` for unweighted pair densities; pair selection leaves the full marginals unchanged.
- **Units:** cube files default to Bohr⁻³; the Python API in `exciview.analysis.nto` returns densities in Å⁻³.

See also [Coherent marginals and NTO pairs (ABACUS)](abacus.md#coherent-marginals-and-nto-pairs) and the [data contract](data-contract.md).
