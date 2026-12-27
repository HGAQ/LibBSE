# ExciView User Manual

Pure-Python + NumPy post-processing for periodic BSE excitons (**FHI-aims**, **HGAQ/LibBSE** with FHI-aims or ABACUS orbitals, experimental native **ABACUS LR/BSE**) and real-time TDDFT **DTOs** (**PySCF**, **QBACH**).

## What do you want to know?

| Goal | Command |
| --- | --- |
| Inspect states, k-mesh, and files | `exciview inspect RUN` |
| Stage ABACUS LibRPA exports | `exciview stage --scf OUT.scf --librpa OUT.librpa --solver solver --analysis analysis` |
| Dominant k-points and transitions | `exciview report RUN 0 out/state` |
| Atomic / orbital Mulliken character | `exciview mulliken run --source RUN --files DIR --output-prefix out/mlk` |
| Incoherent average densities | `exciview average run --source RUN --orbitals DIR --cube-unit bohr^-3` |
| Coherent conditional density | `exciview conditional run --source RUN --orbitals DIR --state 0 --atom 1` |
| Per-k NTO pairs (TDA only) | `exciview nto run --source RUN --state 0 --output-prefix out/pairs` |
| Broadened $\varepsilon_2(\omega)$ CSV | `exciview spectrum RUN out/spec.csv --broadening lorentzian --width 0.2 --energy-min 0 --energy-max 10 --axis x` |
| Real-time TDDFT DTOs | `exciview dto run --source traj.npz --output-prefix out/dto` |

All 11 subcommands also run via `python -m exciview <cmd>`; `exciview RUN` opens the 0–7 interactive menu. See [CLI Reference](cli-reference.md) for flags and all 8 permanent console scripts.

## Tutorials

- **[Average Exciton Densities](tutorials/average-density.md)** — MgO warm-up, FHI-aims/LibBSE TDA & Full-BSE cubes, ABACUS route, VESTA
- **[Real-Time DTOs](tutorials/dto.md)** — PySCF benzene kicks & passing proton, QBACH import, VESTA

## Contents

| Guide | Scope |
| --- | --- |
| [README.md](../README.md) | Pure-NumPy install, 2-minute Quick Start, boundaries, Python API |
| [theory.md](theory.md) | Equations for conditional density, NTOs, D2 averages, $\varepsilon_2(\omega)$, units |
| [cli-reference.md](cli-reference.md) | All 11 subcommands, flags, defaults, 8 console scripts, menu |
| [periodic-bse-workflow.md](periodic-bse-workflow.md) | End-to-end FHI-aims & LibBSE recipes and troubleshooting |
| [nto.md](nto.md) | TDA per-k SVD weights, tie groups, coherent marginals |
| [abacus.md](abacus.md) | LibRPA staging, LibBSE Full-BSE parity (cubes & NAOs), native LR, binding |
| [data-contract.md](data-contract.md) | Boundaries, ELSI layout, Full-BSE D2 keys, schemas, licenses |
| [dto.md](dto.md) | Residual-SVD principal angles, Input NPZ v1, QBACH import |
| [examples/README.md](../examples/README.md) | Offline MgO and rock-salt LiF examples |

## Recommended reading paths

- **New FHI-aims / LibBSE user:** [Quick Start](../README.md#quick-start) → [periodic-bse-workflow.md](periodic-bse-workflow.md)
- **ABACUS or NTOs:** [abacus.md](abacus.md) and [nto.md](nto.md)
- **Real-time TDDFT:** [DTO tutorial](tutorials/dto.md) → [dto.md](dto.md)
- **Equations, units, or schemas:** [theory.md](theory.md) and [data-contract.md](data-contract.md)
