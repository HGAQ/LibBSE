# ExciView User Manual

**ExciView** is an open-source post-processing toolkit for Bethe–Salpeter equation (BSE) and linear-response TDDFT exciton wavefunctions from **FHI-aims**, **HGAQ/LibBSE**, and experimental **ABACUS** workflows.

## Contents

| Section | Guide | Scope |
| --- | --- | --- |
| **1. Overview & Quick Start** | [README.md](../README.md) | Installation (`pip install .` / `.[full]`), LiF benchmark, and interactive walkthrough |
| **2. Theory & Conventions** | [theory.md](theory.md) | Equations for coherent conditional density (TDA & Full-BSE), per-k NTOs, reciprocal/Mulliken marginals, optical spectra $\varepsilon_2(\omega)$, and unit conventions |
| **3. CLI Reference** | [cli-reference.md](cli-reference.md) | Complete flags, defaults, and outputs for all 7 ExciView commands |
| **4. FHI-aims & LibBSE Workflow** | [periodic-bse-workflow.md](periodic-bse-workflow.md) | End-to-end periodic BSE run directory preparation, spectra, reports, Mulliken, average cubes, and conditional density |
| **5. Natural Transition Orbitals** | [nto.md](nto.md) | Per-k SVD weights, tie groups, coherent marginals, and pair densities (`exciview-nto`) |
| **6. ABACUS Workflows (Experimental)** | [abacus.md](abacus.md) | LibRPA staging, native LR-TDDFT / internal BSE shards, Bloch cubes, and direct NAO evaluation (Route 2) |
| **7. Data Contract & Schemas** | [data-contract.md](data-contract.md) | Supported calculation boundaries, ELSI CSC binary layout, gauge rules, serialization, and LibBSE migration |
| **8. Offline Examples** | [examples/README.md](../examples/README.md) | Runnable offline packages with `input/`, `expected/`, and manifest hash validation |

## Recommended reading paths

- **First time running on FHI-aims or LibBSE:** start with [README.md Quick Start](../README.md#quick-start), then follow [periodic-bse-workflow.md](periodic-bse-workflow.md).
- **Analyzing excitons with NTOs or ABACUS:** read [nto.md](nto.md) and [abacus.md](abacus.md).
- **Checking equations, signs, gauges, or cube units:** consult [theory.md](theory.md) and [data-contract.md](data-contract.md).
- **Looking up a specific command-line flag:** jump directly to [cli-reference.md](cli-reference.md).
