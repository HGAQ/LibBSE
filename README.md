<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://ruiyiqm.github.io/ExciView/assets/v2/wordmark-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="https://ruiyiqm.github.io/ExciView/assets/v2/wordmark-light.svg" />
  <img src="https://ruiyiqm.github.io/ExciView/assets/v2/wordmark-light.svg" alt="ExciView" height="44" />
</picture>

[![CI status](https://img.shields.io/github/actions/workflow/status/ruiyiQM/ExciView/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/ruiyiQM/ExciView/actions/workflows/ci.yml)
[![Latest release](https://img.shields.io/github/v/release/ruiyiQM/ExciView?style=flat-square&color=1f4e79&label=release)](https://github.com/ruiyiQM/ExciView/releases)
[![Python >=3.9](https://img.shields.io/badge/python-%E2%89%A53.9-52525b?style=flat-square)](https://github.com/ruiyiQM/ExciView/blob/main/pyproject.toml)
[![BSD-3-Clause license](https://img.shields.io/badge/license-BSD--3--Clause-52525b?style=flat-square)](https://github.com/ruiyiQM/ExciView/blob/main/LICENSE)

[Showcase](https://ruiyiqm.github.io/ExciView/) &middot; [Manual](https://github.com/ruiyiQM/ExciView/blob/main/docs/README.md) &middot; [Quick Start](#quick-start) &middot; [Workflow](#workflow) &middot; [Capabilities](#capabilities) &middot; [Examples](#examples) &middot; [References](#references)

ExciView analyzes Bethe–Salpeter equation (BSE) excitons and natural transition orbitals (NTOs) from **FHI-aims**, **HGAQ/LibBSE** (FHI-aims and periodic ABACUS orbitals), and experimental native **[ABACUS LR-TDDFT / internal BSE](https://github.com/ruiyiQM/ExciView/blob/main/docs/abacus.md)** runs, plus real-time TDDFT dynamical transition orbitals (DTOs) from **PySCF** or **QBACH**. All core analyses run on **Python ≥ 3.9 and NumPy only** (no ASE or SciPy required). Use ExciView standalone or inside [HGAQ/LibBSE](https://github.com/HGAQ/LibBSE/tree/main/examples/09_libbse_exciview_analysis).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://ruiyiqm.github.io/ExciView/assets/v2/lif-conditional-hero-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="https://ruiyiqm.github.io/ExciView/assets/v2/lif-conditional-hero-light.png" />
  <img src="https://ruiyiqm.github.io/ExciView/assets/v2/lif-conditional-hero-light.png" alt="Coherent conditional electron density of rock-salt LiF on the (001) plane" width="540" />
</picture>

<sub>Coherent conditional electron density of rock-salt LiF on the (001) plane (FHI-aims G₀W₀ + LibBSE; <a href="https://github.com/ruiyiQM/ExciView/tree/main/examples/conditional_density/">dataset</a> &middot; <a href="https://github.com/ruiyiQM/ExciView/blob/main/docs/assets/generate_hero.py">script</a>).</sub>

## Quick Start

Install ExciView from PyPI using pip.

```sh
python -m pip install exciview
```

To install from a source checkout, run `python -m pip install .` in the repository root.

The examples use data in the [GitHub repository](https://github.com/ruiyiQM/ExciView). Run the following commands from the repository root to inspect the rock-salt LiF Full-BSE dataset, export state 0 weights, and compute the conditional electron density with the hole fixed on an F 2p lobe (atom 2).

```sh
run=examples/conditional_density/input
exciview inspect "$run" --bse-mode full
exciview report "$run" 0 out/lif --bse-mode full
exciview conditional run --source "$run" --orbitals "$run/aims_export" \
  --states 0 1 2 --fix hole --atom 2 --offset 0.25 0 0 --bse-mode full \
  --output-prefix out/lif-density --write-cube --crop-cells 2 2 2
```

Open `out/lif-density.cube` in VESTA; `.json` and `.npz` store metadata and full Born–von Kármán arrays. States, k-points, and NTO pairs are **0-based**; bands and atoms are **1-based**. Try [Mulliken](https://github.com/ruiyiQM/ExciView/blob/main/examples/mulliken/README.md) and [average densities](https://github.com/ruiyiQM/ExciView/blob/main/docs/tutorials/average-density.md) on bundled synthetic MgO:

```sh
exciview mulliken run --source examples/mulliken/input --output-prefix out/mulliken
exciview average run --source examples/average_density/input \
  --orbitals examples/average_density/input --cube-unit bohr^-3 --output-prefix out/average-density
```

Run `exciview RUN_DIR` (e.g., `exciview run`) for the interactive 0–7 menu, which prints each equivalent batch command. Every subcommand also runs as `python -m exciview <cmd>`, and all 8 console scripts (`exciview` and 7 `exciview-*` aliases) remain permanent without deprecation warnings.

<details>
<summary>Alternative installs &amp; tests</summary>

- Install the latest source with `python -m pip install git+https://github.com/ruiyiQM/ExciView.git`.
- **Editable / Release:** `python -m pip install -e .` or install a wheel/tarball from [GitHub Releases](https://github.com/ruiyiQM/ExciView/releases).
- **Optional sparse ELSI reader:** `python -m pip install "exciview[scipy]"` (`full` aliases `scipy`). Core analyses need NumPy only.
- **Test suite:** `python -m unittest discover -s tests -v`
- **Inside HGAQ/LibBSE:** `bash examples/09_libbse_exciview_analysis/run_examples.sh`

</details>

## Workflow

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://ruiyiqm.github.io/ExciView/assets/v2/workflow-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="https://ruiyiqm.github.io/ExciView/assets/v2/workflow-light.svg" />
  <img src="https://ruiyiqm.github.io/ExciView/assets/v2/workflow-light.svg" alt="ExciView workflows for periodic BSE/LR-TDDFT exciton analysis and real-time TDDFT dynamical transition orbitals (DTOs)" width="100%" />
</picture>

## Capabilities

- **Inspect & stage (`exciview inspect`, `exciview stage`):** summarize states, k-mesh, degeneracies, and stage ABACUS LibRPA exports.
- **[Reciprocal reports](https://github.com/ruiyiQM/ExciView/blob/main/docs/periodic-bse-workflow.md#3-export-an-exciton-result) (`exciview report`):** k-point/band marginals and JSON/NPZ bundles from FHI-aims (TDA) or LibBSE (TDA & Full-BSE).
- **[Mulliken projections](https://github.com/ruiyiQM/ExciView/blob/main/examples/mulliken/README.md) (`exciview mulliken prepare|run`):** retained-mass atomic and angular-momentum populations from FHI-aims or ABACUS (`pbands1.xml`).
- **[Average densities](https://github.com/ruiyiQM/ExciView/blob/main/docs/tutorials/average-density.md) (`exciview average prepare|run`):** incoherent hole/electron `.cube` volumes from FHI-aims cubes, ABACUS cubes, or direct NAOs.
- **[Conditional density](https://github.com/ruiyiQM/ExciView/blob/main/docs/periodic-bse-workflow.md#7-compute-a-conditional-density) (`exciview conditional prepare|validate|run`):** coherent 3D FFT fixed-hole/fixed-electron densities (TDA & Full-BSE).
- **[Natural transition orbitals](https://github.com/ruiyiQM/ExciView/blob/main/docs/nto.md) (`exciview nto run`):** per-k SVD weights, coherent marginals, and pair densities (**TDA only**).
- **[Optical spectra](https://github.com/ruiyiQM/ExciView/blob/main/docs/periodic-bse-workflow.md#2-export-a-spectrum) (`exciview spectrum`):** broadened ε₂(ω) CSV from FHI-aims ELSI dipoles.
- **[Dynamical transition orbitals](https://github.com/ruiyiQM/ExciView/blob/main/docs/dto.md) (`exciview dto run|import-qbach`):** real-time occupied-subspace DTOs (PySCF NPZ) and read-only QBACH import.
- **Archive & validate (`exciview import`, `exciview validate`):** gather LibBSE MPI shards into `.npz`; check FHI-aims golden manifests.

**Scope & hard boundaries:** Periodic LibBSE→ABACUS TDA and Full-BSE runs (native gauge, full unshifted scalar SCF mesh, `bse_use_fine_kgrid 0`) match FHI-aims across reports, Mulliken, average densities, and conditional densities (both `.cube` and cube-free [direct NAOs](https://github.com/ruiyiQM/ExciView/blob/main/docs/abacus.md#direct-numerical-atomic-orbitals) with +*Y*). Full-BSE diagonal averages use [unrelaxed D2 weights](https://github.com/ruiyiQM/ExciView/blob/main/docs/data-contract.md#libbse-full-bse-averages). Three hard limits: **(1)** NTOs require **TDA**; **(2)** FHI-aims uses **`.cube` files only** (no `NaoProvider`); **(3)** native ABACUS `abacus-lr` Full-BSE is **inspection-only**.

## Python API

```python
import exciview

state = exciview.load("examples/conditional_density/input", 0)
k_weights = exciview.reciprocal(state)["k_weights"]
nto_result = exciview.nto(state)
```

Lazy top-level helpers expose `load`, `load_states`, `reciprocal`, `conditional_density`, `nto`, and `dto` (plus `ExcitonState`, `KPoint`, `RunMetadata`). For Python Mulliken or average-density calls, import `exciview.analysis.mulliken` or `exciview.analysis.volumetric`.

## Examples

- **[Conditional density](https://github.com/ruiyiQM/ExciView/blob/main/examples/conditional_density/README.md)** — ETH Euler rock-salt LiF (`python examples/conditional_density/run.py /tmp/exciview-lif`)
- **[Mulliken](https://github.com/ruiyiQM/ExciView/blob/main/examples/mulliken/README.md)** & **[Average density](https://github.com/ruiyiQM/ExciView/blob/main/examples/average_density/README.md)** — synthetic MgO (`run.py` in each folder)
- **[Real-time DTOs](https://github.com/ruiyiQM/ExciView/blob/main/examples/dto_benzene/README.md)** — PySCF benzene kicks & bare proton (needs `pyscf` and `scipy`)

## Documentation

- **[User Manual](https://github.com/ruiyiQM/ExciView/blob/main/docs/README.md)** &middot; **[CLI Reference (11 subcommands + 8 scripts)](https://github.com/ruiyiQM/ExciView/blob/main/docs/cli-reference.md)**
- **Tutorials:** [Average densities](https://github.com/ruiyiQM/ExciView/blob/main/docs/tutorials/average-density.md) &middot; [Real-time DTOs](https://github.com/ruiyiQM/ExciView/blob/main/docs/tutorials/dto.md)
- **Guides:** [FHI-aims / LibBSE workflow](https://github.com/ruiyiQM/ExciView/blob/main/docs/periodic-bse-workflow.md) &middot; [ABACUS & direct NAOs](https://github.com/ruiyiQM/ExciView/blob/main/docs/abacus.md) &middot; [NTOs](https://github.com/ruiyiQM/ExciView/blob/main/docs/nto.md) &middot; [DTOs](https://github.com/ruiyiQM/ExciView/blob/main/docs/dto.md)
- **Reference:** [Theory & units](https://github.com/ruiyiQM/ExciView/blob/main/docs/theory.md) &middot; [Data contract](https://github.com/ruiyiQM/ExciView/blob/main/docs/data-contract.md) &middot; [Examples](https://github.com/ruiyiQM/ExciView/blob/main/examples/README.md) &middot; [Changelog](https://github.com/ruiyiQM/ExciView/blob/main/CHANGELOG.md)

## References

- R. Zhou and Y. Kanai, *J. Chem. Phys.* **154**, 054107 (2021). [DOI: 10.1063/5.0035435](https://doi.org/10.1063/5.0035435)
- S. Bhattacharya, J. Xu, R. Zhou, and Y. Kanai, *J. Phys. Chem. Lett.* **17**, 1419–1427 (2026). [DOI: 10.1021/acs.jpclett.5c03515](https://doi.org/10.1021/acs.jpclett.5c03515) &middot; [arXiv:2602.07791](https://arxiv.org/abs/2602.07791)
- *LibBSE* — periodic BSE solver with integrated `ExciView` ([HGAQ/LibBSE](https://github.com/HGAQ/LibBSE)). *Manuscript in preparation.*

## License & Acknowledgments

Thanks to **Songrui Liu** ([HGAQ/LibBSE](https://github.com/HGAQ/LibBSE)) for the LibBSE eigenvector format and early conditional-density prototype. [BSD 3-Clause License](https://github.com/ruiyiQM/ExciView/blob/main/LICENSE).

<details>
<summary>BibTeX citation</summary>

```bibtex
@software{zhou_exciview,
  author  = {Zhou, Ruiyi},
  title   = {ExciView: Bethe--Salpeter Equation Exciton Wavefunction Analysis},
  version = {<release-tag>},
  url     = {https://github.com/ruiyiQM/ExciView}
}
```

</details>
