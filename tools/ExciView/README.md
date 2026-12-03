# <img src="docs/assets/exciview-emblem.svg" width="26" valign="middle" alt="" /> ExciView

[![CI status](https://img.shields.io/github/actions/workflow/status/ruiyiQM/ExciView/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/ruiyiQM/ExciView/actions/workflows/ci.yml)
[![Latest release](https://img.shields.io/github/v/release/ruiyiQM/ExciView?style=flat-square&color=1f4e79&label=release)](https://github.com/ruiyiQM/ExciView/releases)
[![Python >=3.9](https://img.shields.io/badge/python-%E2%89%A53.9-52525b?style=flat-square)](pyproject.toml)
[![BSD-3-Clause license](https://img.shields.io/badge/license-BSD--3--Clause-52525b?style=flat-square)](LICENSE)

[Workflow](#workflow) &middot; [Capabilities](#capabilities) &middot; [Quick Start](#quick-start) &middot; [Examples](#examples) &middot; [Documentation](#documentation)

Bethe–Salpeter equation (BSE) exciton wavefunction analysis for **FHI-aims** and **LibBSE** — from broadened optical spectra and reciprocal-space weights to coherent real-space conditional densities. Use ExciView standalone or via the release-pinned subtree integrated in [HGAQ/LibBSE](https://github.com/HGAQ/LibBSE/tree/main/examples/09_libbse_exciview_analysis).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://ruiyiqm.github.io/ExciView/assets/v2/lif-conditional-hero-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="https://ruiyiqm.github.io/ExciView/assets/v2/lif-conditional-hero-light.png" />
  <img src="https://ruiyiqm.github.io/ExciView/assets/v2/lif-conditional-hero-light.png" alt="Coherent conditional electron density of rock-salt LiF on the (001) plane" width="540" />
</picture>

<sub>Coherent conditional electron density of rock-salt LiF on the (001) plane (FHI-aims G₀W₀ + LibBSE; <a href="examples/conditional_density/">dataset</a> &middot; <a href="docs/assets/generate_hero.py">script</a>).</sub>

## Workflow

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/workflow-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/workflow-light.svg" />
  <img src="docs/assets/workflow-light.svg" alt="ExciView workflow from FHI-aims and HGAQ/LibBSE to spectra, weights, average densities, and conditional density" width="100%" />
</picture>

## Capabilities

- **Absorption spectra** — Broadened ε₂ CSV spectra from FHI-aims ELSI TDA transition dipoles (`exciview-spectrum`).
- **Reciprocal-space weights & reports** — k-point and band marginals, dominant transitions, and JSON/NPZ state bundles from ELSI or LibBSE TDA (`exciview-report`, menu 5).
- **Mulliken projections** — Retained-mass-normalized atomic and orbital populations from FHI-aims outputs (menus 1–2).
- **Average densities** — Incoherent hole and electron `.cube` volumes from matched `eigenstate_density` grids (menus 3–4).
- **Conditional density & LibBSE import** — Coherent fixed-hole or fixed-electron 3D FFT `.npz` / `.cube` densities and validated MPI rank import for TDA and Full-BSE `(X, Y)` amplitudes (`exciview-conditional`, `exciview-import-libbse`, menus 6–7).

Menus **1–5** accept TDA inputs only; conditional density supports both TDA and Full-BSE `(X, Y)` amplitudes using native-gauge scalar orbital cubes ([data contract](docs/data-contract.md)).

## Quick Start

Install ExciView (Python ≥ 3.9), run the offline rock-salt LiF Full-BSE conditional density example, and verify the test suite:

```sh
python -m pip install .

exciview-conditional run \
  --source examples/conditional_density/input \
  --orbitals examples/conditional_density/input/aims_export \
  --states 0 1 2 --fix hole --atom 2 --offset 0.25 0 0 \
  --spin singlet --bse-mode full --v-start 4 --c-start 7 \
  --output-prefix /tmp/lif-conditional --write-cube --crop-cells 2 2 2

python -m unittest discover -s tests
```

<details>
<summary>Alternative installs &amp; native FHI-aims walkthrough</summary>

- **Editable or GitHub install:** `python -m pip install -e .` or `python -m pip install git+https://github.com/ruiyiQM/ExciView.git`
- **Dependencies:** `python -m pip install .` installs the NumPy-only core. `python -m pip install ".[full]"` adds ASE for average-density cubes and SciPy for the sparse ELSI API.
- **Inside HGAQ/LibBSE:** `bash examples/09_libbse_exciview_analysis/run_examples.sh` (pass `--numpy-only` for LiF conditional density only)
- **Native FHI-aims ELSI walkthrough** (`tests/fixtures/synthetic_periodic` — in interactive `exciview`, select state `0` and menu `5`, which is read-only and requires no orbital cubes, then `0` to exit):

```sh
aims=tests/fixtures/synthetic_periodic
out=$(mktemp -d)
exciview "$aims"
exciview-report "$aims" 0 "$out/state-0" --retained-mass 0.99
exciview-spectrum "$aims" "$out/spectrum.csv" --broadening lorentzian --width 0.20 --energy-min 0 --energy-max 10 --step 0.01 --axis x
```

</details>

## Examples

- **[Conditional density](examples/conditional_density/README.md)** — Real ETH Euler rock-salt LiF (`python examples/conditional_density/run.py /tmp/exciview-lif`).
- **[Mulliken projections](examples/mulliken/README.md)** — Synthetic MgO (`python examples/mulliken/run.py /tmp/exciview-mgo-mulliken`).
- **[Average density](examples/average_density/README.md)** — Synthetic MgO (`python examples/average_density/run.py /tmp/exciview-mgo-density`).

## Documentation

- [Periodic BSE workflow & orbital export](docs/periodic-bse-workflow.md)
- [Data contract, units & schemas](docs/data-contract.md)
- [Examples index](examples/README.md) &middot; [Release history](CHANGELOG.md)
- [Test suite](tests/) &middot; [Si validation manifest](validation/si-777-1v1c-average-density.json)

## License & Acknowledgments

Thanks to **Songrui Liu** ([HGAQ/LibBSE](https://github.com/HGAQ/LibBSE)) for the LibBSE eigenvector format and early conditional-density prototype. Distributed under the [BSD 3-Clause License](LICENSE).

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
