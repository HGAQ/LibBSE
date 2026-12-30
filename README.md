<p align="center">
  <img src="docs/Logo.png" alt="LibBSE Logo" width="429">
</p>

# LibBSE

[中文说明](README_zh.md)

LibBSE solves the periodic Bethe–Salpeter equation on top of FHI-aims, ABACUS
and LibRPA output. It reads the ground-state data through LibRPA, builds the
BSE matrix with LibRI, diagonalizes the Tamm–Dancoff (TDA) and the full BSE
problem with ELPA, and computes velocity-gauge oscillator strengths and
spectra. It is licensed under the [GNU LGPLv3](LICENSE).

## Documentation

The user documentation is three HTML pages in [`docs/`](docs/). Open them in a
browser from a checkout (they need no server; formulas load KaTeX from a CDN).

| Page | What it is for |
| --- | --- |
| [`docs/build.html`](docs/build.html) | Building: dependencies, the two source trees, environment, the CMake commands for LibBSE and the standalone LibRPA driver, tests, common errors. |
| [`docs/workflow_guide.html`](docs/workflow_guide.html) | Interactive workflow: pick the DFT code, the GW source and the BSE mode; the page shows the input file, required and produced files of every step and generates `libbse.in`. |
| [`docs/manual.html`](docs/manual.html) | Reference for every `libbse.in` option (type, default, allowed values, what it does) and the output files. |

Runnable Si examples for all workflows are in [`examples/`](examples/README.md).

## Quick start

```sh
# build (see docs/build.html for the full flag list)
cmake -S . -B build -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_Fortran_COMPILER=mpifort \
  -DEXTERNAL_ELPA_DIR=$ELPA_PREFIX \
  -DCEREAL_INCLUDE_DIR=thirdparty/cereal-1.3.0/include \
  -DLIBRPA_INCLUDE_DIR=../LibRPA/include \
  -DLIBRI_INCLUDE_DIR=thirdparty/LibRI/include \
  -DLIBCOMM_INCLUDE_DIR=thirdparty/LibComm/include
cmake --build build -j 8
ctest --test-dir build --output-on-failure

# run: libbse.in is read from the current directory
cd examples/01_abacus_librpa_libbse
OMP_NUM_THREADS=4 mpirun -np 4 /path/to/LibBSE/build/LibBSE
```

The `LibBSE` executable reads input files through
[HGAQ/LibRPA_LibBSE](https://github.com/HGAQ/LibRPA_LibBSE/commit/7551e28df26175167eb2415e5dbbaf5bec7d1ce6).
The linked revision and the bundled LibRI were tested together. Supply the
source checkout via `LIBRPA_INCLUDE_DIR`.

## Finite exciton momentum

Add the following to `libbse.in` on a complete uniform BSE mesh with a
multiple of three points along the first reciprocal direction.

```text
bse_q 1/3 0 0
bse_tda tda
output_dir bse_q_third
```

[`bse_q`](docs/manual.html#bse_q) gives the exciton momentum in fractional
reciprocal coordinates. It defaults to zero and must permute the BSE mesh.
Use a separate output directory for each momentum.

At finite momentum the [`LibBSE` executable](driver/main.cpp) defaults to
static TDA. Set [`bse_tda full`](docs/manual.html#bse_tda) for the coupled
problem or `both` for both calculations. Interacting channels require batched
RI. The coupled solver uses distributed complex Hermitian ELPA and requires
a positive definite stability matrix. See `exciton_momentum.dat` for the
indices of $k$, $k+Q$ and, for a coupled run, $k-Q$. The driver skips
vertical spectra. Use ExciView only at $Q=0$ until it reads this momentum map.

The file-based driver uses the unscreened, truncated Coulomb interaction
$V_{\mathrm{cut}}(Q)$ for exchange, including at $Q=0$.
When interpolating from even grids, enable
[`bse_w_boundary_average`](docs/manual.html#bse_w_boundary_average) to
average the boundary images of $W(q)$ and $V_{\mathrm{cut}}(Q)$.

The [`MolecularLri` C++ API](src/bse/molecular_lri.h) provides the Hartree
and screened terms of both $A_Q$ and $B_Q$. Use `MomentumScope::paired`
and `set_momentum` to also build $A_{-Q}$ with the same transformed orbitals.
Use `InputSource::tensor_maps` when supplying all three tensor
maps to `initialize`. An empty `InputParameters::output_dir` disables
rank-local logging.

## Exciton analysis with ExciView

ExciView v0.5.0 computes conditional electron and hole densities from LibBSE
eigenvectors and FHI-aims cubes (TDA or full BSE) or ABACUS orbitals
(scalar TDA). It also analyzes Mulliken populations and scalar TDA natural
transition orbitals. Reports, Mulliken populations, and average densities
also support LibBSE full BSE. ExciView is
bundled under [`tools/ExciView/`](tools/ExciView/README.md)
([BSD 3-Clause](tools/ExciView/LICENSE)). Convert a finished run with

```sh
python3 tools/Formats/libbse_to_exciview.py RUN_DIR --v-start 4 --c-start 7 -o excitons.npz
```

Band indices are one based; use `--bse-mode full` for full-BSE output. See
[example 09](examples/09_libbse_exciview_analysis/README.md).

## Developer notes

- Tests: `ctest --test-dir build -LE 'integration|real_si'` runs the fast
  tests, `-L real_si` the bundled Si 2×2×2 run. The inventory is in
  [`regression_test/doc/UNIT_TESTS.md`](regression_test/doc/UNIT_TESTS.md).
- `ScopedTimer` prints wall/CPU time and the explicitly tracked array payload
  at scope exit. Pass the stage communicator as its fourth argument only when
  every rank enters the same scopes in the same order.
- Memory reports (decimal MB) cover registered arrays only, not process RSS:
  ELPA/BLAS/MPI workspaces and expression temporaries are not counted. Register
  a new array with `auto name_memory = watch_memory("name", name);` after it is
  allocated, keep the guard alive while the array is in use, and call
  `MemoryTracker::instance().checkpoint()` after major resizes.
