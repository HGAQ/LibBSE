# ABACUS exciton analysis

Requires scalar insulating runs (`nspin 1`, `kpar 1`, `symmetry -1`, full unshifted $\Gamma$-centered mesh, identical `KPT` for SCF and `get_wf`). Two routes are supported:

1. **LibBSE → ABACUS parity (TDA & Full-BSE):** reciprocal reports, Mulliken (`pbands1.xml`), average densities, and coherent conditional densities (Route 1 complex `.cube` files and Route 2 cube-free `abacus-nao` $+Y$) match FHI-aims. NTOs require TDA.
2. **Experimental native ABACUS LR / internal BSE (`--producer abacus-lr`):** TDA inspection, Mulliken, average, NTO, and conditional density; **native `abacus-lr` Full-BSE is inspection-only**.

ABACUS files index bands and k-points from **1**; ExciView states, k-points, and NTO pairs start at **0**. Complex cubes use `wfi<B>s1k<K>re.cube` and `wfi<B>s1k<K>im.cube` in $\mathrm{bohr}^{-3/2}$.

---

## Stage a solver view and an analysis view

For upstream `deepmodeling/abacus-develop` `.txt` exports, stage two fresh directories **after SCF and before LibRPA** (`python tools/stage_abacus_librpa.py` accepts identical flags):

```sh
exciview stage --scf OUT.scf --librpa OUT.librpa --solver solver --analysis analysis
```

- `solver` uses LibRPA's `abacus-legacy` preset (`fn_vxc_scf vxc_out`).
- `analysis` holds five-column `bz_sampling_out`, `band_out`, `KS_eigenvector_0.txt`, and `abacus_stage.json`. Keep raw files and mtimes; `energy_qp` must be newer than `abacus_stage.json`.

Validate `energy_qp` before LibBSE (example: 4 valence, 4 conduction bands):

```python
from exciview.io.abacus import read_stru_out
from exciview.io.abacus_binding import validate_energy_qp_strict

validate_energy_qp_strict(
    "energy_qp", "analysis/band_out", read_stru_out("solver/stru_out").kpoints,
    nocc=4, nvirt=4, newer_than="analysis/abacus_stage.json",
)
```

Each QP block starts at `ncore + 1` (default 1) and covers the active window (extra virtual bands up to the last KS band are checked against `band_out`; pass `nstates` for exact count). Point the ExciView copy of `libbse.in` at `input_dir = analysis`, `qp_data = energy_qp`, and the eigenpair `output_dir` with `input_format librpa`, `wavefunction_gauge native`, `bse_use_fine_kgrid 0`, `bse_tda tda|full|both`, and `bse_spin_types` matching `--spin`.

---

## Periodic LibBSE Full-BSE analysis

Directories default to TDA; pass `--bse-mode full` for Full-BSE `(X, Y)` outputs (including when `bse_tda both` was used):

```sh
exciview report run 0 out/report --bse-mode full --spin singlet --retained-mass 1
exciview conditional run --source run --state 0 --bse-mode full \
  --orbital-format abacus --orbitals OUT.get_wf --stru-out OUT.librpa/stru_out.txt \
  --binding-manifest binding.json --fix hole --atom 1 --output-prefix out/cube
exciview conditional run --source run --state 0 --bse-mode full \
  --orbital-format abacus-nao --orbitals solver --stru scf/STRU --grid 54 54 54 \
  --fix hole --atom 1 --output-prefix out/nao
```

Both routes coherently sum $X$ and band-reversed $+Y$ before normalizing over the BvK supercell (`--fix electron` gives the hole field). Match `--grid` to the SCF FFT grid and compare cubes and NAOs at a shared grid point (only cubes interpolate off-grid coordinates). Relocated NPZ archives require `--source-root`.

---

## Mulliken populations and average densities

Set `out_proj_band 1` during SCF for `pbands1.xml`. In Route 1 `get_wf`, set **`out_proj_band 0`** and export both components via `out_wfc_re_im` for all active bands and k-points (average and conditional reuse the same cubes; no `get_pchg` or FHI-aims snippet needed):

```sh
exciview mulliken run --source run --bse-mode full --pbands OUT.scf/pbands1.xml \
  --stru-out solver/stru_out --band-out analysis/band_out --output-prefix out/mlk
exciview average run --source run --bse-mode full --orbital-format abacus \
  --orbitals OUT.get_wf --stru-out solver/stru_out --output-prefix out/cube/avg
exciview average run --source run --bse-mode full --orbital-format abacus-nao \
  --orbitals solver --stru scf/STRU --grid 54 54 54 --output-prefix out/nao/avg
```

Use separate output directories for cube vs. NAO averages of the same state (`avg_{hole,elec}_state_<S>.cube` write beside `<prefix>`). ABACUS `average run` defaults output `--cube-unit` to `bohr^-3` (input cubes are fixed at `bohr^-3/2`; omit `--orbital-unit` for `abacus-nao`). Interactive `exciview run --bse-mode full --orbital-format abacus` (or `abacus-nao`) offers menu `2`, `4`, and `5`.

Python equivalent (Full-BSE state 0 with cubes):

```python
from exciview.analysis.conditional import load_conditional_state
from exciview.analysis.mulliken import analyze_abacus_mulliken
from exciview.analysis.volumetric import sum_abacus_average_density
from exciview.io.abacus import AbacusCubeProvider

state = load_conditional_state("run", 0, bse_mode="full")
stru = "OUT.librpa/stru_out.txt"
analyze_abacus_mulliken(state, "OUT.scf/pbands1.xml", stru, "analysis/band_out")
sum_abacus_average_density(state, AbacusCubeProvider("OUT.get_wf", stru, binding_manifest="binding.json"), density_unit="bohr^-3")
```

- `pbands1.xml` must pair with same-SCF `stru_out` and `band_out`: ExciView verifies mesh order, XML vs. `band_out` energies ($10^{-5}\text{ eV}$ or 6-digit rounding; equal spectra cannot detect swapped rows), and unit AO population sums ($10^{-5}$). CLI writes `<prefix>.{dat,json,npz}` (direct Python calls default the text summary to `exciton_analysis_state_<S>.dat`).
- Average densities require orbital norms within $10^{-3}$ of unity and use all active diagonal weights ($|X|^2$ for TDA; [D2 weights](data-contract.md#libbse-full-bse-averages) $(|X|^2+|Y|^2)/N_+$ for Full-BSE).

---

## Direct numerical atomic orbitals

`--orbital-format abacus-nao` (Route 2) evaluates Bloch orbitals directly from KS coefficients and radial `.orb` tables (up to $g$), avoiding per-band cube storage on dense meshes. Shared by `conditional`, `average`, and `nto` (TDA only):

- Keep `stru_out` and `band_out` with KS files or pass `--stru-out`/`--band-out`. Supports `Direct`, `Cartesian`, `Cartesian_au`, `Cartesian_angstrom` (`NUMERICAL_ORBITAL` resolves relative to `STRU`; override with repeatable `--orb SPECIES FILE`).
- Choose `--nao-source ks` (LibRPA KS files) or `dat`/`txt` (single-step complex `wfk*_nao` restarts); $\Gamma$-only real `wf_nao` requires `gamma-dat` or `gamma-txt`. Pass `--overlaps S.npy` (`(Nk, NAO, NAO)`) to check $C^\dagger S C = I$ without a grid-norm pass.
- Optional NAO binding manifests match exact `grid`, `origin_angstrom`, `dr_uniform`, `source`, and `sha256` (absolute paths) from a trusted `abacus_binding`.
- For large BvK supercells, pass `--crop-only --crop-cells 1 1 1` on a single state (NAO caps retained conditional arrays at 64 MiB and one complex BvK plane group at 16 MiB while preserving full-BvK normalization and Parseval checks).

---

## Coherent marginals and NTO pairs

Scalar **TDA only**:

```sh
exciview nto run --source run --state 0 --output-prefix out/s0 \
  --orbital-format abacus --orbitals OUT.get_wf --stru-out OUT.librpa/stru_out.txt \
  --binding-manifest binding.json --pair 0 0
```

Writes coherent primitive-cell marginals (`*.coherent.{hole,electron}.cube`) retaining interband $X^\dagger X$ / $X X^\dagger$ interference (primitive integral $W = \sum|X|^2$; divide by $N_k$ over the BvK cell) under the same binding checks as conditional density.

---

## Native LR-TDDFT and internal BSE

Point `--producer abacus-lr` at a completed `OUT.*` directory (`out_wfc_lr 1`, keeping `INPUT.info`, log, `KPT.info`/`kpts_coarse.dat`, energies, and all 1-based shards). Pass `--spin`, `--bse-mode`, `--lr-step N`, or `--kmesh` when needed. ABACUS `plot_istate` is 0-based; `st<N>` in `exc_cond_*_st<N>` is 1-based.

- Single-pool runs infer the row-major BLACS grid (`nb = 1`); custom/inherited grids take `--lr-layout layout.json` (e.g., `{"nprows":2,"npcols":3,"nb":2}`).
- **Hard boundary:** raw native `abacus-lr` Full-BSE `(X, Y)` is **inspection-only**.
- **Gauge:** internal BSE uses `first_k`; pass `--ks-dir solver` (`stru_out`, `band_out`, `KS_eigenvector_0.txt`) to convert TDA states to native gauge while keeping the original `rpa_outdir` exports or the job's `inputs.sha256` (or call `exciview.io.abacus_lr.convert_first_k_to_native`). Ordinary LR uses native coefficients (synthetic coverage only) and needs matching binary NAO restarts in `read_file_dir` (or the solve directory for KS-LR; `step<N>/` for stepped LR).

```sh
exciview inspect OUT.oracle --producer abacus-lr --ks-dir solver --state 1
exciview conditional run --source OUT.oracle --producer abacus-lr --state 1 \
  --ks-dir solver --orbital-format abacus --orbitals OUT.get_wf \
  --stru-out OUT.librpa/stru_out.txt --binding-manifest binding.json \
  --fix hole --atom 1 --output-prefix out/cond
```

Interactive `exciview OUT.oracle --producer abacus-lr --ks-dir solver` exposes menu `5`, `2`, and `4`; omit LibBSE control/echo files.

---

## Binding evidence

Without a manifest (or with `type_to_z` only), cube results record `abacus_binding.status = "incomplete"`. Paths resolve relative to the JSON (`lat0` in bohr; optional top-level `sha256` pins digests):

```json
{
  "type_to_z": {"1": "Si"}, "lat0": 10.2, "restart_dir": "OUT.scf",
  "files": {
    "scf_input": "scf/INPUT", "get_wf_input": "get_wf/INPUT",
    "scf_kpt": "scf/KPT", "get_wf_kpt": "get_wf/KPT",
    "scf_log": "OUT.scf/running_scf.log", "get_wf_log": "OUT.get_wf/running_get_wf.log",
    "echo": "libbse.log", "overlaps": "overlaps.npy", "points": "ao_points.json"
  }
}
```

Standalone `validate_binding(manifest, provider)` also requires `control`, `ks`, and `band_out` under `files`. `overlaps.npy` has shape `(Nk, NAO, NAO)`; `ao_points.json` maps 1-based `"k,band"` to `[ix, iy, iz, real, imag]` ($\mathrm{Å}^{-3/2}$) at $\ge 12$ distinct 0-based interior, boundary, and unwrapped translated points (including nontrivial non-$\Gamma$ translations).

- **G0** checks log tables and restarts; **G1** checks complex KS vectors and AO metric; **G2** checks orbital Gram matrices, half-voxel seams, and reference points. Failures raise errors; missing `points` leaves `incomplete`; `producer_verified` covers producer evidence only (leaving LibBSE's internal frame unverified).
- TRIM-only meshes ($\Gamma$-only or $\Gamma$-centered $2\times 2\times 2$) cannot verify Bloch phase sign; include a non-TRIM point such as $(1/3, 0, 0)$. Retained k representatives (e.g., $2/3$ vs. $-1/3$) can differ by $\sim 10^{-3}$ in off-grid interpolation on a 48-plane grid.
