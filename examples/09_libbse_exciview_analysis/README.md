# Analyze LibBSE Excitons with ExciView

ExciView analyzes LibBSE eigenstates in reciprocal space, by atomic orbital (Mulliken projections), and in real space (average hole/electron densities and coherent conditional densities). All core analyses run on **Python ≥ 3.9 and NumPy only** (no ASE or SciPy required).

## Bundled offline examples

Runnable examples ship in `tools/ExciView/examples/`:
- [Synthetic MgO Mulliken populations](../../tools/ExciView/examples/mulliken/README.md)
- [Synthetic MgO average hole and electron densities](../../tools/ExciView/examples/average_density/README.md)
- [Rock-salt LiF conditional electron density (2×2×2 mesh, ETH Euler)](../../tools/ExciView/examples/conditional_density/README.md)

Run from the LibBSE root with Python and NumPy:

```sh
bash examples/09_libbse_exciview_analysis/run_examples.sh /tmp/libbse-exciview-full
```

Pass `--numpy-only` to run only the LiF conditional-density check (averaging the threefold $T_{1u}$ degenerate manifold, states `0 1 2`, RMS electron–hole distance `2.018 Å`) and skip the synthetic MgO examples. Both modes verify reference outputs, compute TDA NTO weights, and check a full-BSE report for LiF state `0`. Omit the output path to use a temporary directory.

Install the bundled package:

```sh
python3 -m pip install "$LIBBSE_ROOT/tools/ExciView"
```

For a standalone installation from PyPI, run `pip install exciview` or pin this release with `pip install exciview==0.6.1`.

Commands below use unified `exciview <subcommand>` (`python3 -m exciview <subcommand>`). Standalone `exciview-*` scripts, `tools/stage_abacus_librpa.py`, and the `exciview run` interactive menu remain permanently backward-compatible. States, k-points, and NTO pairs are **0-based**; bands and atoms are **1-based**.

---

## ABACUS → LibRPA → LibBSE → ExciView

Periodic LibBSE analyses on ABACUS support **both TDA and full-BSE** across reciprocal reports, Mulliken (`pbands1.xml`), average hole/electron densities, and coherent conditional densities (both exported complex Bloch `.cube` files and cube-free direct NAOs). NTOs require TDA.

Start from a fresh copy of [example 01](../01_abacus_librpa_libbse/README.md), set `LIBBSE_ROOT`, and apply [abacus_input_snippet.in](abacus_input_snippet.in) (`nspin 1`, `gamma_only 0`, `symmetry -1`, `kpar 1`, complete unshifted $\Gamma$-centered regular SCF k-mesh; for Si, bands `1–4` occupied and `5–8` virtual). In `libbse.in`, **replace** `wavefunction_gauge first_k` with `wavefunction_gauge native` and set `out_bse_eigenvectors true` before solving (changing the gauge label after the solve invalidates the orbital phases); keep `input_format librpa`, `bse_use_fine_kgrid 0`, `bse_spin_types singlet`, and `bse_tda` set to `tda`, `full`, or `both`.

### 1. Stage solver and analysis views

For patched example 01 builds, point `run/libbse.in` at the directory holding `band_out`, `KS_eigenvector_0.txt`, and five-column `bz_sampling_out` (absolute paths for `input_dir`, `qp_data`, `output_dir`; keep original control/echo; set `structure=OUT.librpa/stru_out`). In the commands below, `analysis` denotes your analysis input directory.

For upstream `deepmodeling/abacus-develop` `.txt` exports, stage two fresh directories **after SCF and before LibRPA**:

```sh
exciview stage --scf OUT.scf --librpa OUT.librpa --solver solver --analysis analysis
```

*(Backward-compatible script: `python3 "$LIBBSE_ROOT/tools/ExciView/tools/stage_abacus_librpa.py"`.)* Staging reads `OUT.scf/eband_vxc.txt` (stripping leading `#` headers and verifying dimensions and Ha/eV pairs; if your file is `vxc_out.dat`, copy it to `eband_vxc.txt` in a separate `--scf` directory only if the format is identical). Use `input_dir = solver` and `fn_vxc_scf = vxc_out` in `librpa.in`, run LibRPA and LibBSE against `solver`, then point the ExciView `libbse.in` copy at `input_dir = analysis` and set `structure=solver/stru_out`. See [ABACUS staging and QP checks](../../tools/ExciView/docs/abacus.md#stage-a-solver-view-and-an-analysis-view).

### 2. Inspect, report, Mulliken, and average densities

Omit `--bse-mode full` for TDA; include it for full-BSE (including when `bse_tda both` was used):

```sh
exciview inspect run --bse-mode full
exciview report run 0 out/si-report --bse-mode full --retained-mass 0.99

# Mulliken projections (requires out_proj_band 1 in SCF; writes .dat, .json, .npz):
exciview mulliken run --source run --state 0 --bse-mode full \
  --pbands OUT.scf/pbands1.xml --stru-out "$structure" \
  --band-out analysis/band_out --output-prefix out/si-mulliken

# Average hole/electron densities — Route 2 (direct NAOs, no orbital cubes) or Route 1 (complex cubes):
exciview average run --source run --state 0 --bse-mode full \
  --orbital-format abacus-nao --orbitals analysis --nao-source ks \
  --stru STRU --stru-out "$structure" --grid 54 54 54 --output-prefix out/nao-avg/avg

exciview average run --source run --state 0 --bse-mode full \
  --orbital-format abacus --orbitals OUT.get_wf \
  --stru-out "$structure" --output-prefix out/cube-avg/avg
```

ABACUS `average run` defaults output `--cube-unit` to `bohr^-3` (use separate folders for cube vs. NAO outputs). Interactive `exciview run --orbital-format abacus` (or `abacus-nao`) remains available (menu `2` Mulliken, `4` average, `5` reciprocal) and prints each batch command.

### 3. Coherent conditional density (Route 2 direct NAOs or Route 1 cubes)

**Route 2 — direct from KS coefficients and radial NAO basis functions (recommended on dense meshes):** keep `STRU` and `.orb` files. Works for both TDA and full-BSE ($+Y$ included). Use `--orbitals OUT.scf --nao-source dat` for `wfk*_nao.dat` restarts (`out_wfc_lcao 2`), or `--orbitals analysis --nao-source ks` for staged KS files:

```sh
exciview conditional run --source run --state 0 --bse-mode full \
  --orbital-format abacus-nao --orbitals OUT.scf --nao-source dat \
  --stru STRU --stru-out "$structure" --band-out analysis/band_out \
  --grid 54 54 54 --fix hole --atom 1 --offset 0.25 0 0 \
  --output-prefix out/si-nao --write-cube
```

**Route 1 — exported complex Bloch `.cube` files:** in a separate `get_wf` run (`init_wfc file binary`, `symmetry -1`, `out_proj_band 0`, identical `KPT`), export real and imaginary cubes for all active bands and k-points (`out_wfc_re_im`):

```sh
exciview conditional run --source run --state 0 --bse-mode full \
  --orbital-format abacus --orbitals OUT.get_wf --stru-out "$structure" \
  --fix hole --atom 1 --offset 0.25 0 0 --output-prefix out/si-cubes --write-cube
```

Without [binding evidence](../../tools/ExciView/docs/abacus.md#binding-evidence), cube outputs record `abacus_binding.status = "incomplete"`. Use `--fix electron` for conditional hole density or `--states` for a symmetry-degenerate manifold.

### 4. Natural transition orbitals (TDA only)

```sh
exciview nto run --source run --state 0 --bse-mode tda --output-prefix out/weights
exciview nto run --source run --state 0 --bse-mode tda \
  --orbital-format abacus-nao --orbitals analysis --nao-source ks \
  --stru STRU --stru-out "$structure" --grid 54 54 54 --pair 0 0 --output-prefix out/si-nto
```

---

## FHI-aims → LibBSE → ExciView

Use an FHI-aims `libBSE_develop` build exporting complex Bloch cubes (FHI-aims uses `.cube` files only; no direct NAO provider). Below uses the LiF band window (occupied `4–6`, virtual `7`); keep geometry, species defaults, unshifted $\Gamma$-centered k-mesh, and bands identical across export, $GW$, and BSE.

1. **Prepare orbital requests** (`LIBBSE_ROOT`, `AIMS_EXE`, `LIBBSE_EXE` set):

   ```sh
   mkdir aims_export aims_gw && cp geometry.in aims_export/ && cp geometry.in aims_gw/
   exciview conditional prepare --geometry geometry.in --kmesh 2 2 2 \
     --nv 3 --nc 1 --v-start 4 --c-start 7 --grid 24 24 24
   ```

2. **Export KS orbitals, LRI data, and velocities.** Copy [control_cube_template.in](control_cube_template.in) to `aims_export/control.in`, insert `cube_cond_snippet.in` before `species`, and append species defaults. Keep `output librpa version:1 nodielfunc novxc novexx` and `compute_momentummatrix -100 100 0` (`force_complex_eigenvectors .true.` is included for meshes with $\le 2$ points/axis). Convert `mommat.h5` (requires NumPy and `h5py`; pass `--libbse-in PATH` to infer the window from `libbse.in`):

   ```sh
   (cd aims_export && mpirun -n 1 "$AIMS_EXE" > aims.out)
   python3 "$LIBBSE_ROOT/tools/Formats/aims_mommat_to_velocity.py" aims_export --band-window 4 7
   ```

   Coarse-to-fine interpolation and analytic $\chi_0$ head/wing screening require the **full SCF band window** (not `--band-window 4 7`). With `velocity_kgrid fine`, supply fine-grid velocities in `band_kpath_info` order via a separate `velocity_file`, and run this converter on the coarse export only if analytic head/wing screening needs the SCF-grid `velocity_matrix`.

3. **Run FHI-aims $GW$ for QPEs and $W$.** Adapt [control_gw.in](../03_fhiaims_fhiaims_libbse_Wmatrix/control_gw.in) in `aims_gw/control.in` matching `default_prodbas_acc`, `default_max_l_prodbas`, complex eigenvectors, and active bands (`output k_eigenvalue` = total k-points, `read_write_qpe w`, `output gw_regular_kgrid`, `periodic_gw_output_w .true.`):

   ```sh
   (cd aims_gw && mpirun -n 4 "$AIMS_EXE" > aims.out)
   ```

4. **Solve TDA and full BSE.** Adapt [libbse_exciview.in](libbse_exciview.in) (`wavefunction_gauge native`, `bse_use_fine_kgrid 0`, `out_bse_eigenvectors true`, `bse_tda both`):

   ```sh
   cp "$LIBBSE_ROOT/examples/09_libbse_exciview_analysis/libbse_exciview.in" libbse.in
   # Edit libbse.in before running if the LiF template values do not apply.
   mpirun -n 4 "$LIBBSE_EXE" > libbse.out
   ```

5. **Validate and compute conditional densities** (averaging threefold $T_{1u}$ states `0 1 2` with the hole on an F 2p lobe; add `--bse-mode full` for full-BSE, `--fix electron` for conditional hole density, or `--cube-unit bohr^-3/2` for `cube_content_unit bohr`):

   ```sh
   exciview conditional validate . --orbitals aims_export --producer libbse --json
   exciview conditional run --source . --orbitals aims_export \
     --states 0 1 2 --spin singlet --bse-mode tda --v-start 4 --c-start 7 \
     --fix hole --atom 2 --offset 0.25 0 0 --output-prefix conditional-tda \
     --write-cube --crop-cells 2 2 2
   ```

   JSON/NPZ store full Born–von Kármán densities ($\mathrm{Å}^{-3}$); `.cube` defaults to `bohr^-3`.

6. **Reciprocal reports, Mulliken, and average densities** (both TDA and full-BSE unrelaxed D2 weights):

   ```sh
   exciview report . 0 report-full --bse-mode full --retained-mass 0.99
   exciview mulliken prepare --source . --state 0 --bse-mode full --retained-mass 0.99
   exciview average prepare --source . --state 0 --bse-mode full --retained-mass 0.99
   ```

   After running FHI-aims on the snippets, finish with `exciview mulliken run` or `exciview average run --cube-unit bohr^-3` (FHI-aims `average run` requires explicit `--cube-unit`: `bohr^-3` or `angstrom^-3`).

See the [ExciView manual](../../tools/ExciView/docs/README.md) for [theory](../../tools/ExciView/docs/theory.md), [CLI reference](../../tools/ExciView/docs/cli-reference.md), and [data contract](../../tools/ExciView/docs/data-contract.md).
