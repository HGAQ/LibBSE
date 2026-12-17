# Analyze LibBSE excitons with ExciView

The runnable examples ship with ExciView:

- [Mulliken populations in synthetic MgO](../../tools/ExciView/examples/mulliken/README.md)
- [Average hole and electron densities in synthetic MgO](../../tools/ExciView/examples/average_density/README.md)
- [Conditional electron density in rock-salt LiF on a 2×2×2 mesh, computed on ETH Euler](../../tools/ExciView/examples/conditional_density/README.md)

Run from the LibBSE root with NumPy, SciPy, and ASE available to Python:

```sh
bash examples/09_libbse_exciview_analysis/run_examples.sh /tmp/libbse-exciview-full
```

Use `--numpy-only` to run the LiF example with just NumPy. It averages the
lowest three degenerate excitons (states 0, 1, and 2) and gives an RMS
electron–hole distance of about 2.018 Å for the chosen hole position. The
runner loads ExciView from the checkout and compares each output with its
reference. Both modes also compute TDA NTO weights and check a full-BSE
report for LiF state 0.
Omit the output directory to keep the results in a new temporary
directory.

## ABACUS → LibRPA → LibBSE → ExciView

Start in a fresh copy of [example 01](../01_abacus_librpa_libbse/README.md).
Set `LIBBSE_ROOT` to this checkout and install with
`python3 -m pip install "$LIBBSE_ROOT/tools/ExciView"`. Apply the SCF lines
from [the ABACUS snippet](abacus_input_snippet.in) before running ABACUS.
For Si, keep bands 1–4 occupied and 5–8 empty in the BSE window.

In your copy of `libbse.in`, **replace** `wavefunction_gauge first_k` with
`wavefunction_gauge native` and set `out_bse_eigenvectors true` before solving.
Keep `input_format librpa`, `bse_use_fine_kgrid 0`, `bse_spin_types singlet`
and `bse_tda tda`. Changing the gauge label after the solve invalidates the
orbital phases.

### Prepare the run directory

For the patched builds in example 01, follow its run instructions. The commands
below use `run/libbse.in`, a copy pointing to the analysis files. Set
`input_dir` to a directory with matching `band_out`, `KS_eigenvector_0.txt`
and five-column `bz_sampling_out`. Use absolute paths for this directory,
`qp_data` and `output_dir` in the copy. Keep the original control and parameter
echo. Set `structure` to the matching ABACUS structure export
(e.g. `structure=OUT.librpa/stru_out`).

For upstream `deepmodeling/abacus-develop` exports with `.txt` filenames,
run the stages separately. **After SCF and before LibRPA**, create two fresh
directories with the [staging helper](../../tools/ExciView/tools/stage_abacus_librpa.py):

```sh
python3 "$LIBBSE_ROOT/tools/ExciView/tools/stage_abacus_librpa.py" \
  --scf OUT.scf --librpa OUT.librpa --solver solver --analysis analysis
```

The helper strips leading `#` headers from `OUT.scf/eband_vxc.txt` and checks
dimensions and Ha/eV pairs. If the file is called `vxc_out.dat`, supply a copy
named `eband_vxc.txt` in a separate `--scf` directory only for the same format.
Use `input_dir = solver` and `fn_vxc_scf = vxc_out` in `librpa.in`, then run
LibRPA and LibBSE with the solver files. Use `analysis` for the ExciView
copy of `libbse.in` and set `structure=solver/stru_out`. See the
[staging and QP checks](../../tools/ExciView/docs/abacus.md#stage-a-solver-view-and-an-analysis-view).

### Route 2 — conditional density without orbital cubes

Use scalar insulating TDA on a full, unshifted uniform k mesh with
`symmetry -1` and `kpar 1`. Keep the original `STRU` and radial orbital files.
For binary `wfk*_nao.dat` restarts from `out_wfc_lcao 2`, run:

```sh
exciview-conditional run --source run --state 0 --orbital-format abacus-nao \
  --orbitals OUT.scf --nao-source dat --stru STRU --stru-out "$structure" \
  --band-out analysis/band_out --grid 54 54 54 --fix hole --atom 1 \
  --offset 0.25 0 0 --output-prefix si-nao
```

Here `analysis` denotes the analysis input directory. Alternatively, use
`--orbitals analysis --nao-source ks` for the staged KS coefficients.
Adjust the grid and hole position for your system.

### Route 1 — native complex cubes

In the separate `get_wf` run, set `init_wfc file binary` to read the SCF
wavefunctions written by `out_wfc_lcao 2`. Keep `symmetry -1` and the same
KPT. Export both real and imaginary components for bands 1–8 at every k
point. The charge and overlap outputs alone do not produce orbital cubes.

```sh
exciview-conditional run --source run --state 0 --orbital-format abacus \
  --orbitals OUT.get_wf --stru-out "$structure" --fix hole --atom 1 \
  --offset 0.25 0 0 --output-prefix si-cubes
```

Without [binding evidence](../../tools/ExciView/docs/abacus.md#binding-evidence),
the cube result records incomplete verification.

### Mulliken populations and natural transition orbitals

For Mulliken populations, enable `out_proj_band 1` in the SCF run. Run
`exciview run --orbital-format abacus`, select state 0 and option 2, then
supply `OUT.scf/pbands1.xml`, the structure export and `analysis/band_out`
from that SCF in prompt order.

For scalar TDA from either ABACUS or FHI-aims, the first command computes
natural transition orbital (NTO) weights without orbital files. The second
also writes densities for the first pair at the first k point using Route 2.

```sh
exciview-nto run --source run --state 0 --bse-mode tda --output-prefix weights
exciview-nto run --source run --state 0 --orbital-format abacus-nao \
  --orbitals analysis --nao-source ks --stru STRU --stru-out "$structure" \
  --grid 54 54 54 --pair 0 0 --output-prefix si-nto
```

## FHI-aims → LibBSE → conditional density

Use a FHI-aims `libBSE_develop` build that exports scalar real and imaginary
Bloch cubes. The commands below use the LiF band window (occupied 4–6 and
virtual 7) for illustration. Set the paths, basis, k mesh, and retained bands
for your calculation. Keep the geometry, basis, regular unshifted k mesh and
band indices consistent across the export, GW, and BSE runs.

1. **Prepare the orbital requests.** Set `LIBBSE_ROOT` to the absolute path to
   this checkout, `AIMS_EXE` to the FHI-aims executable, and `LIBBSE_EXE` to
   the LibBSE executable. Install the local package in your Python environment
   with `python3 -m pip install "$LIBBSE_ROOT/tools/ExciView"`. From a fresh run
   directory containing `geometry.in`, run:

   ```sh
   mkdir aims_export aims_gw
   cp geometry.in aims_export/
   cp geometry.in aims_gw/
   exciview-conditional prepare --geometry geometry.in --kmesh 2 2 2 \
     --nv 3 --nc 1 --v-start 4 --c-start 7 --grid 24 24 24
   ```

2. **Export KS orbitals, RI data, and momentum.** Copy
   [the export template](control_cube_template.in) to `aims_export/control.in`
   and adapt the SCF settings. Insert `cube_cond_snippet.in` before the
   `species` sections, then append the species defaults. Keep
   `output librpa version:1 nodielfunc novxc novexx` and
   `compute_momentummatrix -100 100 0` for this route. On small periodic meshes
   with at most two points along each axis, including 2×2×2, the generated
   snippet sets `force_complex_eigenvectors .true.`. Run the export and
   convert `mommat.h5` with NumPy and h5py:

   ```sh
   (cd aims_export && mpirun -n 1 "$AIMS_EXE" > aims.out)
   python3 "$LIBBSE_ROOT/tools/Formats/aims_mommat_to_velocity.py" aims_export --band-window 4 7
   ```

   If `mommat.h5` contains a partial band window, set `--band-window` to the
   occupied-through-virtual interval needed by the BSE calculation. With an
   existing `libbse.in`, use `--libbse-in PATH` to derive the interval from
   `nocc`, `nvirt`, and the occupations in `band_out`. The converter also
   looks for a `libbse.in` that points to the export directory in either the
   export directory or its parent.

   Coarse-to-fine interpolation and analytic χ₀ head/wing screening require
   the full SCF band window. With `velocity_kgrid fine`, supply velocity data
   in `band_kpath_info` order for the fine-grid spectrum. Run this converter
   on the coarse export only if analytic χ₀ head/wing screening needs the
   SCF-grid `velocity_matrix`. In that case, set `velocity_file` to the
   separate fine-grid file.

3. **Generate quasiparticle energies and full W.** Run native FHI-aims GW in
   `aims_gw/` with the same geometry, species defaults, k mesh, and
   complex-eigenvector setting as the export. Copy `default_prodbas_acc`
   and `default_max_l_prodbas` from `aims_export/control.in` to
   `aims_gw/control.in`. LibBSE rejects auxiliary-basis dimension mismatches
   between `basis_out` and `periodic_gw_w_q_*_rank_*.dat`. Use
   [the native GW control](../03_fhiaims_fhiaims_libbse_Wmatrix/control_gw.in)
   as a starting point. Replace the Si species and band limits with those for
   your system. Cover the retained bands with `state_lower_limit` and
   `state_upper_limit`. Set `output k_eigenvalue` to the total mesh size
   (8 here), keep `read_write_qpe w`, `output gw_regular_kgrid`, and
   `periodic_gw_output_w .true.`. This separate run supplies `energy_qp` and
   `periodic_gw_w_q_*_rank_*.dat` to LibBSE.

   ```sh
   (cd aims_gw && mpirun -n 4 "$AIMS_EXE" > aims.out)
   ```

4. **Solve TDA and full BSE.** Copy
   [the LibBSE template](libbse_exciview.in) to `libbse.in` and adjust
   `nocc`, `nvirt`, and the paths if needed. Keep `wavefunction_gauge native`
   so the BSE amplitudes match the orbital cubes. Set `bse_use_fine_kgrid 0`,
   `out_bse_eigenvectors true`, and `bse_tda both` to retain both solutions
   on the SCF mesh.

   ```sh
   cp "$LIBBSE_ROOT/examples/09_libbse_exciview_analysis/libbse_exciview.in" libbse.in
   # Edit libbse.in before running if the LiF template values do not apply.
   mpirun -n 4 "$LIBBSE_EXE" > libbse.out
   ```

5. **Validate and compute the conditional probability density.** The validator
   compares exported orbital densities and translated Bloch phases. The run
   below fixes the hole on an F 2p lobe and averages the electron density of
   the three lowest degenerate singlets. Adjust `--states`, `--atom`, and
   `--offset` for your system, or supply
   `--position X Y Z` in Å.

   ```sh
   exciview-conditional validate . --orbitals aims_export --producer libbse --json
   exciview-conditional run --source . --orbitals aims_export \
     --states 0 1 2 --spin singlet --bse-mode tda --v-start 4 --c-start 7 \
     --fix hole --atom 2 --offset 0.25 0 0 --output-prefix conditional-tda \
     --write-cube --crop-cells 2 2 2
   ```

   Use `--bse-mode full` and a different output prefix for the full-BSE
   density. Use `--fix electron` to obtain the hole density at a fixed
   electron position. The NPZ and JSON describe the full Born–von Karman
   density in Å⁻³. The optional visualization cube defaults to bohr⁻³.
   Use `--cube-unit bohr^-3/2` if FHI-aims wrote the input orbital cubes with
   `cube_content_unit bohr`.

6. **Generate a full-BSE report for state 0.**

   ```sh
   exciview-report . 0 report-full --bse-mode full --retained-mass 0.99
   ```

   With FHI-aims data, ExciView also supports full-BSE Mulliken projections
   and average electron and hole density cubes using the D2 unrelaxed
   difference density.

See the [ExciView manual](../../tools/ExciView/docs/README.md) for the
[theory](../../tools/ExciView/docs/theory.md) and
[CLI reference](../../tools/ExciView/docs/cli-reference.md).
