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
reference. Omit the output directory to keep the results in a new temporary
directory.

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
