# ABACUS v0 exciton analysis

This experimental route accepts scalar insulating runs with `nspin 1`,
`kpar 1`, `symmetry -1` and an unshifted full Gamma mesh. Use identical
KPT files for SCF and `get_wf`. For the cube route export complex Bloch orbitals as
`wfi<B>s1k<K>re.cube` and `wfi<B>s1k<K>im.cube` in Bohr⁻³ᐟ².
Band and k IDs start at one. Exciton indices start at zero.

## Direct numerical atomic orbitals

For scalar native TDA, `abacus-nao` evaluates Bloch orbitals directly from
the solver coefficients and radial tables through g. The conditional and
NTO commands accept the same orbital options. For example, with a LibBSE
run using the staged solver inputs below,

```sh
exciview-conditional run --source run --state 1 --orbital-format abacus-nao \
  --orbitals solver --stru scf/STRU --grid 54 54 54 --fix hole --atom 1 \
  --offset 0.25 0 0 --crop-only --crop-cells 1 1 1 --write-cube --output-prefix out/cond
exciview-nto run --source run --state 1 --orbital-format abacus-nao \
  --orbitals solver --stru scf/STRU --grid 54 54 54 --pair 0 0 --output-prefix out/nto
```

Keep `stru_out` and `band_out` with the KS files or supply `--stru-out` and
`--band-out`. For LR also supply `--ks-dir` as described below. Use the
matching ionic step, atom order and unwrapped centers. Direct, Cartesian,
Cartesian_au and Cartesian_angstrom are supported. Orbital paths in
NUMERICAL_ORBITAL are relative to STRU. Repeat `--orb Si path/Si.orb` for
species overrides. Menu option 4 of `exciview run --orbital-format abacus-nao`
computes the diagonal average.

Select `--nao-source ks` for scalar LibRPA KS_eigenvector files or `dat`
or `txt` for complex wfk*_nao restarts when sources coexist. Real Γ-only
wf_nao restarts always require `gamma-dat` or `gamma-txt`. Each restart
must contain one step. Solver-backed fields compare the complex columns
directly. Supply `--overlaps S.npy` (k, AO, AO) to verify C†SC and avoid
a separate grid norm pass. The optional NAO binding manifest is an exact
JSON match to the `grid`, `origin_angstrom`, `dr_uniform`, `source` and
`sha256` fields in a trusted result's `abacus_binding`. Its file keys are
absolute paths. Preserve a trusted manifest to detect changed basis files.

Fixed positions are evaluated directly in Å. Off-grid values can differ
from interpolated cubes. For large BvK volumes, select one state and use
`--crop-only --crop-cells 1 1 1`. The NPZ and optional cube retain the
window with full-space normalization. Moments and Parseval checks cover
the entire BvK volume. The NAO path limits retained conditional arrays to
64 MiB and one complex BvK plane group to 16 MiB.

## Native LR-TDDFT and internal BSE

Point `--producer abacus-lr` at the original completed `OUT.*` directory
with `out_wfc_lr 1`. Keep its `INPUT.info`, running log, `KPT.info` or
`kpts_coarse.dat`, energies and every one-based amplitude shard together.
Select `--spin singlet|triplet`, `--bse-mode tda|full` and `--lr-step N`
when ambiguous. The unstepped `trans_analysis` table must match the selected
energies. Missing optics are unavailable. ABACUS `plot_istate` is zero-based
while the `st<N>` suffix in `exc_cond_*_st<N>` is one-based.

Standalone single-pool solves use the logged process count and the ABACUS
row-major grid with block size 1. For inherited KS-LR or unknown layouts
supply `--lr-layout layout.json`, for example
`{"nprows":2,"npcols":3,"nb":2}` for six world ranks.
Equal-width shard permutations require independent hashes to detect.
Use `--kmesh NX NY NZ` to check the complete unshifted mesh.

```python
from exciview.io.abacus_lr import read_abacus_lr, convert_first_k_to_native

raw = read_abacus_lr("OUT.oracle", 1, spin="singlet", mode="tda")
native = convert_first_k_to_native(raw, "solver/KS_eigenvector_0.txt")
```

Internal BSE uses `first_k`. The conversion above returns a separate state.
Ordinary LR already uses native coefficients. Raw full X and Y are available
for inspection only. Reciprocal weights and NTO singular values need no KS
files. For projections and fields, pass `--ks-dir solver` with `stru_out`,
`band_out` and `KS_eigenvector_0.txt`. This explicitly converts internal
BSE TDA using the original `rpa_outdir` exports or the job's `inputs.sha256`.
Ordinary LR requires matching binary NAO restarts in `read_file_dir`
(or the solve directory for KS-LR). For stepped LR, preserve each matching
restart and `stru_out` in its own `step<N>/` subdirectory.
The ordinary LR gauge has synthetic coverage only.

```sh
exciview OUT.oracle --producer abacus-lr --ks-dir solver
exciview-conditional run --source OUT.oracle --producer abacus-lr --state 1 \
  --ks-dir solver --orbital-format abacus --orbitals OUT.get_wf \
  --stru-out OUT.librpa/stru_out.txt --binding-manifest binding.json \
  --fix hole --atom 1 --output-prefix out/cond
exciview-nto run --source OUT.oracle --producer abacus-lr --state 1 \
  --ks-dir solver --orbital-format abacus --orbitals OUT.get_wf \
  --stru-out OUT.librpa/stru_out.txt --binding-manifest binding.json \
  --pair 0 0 --output-prefix out/nto
```

Use menu 5 for reciprocal statistics, 2 for `pbands1.xml` and 4 for
diagonal average density. LR cube workflows require the restart and log
evidence described below. Omit LibBSE control and echo files for LR.

## Stage a solver view and an analysis view

From the checkout, choose two new directories outside the raw exports.

```sh
python tools/stage_abacus_librpa.py --scf OUT.scf --librpa OUT.librpa \
  --solver solver --analysis analysis
```

The solver view uses the LibRPA `abacus-legacy` preset with `fn_vxc_scf vxc_out`.
Only the analysis view contains the five-column `bz_sampling_out`.
It also contains `band_out`, `KS_eigenvector_0.txt` and the alias hashes in
`abacus_stage.json`. Keep the raw inputs and preserve modification times
when copying run files. The QP result must be newer than the stage manifest.

Check the fresh result before running LibBSE. For example, for four occupied
and four virtual bands starting at state one, run the following from Python.

```python
from exciview.io.abacus import read_stru_out
from exciview.io.abacus_binding import validate_energy_qp_strict

validate_energy_qp_strict(
    "energy_qp", "analysis/band_out", read_stru_out("solver/stru_out").kpoints,
    nocc=4, nvirt=4, newer_than="analysis/abacus_stage.json",
)
```

Each QP block must start at `ncore + 1` (default 1), cover the active bands
and end at the same state. Extra virtual bands through the last KS band are
allowed and checked against `band_out`. Supply `nstates` to require an exact
count. Retain the original
LibBSE settings and parameter echo. For analysis, use a copy of `libbse.in`
pointing `input_dir` at the analysis view, `qp_data` at the checked
`energy_qp` and `output_dir` at the actual eigenpair files. Record these path
changes. Set `input_format librpa`, `wavefunction_gauge native`,
`bse_use_fine_kgrid 0`, `bse_spin_types singlet` and `bse_tda tda` explicitly.

```sh
python -m exciview.conditional_cli run --source run --state 0 \
  --orbital-format abacus --orbitals OUT.get_wf --stru-out OUT.librpa/stru_out.txt \
  --binding-manifest binding.json --fix hole --atom 1 --output-prefix state0
```

## Mulliken populations and average densities

Set `out_proj_band 1` during the LCAO SCF calculation. For the subsequent
`get_wf` calculation set **`out_proj_band 0`** and enable `out_wfc_re_im`
for every active valence and conduction band at every k-point. Keep both
components of each complex orbital. The average and conditional analyses
use the same cubes. No `get_pchg` calculation or FHI-aims snippet is needed.

Run `exciview run --orbital-format abacus` with the LibBSE directory above.
Select the state, then choose option 2 for Mulliken populations or option 4
for average densities. The default format remains `aims`. The equivalent
Python calls for state zero are

```python
from exciview.analysis.conditional import load_conditional_state
from exciview.analysis.mulliken import analyze_abacus_mulliken
from exciview.analysis.volumetric import sum_abacus_average_density
from exciview.io.abacus import AbacusCubeProvider

state = load_conditional_state("run", 0)
stru = "OUT.librpa/stru_out.txt"
analyze_abacus_mulliken(state, "OUT.scf/pbands1.xml", stru, "analysis/band_out")
provider = AbacusCubeProvider("OUT.get_wf", stru, binding_manifest="binding.json")
sum_abacus_average_density(state, provider, density_unit="bohr^-3")
```

Pair the XML with `stru_out.txt` and `band_out` from the same SCF. The XML
omits k coordinates. ExciView checks the ordered fractional mesh against
LibBSE and compares all XML energies with the eV column of `band_out` within
1e-5 eV or the writer's six-significant-digit rounding. Equal spectra cannot
distinguish swapped rows. Signed AO populations must sum to one within 1e-5
per band and k-point. In `mulliken_state_0.npz` rows follow `atom_ids` and
columns start at l=0. The JSON lists species in row order. The text summary
is `exciton_analysis_state_0.dat`.

The average uses primitive-cell |ψ|² and requires each discrete orbital
norm to be within 1e-3 of unity. Both `avg_hole_state_0.cube` and
`avg_elec_state_0.cube` use Bohr geometry. Their density values and the
`average_density_state_0.npz` arrays use the selected `bohr^-3` or
`angstrom^-3` unit. Both analyses weight the diagonal bands by |X|²,
divide by the full retained mass and report zero omitted mass. The JSON
records the approximation, source hashes and population sums or integrals.

## Coherent marginals and NTO pairs

```sh
exciview-nto run --source run --state 0 --output-prefix out/s0 \
  --orbital-format abacus --orbitals OUT.get_wf --stru-out OUT.librpa/stru_out.txt \
  --binding-manifest binding.json --pair 0 0
```

The existing `volumetric` average uses the diagonal-band approximation.
`coherent_marginals` retains the off-diagonal terms of the native ABACUS
average-density contractions X†X and XX†. For example, each electron term
is |Σ_c X_kvc ψ_kc|² before summing over k and v. Each folded primitive
density integrates to W = Σ|X|² for orthonormal orbitals. Divide by the
number of k points when repeating the density over the Born–von Kármán
supercell. The same binding checks apply as for conditional density.

## Binding evidence

Without a manifest, or with only a `type_to_z` map, the result records
`abacus_binding.status = incomplete`. The following example uses paths relative
to the binding JSON. Set `lat0` to the run's lattice constant in Bohr.

```json
{
  "type_to_z": {"1": "Si"},
  "lat0": 10.2,
  "restart_dir": "OUT.scf",
  "files": {
    "scf_input": "scf/INPUT",
    "get_wf_input": "get_wf/INPUT",
    "scf_kpt": "scf/KPT",
    "get_wf_kpt": "get_wf/KPT",
    "scf_log": "OUT.scf/running_scf.log",
    "get_wf_log": "OUT.get_wf/running_get_wf.log",
    "echo": "libbse.log",
    "overlaps": "overlaps.npy",
    "points": "ao_points.json"
  }
}
```

The optional top-level `sha256` object maps input paths to expected digests.
The CLI obtains the control, KS vectors and bands from the run. For standalone
`validate_binding(manifest, provider)` supply `control`, `ks` and `band_out`
in `files`. The overlap array has shape (Nk, NAO, NAO). Point JSON maps
each one-based `"k,band"` to rows `[ix, iy, iz, real, imag]` in Å⁻³ᐟ².
Supply independently evaluated complex AO sums at 12 or more distinct
zero-based grid points including boundary and interior sites and translated
images with unwrapped indices. Include nontrivial translations at non-Gamma k.

G0 compares ordered log tables and restart vectors. G1 compares the complex
KS coefficients directly and checks the AO metric. G2 checks the orbital Gram
matrix, half-voxel Bloch seams and supplied points. Failed checks raise errors.
Missing independent points leave the status incomplete. A `producer_verified`
result covers producer evidence only. The internal LibBSE frame remains
unverified. TRIM-only meshes such as Γ-only or Γ-centred 2×2×2 cannot
establish the Bloch phase sign because the two translation phases coincide.
Use a mesh containing a non-TRIM point such as (1/3, 0, 0) for sign evidence.

The interpolator retains the printed k representative, including 2/3 or
−1/3. Their cell-periodic parts differ by one oscillation per cell, so
off-grid interpolation can differ by about 0.001 on a 48-plane grid.
