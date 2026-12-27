# Tutorial: Real-Time Dynamical Transition Orbitals (DTOs)

Dynamical transition orbitals (DTOs) decompose a real-time TDDFT trajectory of occupied Kohn–Sham orbitals into paired **hole** and **excited-electron** orbitals at each step—without virtual states or linear-response assumptions.

You will run the bundled **PySCF benzene** check (weak kicks and a passing proton), import a plane-wave **QBACH** simulation with `exciview dto import-qbach` ($1/\Omega$ and $\cos^2\theta_p$ normalizations), and view the cubes in **VESTA**.

Background: R. Zhou and Y. Kanai, *J. Chem. Phys.* **154**, 054107 (2021), [DOI 10.1063/5.0035435](https://doi.org/10.1063/5.0035435) · [Conceptual overview (Blog)](https://ruiyiqm.github.io/blog/2026/dynamical-transition-orbitals/).

---

## Prerequisites

`exciview dto` (alias `exciview-dto`) uses **Python ≥ 3.9 and NumPy only** (no ASE or SciPy). Install from PyPI:

```text
python -m pip install exciview
```

For the bundled benzene example, check out the [ExciView repository](https://github.com/ruiyiQM/ExciView) and run the commands from its root.

Part A's optional PySCF generator also requires `pyscf` and `scipy`.

---

## 1. Definitions

At time $t$ and one $\mathbf{k}$-point, let $R = C_{\mathrm{ref}}$ and $T = C_t$ be orthonormal occupied blocks in metric $S = L L^\dagger$, with $M = R^\dagger S T$. Double projection isolates the orthogonal excited residual:

$$
D_1 = T - R M,
\qquad
D = D_1 - R(R^\dagger S D_1),
\qquad
X = L^\dagger D = U\,\operatorname{diag}(\sin\theta_p)\,V^\dagger.
$$

Each pair $p$ splits the rotated occupied state into hole $h_p$ and orthogonal electron $e_p$ with weight $w_p = \sin^2\theta_p$:

$$
T V_p = \cos\theta_p\, h_p + \sin\theta_p\, e_p,
\qquad
N_{\mathrm{ex}}(t) = g \sum_{\mathbf{k}, p} a_{\mathbf{k}}\,\sin^2\theta_{\mathbf{k}p}(t),
$$

with spin factor $g$ ($2$ restricted, $1$ explicit spin) and $\sum_{\mathbf{k}} a_{\mathbf{k}} = 1$. Evaluating $\sin\theta_p$ from $X$ avoids cancellation in $1 - \cos^2\theta_p$ for weak kicks ($\theta_p \lesssim 10^{-8}\text{ rad}$).

---

## 2. Part A: Proton passing benzene in PySCF

### Step 1 — Run the trajectory and weak-kick precision check

```sh
OMP_NUM_THREADS=4 PYTHONPATH=. python examples/dto_benzene/run_pyscf_benzene_dto.py --output build/benzene
```

Runs RT-PBE/6-31G* (~20 s) for two weak kicks ($E_0 = 10^{-3}, 10^{-7}\text{ a.u.}$) and a bare proton moving along $(2, 0, t - 4)\text{ bohr}$ at $v = 1\text{ a.u.}$ (crossing the ring at frame 20, $t = 4.0\text{ a.u.}$), writing `proton.npz`, `metrics.json`, `hole.cube`, and `electron.cube`. Compare against `validation/dto-benzene.json`:

| Kick $E_0$ (a.u.) | Initial $N_{\mathrm{ex}}$ | Residual SVD rel. error | Overlap ($1 - \cos^2\theta$) rel. error |
| --- | ---: | ---: | ---: |
| $10^{-3}$ | $2.689\times 10^{-5}$ | $2.13\times 10^{-15}$ | $5.57\times 10^{-10}$ |
| $10^{-7}$ | $2.689\times 10^{-13}$ | **$1.77\times 10^{-15}$** | **$1.44\times 10^{-1}$ (14.4%)** |

### Step 2 — Track excited populations and leading DTO modes

```sh
exciview dto run --source build/benzene/proton.npz \
  --frames 0 20 40 --track-modes --output-prefix build/benzene/selected
```

Writes `selected.json` and `selected.npz` ([DTO specification](../dto.md)). $N_{\mathrm{ex}}(t)$ rises from `0.98` at ring crossing to **`1.68`** at $t = 8.0\text{ a.u.}$; the leading three pairs carry **86.5%** of the excitation (`0.87` $\pi$ and `0.81` $\sigma$ holes) and both cubes integrate to `1`. `--track-modes` aligns consecutive frames by maximizing squared hole/electron overlaps.

<!-- EXCIVIEW_FIGURE:dto-benzene-population -->

### Step 3 — Inspect the PySCF hole and excited-electron orbitals

At $t = 8.0\text{ a.u.}$ ($z_{\mathrm{H}^+} = +4.0\text{ bohr}$):

<!-- EXCIVIEW_FIGURE:dto-benzene-orbitals -->

Without basis functions on the bare proton or in vacuum, the excited electron polarizes toward $\mathrm{H}^+$ without capturing onto it; resolving charge transfer requires a cell-spanning basis such as plane waves.

---

## 3. Part B: Plane-wave charge transfer with QBACH (`exciview dto import-qbach`)

Plane-wave [QBACH](https://github.com/chrsshpr/QBACH) writes `<nto_set>` XML logs and orbital **modulus** cubes $A(\mathbf{r}) = \sqrt{\Omega}\,|\psi(\mathbf{r})|$ ($\Omega = N_{\mathrm{vox}}\Delta V$ in $\mathrm{bohr}^3$).

![QBACH modulus cube to unit-normalized density pipeline](../assets/dto-qbach-pipeline-light.svg)

### Step 1 — Import the log and convert modulus cubes

Put **only** raw QBACH modulus cubes in `cubes/` and run (`--spin-factor 1` for explicit spin):

```sh
exciview dto import-qbach --log stage2b.out --cubes-dir cubes \
  --write-density-cubes --output-prefix out/benzene_p
```

Writes `out/benzene_p.{json,npz}` and density cubes $\rho_{\mathrm{raw}} = A^2/\Omega$ in $\mathrm{bohr}^{-3}$ (`out/benzene_p.<stem>.density.cube`), preserving QBACH's half-grid shift and origin. Because QBACH prints 10 decimals of $\cos^2\theta_p$, `import-qbach` warns when $\cos^2\theta_p \ge 1 - 10^{-10}$.

### Step 2 — Renormalize hole cubes

Electron (`elec.*.cube`) and occupied DTO (`nto.*.cube`) cubes integrate to `1.000000`, whereas hole (`hole.*.cube`) cubes omit $1/\cos\theta_p$ and integrate to **$\cos^2\theta_p$** (`raw_squared_integral` in JSON). Filenames do not encode the orbital index, and their MD counter can differ from the log iteration, so match each hole cube to its `cos2_theta` entry manually:

| Snapshot | Iteration | `elec` / `nto` integral | Raw `hole` integral | Printed $\lambda_0 = \cos^2\theta_0$ | Renormalized `hole` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0000100` | 100 | `1.000000` | `0.888841` | `0.888841` | `1.000000` |
| `0000400` | 400 | `1.000000` | `0.405581` | `0.405581` | `1.000000` |

```python
from exciview.io.qbach import qbach_amplitude_cube_to_density

density, info = qbach_amplitude_cube_to_density(
    "cubes/hole.0000400.cube", "out/hole_400_renorm.cube", cos2_theta=0.405581,
)  # or normalize=True
print(info["raw_squared_integral"], "->", info["density_integral"])
```

### Step 3 — Visualize charge transfer onto the departing proton

At step 400 ($t = 20.0\text{ a.u.}$, $z_{\mathrm{H}^+} = +6.5\text{ bohr}$, $N_{\mathrm{ex}} = 1.87$):

<!-- EXCIVIEW_FIGURE:dto-qbach-orbitals -->

Across $\Omega = 13{,}824\text{ bohr}^3$, the leading hole remains on benzene ($< 0.2\%$ within $3\text{ bohr}$ of $\mathrm{H}^+$), while **41%** of the leading excited-electron DTO rides away bound to the proton.

---

## 4. Visualizing DTO densities in VESTA

Output density cubes store non-negative densities in $\mathrm{bohr}^{-3}$:

1. *File → Open* `hole.cube` (or `out/hole_400_renorm.cube`).
2. *Edit → Edit Data → Phase* → **Import...** `electron.cube` (or `out/benzene_p.elec.0000400.density.cube`) as a second **Phase** (hide duplicate atoms in *Objects → Phases*).
3. *Properties → Isosurfaces*: enable **Positive** only per Phase with contrasting colors, starting at **`0.005 bohr⁻³`** (`0.002 bohr⁻³` for plane waves).
4. Optional $\rho_e - \rho_h$: open `electron.cube`, import `hole.cube` via *Volumetric Data → Import...* (**Subtract from current data**), and enable **Positive and Negative** isosurfaces.

---

## 5. Common pitfalls

| Symptom | Fix |
| --- | --- |
| `Expected a QBACH orbital modulus` | Keep raw QBACH cubes out of `--output-prefix` so `*.density.cube` files are not mixed into `--cubes-dir`. |
| `Expected integer scalar schema_version=1` | Save scalar integer `schema_version=1` in custom NPZ files. |
| `Reference and trajectory dimensions disagree.` | Keep shape `(F, 1, B, N)` for multi-frame molecular `C_t`. |
| Open-shell $N_{\mathrm{ex}}$ doubled | Pass `--spin-factor 1`, analyze $\alpha$ and $\beta$ separately, and sum. |
| Bloated Git repo | Write `.cube` outputs to `/tmp` or a gitignored `build/` directory. |

---

**See also:** [DTO specification](../dto.md) · [CLI reference](../cli-reference.md#8-exciview-dto) · [Data contract](../data-contract.md) · [Average Density tutorial](average-density.md)
