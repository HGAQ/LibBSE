# Tutorial: Average Exciton Hole and Electron Densities

After a periodic BSE calculation in **FHI-aims** or **HGAQ/LibBSE**, the fastest real-space check of hole and electron localization in the unit cell is the **average (band-averaged) density**. It weights per-band Kohn–Sham densities directly by the BSE weights without fixing a hole position or exporting complex Bloch phases.

You will run the **offline synthetic MgO example**, step through the **FHI-aims / LibBSE batch workflow** (plus **ABACUS** cubes and direct NAOs), compare **TDA vs. Full-BSE weights**, and visualize both densities in **VESTA**.

---

## Prerequisites

All ExciView analyses—including cube I/O—use **Python ≥ 3.9 and NumPy only** (no ASE or SciPy). Install from PyPI:

```text
python -m pip install exciview
```

For the bundled MgO inputs, check out the [ExciView repository](https://github.com/ruiyiQM/ExciView) and run the examples from its root.

---

## 1. Offline warm-up (synthetic MgO)

Run and validate the bundled synthetic MgO fixture (not a physical MgO benchmark):

```sh
python examples/average_density/run.py /tmp/exciview-mgo-density
exciview validate examples/average_density/input \
  examples/average_density/input/manifest.json --json
```

Outputs `avg_hole_state_0.cube`, `avg_elec_state_0.cube`, `average-density.json`, and `average-density.npz` in $\mathrm{bohr}^{-3}$, with both densities integrating to `1.0`.

<!-- EXCIVIEW_FIGURE:avg-density-mgo -->

Average densities sum $|\psi_{n\mathbf{k}}(\mathbf{r})|^2$ incoherently and omit electron–hole spatial correlation. For coherent $\rho_e(\mathbf{r}_e \mid \mathbf{r}_h)$, see [`exciview conditional`](../periodic-bse-workflow.md#7-compute-a-conditional-density).

---

## 2. End-to-end FHI-aims / LibBSE workflow

### Step 1 — Inspect weights and generate `cube_snippet.in`

```sh
exciview inspect examples/conditional_density/input --bse-mode full --state 0
exciview report examples/conditional_density/input 0 /tmp/lif-full --bse-mode full --retained-mass 1
exciview average prepare --source RUN_DIRECTORY --state 0 --retained-mass 0.99  # add --bse-mode full for LibBSE Full-BSE
```

Writes `cube_snippet.in` with 1-based FHI-aims `cube kpoint` indices and BSE-mode header metadata. *(Interactive `exciview RUN_DIRECTORY` menu `3` runs the same command.)*

### Step 2 — Export `eigenstate_density` cubes in FHI-aims

Append `cube_snippet.in` to a matching `control.in` (same geometry, functional, basis, `k_grid`, and active bands) with one identical grid block per request:

```text
# Place before the species blocks in control.in
cube_content_unit bohr
output cube eigenstate_density 40
   cube kpoint 1
   cube origin  2.014  2.014  2.014      # grid CENTER in Å (not first corner)
   cube edge   24  0.16783  0.00000  0.00000
   cube edge   24  0.00000  0.16783  0.00000
   cube edge   24  0.00000  0.00000  0.16783
```

`cube origin` is the **grid center** in Å, `cube edge` is in Å, and `cube_content_unit bohr` writes $\mathrm{bohr}^{-3}$. Keep shape, origin, and edges identical across all cubes.

### Step 3 — Sum cubes with `exciview average run`

```sh
exciview average run --source RUN_DIRECTORY --state 0 --orbitals CUBES \
  --cube-unit bohr^-3 --output-prefix out/avg   # add --bse-mode full for LibBSE Full-BSE
```

FHI-aims **requires** explicit `--cube-unit` (`bohr^-3` or `angstrom^-3`). ExciView validates identical grids/atoms and writes `out/avg.json`, `out/avg.npz`, `out/avg_hole_state_0.cube`, and `out/avg_elec_state_0.cube`.

> **ABACUS orbitals:** No `cube_snippet.in` is needed. Pass `--orbital-format abacus` (complex cubes) or `--orbital-format abacus-nao` (cube-free direct NAOs); output `--cube-unit` defaults to `bohr^-3`. See [abacus.md](../abacus.md#mulliken-populations-and-average-densities).

---

## 3. TDA vs. Full-BSE weights and weight cutoff

![Comparison of TDA and Full-BSE attachment/detachment weights and weight cutoff](../assets/avg-density-weights-light.svg)

| Mode | Normalization | Transition weight $w_{\mathbf{k}vc}$ | Band weights |
| --- | --- | --- | --- |
| **TDA** | $\lVert X \rVert^2 = 1$ | $\lvert X_{\mathbf{k}vc} \rvert^2$ | $w^{(h)}_{\mathbf{k}v} = \sum_c w_{\mathbf{k}vc}$, $w^{(e)}_{\mathbf{k}c} = \sum_v w_{\mathbf{k}vc}$ |
| **Full-BSE** (LibBSE) | $\lVert X \rVert^2 - \lVert Y \rVert^2 = 1$ | $\dfrac{\lvert X_{\mathbf{k}vc} \rvert^2 + \lvert Y_{\mathbf{k}vc} \rvert^2}{N_+}$, $N_+ = \lVert X \rVert^2 + \lVert Y \rVert^2$ | $w^{(h)}_{\mathbf{k}v} = \sum_c w_{\mathbf{k}vc}$, $w^{(e)}_{\mathbf{k}c} = \sum_v w_{\mathbf{k}vc}$ |

Full-BSE averages use **unrelaxed D2 attachment/detachment weights**, keeping holes on valence bands and electrons on conduction bands (coinciding with TDA when $Y = 0$). Keeping the smallest sorted subset $\mathcal{S}_h$ reaching `--retained-mass` avoids exporting negligible cubes:

$$
\bar{\rho}_{h}(\mathbf{r}) = \frac{1}{W_h^{\mathrm{ret}}} \sum_{(\mathbf{k},v) \in \mathcal{S}_h} w^{(h)}_{\mathbf{k}v}\,\rho_{v\mathbf{k}}(\mathbf{r}),
\qquad
W_h^{\mathrm{ret}} + W_h^{\mathrm{omit}} = 1.
$$

ExciView divides by $W^{\mathrm{ret}}$ and records retained/omitted weights in JSON. For degenerate multiplets (e.g., LiF $T_{1u}$), inspect all partners via `exciview inspect` before interpreting one state.

---

## 4. Units (`bohr^-3` vs. `angstrom^-3`) and VESTA visualization

Cube headers store coordinates in bohr but omit density units ($1\ \mathrm{bohr}^{-3} \approx 6.7483\ \mathrm{Å}^{-3}$). Declaring `--cube-unit` preserves exact units and checks `integrals.{hole,electron}` $\approx 1.0$.

1. **Hole:** *File → Open* `avg_hole_state_0.cube`.
2. **Electron overlay:** *Edit → Edit Data → Phase* → **Import...** `avg_elec_state_0.cube` as a second **Phase** (hide duplicate atoms under *Objects → Phases*; avoid *Volumetric Data → Add*).
3. **Isosurfaces:** Under *Properties → Isosurfaces*, enable **Positive** only per Phase with contrasting colors (start at **`0.005 bohr⁻³`**, or `0.015`–`0.07 Å⁻³` for `angstrom^-3`).
4. **Supercell:** Use *Boundary...* ($2\times 2\times 2$) when lobes cross cell faces.

---

## 5. Common pitfalls

| Symptom | Fix |
| --- | --- |
| `density_unit must be explicitly set` | Pass `--cube-unit bohr^-3` or `--cube-unit angstrom^-3` (required for FHI-aims). |
| `Missing cube for band B, k-point K` | Export matching 1-based `(band, k)` cubes; put band first and k-point second. |
| `Ambiguous cube mapping` | Keep one run per directory or tighten the glob. |
| `grid/atoms differ` | Re-export all cubes with one identical grid block. |
| `integrals.hole` is `~6.75` or `~0.148` | Match `--cube-unit` to `cube_content_unit` and re-run `exciview average run`. |
| `Cube requests do not map to the active BSE space` | Re-run `exciview average prepare` on the current state. |

---

**See also:** [Periodic BSE workflow](../periodic-bse-workflow.md) · [Theory & conventions](../theory.md#4-reciprocal-space-weights-mulliken-projections-and-average-densities) · [Data contract (Full-BSE averages)](../data-contract.md#libbse-full-bse-averages) · [DTO tutorial](dto.md)
