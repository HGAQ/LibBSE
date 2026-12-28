# Theory & Physical Conventions

Equations and units implemented in `exciview.analysis`. For schemas and fail-closed checks, see [data-contract.md](data-contract.md).

## 1. Exciton amplitudes and gauge conventions

On a spin-unpolarized, full unshifted $\mathbf{k}$-mesh ($N_k$ points, $N_v$ valence, $N_c$ conduction bands), a $\mathbf{q} = 0$ exciton $S$ uses:

- **TDA:** $X^S_{\mathbf{k}vc}$ with $\sum_{\mathbf{k}vc} |X^S_{\mathbf{k}vc}|^2 = 1$.
- **LibBSE Full-BSE:** $(X^S_{\mathbf{k}vc}, Y^S_{\mathbf{k}vc})$ with symplectic norm $\sum_{\mathbf{k}vc}(|X^S_{\mathbf{k}vc}|^2 - |Y^S_{\mathbf{k}vc}|^2) = 1$.

Amplitudes canonicalize internally to LibBSE's `pv_pc_conj` convention ($X^S_{\mathbf{k}vc}$ multiplies $\psi_{c\mathbf{k}}(\mathbf{r}_e)\psi_{v\mathbf{k}}^*(\mathbf{r}_h)$); native FHI-aims ELSI `pv_conj_pc` vectors are conjugated on load. Coherent real-space fields require matching `native` band phases (`wavefunction_gauge native`).

---

## 2. Coherent conditional exciton density

`exciview.analysis.conditional` (`exciview conditional`):

$$\Psi_S(\mathbf{r}_e, \mathbf{r}_h) = \sum_{\mathbf{k}vc} \left[ X^S_{\mathbf{k}vc}\,\psi_{c\mathbf{k}}(\mathbf{r}_e)\,\psi_{v\mathbf{k}}^*(\mathbf{r}_h) + Y^S_{\mathbf{k}vc}\,\psi_{v\mathbf{k}}(\mathbf{r}_e)\,\psi_{c\mathbf{k}}^*(\mathbf{r}_h) \right],$$

with $Y^S = 0$ in TDA. Fixing $\mathbf{r}_h$ (or $\mathbf{r}_e$) evaluates cell-periodic orbital parts at the fixed point (periodic interpolation for cubes, direct AO evaluation for `abacus-nao`), restores Bloch phases $e^{i\mathbf{k}\cdot\mathbf{r}}$, and sums over $\mathbf{k}$ via 3D FFT on the Born–von Kármán (BvK) supercell.

### Degenerate subspace aggregation

With `--states`, ExciView sums $|\Psi_S|^2$ over a degenerate manifold $\mathcal{D}$ before normalizing over $\Omega_{\text{BvK}}$:

$$\rho(\mathbf{r}) = \frac{\sum_{S \in \mathcal{D}} \left|\Psi_S(\mathbf{r}; \mathbf{r}_{\text{fix}})\right|^2}{\int_{\Omega_{\text{BvK}}} \sum_{S \in \mathcal{D}} \left|\Psi_S(\mathbf{r}'; \mathbf{r}_{\text{fix}})\right|^2\,\mathrm{d}\mathbf{r}'}.$$

This sum is invariant under unitary rotations within $\mathcal{D}$ (e.g., threefold $T_{1u}$ in rock-salt LiF). ExciView verifies discrete Parseval closure, guards against orbital nodes (`--min-node-ratio 1e-8`), and tags outputs `conditional_probability_density` (TDA) or `conditional_transition_density_intensity` (Full-BSE).

---

## 3. Natural transition orbitals (NTOs)

`exciview.analysis.nto` (`exciview nto`, **scalar TDA only**). At each $\mathbf{k}$, reduced SVD of $X_{\mathbf{k}} \in \mathbb{C}^{N_v \times N_c}$ gives:

$$X_{\mathbf{k}} = U_{\mathbf{k}} \Sigma_{\mathbf{k}} V_{\mathbf{k}}^\dagger, \qquad \Sigma_{\mathbf{k}} = \operatorname{diag}(\sigma_{\mathbf{k},0}, \dots, \sigma_{\mathbf{k},r-1}), \quad r = \min(N_v, N_c).$$

- Pair weights $\lambda_{\mathbf{k}i} = \sigma_{\mathbf{k}i}^2$, norm $W = \sum_{\mathbf{k}i} \lambda_{\mathbf{k}i}$, participation ratio $\mathrm{PR} = W^2 / \sum_{\mathbf{k}i} \lambda_{\mathbf{k}i}^2$.
- Ket coefficients: `result.hole[k, :, i]` stores $U_{\mathbf{k},:,i}^*$, `result.electron[k, :, i]` stores $(V_{\mathbf{k}}^\dagger)_{i,:}$. Primitive pair densities:

$$\rho^{(h)}_{\mathbf{k}i}(\mathbf{r}) = \left| \sum_v U_{\mathbf{k},vi}^*\,\psi_{v\mathbf{k}}(\mathbf{r}) \right|^2, \qquad \rho^{(e)}_{\mathbf{k}i}(\mathbf{r}) = \left| \sum_c (V_{\mathbf{k}}^\dagger)_{ic}\,\psi_{c\mathbf{k}}(\mathbf{r}) \right|^2.$$

- Weighted sums yield coherent primitive marginals (integral $W$; divide by $N_k$ on BvK). Adjacent $\sigma$ within $32\,\varepsilon_{\text{mach}}\max(N_v, N_c)\,\sigma_{\mathbf{k},0}$ form tie groups `[k, first, stop]`.

### Real-time dynamical transition orbitals

Principal angles between reference and evolved occupied subspaces give $N_{\mathrm{ex}}(t) = g\sum_{\mathbf{k}p} a_{\mathbf{k}}\sin^2\theta_{\mathbf{k}p}(t)$; see [dto.md](dto.md#principal-angles-at-one-k-point).

---

## 4. Reciprocal-space weights, Mulliken projections, and average densities

`exciview.analysis.{reciprocal,mulliken,volumetric}` (TDA & LibBSE Full-BSE). Transition weights are $w_{\mathbf{k}vc} = |X_{\mathbf{k}vc}|^2$ (TDA) or $(|X_{\mathbf{k}vc}|^2 + |Y_{\mathbf{k}vc}|^2)/N_+$ with $N_+ = \|X\|^2 + \|Y\|^2$ ([unrelaxed D2](data-contract.md#libbse-full-bse-averages)):

$$w_{\mathbf{k}} = \sum_{vc} w_{\mathbf{k}vc}, \qquad w^{(h)}_{\mathbf{k}v} = \sum_c w_{\mathbf{k}vc}, \qquad w^{(e)}_{\mathbf{k}c} = \sum_v w_{\mathbf{k}vc}.$$

Retained-mass selection picks the smallest descending subset reaching `retained_mass` $\in (0, 1]$ (stable C-order tie-breaking). Mulliken and average densities weight single-band populations or $|\psi_{n\mathbf{k}}|^2$ by $w^{(h)}_{\mathbf{k}v}, w^{(e)}_{\mathbf{k}c}$ and divide by retained mass (`incoherent_marginal=true`).

---

## 5. Optical absorption spectra $\varepsilon_2(\omega)$

`exciview.analysis.spectrum` (`exciview spectrum`, FHI-aims ELSI `BSE_transition_dipole.dat`), with Hartree energies $E_S^{\text{Ha}}, \omega^{\text{Ha}}, \gamma^{\text{Ha}}$, primitive volume $\Omega$ ($\mathrm{bohr}^3$), and $|S_\alpha|^2$ ($\alpha \in \{x,y,z\}$ or isotropic average):

- **Gaussian** (matches FHI-aims periodic-BSE tutorial code):

$$\varepsilon_2(\omega) = \frac{4\pi^2}{N_k \Omega}\,\frac{1}{\sqrt{2\pi}\,\gamma^{\text{Ha}}} \sum_S \frac{|S_{\alpha}|^2}{(E_S^{\text{Ha}})^2} \exp\!\left[-\frac{(\omega - E_S)^2}{2\gamma^2}\right].$$

- **Lorentzian** (causal, odd-symmetric; zero at $\omega = 0$, nonnegative for $\omega > 0$; retains $\frac{2}{\pi}\arctan(E_S/\gamma)$ of Gaussian weight):

$$\varepsilon_2(\omega) = \frac{4\pi}{N_k \Omega} \sum_S \frac{|S_{\alpha}|^2}{(E_S^{\text{Ha}})^2} \left[\frac{\gamma^{\text{Ha}}}{(\omega^{\text{Ha}} - E_S^{\text{Ha}})^2 + (\gamma^{\text{Ha}})^2} - \frac{\gamma^{\text{Ha}}}{(\omega^{\text{Ha}} + E_S^{\text{Ha}})^2 + (\gamma^{\text{Ha}})^2}\right].$$

Dimensionless oscillator strength is reported as unavailable.

---

## 6. Unit conventions summary

| Quantity | Python / NPZ | `.cube` default | Notes |
| --- | --- | --- | --- |
| Coordinates & lattice | Å | bohr | Cubes always store bohr geometry |
| Energies & broadening | eV | — | Converted to Ha for $\varepsilon_2$; LibBSE archives store `energies_ry`/`energies_ha` |
| Input orbital cubes | `angstrom^-3/2` (aims) / `bohr^-3/2` (ABACUS) | — | Override with `--cube-unit` for FHI-aims only; ABACUS cubes are fixed at `bohr^-3/2` and `abacus-nao` rejects unit overrides |
| Conditional & NTO densities | $\mathrm{Å}^{-3}$ | `bohr^-3` | `--cube-output-unit angstrom^-3` switches cube unit |
| Raw conditional amplitudes | $\mathrm{Å}^{-3}$ | — | Divide by $\sqrt{\text{raw\_integral}}$ for $\mathrm{Å}^{-3/2}$ |
| Average densities | Explicit | Explicit | FHI-aims requires `--cube-unit`; ABACUS defaults output to `bohr^-3` |
