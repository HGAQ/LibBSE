# Theory & Physical Conventions

This page summarizes the mathematical definitions and unit conventions implemented in `exciview.analysis`. All formulas match the source code directly; for file schemas and fail-closed validation rules, see [data-contract.md](data-contract.md).

## 1. Exciton amplitudes and gauge conventions

For a spin-unpolarized periodic calculation on a uniform, unshifted $\mathbf{k}$-mesh of $N_k$ points with $N_v$ active valence bands and $N_c$ active conduction bands, a $q = 0$ exciton state $S$ is represented by:

- **Tamm–Dancoff approximation (TDA):** a resonant amplitude tensor $X^S_{\mathbf{k}vc}$ normalized to

$$\sum_{\mathbf{k}=1}^{N_k} \sum_{v=1}^{N_v} \sum_{c=1}^{N_c} \left| X^S_{\mathbf{k}vc} \right|^2 = 1.$$

- **LibBSE Full-BSE:** resonant and antiresonant amplitude pairs $(X^S_{\mathbf{k}vc}, Y^S_{\mathbf{k}vc})$ satisfying symplectic normalization $\sum_{\mathbf{k}vc}\left(|X^S_{\mathbf{k}vc}|^2 - |Y^S_{\mathbf{k}vc}|^2\right) = 1$.

**Producer convention canonicalization:** ExciView standardizes amplitudes internally to the `pv_pc_conj` convention used by LibBSE, where $X^S_{\mathbf{k}vc}$ multiplies $\psi_{c\mathbf{k}}(\mathbf{r}_e)\psi_{v\mathbf{k}}^*(\mathbf{r}_h)$. Native FHI-aims ELSI eigenvectors use `pv_conj_pc`, so ExciView conjugates them before contraction. Real-space coherent observables (conditional densities and NTO fields) require the orbital cubes and BSE amplitudes to share the same `native` band phase gauge (e.g., `wavefunction_gauge native` in LibBSE).

---

## 2. Coherent conditional exciton density

Implemented in `exciview.analysis.conditional` (`exciview-conditional`).

For a single exciton state $S$, the two-particle real-space amplitude on the Born–von Kármán (BvK) supercell is

$$\Psi_S(\mathbf{r}_e, \mathbf{r}_h) = \sum_{\mathbf{k}vc} X^S_{\mathbf{k}vc}\,\psi_{c\mathbf{k}}(\mathbf{r}_e)\,\psi_{v\mathbf{k}}^*(\mathbf{r}_h) \quad \text{(TDA)},$$

and in Full-BSE includes the antiresonant contribution:

$$\Psi_S(\mathbf{r}_e, \mathbf{r}_h) = \sum_{\mathbf{k}vc} \left[ X^S_{\mathbf{k}vc}\,\psi_{c\mathbf{k}}(\mathbf{r}_e)\,\psi_{v\mathbf{k}}^*(\mathbf{r}_h) + Y^S_{\mathbf{k}vc}\,\psi_{v\mathbf{k}}(\mathbf{r}_e)\,\psi_{c\mathbf{k}}^*(\mathbf{r}_h) \right] \quad \text{(Full-BSE)}.$$

Fixing the hole at $\mathbf{r}_h$ (or fixing the electron at $\mathbf{r}_e$) evaluates the cell-periodic orbital parts at the fixed coordinate by periodic interpolation, restores their Bloch phases, and evaluates the sum over $\mathbf{k}$ across the BvK supercell via 3D FFT while preserving inter-band and inter-$\mathbf{k}$ coherence.

### Degenerate subspace aggregation

When multiple states $\mathcal{D}$ are supplied via `--states`, ExciView sums their raw squared amplitudes before normalizing over the full BvK volume $\Omega_{\text{BvK}}$:

$$\rho(\mathbf{r}) = \frac{\sum_{S \in \mathcal{D}} \left|\Psi_S(\mathbf{r}; \mathbf{r}_{\text{fix}})\right|^2}{\int_{\Omega_{\text{BvK}}} \sum_{S \in \mathcal{D}} \left|\Psi_S(\mathbf{r}'; \mathbf{r}_{\text{fix}})\right|^2\,\mathrm{d}\mathbf{r}'}.$$

Because $\sum_{S \in \mathcal{D}} |\Psi_S|^2$ is invariant under unitary rotations within a degenerate subspace, this avoids arbitrary basis dependence for degenerate excitons (such as the triply degenerate $T_{1u}$ manifold in rock-salt LiF).

- **Observable metadata:** recorded as `conditional_probability_density` for TDA and `conditional_transition_density_intensity` for Full-BSE.
- **Discrete checks:** ExciView verifies discrete Parseval closure and guards against placing $\mathbf{r}_{\text{fix}}$ on an orbital node (`--min-node-ratio`, default `1e-8`).

---

## 3. Natural transition orbitals (NTOs)

Implemented in `exciview.analysis.nto` (`exciview-nto`, scalar TDA states only).

For each $\mathbf{k}$-point independently, ExciView performs a reduced singular value decomposition of the canonical transition matrix $X_{\mathbf{k}} \in \mathbb{C}^{N_v \times N_c}$:

$$X_{\mathbf{k}} = U_{\mathbf{k}} \Sigma_{\mathbf{k}} V_{\mathbf{k}}^\dagger, \qquad \Sigma_{\mathbf{k}} = \operatorname{diag}(\sigma_{\mathbf{k},0}, \sigma_{\mathbf{k},1}, \dots, \sigma_{\mathbf{k},r-1}), \quad r = \min(N_v, N_c).$$

- **Pair weights & participation ratio:** each NTO pair $(\mathbf{k}, i)$ has weight $\lambda_{\mathbf{k}i} = \sigma_{\mathbf{k}i}^2$, with total norm $W = \sum_{\mathbf{k}i} \lambda_{\mathbf{k}i}$ and participation ratio

$$\mathrm{PR} = \frac{1}{\sum_{\mathbf{k}i} (\lambda_{\mathbf{k}i} / W)^2} = \frac{W^2}{\sum_{\mathbf{k}i} \lambda_{\mathbf{k}i}^2}.$$

- **Hole and electron NTO ket coefficients:** because valence states enter the exciton as bras, `result.hole[k, :, i]` stores $U_{\mathbf{k},:,i}^*$ while `result.electron[k, :, i]` stores $(V_{\mathbf{k}}^\dagger)_{i,:}$ (i.e., column $i$ of $(V_{\mathbf{k}}^\dagger)^\top$). The real-space NTO pair densities on the primitive cell are

$$\rho^{(h)}_{\mathbf{k}i}(\mathbf{r}) = \left| \sum_v U_{\mathbf{k},vi}^*\,\psi_{v\mathbf{k}}(\mathbf{r}) \right|^2, \qquad \rho^{(e)}_{\mathbf{k}i}(\mathbf{r}) = \left| \sum_c (V_{\mathbf{k}}^\dagger)_{ic}\,\psi_{c\mathbf{k}}(\mathbf{r}) \right|^2.$$

- **Coherent folded marginals:** summing weighted pair densities over all $(\mathbf{k}, i)$ produces the exact coherent hole and electron primitive-cell marginals (including inter-band interference), with primitive integral $W$ for orthonormal orbitals (divide by $N_k$ on the BvK supercell).
- **Degenerate singular values (tie groups):** adjacent singular values separated by at most $32\,\varepsilon_{\text{mach}}\max(N_v, N_c)\,\sigma_{\mathbf{k},0}$ are reported as half-open ranges `[k, first, stop]`; only their joint subspace is invariant.

---

## 4. Reciprocal-space weights, Mulliken projections, and average densities

Implemented in `exciview.analysis.reciprocal`, `exciview.analysis.mulliken`, and `exciview.analysis.volumetric` (TDA and LibBSE Full-BSE).

For TDA, use $w_{\mathbf{k}vc} = |X_{\mathbf{k}vc}|^2$ ($\sum_{\mathbf{k}vc} w_{\mathbf{k}vc} = 1$). For LibBSE Full-BSE, use the [unrelaxed attachment and detachment weights](data-contract.md#libbse-full-bse-averages) $w_{\mathbf{k}vc} = (|X_{\mathbf{k}vc}|^2 + |Y_{\mathbf{k}vc}|^2)/N_+$, where $N_+ = \|X\|^2 + \|Y\|^2$. The conditional intensity marginal assigns the Y contribution to the opposite band sectors. In both modes the transition weights give

$$w_{\mathbf{k}} = \sum_{vc} w_{\mathbf{k}vc}, \qquad w^{(h)}_{\mathbf{k}v} = \sum_c w_{\mathbf{k}vc}, \qquad w^{(e)}_{\mathbf{k}c} = \sum_v w_{\mathbf{k}vc}.$$

- **Retained-mass selection:** given `retained_mass` $\in (0, 1]$, ExciView sorts positive weights in descending order (stable C-order tie-breaking) and selects the fewest entries whose cumulative sum reaches the target fraction.
- **Diagonal-band (incoherent marginal) approximation:** Mulliken atomic/orbital projections and average volumetric hole/electron densities weight per-band populations or orbital densities $|\psi_{n\mathbf{k}}(\mathbf{r})|^2$ by $w^{(h)}_{\mathbf{k}v}$ and $w^{(e)}_{\mathbf{k}c}$ and divide by the retained exciton mass (never silently renormalizing by observed Mulliken totals). Inter-band coherences are excluded by construction (`approximation="diagonal_band_approximation"`, `incoherent_marginal=true`).

---

## 5. Optical absorption spectra $\varepsilon_2(\omega)$

Implemented in `exciview.analysis.spectrum` (`exciview-spectrum`, FHI-aims ELSI `BSE_transition_dipole.dat`).

Let $E_S$ be the excitation energy and $|S_{\alpha}|^2$ the squared transition dipole along axis $\alpha \in \{x, y, z\}$ (or the isotropic average $\frac{1}{3}\sum_{\alpha} |S_{\alpha}|^2$ for `--axis average`), with energies and broadening width $\gamma$ converted to Hartree ($E_S^{\text{Ha}}, \omega^{\text{Ha}}, \gamma^{\text{Ha}}$) and primitive cell volume $\Omega$ in Bohr$^3$.

- **Gaussian broadening** (matching the official FHI-aims periodic-BSE tutorial Python implementation):

$$\varepsilon_2(\omega) = \frac{4\pi^2}{N_k \Omega}\,\frac{1}{\sqrt{2\pi}\,\gamma^{\text{Ha}}} \sum_S \frac{|S_{\alpha}|^2}{(E_S^{\text{Ha}})^2} \exp\!\left[-\frac{(\omega - E_S)^2}{2\gamma^2}\right].$$

- **Lorentzian broadening** (causal, odd-symmetric kernel vanishing at $\omega = 0$ and nonnegative for $\omega > 0$):

$$\varepsilon_2(\omega) = \frac{4\pi}{N_k \Omega} \sum_S \frac{|S_{\alpha}|^2}{(E_S^{\text{Ha}})^2} \left[\frac{\gamma^{\text{Ha}}}{(\omega^{\text{Ha}} - E_S^{\text{Ha}})^2 + (\gamma^{\text{Ha}})^2} - \frac{\gamma^{\text{Ha}}}{(\omega^{\text{Ha}} + E_S^{\text{Ha}})^2 + (\gamma^{\text{Ha}})^2}\right] = \frac{4\pi}{N_k \Omega} \sum_S \frac{|S_{\alpha}|^2}{(E_S^{\text{Ha}})^2}\,\frac{4\gamma^{\text{Ha}} \omega^{\text{Ha}} E_S^{\text{Ha}}}{\left[(\omega^{\text{Ha}} - E_S^{\text{Ha}})^2 + (\gamma^{\text{Ha}})^2\right]\left[(\omega^{\text{Ha}} + E_S^{\text{Ha}})^2 + (\gamma^{\text{Ha}})^2\right]}.$$

Each transition retains a fraction $\frac{2}{\pi}\arctan(E_S / \gamma)$ of its Gaussian spectral weight over $\omega > 0$ (tending to $1$ as $\gamma \to 0$). Because primary FHI-aims periodic-BSE sources do not establish a unique dimensionless oscillator-strength normalization from `BSE_transition_dipole.dat`, ExciView exports raw complex $S$ and $|S|^2$ and marks oscillator strength as unavailable.

---

## 6. Unit conventions summary

| Quantity | Python API & NPZ | `.cube` output (default) | Notes |
| --- | --- | --- | --- |
| Coordinates & cell vectors | Å | Bohr | Gaussian cube files always store Bohr geometry |
| Excitation energies & broadening | eV | — | Converted internally to Hartree for $\varepsilon_2(\omega)$; raw LibBSE import NPZ stores `energies_ry`/`energies_ha` |
| Input orbital cubes (`--cube-unit`) | `angstrom^-3/2` (aims) / `bohr^-3/2` (ABACUS) | — | Explicit override via `--cube-unit` |
| Conditional & NTO densities | Å$^{-3}$ | `bohr^-3` | Switchable via `--cube-output-unit angstrom^-3` |
| Raw conditional amplitudes | Å$^{-3}$ | — | Unnormalized; divide by $\sqrt{\text{raw\_integral}}$ for Å$^{-3/2}$ |
| Average densities | Explicit unit | Explicit unit | FHI-aims preserves input cube unit (`bohr^-3` or `angstrom^-3`); ABACUS defaults to `bohr^-3` |
