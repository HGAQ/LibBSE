# Dynamical transition orbitals (DTOs)

DTOs compare an occupied subspace at time $t$ against the initial occupied reference, identifying hole and excited-electron orbitals using only occupied *ket coefficients* in a common basis (unlike linear-response [NTOs](nto.md)).

Reference: R. Zhou and Y. Kanai, *J. Chem. Phys.* **154**, 054107 (2021), [DOI 10.1063/5.0035435](https://doi.org/10.1063/5.0035435) · [DTO tutorial](tutorials/dto.md).

## Principal angles at one k-point

Let $R = C_{\mathrm{ref}}$, $T = C_t$, and $M = R^\dagger S T$, orthonormal in Hermitian positive-definite metric $S = L L^\dagger$. `residual_exact` mode projects twice and takes the thin SVD:

$$D_1 = T - R M, \qquad D = D_1 - R(R^\dagger S D_1), \qquad X = L^\dagger D = U\,\operatorname{diag}(\sin\theta_p)\,V^\dagger.$$

- Pair weights are $w_p = \sin^2\theta_p$ ($X = D$ for orthonormal bases), avoiding condition-number squaring and cancellation in $1 - \sigma_p(M)^2$.
- With $B = MV$ and $c_p = \|B_p\|_2$, $T V_p = c_p h_p + \sin\theta_p\, e_p$, where $h_p = R B_p / c_p$ and $L^\dagger e_p = U_p$ (reprojected twice and metric-orthonormalized). Near-unit promotion clusters rotate via overlap SVD; zero-cosine complements supply missing holes. Modes $\le$ `--sin-tol` set electron vectors to zero and `active_mask = false` while keeping their weights.
- `overlap_only` (`M` alone) uses $1 - \sigma_p(M)^2$, losing precision near $\theta \sim 10^{-8}\text{ rad}$ with no coefficients or tracking; `residual_exact` resolves down to $10^{-14}\text{ rad}$.

## Input NPZ v1

Finite numeric arrays (`allow_pickle=False`) with scalar integer `schema_version=1`. Dimensions $F, K, B, N$ = frames, k-points, basis, occupied orbitals; supply either (`C_ref`, `C_t`, optional `S`) or `M`:

| Key | Shape | Meaning |
| --- | --- | --- |
| `C_ref` | `(K,B,N)` or `(B,N)` | Reference occupied orbitals |
| `C_t` | `(F,K,B,N)` | Time-dependent occupied orbitals |
| `S` | `(B,B)` or `(K,B,B)` | Optional Hermitian positive-definite metric (default $I$) |
| `M` | `(F,K,N,N)` | Alternative to `C_ref`/`C_t`/`S` |
| `times` | `(F,)` | Optional times (a.u.) |
| `kpoints` | `(K,3)` | Optional fractional k-coordinates |
| `k_weights` | `(K,)` | Optional nonnegative quadrature (normalized to 1; default uniform) |
| `spin_factor` | scalar | `2` restricted (default), `1` explicit spin |

Omit `F` for one frame (or `F, K` at one k-point); a 3D array always has a k-axis, so keep `(F, 1, B, N)` for multi-frame molecules. Fractional occupations and changing basis sets are unsupported. Excited count $N_{\mathrm{ex}} = g\sum_{kp} a_k w_{kp}$; participation $(\sum x)^2/\sum x^2$ (per-k $x_p=w_{kp}$; per-frame $x_{kp}=a_k w_{kp}$).

```python
import numpy as np, exciview

angles = np.array([0.0, 1e-8, 0.1])
ref = np.eye(2, 1)
td = np.stack([np.cos(angles), np.sin(angles)], axis=1)[:, None, :, None]
np.savez("kick.npz", schema_version=1, C_ref=ref, C_t=td, times=[0.0, 0.1, 0.2])
print(exciview.dto(ref, td)["excited_electrons"])
```

## Commands and output

```sh
exciview dto run --source kick.npz --output-prefix out/kick --frames 0 1 2 --track-modes
exciview dto import-qbach --log qbach.out --cubes-dir amplitudes --write-density-cubes --output-prefix out/qbach
```

Defaults: all frames sorted descending per k-point (`--frames` must be strictly increasing), `--ortho-tol 1e-10`, `--sin-tol 1e-12`, `--cos-tol 1e-12`. `--track-modes` matches consecutive frames per k-point by maximizing squared hole+electron metric overlaps (only the joint subspace is invariant at degeneracy). Outputs use atomic hash-linked `.json` + `.npz` (`precision_mode`, `frame_indices`, `source_order`, `weights`, `sin_theta`, `cos_theta`, `theta`, `active_mask` or `cos2_theta`, and in orbital mode `hole`, `electron`, `rotated_td`, `max_he_overlap`, `max_ref_ortho_err`, `max_td_ortho_err`).

## Read-only QBACH import

Follows QBACH [EhrenSampleStepper.cc](https://github.com/chrsshpr/QBACH/blob/6e64062d5128a9891b6fb93a66c9f1a6c09b8b15/src/qball/EhrenSampleStepper.cc), [TDNaturalOrbital.cc](https://github.com/chrsshpr/QBACH/blob/6e64062d5128a9891b6fb93a66c9f1a6c09b8b15/src/qball/TDNaturalOrbital.cc#L153-L184), and [SlaterDet.cc](https://github.com/chrsshpr/QBACH/blob/6e64062d5128a9891b6fb93a66c9f1a6c09b8b15/src/qball/SlaterDet.cc#L849). Each `<nto_set>` maps to one frame (`--spin-factor 1` for explicit spin), storing `cos2_theta` and `weights = clip(1 - cos2_theta, 0, 1)` (warns for $\cos^2\theta_p \ge 1 - 10^{-10}$, QBACH's 10-decimal limit). Handles `electron_projection`/`elec_projection` tags and validates table widths and occupied/virtual counts.

Pass a folder containing **only raw QBACH modulus cubes** $A(\mathbf{r}) = \sqrt{\Omega}\,|\psi(\mathbf{r})|$ ($\Omega = N\Delta V$ in $\mathrm{bohr}^3$). `--write-density-cubes` writes $A^2/\Omega$ ($\mathrm{bohr}^{-3}$), preserving QBACH's half-grid shift and origin $-(a_0+a_1+a_2)/2$. `raw_squared_integral = mean(A²)` equals `1` for electron/rotated cubes and $\cos^2\theta$ for hole cubes. Filenames do not encode the orbital index, and their MD counter can differ from the log iteration; match each hole cube to its `cos2_theta` entry manually before calling `exciview.io.qbach.qbach_amplitude_cube_to_density(path, output, cos2_theta=...)` (or `normalize=True`). Phases cannot be reconstructed.

## Benzene verification

See [examples/dto_benzene/README.md](../examples/dto_benzene/README.md), [validation/dto-benzene.json](../validation/dto-benzene.json), and the [DTO tutorial](tutorials/dto.md).
