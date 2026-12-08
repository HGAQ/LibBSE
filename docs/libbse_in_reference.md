# `libbse.in` 选项速查与模板

对应源码 `src/parameter/parameter.h` / `parameter.cpp`（2026-12-08，33 个选项）。
规则：每行 `key value`，同一键以最后一次出现为准，未知键报错；布尔值接受
`1/0`、`t/f`、`true/false`、`.true./.false.`、`yes/no`；相对路径以 `libbse.in`
所在目录为准（`screened_dir` 默认取 `input_dir` 上一级下的 `librpa.d`）。

旧版 FHI-aims BSE 关键字 `bse_continue`、`bse_q_approx_mode`、`abs_gauge` 已删除，
写出会报未知选项错误。

## 1. 输入数据（6）

| 选项 | 默认 | 取值 / 说明 |
| --- | --- | --- |
| `input_dir` | 必填 | KS、RI 系数、Coulomb 等导出目录 |
| `input_format` | `auto` | `auto`、`librpa`、`fhi_aims`；auto 按 `basis_out` 的 producer 标签判断 |
| `qp_data` | 空 | QP 能量文件；相对运行目录解析，不是相对 `input_dir` |
| `qp_format` | `auto` | `auto`、`energy_qp`、`fine_band`；auto 只识别字面名 `energy_qp` |
| `wavefunction_gauge` | `auto` | `auto`、`native`、`first_k`；auto 对 aims 取 native，其余取 first_k |
| `output_dir` | `libbse.d` | 输出目录 |

## 2. 屏蔽相互作用 W（7）

| 选项 | 默认 | 取值 / 说明 |
| --- | --- | --- |
| `screened_format` | `librpa_wc` | `librpa_wc`（Wc(R)，LibBSE 加一次 V_cut）、`fhi_aims_w`（完整 W，原样使用）、`fhi_aims_chi0`、`librpa_chi0`（χ₀ → 重建 W）、`full_w_binary` |
| `screened_dir` | `<input_dir>/../librpa.d` | 屏蔽文件目录 |
| `chi0_coulomb_metric` | `full` | `full`（ε 用 V_full，W 外侧 V_cut，生产设置）、`single_cut`（历史对照，须 `chi0_headwing false`） |
| `chi0_headwing` | `true` | χ₀ 路径在 Γ 加解析 head/wing；需要 SCF 网格 `velocity_matrix` |
| `chi0_coulomb_eigensolver` | `elpa` | `elpa`、`scalapack`（旧路径备份） |
| `bse_w_boundary_average` | `false` | 偶数网格 BZ 边界 W 平均；要求 `bse_plasma_energy_ev 0` |
| `out_screening_matrices` | `false` | 输出 `screening_q_<i>.bin` 诊断矩阵 |

## 3. BSE 空间与网格（4）

| 选项 | 默认 | 取值 / 说明 |
| --- | --- | --- |
| `nocc` | `4` | 价带条数（spinor 时为旋量态数） |
| `nvirt` | `4` | 空带条数 |
| `bse_use_fine_kgrid` | `1` | `0` 直接用 SCF 网格；`1` 用 `band_kpath_info` 细网格并插值 W、V。**单网格必须写 0** |
| `bse_nstates` | `-1` | 保存/求解的激发态数，`-1` 为全部 |

## 4. 求解器与通道（5）

| 选项 | 默认 | 取值 / 说明 |
| --- | --- | --- |
| `bse_spin_types` | `singlet triplet` | 列表，`singlet`(2V−W)、`triplet`(−W)、`rpa`(2V)、`ipa`(0)；纯 ipa 走直接排序路径 |
| `bse_tda` | `both` | `tda`、`full`、`both`；纯 ipa 只允许 tda |
| `bse_solver` | `elpa` | `elpa` 构造并对角化；`spectrum` 读已有能量/振幅只重算光谱（MPI 数须相同） |
| `bse_ri_hartree` | `true` | singlet/rpa 必须为 true；false 只对 triplet/ipa 合法且无实际效果 |
| `bse_plasma_energy_ev` | `0` | >0 启用一次性有效动态核；要求 χ₀ 输入、`bse_tda tda`、`bse_solver elpa` |

## 5. 性能与内存（3）

| 选项 | 默认 | 取值 / 说明 |
| --- | --- | --- |
| `bse_memory_optimized` | `true` | 求解后释放矩阵、启用批处理 RI 路径 |
| `bse_ri_batch_blocks` | `64` | 每 rank 每批返回的 k 对块数上限；`0` = 旧的一次性路径 |
| `bse_screened_a_hermitian` | `false` | 只算半数 k 对再共轭补全，要求 `bse_memory_optimized true` 且批块 ≥ 2；实测 screened A 快约 2 倍 |

## 6. 光学与光谱（6）

| 选项 | 默认 | 取值 / 说明 |
| --- | --- | --- |
| `velocity_kgrid` | `coarse` | `coarse`：`input_dir/velocity_matrix` 在 SCF 网格上，必要时 k→R→k 插值；`fine`：直接给细网格文件 |
| `velocity_file` | 空 | 仅 `velocity_kgrid fine` 时使用，默认 `<input_dir>/velocity_matrix` |
| `spectrum_broadening_ev` | `0.10` | Lorentz 半高半宽，eV |
| `spectrum_energy_step_ev` | `0.01` | 光谱步长，eV |
| `spectrum_energy_min_ev` | `0.0` | 光谱下限，eV |
| `spectrum_energy_max_ev` | `-1.0` | 负值 = 最高激发能 + 5 个半宽 |

## 7. 输出（2）

| 选项 | 默认 | 取值 / 说明 |
| --- | --- | --- |
| `out_bse_eigenvectors` | `true` | 写 `Excitation_Amplitude_*`；`spectrum` 重启和 ExciView 需要 |
| `out_bse_ab` | `false` | 保留：输出原始 A/B 矩阵，当前置 true 报错 |

分支 `worktree-libbse-chi0-builder` 另有 `screened_format libbse_chi0` 及
`chi0_coarse_grid`、`w_coarse_grid`、`chi0_frequency_ha`、`chi0_energy_source`、
`chi0_nstates`，合并后归入第 2 节。

## 8. 模板

### T1 ABACUS → LibRPA Wc → LibBSE，单网格静态 TDA

```text
input_dir                  OUT.librpa
input_format               librpa
qp_data                    energy_qp
qp_format                  energy_qp
screened_format            librpa_wc
screened_dir               librpa.d
output_dir                 libbse.d
nocc                       4
nvirt                      4
bse_nstates                -1
bse_solver                 elpa
bse_spin_types             singlet
bse_tda                    tda
bse_use_fine_kgrid         0
wavefunction_gauge         first_k
spectrum_broadening_ev     0.10
spectrum_energy_step_ev    0.01
spectrum_energy_min_ev     0.0
spectrum_energy_max_ev     12.0
```

### T2 FHI-aims 原生 W，粗网格 → 细网格插值（例如 3×3×3 → 4×4×4）

```text
input_dir                  aims_export
input_format               fhi_aims
qp_data                    aims_gw/energy_qp
qp_format                  energy_qp
screened_format            fhi_aims_w
screened_dir               aims_gw
output_dir                 libbse.d
nocc                       4
nvirt                      3
bse_nstates                -1
bse_solver                 elpa
bse_spin_types             singlet
bse_tda                    tda
bse_use_fine_kgrid         1
wavefunction_gauge         native
velocity_kgrid             coarse
spectrum_broadening_ev     0.10
spectrum_energy_step_ev    0.01
spectrum_energy_min_ev     0.0
spectrum_energy_max_ev     12.0
```

### T3 FHI-aims χ₀ → W（head/wing），有效动态 BSE

```text
input_dir                  aims_export
input_format               fhi_aims
qp_data                    aims_gw/energy_qp
qp_format                  energy_qp
screened_format            fhi_aims_chi0
screened_dir               aims_gw
chi0_coulomb_metric        full
chi0_headwing              true
chi0_coulomb_eigensolver   elpa
output_dir                 libbse.d
nocc                       4
nvirt                      3
bse_nstates                -1
bse_solver                 elpa
bse_spin_types             singlet
bse_tda                    tda
bse_use_fine_kgrid         0
bse_plasma_energy_ev       15
wavefunction_gauge         native
spectrum_broadening_ev     0.10
spectrum_energy_step_ev    0.01
spectrum_energy_min_ev     0.0
spectrum_energy_max_ev     12.0
```

### T4 大体系生产设置（内存批处理 + Hermitian 半矩阵 + 细网格速度文件）

```text
input_dir                  aims_export
input_format               fhi_aims
qp_data                    aims_gw/energy_qp
qp_format                  energy_qp
screened_format            fhi_aims_w
screened_dir               aims_gw
output_dir                 libbse.d
nocc                       48
nvirt                      32
bse_nstates                -1
bse_solver                 elpa
bse_spin_types             singlet
bse_tda                    tda
bse_use_fine_kgrid         1
wavefunction_gauge         native
velocity_kgrid             fine
velocity_file              aims_fine_scf/velocity_matrix
bse_memory_optimized       true
bse_ri_batch_blocks        64
bse_screened_a_hermitian   true
out_bse_eigenvectors       false
spectrum_broadening_ev     0.10
spectrum_energy_step_ev    0.01
spectrum_energy_min_ev     0.0
spectrum_energy_max_ev     12.0
```

`out_bse_eigenvectors false` 后不能再做 `spectrum` 重启或 ExciView 分析。

### T5 只重算光谱（spectrum 重启，MPI 进程数与原始运行相同）

```text
input_dir                  aims_export
input_format               fhi_aims
qp_data                    aims_gw/energy_qp
qp_format                  energy_qp
screened_format            fhi_aims_w
screened_dir               aims_gw
output_dir                 libbse.d
nocc                       4
nvirt                      3
bse_nstates                -1
bse_solver                 spectrum
bse_spin_types             singlet
bse_tda                    tda
bse_use_fine_kgrid         0
bse_plasma_energy_ev       0
wavefunction_gauge         native
spectrum_broadening_ev     0.05
spectrum_energy_step_ev    0.005
spectrum_energy_min_ev     0.0
spectrum_energy_max_ev     8.0
```

### T6 独立粒子近似对照（IPA，不用 LibRI / ELPA）

```text
input_dir                  OUT.librpa
input_format               librpa
qp_data                    energy_qp
qp_format                  energy_qp
output_dir                 libbse_ipa.d
nocc                       4
nvirt                      4
bse_spin_types             ipa
bse_tda                    tda
bse_use_fine_kgrid         0
wavefunction_gauge         first_k
spectrum_broadening_ev     0.10
spectrum_energy_step_ev    0.01
spectrum_energy_min_ev     0.0
spectrum_energy_max_ev     12.0
```
