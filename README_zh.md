<p align="center">
  <img src="docs/Logo.png" alt="LibBSE Logo" width="429">
</p>

# LibBSE

[English](README.md)

LibBSE 在 FHI-aims、ABACUS 和 LibRPA 的输出基础上求解周期体系的 Bethe–Salpeter 方程。它通过 LibRPA 读取基态数据，用 LibRI 构造 BSE 矩阵，用 ELPA 对角化 Tamm–Dancoff（TDA）和完整 BSE 问题，并计算速度规范下的振子强度和光谱。许可证为 [GNU LGPLv3](LICENSE)。

## 文档

用户文档是 [`docs/`](docs/) 下的三个 HTML 页面，从代码目录直接用浏览器打开即可（公式通过 CDN 加载 KaTeX）。

| 页面 | 内容 |
| --- | --- |
| [`docs/build.html`](docs/build.html) | 编译：依赖、两个源码树、环境变量、LibBSE 与独立 LibRPA 驱动的 CMake 命令、测试、常见错误。 |
| [`docs/workflow_guide.html`](docs/workflow_guide.html) | 交互式工作流：选择 DFT 程序、GW 来源和 BSE 模式，页面给出每一步的输入文件、所需/产生的文件，并生成 `libbse.in`。 |
| [`docs/manual.html`](docs/manual.html) | `libbse.in` 每个选项的参考（类型、默认值、取值、作用）和输出文件说明。 |

所有工作流的 Si 算例在 [`examples/`](examples/README.md)。

## 快速开始

```sh
# 编译（完整参数见 docs/build.html）
cmake -S . -B build -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_Fortran_COMPILER=mpifort \
  -DEXTERNAL_ELPA_DIR=$ELPA_PREFIX \
  -DCEREAL_INCLUDE_DIR=thirdparty/cereal-1.3.0/include \
  -DLIBRPA_INCLUDE_DIR=../LibRPA/include \
  -DLIBRI_INCLUDE_DIR=thirdparty/LibRI/include \
  -DLIBCOMM_INCLUDE_DIR=thirdparty/LibComm/include
cmake --build build -j 8
ctest --test-dir build --output-on-failure

# 运行：libbse.in 从当前目录读取
cd examples/01_abacus_librpa_libbse
OMP_NUM_THREADS=4 mpirun -np 4 /path/to/LibBSE/build/LibBSE
```

`LibBSE` 可执行文件通过 [HGAQ/LibRPA_LibBSE 的文件读取接口](https://github.com/HGAQ/LibRPA_LibBSE/commit/7551e28df26175167eb2415e5dbbaf5bec7d1ce6)加载输入。已用链接中的提交与随附的 LibRI 完成测试。用 `LIBRPA_INCLUDE_DIR` 指定该源码的头文件目录。

## 有限激子动量

在完整均匀的 BSE 网格上，可在 `libbse.in` 中加入以下设置。示例要求第一方向的网格点数是 3 的倍数。

```text
bse_q 1/3 0 0
bse_tda tda
output_dir bse_q_third
```

[`bse_q`](docs/manual.html#bse_q) 采用倒格矢分数坐标，默认为零，平移后必须仍落在同一网格。不同动量使用独立输出目录。

有限动量下，[`LibBSE` 命令行程序](driver/main.cpp)默认求静态 TDA。设置 [`bse_tda full`](docs/manual.html#bse_tda) 可求完整静态 BSE，`both` 则两者都算。相互作用通道需要批量 RI。完整 BSE 使用 ELPA 的分布式复厄米求解器，要求稳定性矩阵正定。`exciton_momentum.dat` 记录 $k$、$k+Q$ 的网格下标，完整 BSE 还记录 $k-Q$。程序跳过垂直光谱。ExciView 尚未读取该动量映射，请仅用于 $Q=0$ 的结果。

命令行程序的交换项沿用 $Q=0$ 的约定，使用未经屏蔽的截断库仑相互作用 $V_{\mathrm{cut}}(Q)$。从偶数粗网格插值时，建议启用 [`bse_w_boundary_average`](docs/manual.html#bse_w_boundary_average) 对 $W(q)$ 和 $V_{\mathrm{cut}}(Q)$ 的边界像取平均。

[`MolecularLri` C++ 接口](src/bse/molecular_lri.h)提供 $A_Q$ 和 $B_Q$ 各自的 Hartree 项和屏蔽项。用 `MomentumScope::paired` 和 `set_momentum` 可复用已变换的轨道构造 $A_{-Q}$。向 `initialize` 直接传入三个张量映射时，选择 `InputSource::tensor_maps`。将 `InputParameters::output_dir` 留空可关闭各进程的日志。

## 使用 ExciView 分析激子

ExciView v0.5.0 结合 LibBSE 本征矢与 FHI-aims 轨道 cube 文件（TDA 或完整 BSE）或 ABACUS 轨道（标量 TDA），计算条件电子和空穴密度。它还支持 Mulliken 布居分析和标量 TDA 的自然跃迁轨道分析。激子报告、Mulliken 布居和平均密度计算也支持 LibBSE 的完整 BSE 结果。它位于 [`tools/ExciView/`](tools/ExciView/README.md)（[BSD 3-Clause](tools/ExciView/LICENSE)）。转换一次完成的计算：

```sh
python3 tools/Formats/libbse_to_exciview.py RUN_DIR --v-start 4 --c-start 7 -o excitons.npz
```

能带编号从 1 开始；完整 BSE 输出加 `--bse-mode full`。见 [例子 09](examples/09_libbse_exciview_analysis/README.md)。

## 开发者说明

- 测试：`ctest --test-dir build -LE 'integration|real_si'` 运行快速测试，`-L real_si` 运行自带的 Si 2×2×2 算例。清单见 [`regression_test/doc/UNIT_TESTS.md`](regression_test/doc/UNIT_TESTS.md)。
- `ScopedTimer` 在作用域结束时打印墙钟/CPU 时间和已登记的数组内存。只有在所有 rank 以相同顺序进入相同作用域时才传入通信子作为第四个参数。
- 内存报告（十进制 MB）只统计已登记的数组，不是进程 RSS：ELPA/BLAS/MPI 工作区和表达式临时量不计入。新数组在分配后用 `auto name_memory = watch_memory("name", name);` 登记，使用期间保持 guard 存活，大的 resize 之后调用 `MemoryTracker::instance().checkpoint()`。
