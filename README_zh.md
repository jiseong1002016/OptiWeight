# OptiWeight: Lightweight Weight-Space Programming Infrastructure for Control Specifications

**写下控制规格，得到一个尽量少用权重、能运行求解器的稀疏网络。**

[![OptiWeight 影片：RaiSim 中的四项机器人控制实验](media/cinema_v2/teaser_OptiWeight_cinema_v2_preview.gif)](media/cinema_v2/teaser_OptiWeight_cinema_v2.mp4)

[观看影片（57.7 秒）](media/cinema_v2/teaser_OptiWeight_cinema_v2.mp4) · [RaiSim 原生 OpenGL 片段（22.7 秒）](media/raisim_native/raisim_native_proof.mp4) · [编译器介绍（28 秒）](media/teaser_OptiWeight_28s.mp4)

[在线演示](https://jiseong1002016.github.io/OptiWeight) · [预印本 PDF](paper/OptiWeight.pdf) · [结果报告（英文）](REPORT.md) · [English](README.md)

OptiWeight 是面向小规模已知模型控制任务的开源轻量级权重空间编程（WSP）基础设施。给定二次规划（QP）、控制障碍函数（CBF）滤波器、迟滞自动机或冻结策略的附加门控规则，编译器无需训练即可生成稀疏的 PyTorch ReLU 或 GRU 网络，检查输出边界，量化至 INT8 后再次检查，并导出 C++17 头文件。减少权重是设计目标，未证明全局最小。有限次迭代后仍可能有残差。

## RaiSim 500 Hz 四项实验

RaiSim 2.17.0，Kinova 六关节机械臂加 Robotiq 2F-85 夹爪，`FORCE_AND_TORQUE` 控制。网络以 500 Hz 运行，物理仿真为 2 kHz。仅为仿真结果。权重数指非零参数，包含偏置。下表为种子 42 的结果。

| 实验 | 原来 | OptiWeight | 变化 | RaiSim 中的表现 |
|---|---:|---:|---:|---|
| 1. 压缩训练好的抓取控制器 | 101 | 61 | −39.6% | 夹住方块，指令违反率 0% |
| 2. 从 W = 0 写入安全滤波器 | 0 | 26 | 无需训练 | 与玻璃杯零接触，最小间隙 43.8 mm |
| 3. 融合三个稠密传感器网络 | 3,042 | 1,138 | −62.6% | 跟踪误差与稠密网络组相差不超过 1.3% |
| 4. 给冻结策略打补丁 | 851,590 | + 42 | +0.0049% | 握力突增测试中夹住方块，未打补丁时掉落 |

实验 4 的补丁在 100,000 个正常状态上的动作漂移为 0.000000。

**看数字时请注意：**

- **实验 1。** 另外两个种子为 −37.5% 和 −16.9%。如果把约束直接交给训练网络，它只需 55 到 57 个权重，比我们的更少。种子 44 上，压缩后的网络能夹住方块，但跟踪误差未达标。
- **实验 2。** 这个 26 权重的滤波器是针对该通道手工设计的，通用编译器在这里需要 111 个权重。27 到 35 个权重的训练网络同样不碰杯子，离线测试中超出容差的违反率为 2.2% 到 3.8%。影片中杯子倒下的画面来自种子 44：不加滤波器、以及把训练网络剪到 26 个权重时，各碰倒一只。在另外两个种子上，剪小的网络没有碰到杯子，只是没通过离线测试。
- **实验 3。** 另外两个种子为 −61.1% 和 −54.5%。节省只是相对稠密网络而言。普通剪枝加微调可以更轻，分别为 845、727 和 687 个权重。
- **实验 4。** 这里用的是替代策略：与我们的抓取策略规模相同、训练时没有加入约束的新网络。手写的截断函数与该补丁在数学上等价。
- **压力。** 147 kPa 的限制按两侧指垫的平均值、经 20 ms 滤波后判断。使用我们的压缩网络和补丁网络时，未滤波的单侧峰值最高为 247 kPa，每次运行最多持续 2 个控制步。

影片中机器人和物体的运动来自 RaiSim 日志，由 Blender 渲染。权重图形为示意。原生片段由 RaiSim 自带的 OpenGL 渲染器实时绘制，展示的是另外三个较早的任务，网络分别有 86、184 和 57 个权重，不是上面的四项实验。

[全部种子的完整结果（英文）](results/four_demos_v2_summary.md) · [原始基准数据](results/four_demos_v2_benchmark.json)。实验代码尚未放入本仓库。

## 与达到同等表现的最轻训练网络相比，权重减少多少？

这是独立于上述四项实验的另一组基准，任务和匹配标准都不同。

**没有受测训练配置同时达到精度和可行性要求。** 因此三项任务的完整匹配均无法计算减重百分比。末行仅比较可行性。

| 任务与标准 | OptiWeight NNZ（手工 / 默认） | 达标训练网络最小 NNZ | 权重减少比例 (%) | K（手工 / 默认） | 每步稀疏 MAC（手工 / 默认） | 限制 |
|---|---:|---:|---:|---:|---:|---|
| T1 抓取力 | 22 / 184 | 0/36 达标 | N/A | 1 / 96 | 21 / 13,095 | 锥约束与默认多面近似不同 |
| T2 障碍滤波 | 63 / 114 | 0/19 达标 | N/A | 192 / 128 | 6,548 / 9,504 | 耦合约束仅抽样检查 |
| T3 混合力控制 | 35 / 67 | 0/18 达标 | N/A | 1 / 1 | 26 / 52 | 每个时间步执行一次，切换边界敏感 |
| T1 仅比较可行性 | 22 / — | 252 | **91.27%** | 1 / — | 21 / — | 带输出裁剪，误差更大 |

**事后比较标准。** 在 FP32 仿真数据上，每种方法和规模取种子 42、43、44 的平均值。分布内（ID）与分布外（OOD）两个测试集上，违反率（残差 > 0.01）和相对参考动作的平均误差都不能高于手工网络。共比较 73 种梯度训练配置，包括输出裁剪和循环基线。强化学习的闭环回报不提供同口径的误差，不能用作分母。

| 平均动作误差 | 手工 ID | 手工 OOD | 训练最低 ID | 训练最低 OOD |
|---|---:|---:|---:|---:|
| T1，L2（N） | 7.109e−7 | 1.001e−6 | 0.04931 | 0.009142 |
| T2，L2（m/s²） | 0.002639 | 0.004497 | 0.01893 | 0.1809 |
| T3，绝对值（N） | 4.953e−7 | 4.609e−7 | 0.01376 | 0.1573 |

各列最低值可能来自不同网络。手工网络在两组样本上的违反率均为 0%。仅看可行性，T1 有 18 种带裁剪配置达标，其中三种并列最小，实际 NNZ 为 252（目标 250）。这三种中最低的 ID 平均误差为 0.1246 N。仅在这一标准下，手工网络少用 **100 × (1 − 22/252) = 91.27%** 的非零参数。T2 和 T3 连可行性也没有匹配项。

**计数口径。** NNZ 将非零权重和偏置各存一次。K 为迭代次数或单次前向计算。每步 MAC 按实际调用次数累加矩阵非零项，包含编码和读出。手工 T2 为 20 + 34 × 192。T1 裁剪网络一次前向计算用 228 MAC。不计偏置加法、归一化、激活、逐元素门控与裁剪。稠密内核的实际计算量可能更高。在另一组对偶求解器计时中，手写 C++ 投影梯度更快。

编译器默认规格与手工任务不同，缺少对应的训练对照，只报告开销。下表不含代码。

| 默认控制器 | NNZ | FP32 表 | INT8 表 |
|---|---:|---:|---:|
| 抓取 QP | 184 | 1,652 字节 | 932 字节 |
| 多障碍滤波器 | 114 | 900 字节 | 520 字节 |
| 迟滞自动机 | 67 | 468 字节 | 276 字节 |

## 快速开始

```bash
git clone https://github.com/jiseong1002016/OptiWeight && cd OptiWeight
pip install -e .
optiweight export-cpp --spec cbf --out Filter.hpp --verify
```

最后一条命令会编译一个安全滤波器，生成 C++17 头文件，再用 g++ 构建，并与 PyTorch 的输出对比。

命令名是 `optiweight`，Python 模块名是 `wsp_compile`：

```python
import torch
from wsp_compile import compile_spec, default_multi_cbf_spec

policy = compile_spec(default_multi_cbf_spec())
# 前四个是状态，后两个是期望的控制指令
print(policy.module(torch.tensor([0., 0., 0., 0., 4., 4.])), policy.stats.nnz)
```

其他预设有 `qp`、`hybrid`、`nullspace_gru` 和 `nullspace_mlp`。`--spec` 也接受 YAML 或 JSON 文件。更多例子见 [`examples/`](examples)。

## 什么时候不该用

- **没有模型。** 编译器需要代价函数、约束和可靠的输入，不能从数据中学习新技能。
- **目标平台可以运行 C++。** 同样的迭代手写成 C++，在我们测试的 20 种规模上都更快（中位数 0.37 微秒对 1.22 微秒，迭代 16 次）。该测试使用对偶迭代，目前的编译器尚未包含这种形式。
- **只允许少量循环。** 我们测试了 11 个随机约束矩阵，32 次循环后全部还有违反，其中 6 个到 4,096 次仍未完全消除（同样是对偶迭代）。
- **需要真机证据。** 目前只有仿真和离线测试。
- **需要证明每一条约束。** 输出范围在给定输入区域内有界，耦合约束只做了抽样检查。

INT8 也要谨慎。编译器会加入余量，并重新检查 INT8 网络。如果不加余量，直接把手工定制的混合控制网络取整，分布内有 31% 的时间步违反限制。

## 相关工作

[Kennedy 与 Chua（1988）](https://doi.org/10.1109/31.1783) 和 [Bouzerdoum 与 Pattison（1993）](https://doi.org/10.1109/72.207617) 研究了用设计好的网络求解约束优化问题。机器人领域已有 [Zhang、Wang 与 Xia（2003）](https://doi.org/10.1109/TNN.2003.810607) 的关节受限冗余机械臂解算，以及 [Xia、Wang 与 Fok（IEEE T-RA 2004）](https://doi.org/10.1109/TRA.2004.824946) 的多指手抓取力优化。

[Karg 与 Lucia（IEEE Transactions on Cybernetics，2020）](https://arxiv.org/abs/1806.10644) 研究了线性 MPC 控制律的 ReLU 表示。[Schulze Darup（ECC 2020）](https://doi.org/10.23919/ECC51009.2020.9143957) 用 maxout 网络表示分段仿射函数。[ReLU-QP（Bishop 等，ICRA 2024）](https://doi.org/10.1109/ICRA57147.2024.10611249) 将 ADMM 写成共享权重的 ReLU 网络。[Lupu 与 Necoara（2024）](https://arxiv.org/abs/2401.05076) 展开 MPC 的投影梯度迭代，[Beylunioglu 等（2025）](https://arxiv.org/abs/2510.23737) 无需训练即可推导 QP 网络权重。[TinyMPC（Nguyen 等，ICRA 2024）](https://doi.org/10.1109/ICRA57147.2024.10610987) 在微控制器上运行基于 ADMM 的 MPC。

[Tracr（Lindner 等，NeurIPS 2023）](https://arxiv.org/abs/2301.05062) 和 [ALTA（Shaw 等，TMLR 2025）](https://arxiv.org/abs/2410.18077) 把程序编译成 Transformer。[Progressive Neural Networks（Rusu 等，2016）](https://arxiv.org/abs/1606.04671) 在冻结网络旁增加容量，[REASSURE（Fu 与 Li，ICLR 2022）](https://arxiv.org/abs/2110.07682) 研究局部修复。[Stranghöner 等（2026 年 11 月，博客）](https://jstranghoener.github.io/blog/robotic-weight-space-programming/) 将控制器写入机器人策略中未使用的单元。编译器优先复用结构上隔离的空闲单元，容量不足时追加门控单元。抓取策略实验采用原位复用。

“权重空间编程”一词来自 [Takehi 等（2026 年 11 月，博客）](https://rikiyat.github.io/blog/weight-space-programming/)。[Elsayed 等（2026 年 12 月，预印本）](https://arxiv.org/abs/2612.41432) 的 LoopedWSP 研究算法推理。OptiWeight 将多种控制规格、输出检查、INT8 复查和 C++17 导出整合到一个接口中。

### 中文社交平台文案（草稿）

OptiWeight 将已知模型的控制规格编译成稀疏网络，可复查 INT8 并导出 C++17。仿真中，73 种训练配置均未在两组测试上同时匹配动作误差和违反率。仅比较抓取力违反率，手工网络 22 NNZ 对带输出裁剪的训练网络 252 NNZ，少 91.27%（各运行一次，每步 21 对 228 个稀疏 MAC）。默认编译器另计。独立对偶计时中手写 C++ 更快。

相关工作见上文链接。约束优化与机器人控制沿用 Kennedy 与 Chua（1988）、Bouzerdoum 与 Pattison（1993）、Zhang、Wang 与 Xia（2003）、Xia、Wang 与 Fok（2004）等研究。控制律与求解器参考 Karg 与 Lucia、Schulze Darup、ReLU-QP、Lupu 与 Necoara、Beylunioglu 等及 TinyMPC。编译与修复参考 Tracr、ALTA、Progressive Neural Networks、REASSURE、Stranghöner 等、Takehi 等和 Elsayed 等的 LoopedWSP。

## 仓库内容

- `wsp_compile/`：编译器、检查、INT8 量化、C++17 导出和测试
- `theory/`：[定理与证明（英文）](theory/THEOREMS_AND_PROOFS.md)、数值验证和测试
- `examples/`：两个 notebook
- `docs/`：项目主页和浏览器演示
- `paper/`：预印本

运行测试：`pip install -e ".[test]"`，然后执行 `pytest`。需要 g++ 和 pdflatex，大约两分钟。测试覆盖编译器和理论部分。基准实验的训练脚本、抓取控制器以及Raisin 回放插件不包含在本仓库中。

## RaiSim

论文中的抓取实验使用了 [RaiSim](https://raisim.com)。RaiSim 要求使用它的研究引用：

```bibtex
@article{raisim,
  title     = {Per-contact iteration method for solving contact dynamics},
  author    = {Hwangbo, Jemin and Lee, Joonho and Hutter, Marco},
  journal   = {IEEE Robotics and Automation Letters},
  url       = {www.raisim.com},
  volume    = {3},
  number    = {2},
  pages     = {895--902},
  year      = {2018},
  publisher = {IEEE}
}
```

## 引用

```bibtex
@misc{kim2026optiweight,
  title  = {OptiWeight: Lightweight Weight-Space Programming Infrastructure for Control Specifications},
  author = {Kim, Jiseong},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/jiseong1002016/OptiWeight}
}
```

MIT 许可证。本文档由 AI 辅助起草。
