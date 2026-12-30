# OptiWeight

### Analytical Weight-Space Compilation for Optimal Lightweight Neural Control

**不用梯度下降，不用黑箱强化学习，也不用重新训练。**
写下控制律，得到一个能求解它的小型神经网络。

[![演示：把安全滤波器编译成网络权重](media/teaser_OptiWeight_preview.gif)](media/teaser_OptiWeight_28s.mp4)

[**在线演示**](https://jiseong1002016.github.io/OptiWeight) · [**论文 PDF**](paper/OptiWeight.pdf) · [**一页技术报告（英文）**](REPORT.md) · [English](README.md)

OptiWeight 把控制规格编译成普通的稀疏神经网络。支持的规格包括二次规划（QP）、控制障碍函数（CBF）安全滤波器、带迟滞的自动机，以及附加的安全规则。网络精确执行求解器的迭代步骤，可以导出为 PyTorch 模型或 C++17 头文件。

## 主要结果

| 任务 | 编译网络的非零权重 | 与最优解的距离：编译 | 最好的训练网络 | 分布外违反率：编译 | 训练（原始数据） | 训练（加入分布外数据） |
|---|---:|---:|---:|---:|---:|---:|
| 抓取力分配 | **22** | 7.1e-7 N | 0.049 N | **0%** | 59.2% 到 85.9% | 0.1% 到 0.7% |
| 安全滤波器 | **63** | 2.6e-3 m/s² | 0.019 m/s² | **0%** | 10.9% 到 23.7% | 0.4% 到 0.9% |
| 混合力控制 | **35** | 5.0e-7 N | 0.014 N | **0%** | 16.5% 到 30.0% | 0.2% 到 1.9% |

说明：

- 这三个网络按照编译器的规则为每个任务手工定制。编译器的默认输出更大，见下表。
- 训练网络有 250 到 25,000 个权重，每种设置 3 个随机种子。距离是分布内测试的平均值，"最好的训练网络"取自所有方法和规模。
- 违反率来自原始对偶训练，每个数值是 3 个随机种子的平均值，范围对应不同的网络规模。超出限制 0.01 以上算作违反。
- 在抓取任务上，给训练网络加输出截断后也没有违反。因此，满足约束并不一定需要编译。编译的优势是不用数据、网络很小，同时更精确。
- 全部使用 32 位权重和仿真数据。

编译器默认规格的输出：

| 控制器 | 非零权重 | FP32 权重表 | INT8 权重表 |
|---|---:|---:|---:|
| 抓取 QP | 184 | 1,652 字节 | 932 字节 |
| 多障碍安全滤波器 | 114 | 900 字节 | 520 字节 |
| 迟滞自动机 | 67 | 468 字节 | 276 字节 |

大小不含代码。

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

核心步骤并不是我们首先提出的。[ReLU-QP](https://arxiv.org/abs/2311.18056)（Bishop 等，2023）已经把求解 QP 的 ADMM 改写成权重共享的 ReLU 网络，目标是在 GPU 上快速求解。[TinyMPC](https://arxiv.org/abs/2310.16985) 在微控制器上运行基于 ADMM 的预测控制。我们增加了面向多种控制规格的编译器、权重数量的上下界、输出检查，以及可以加到已训练策略上的模块。"权重空间编程"一词来自 [Takehi 等（2026）](https://rikiyat.github.io/blog/weight-space-programming/)。

## 仓库内容

- `wsp_compile/`：编译器、检查、INT8 量化、C++17 导出和测试
- `theory/`：[定理与证明（英文）](theory/THEOREMS_AND_PROOFS.md)、数值验证和测试
- `examples/`：两个 notebook
- `docs/`：项目主页和浏览器演示
- `paper/`：预印本

运行测试：`pip install -e ".[test]"`，然后执行 `pytest`。需要 g++ 和 pdflatex，大约两分钟。测试覆盖编译器和理论部分。基准实验的训练脚本、抓取控制器以及视频中的 Raisin 插件不包含在本仓库中。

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
  title  = {OptiWeight: Analytical Weight-Space Compilation for Optimal Lightweight Neural Control},
  author = {Kim, Jiseong},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/jiseong1002016/OptiWeight}
}
```

MIT 许可证。本文档由 AI 辅助起草。
