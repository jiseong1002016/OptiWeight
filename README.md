# OptiWeight

### Analytical Weight-Space Compilation for Optimal Lightweight Neural Control

**No gradient descent. No black-box RL. No retraining.**
Write down the control law. Get a tiny neural network that solves it.

[![Teaser: a safety filter compiled into network weights](media/teaser_OptiWeight_preview.gif)](media/teaser_OptiWeight_28s.mp4)

[**Live demo**](https://jiseong1002016.github.io/OptiWeight) · [**Paper (PDF)**](paper/OptiWeight.pdf) · [**One-page report**](REPORT.md) · [中文](README_zh.md)

OptiWeight turns a control specification (a quadratic program, a barrier-function safety filter, a hysteresis automaton, or an add-on safety rule) into an ordinary sparse neural network. The network runs the solver iteration exactly and exports as PyTorch or as a C++17 header.

## Results

| Task | Compiled weights | Distance to optimum: compiled | Best trained network | Violations under shift: compiled | Trained, original data | Trained, shifted data included |
|---|---:|---:|---:|---:|---:|---:|
| Grasp force | **22** | 7.1e-7 N | 0.049 N | **0%** | 59.2 to 85.9% | 0.1 to 0.7% |
| Barrier filter | **63** | 2.6e-3 m/s² | 0.019 m/s² | **0%** | 10.9 to 23.7% | 0.4 to 0.9% |
| Hybrid force law | **35** | 5.0e-7 N | 0.014 N | **0%** | 16.5 to 30.0% | 0.2 to 1.9% |

How to read this table:

- These three networks were specialized by hand for each task, using the compiler's rules. The compiler's own defaults are larger (next table).
- Trained networks have 250 to 25,000 weights and three seeds per setting. Distances are in-distribution means, and the trained column is the best over all methods and sizes.
- The violation columns show primal-dual training. Each value is a mean over three seeds, and the range covers the network sizes. A violation is a limit exceeded by more than 0.01.
- On the grasp task, a trained network with an output clip also has no violations. Staying within limits does not require compilation. Accuracy at this size, without data, is what compilation adds.
- Everything uses 32-bit weights and simulated data.

What the compiler produces from its default specifications:

| Controller | Nonzero weights | FP32 table | INT8 table |
|---|---:|---:|---:|
| Grasp QP | 184 | 1,652 B | 932 B |
| Multi-barrier filter | 114 | 900 B | 520 B |
| Hysteresis automaton | 67 | 468 B | 276 B |

Table sizes exclude code.

## Quickstart

```bash
git clone https://github.com/jiseong1002016/OptiWeight && cd OptiWeight
pip install -e .
optiweight export-cpp --spec cbf --out Filter.hpp --verify
```

The last command compiles a safety filter, writes a C++17 header, builds it with g++ and compares its output with PyTorch.

The command is `optiweight`. The Python module is `wsp_compile`:

```python
import torch
from wsp_compile import compile_spec, default_multi_cbf_spec

policy = compile_spec(default_multi_cbf_spec())
# four state values, then the two requested commands
print(policy.module(torch.tensor([0., 0., 0., 0., 4., 4.])), policy.stats.nnz)
```

Other presets are `qp`, `hybrid`, `nullspace_gru` and `nullspace_mlp`. `--spec` also accepts a YAML or JSON file. The notebooks in [`examples/`](examples) go further.

## When not to use this

- **You have no model.** The compiler needs the cost, the constraints and reliable inputs. It does not learn skills from data.
- **Your target runs C++.** The same iteration written by hand was faster at all 20 problem sizes we timed (median 0.37 µs against 1.22 µs at 16 loops). We measured this on the dual iteration, which this compiler does not ship yet.
- **Your loop budget is small.** All 11 random constraint matrices we tried still had violations after 32 loops, and 6 of them after 4,096 (also the dual iteration).
- **You need hardware evidence.** We have only simulation and offline tests.
- **You need a proof of every constraint.** Output limits are bounded over an input region. Coupled constraints are only sampled.

INT8 needs care too. The compiler adds margins and re-checks the INT8 network. Rounding the hand-specialized hybrid network without margins broke limits on 31% of in-distribution steps.

## Prior work

The core step is not new. [ReLU-QP](https://arxiv.org/abs/2311.18056) (Bishop et al., 2023) rewrote ADMM for quadratic programs as a weight-tied ReLU network, aimed at fast solves on GPUs. [TinyMPC](https://arxiv.org/abs/2310.16985) runs ADMM-based predictive control on microcontrollers. We add a compiler for several kinds of control specification, bounds on the number of weights, output checks, and modules that attach to trained policies. The term *weight-space programming* comes from [Takehi et al. (2026)](https://rikiyat.github.io/blog/weight-space-programming/).

## Repository

- `wsp_compile/`: compiler, checks, INT8 quantization, C++17 export, tests
- `theory/`: [statements and proofs](theory/THEOREMS_AND_PROOFS.md), numerical checks, tests
- `examples/`: two notebooks
- `docs/`: project page and browser playground
- `paper/`: preprint

Run the tests with `pip install -e ".[test]"` and `pytest`. They need g++ and pdflatex and take about two minutes. They cover the compiler and the theory. The benchmark training scripts, the grasp controller and the Raisin plugin shown in the video are not in this repository.

## RaiSim

The grasping study in the paper ran in [RaiSim](https://raisim.com). RaiSim asks research that uses it to cite:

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

## Citation

```bibtex
@misc{kim2026optiweight,
  title  = {OptiWeight: Analytical Weight-Space Compilation for Optimal Lightweight Neural Control},
  author = {Kim, Jiseong},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/jiseong1002016/OptiWeight}
}
```

MIT License.
