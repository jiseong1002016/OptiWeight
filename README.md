# OptiWeight: Lightweight Weight-Space Programming Infrastructure for Control Specifications

**Write a control specification. Get a sparse network that runs the solver.**

[![OptiWeight film: four robot control demos in RaiSim](media/teaser_preview.gif)](media/teaser.mp4)

[Watch the film (57.7 s)](media/teaser.mp4) · [RaiSim native OpenGL clip (22.7 s)](media/raisim_native.mp4)

[Browser playground](https://jiseong1002016.github.io/OptiWeight) · [Preprint (PDF)](paper/OptiWeight.pdf) · [Results](REPORT.md) · [中文](README_zh.md)

OptiWeight is open-source, lightweight Weight-Space Programming (WSP) infrastructure for small, known-model control tasks. Specify a quadratic program (QP), a control barrier function (CBF) filter, hysteresis or a gated addition to a frozen policy. The compiler builds a sparse PyTorch ReLU or GRU network without training, checks output bounds, re-checks the INT8 version and exports a C++17 header. Minimizing nonzero weights is a design goal. The compiler does not certify a global minimum, and a finite solver budget can leave residual error.

## Four demos in RaiSim at 500 Hz

RaiSim 2.17.0, a 6-joint Kinova arm with a Robotiq 2F-85 gripper, `FORCE_AND_TORQUE` control. Networks run at 500 Hz and physics at 2 kHz. Simulation only. Weights are nonzero parameters, biases included. The table shows seed 42.

| Demo | Before | OptiWeight | Change | In RaiSim |
|---|---:|---:|---:|---|
| 1. Compress a trained grasp controller | 101 | 61 | −39.6% | Holds the block, 0% command violations |
| 2. Write a safety filter from W = 0 | 0 | 26 | No training | 0 glass contacts, 43.8 mm clearance |
| 3. Fuse three dense sensor networks | 3,042 | 1,138 | −62.6% | Tracking RMSE within 0.6% of the dense stack |
| 4. Patch a frozen policy | 851,590 | + 42 | +0.0049% | Holds the block in the surge test; the unpatched policy drops it |

The patch in demo 4 caused 0.000000 action drift on 100,000 nominal states.

**Read these with the numbers:**

- **Demo 1.** The other seeds give −37.5% and −16.9%. A trained net that is handed the limits needs only 55 to 57 weights, fewer than ours. On seed 44 the compressed net holds the block but misses the tracking target.
- **Demo 2.** The 26-weight filter was designed by hand for this corridor. The general compiler needs 111 weights here. Trained nets of 27 to 35 weights also touch no glass, with 2.2% to 3.8% violations beyond tolerance offline. The toppled glasses in the film come from seed 44, where the unfiltered controller and the trained net pruned to 26 weights and fine-tuned each topple one. Pruning alone causes contact but topples none. On the other two seeds that cut net touches nothing and fails only the offline test.
- **Demo 3.** The other seeds give −61.1% and −54.5%. Across all seeds and sensor schedules, tracking RMSE differs from the dense stack by at most 1.32%. The saving is against dense networks only. Ordinary pruning with fine-tuning goes lighter still, to 845, 727 and 687 weights.
- **Demo 4.** The policy is a stand-in: a new network the same size as our grasp policy, trained without the limits. A hand-written clamp computes the same function as the patch.
- **Pressure.** The 147 kPa limit is judged on both pads averaged, with a 20 ms filter. With our compressed and patched nets, raw single-pad peaks reach 247 kPa, for at most 2 control steps per run.

Robot and object motion in the film comes from RaiSim logs, rendered in Blender. The weight graphics are illustrations. The native clip was drawn live by RaiSim's own OpenGL renderer. It shows three separate, earlier tasks with networks of 86, 184 and 57 weights, not the four demos above.

[Full results, all seeds](results/demos_summary.md) · [Raw benchmark data](results/demos_benchmark.json) · [Demo code](optiweight/demos). To rerun the demos (about 55 minutes), install RaiSim 2.17 with `raisimpy`, set `OPTIWEIGHT_RAISIM_RSC` to the RaiSim `rsc` folder (and `OPTIWEIGHT_RAISIMPY` to the folder with `raisimpy` if it is not on the Python path) and run `python -m optiweight.demos.run_all`.

## Weight reduction vs lightest matched trained network

This is a separate benchmark from the four demos, with different tasks and matching rules.

**No tested trained configuration matched both accuracy and feasibility.** The percentage is therefore unavailable on all three tasks. The last row asks a narrower question about feasibility alone.

| Task and match | OptiWeight NNZ (hand / default) | Lightest matched trained NNZ | Weight Reduction (%) | K (hand / default) | Sparse MACs/step (hand / default) | Caveat |
|---|---:|---:|---:|---:|---:|---|
| T1 grasp force | 22 / 184 | None of 36 | N/A | 1 / 96 | 21 / 13,095 | Cone vs faceted default |
| T2 barrier filter | 63 / 114 | None of 19 | N/A | 192 / 128 | 6,548 / 9,504 | Sampled coupled constraints |
| T3 hybrid force | 35 / 67 | None of 18 | N/A | 1 / 1 | 26 / 52 | One recurrent tick, guard sensitivity |
| T1 feasibility only | 22 / — | 252 | **91.27%** | 1 / — | 21 / — | Output clip, larger error |

**Match rule.** For this post-hoc comparison on simulated FP32 data, a trained configuration must match or improve the hand-built network's violation rate (residual > 0.01) and mean action error against the reference on **both** in-distribution (ID) and shifted (OOD) tests. We use the mean over seeds 42, 43 and 44 for each method and size. The 73 gradient-trained configurations include clipped and looped baselines. RL returns use a different evaluation and cannot supply this denominator.

| Mean reference error | Hand ID | Hand OOD | Lowest trained ID | Lowest trained OOD |
|---|---:|---:|---:|---:|
| T1, L2 (N) | 7.109e−7 | 1.001e−6 | 0.04931 | 0.009142 |
| T2, L2 (m/s²) | 0.002639 | 0.004497 | 0.01893 | 0.1809 |
| T3, absolute (N) | 4.953e−7 | 4.609e−7 | 0.01376 | 0.1573 |

Trained minima are per column and may come from different networks. Hand-built violation rates were 0% on each sampled split. For feasibility alone, 18 clipped T1 configurations matched, including three tied at 252 actual NNZ (target 250). The most accurate of those three on ID had 0.1246 N mean error. **100 × (1 − 22/252) = 91.27%** fewer stored entries for this restricted comparison. No T2 or T3 configuration matched even on feasibility alone.

**What the counts include.** NNZ counts stored nonzero weights and biases once. K counts solver iterations, or one pass/tick. MACs sum nonzero matrix entries at each use, including the encoder and readout. T2 costs 20 + 34 × 192 for the hand build. The clipped T1 MLP uses one pass and 228 MACs. Bias additions, normalization, nonlinearities, elementwise gates and clipping are outside these counts. A dense kernel can do more work. Hand-written C++ projected gradient was faster in a separate dual-solver test.

The compiler defaults use different specifications. They have no paired training comparison here, so we give their costs only. Weight tables exclude code.

| Default | NNZ | FP32 table | INT8 table |
|---|---:|---:|---:|
| Grasp QP | 184 | 1,652 B | 932 B |
| Multi-barrier filter | 114 | 900 B | 520 B |
| Hysteresis automaton | 67 | 468 B | 276 B |

## Quickstart

```bash
git clone https://github.com/jiseong1002016/OptiWeight && cd OptiWeight
pip install -e ".[test]"
python -m wsp_compile.cli --help
pytest
```

The tests need g++ and pdflatex. To compile a safety filter, write a C++17 header, build it with g++ and compare its output with PyTorch:

```bash
optiweight export-cpp --spec cbf --out Filter.hpp --verify
```

The command is `optiweight`, the same as `python -m wsp_compile.cli`. The Python module is `wsp_compile`:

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

Designed networks for constrained optimization go back to [Kennedy & Chua (1988)](https://doi.org/10.1109/31.1783) and [Bouzerdoum & Pattison (1993)](https://doi.org/10.1109/72.207617). Robotics examples include redundancy resolution under joint limits by [Zhang, Wang & Xia (2003)](https://doi.org/10.1109/TNN.2003.810607) and grasp-force optimization by [Xia, Wang & Fok (IEEE T-RA 2004)](https://doi.org/10.1109/TRA.2004.824946).

[Karg & Lucia (IEEE Transactions on Cybernetics, 2020)](https://arxiv.org/abs/1806.10644) studied ReLU representations of linear MPC laws. [Schulze Darup (ECC 2020)](https://doi.org/10.23919/ECC51009.2020.9143957) covered piecewise-affine maps with maxout networks. [ReLU-QP (Bishop et al., ICRA 2024)](https://doi.org/10.1109/ICRA57147.2024.10611249) encoded ADMM as a tied ReLU network. [Lupu & Necoara (2024)](https://arxiv.org/abs/2401.05076) unfolded projected gradient for MPC, and [Beylunioglu et al. (2025)](https://arxiv.org/abs/2510.23737) derived QP network weights without training. [TinyMPC (Nguyen et al., ICRA 2024)](https://doi.org/10.1109/ICRA57147.2024.10610987) targets ADMM-based MPC on microcontrollers.

[Tracr (Lindner et al., NeurIPS 2023)](https://arxiv.org/abs/2301.05062) and [ALTA (Shaw et al., TMLR 2025)](https://arxiv.org/abs/2410.18077) compile programs into transformers. [Progressive Neural Networks (Rusu et al., 2016)](https://arxiv.org/abs/1606.04671) add capacity beside frozen networks. [REASSURE (Fu & Li, ICLR 2022)](https://arxiv.org/abs/2110.07682) studies local repairs. [Stranghöner et al. (Nov 2026, blog)](https://jstranghoener.github.io/blog/robotic-weight-space-programming/) wrote controllers into unused units of an existing robot policy. OptiWeight reuses structurally isolated slots when available and appends units when needed. The policy experiment reports in-place reuse.

[Takehi et al. (Nov 2026, blog)](https://rikiyat.github.io/blog/weight-space-programming/) introduced the term *weight-space programming*. [Elsayed et al. (Dec 2026, preprint)](https://arxiv.org/abs/2612.41432) studied LoopedWSP for algorithmic reasoning. OptiWeight brings these solver and compilation ideas into one control-specification interface with output checks, INT8 re-checking and C++17 export.

## Repository

- `wsp_compile/`: compiler, checks, INT8 quantization, C++17 export, tests
- `optiweight/demos/`: the four RaiSim demos
- `results/`: demo results and raw data
- `tests/`: demo tests
- `theory/`: [statements and proofs](theory/THEOREMS_AND_PROOFS.md), numerical checks, tests
- `examples/`: two notebooks
- `docs/`: project page and browser playground
- `paper/`: preprint

The tests cover the compiler, the theory and the demos. The demo tests are skipped unless RaiSim is installed and `OPTIWEIGHT_RAISIM_RSC` is set. The training scripts for the weight-reduction benchmark, the grasp controller and the Raisin replay plugin are not in this repository.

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
  title  = {OptiWeight: Lightweight Weight-Space Programming Infrastructure for Control Specifications},
  author = {Kim, Jiseong},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/jiseong1002016/OptiWeight}
}
```

MIT License.
