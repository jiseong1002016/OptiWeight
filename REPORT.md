# OptiWeight: Lightweight Weight-Space Programming Infrastructure for Control Specifications

[Preprint](paper/OptiWeight.pdf) · [Playground](https://jiseong1002016.github.io/OptiWeight) · [Prior work and protocol](README.md#prior-work)

**Get a minimal-weight sparse network that runs the solver.** OptiWeight is open-source Weight-Space Programming (WSP) infrastructure for small, known-model control tasks. It compiles QPs, barrier filters, hysteresis and gated rules to sparse PyTorch networks, checks output bounds, re-checks INT8 and exports C++17. Small NNZ is a design target without a global minimum guarantee. Evidence comes from simulation and offline tests. The paper is a preprint.

## Weight reduction vs lightest matched trained network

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

The defaults solve different specifications and have no matched comparison. In closed-loop T1 simulation, PPO and TD3 earned higher returns (40.6 vs 33.3) with violations on 47–48% of steps. Under severe shift the compiled controller returned −31.6 vs −9.8 and 16.1. The return comparison provides no matching action-error threshold.

## Theory and limits

The [size result](theory/THEOREMS_AND_PROOFS.md) concerns a dual projected-gradient loop under sparse constraints, diagonal cost and input-sensitivity assumptions. The released ADMM matrices can grow quadratically. For one coupled two-variable box QP, the kink ends at saturation, ruling out a finite single-hidden-layer ReLU representation on the whole plane. This observation gives no approximation lower bound for the trained baselines.

A hand-written C++ dual PGD loop was faster across 20 sizes (median 0.37 vs 1.22 µs at K = 16). Coupled constraints are sampled. Some constraint matrices need thousands of iterations.

## Adding rules to a trained policy

In a separate in-place experiment we wrote 44 nonzero weights into unused units of a frozen grasping controller with 851,590 parameters. In offline tests on 400 nominal sequences of synthetic observations, the measured maximum action change was 0.000000. This says nothing yet about real contact.

## Deployment

- INT8 weight tables for the default QP, barrier and hysteresis controllers take 932, 520 and 276 bytes, without code.
- A replay inside a Raisin C++ controller plugin, on a desktop with synthetic inputs, needed 21.6 µs per step at the 99.9th percentile at 500 Hz, with no heap allocations. Computation always fit the period, but 57 of 100,000 steps finished late against the schedule. The plugin is not part of this repository.
- We have not measured timing on a microcontroller. Cycle estimates suggest the two solvers are too slow for 1 kHz on a 100 MHz Cortex-M4F.

## Reproduce

```bash
pip install -e ".[test]"
optiweight demo
pytest
```

`optiweight demo` rebuilds the default controllers and prints their sizes and checks. `pytest` also re-runs the numerical checks of the theory. The benchmark training scripts are not included yet.
