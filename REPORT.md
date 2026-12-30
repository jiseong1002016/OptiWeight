# OptiWeight: Analytical Weight-Space Compilation for Optimal Lightweight Neural Control

A one-page summary of [the paper](paper/OptiWeight.pdf). Try the compiled networks in the [browser demo](https://jiseong1002016.github.io/OptiWeight).

**Status.** Preprint, not peer reviewed. Simulation and offline tests only.

## Idea

Many control rules are small optimization problems: grip hard enough to hold an object but not hard enough to crush it, or change a command as little as possible while staying away from a wall. The usual way to turn such a rule into a network is to train on examples.

Clamping a number at zero is a ReLU. A solver that alternates matrix products and clamps is therefore already a ReLU network with shared weights, run K times. ReLU-QP (Bishop et al., 2023) showed this for ADMM. We use the same step inside a compiler that covers quadratic programs, barrier-function filters, hysteresis automata and add-on modules for trained networks.

## Theory

For d controls and m constraints, with diagonal cost and sparse constraints:

- A number of nonzero weights linear in d + m is enough, whatever the accuracy. No network of any depth can beat that by more than a constant factor.
- More accuracy costs more loops, not more weights.
- This applies to the dual form of the solver. The compiler in this repository uses ADMM, whose weight count generally grows quadratically.

Statements and proofs are in [`theory/`](theory/THEOREMS_AND_PROOFS.md).

## Accuracy and constraints

![Distance to the optimal action, compiled and trained](media/fig_gd_vs_wsp_card.png)

Three hand-specialized networks with 22, 63 and 35 nonzero weights showed no violation above 1e-4 on our test sets in 32-bit arithmetic. The best trained networks, with 250 to 25,000 weights, were about 70,000, 7 and 30,000 times further from the optimum on in-distribution tests.

Training does reach low violation rates. With a constraint penalty it broke limits on 0.03 to 0.87% of in-distribution samples. Under shifted conditions this rose to 11 to 86%, and fell to 1.9% or less on average once shifted data was included. An output clip removed violations on the grasp task.

In closed-loop simulation the compiled controllers broke no limit in 1,536 episodes. On the grasp task, PPO and TD3 still earned higher returns (40.6 against 33.3) while breaking limits on 47 to 48% of steps. Under a severe shift the compiled grasp controller also returned less than both (−31.6 against −9.8 and 16.1).

## Adding rules to a trained policy

We added 44 nonzero weights to a frozen grasping controller with 851,590 parameters. In offline tests on 400 nominal sequences of synthetic observations, its actions changed by exactly 0.000000. This says nothing yet about real contact.

## Deployment

- INT8 weight tables for the default QP, barrier and hysteresis controllers take 932, 520 and 276 bytes, without code.
- A replay inside a Raisin C++ controller plugin, on a desktop with synthetic inputs, needed 21.6 µs per step at the 99.9th percentile at 500 Hz, with no heap allocations. Computation always fit the period, but 57 of 100,000 steps finished late against the schedule. The plugin is not part of this repository.
- We have not measured timing on a microcontroller. Cycle estimates suggest the two solvers are too slow for 1 kHz on a 100 MHz Cortex-M4F.

## Limits

The method needs a known model. A hand-written C++ solver is faster, and some constraint matrices need thousands of loops. We measured both on the dual iteration. Coupled constraints are sampled, not proved.

## Reproduce

```bash
pip install -e ".[test]"
optiweight demo
pytest
```

`optiweight demo` rebuilds the default controllers and prints their sizes and checks. `pytest` also re-runs the numerical checks of the theory. The benchmark training scripts are not included yet.
