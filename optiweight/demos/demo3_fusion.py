"""Demo 3: fold three trained sensor networks into one.

Baseline: three trained one-hidden-layer experts plus a router that cancels an expert's idle output when its sensor is off.
Second baseline: the same stack with every expert pruned and fine-tuned until its error would exceed the dense expert's.
Fusion, without retraining: for each expert keep the hidden units that matter, move its linear part into 7 units
shared by all sensors, drop small weights and refit the readout by least squares.
"""
from __future__ import annotations

import numpy as np
import torch

from . import fusion_task as task
from .cpp import benchmark
from .nets import as_policy, init, mlp, nnz, prune_chain, refine, train, zero_

WIDTHS = (64, 32, 48)
UNIT_ERROR, MAX_ERROR = 0.01, 0.015  # RMS error of each folded expert relative to its output RMS
OFFSETS = np.cumsum([0, *task.DIMS])
N_IN = int(OFFSETS[-1]) + 3


def training_data(seed, terms, n=30000):
    """Per expert: scaled inputs and targets, then a held-out set used to stop pruning."""
    out = []
    for i in range(3):
        x, held = (task.sample(i, n, np.random.default_rng([seed, i, k])) for k in (1, 6))
        out.append((x / task.BOX[i], terms(i, x) / task.OUT_SCALE, held / task.BOX[i], terms(i, held) / task.OUT_SCALE))
    return out


def train_expert(i, w, data, seed, steps):
    return train([init(mlp([task.DIMS[i], w, 7]), seed + i)], data[0], data[1], steps, 5e-3, seed=seed + i)[0]


def to_physical(net, i):
    """(W, b, V, c) in physical units for V relu(W x + b) + c."""
    W, b, V, c = (p.detach().double().numpy() for p in (net[0].weight, net[0].bias, net[2].weight, net[2].bias))
    return W / task.BOX[i], b, V * task.OUT_SCALE[:, None], c * task.OUT_SCALE


def prune_expert(job):
    """Lightest net from pruning with fine-tuning whose held-out error is no larger than the dense expert's."""
    net, (x, y, xh, yh), steps, seed = job
    torch.set_num_threads(1)
    error = lambda m: float(np.sqrt(np.mean((as_policy(m)(xh) - yh) ** 2)))
    limit, best, failed = error(net), net, 0
    for stage in prune_chain(net, x, y, 30, steps // 4, seed=seed):
        ok = error(stage) <= limit
        best, failed = (stage, 0) if ok else (best, failed + 1)
        if failed >= 3:
            break
    return refine(best, x, y, steps // 4, lambda m: error(m) <= limit, seed=seed)


def expert(e, x):
    W, b, V, c = e
    return np.maximum(x @ W.T + b, 0) @ V.T + c


def expert_nnz(e):
    return int(sum(np.count_nonzero(p) for p in e))


def stack(experts):
    """The experts side by side as one sparse network, plus 3 router units relu(1 - flag)."""
    h = sum(len(e[1]) for e in experts)
    net, row = zero_(mlp([N_IN, h + 3, 7])), 0
    for i, (W, b, V, c) in enumerate(experts):
        s = slice(row, row + len(b))
        net[0].weight[s, OFFSETS[i]:OFFSETS[i + 1]], net[0].bias[s] = torch.as_tensor(W), torch.as_tensor(b)
        net[2].weight[:, s] = torch.as_tensor(V)
        net[2].bias += torch.as_tensor(c)
        net[0].weight[h + i, OFFSETS[-1] + i], net[0].bias[h + i] = -1.0, 1.0
        net[2].weight[:, h + i] = torch.as_tensor(-expert((W, b, V, c), np.zeros((1, len(W[0]))))[0])
        row += len(b)
    return net


def _masked_fit(design, y, mask):
    coef = np.zeros((design.shape[1], y.shape[1]))
    gram, rhs = design.T @ design, design.T @ y
    for k in range(y.shape[1]):
        m = np.flatnonzero(mask[:, k])
        if len(m):
            coef[m, k] = np.linalg.lstsq(gram[np.ix_(m, m)], rhs[m, k], rcond=1e-12)[0]
    return coef


def reduce_expert(e, i, seed):
    """Fewer units, a linear part and few weights: f(x) ~ V relu(W x + b) + J x + c."""
    W, b, _, _ = e
    x = task.sample(i, 6000, np.random.default_rng([seed, i, 5]))
    y = expert(e, x) / task.OUT_SCALE
    z, Wz = x / task.BOX[i], W * task.BOX[i]
    power = np.sum(y ** 2)

    def design(Wz, b):
        return np.column_stack([np.maximum(z @ Wz.T + b, 0), z, np.ones(len(z))])

    def error(D, coef):
        return float(np.sqrt(np.sum((D @ coef - y) ** 2) / power))

    # 1. Backward selection of hidden units.
    D, tail = design(Wz, b), list(range(len(b), len(b) + z.shape[1] + 1))
    gram, rhs, kept = D.T @ D + 1e-9 * np.eye(D.shape[1]), D.T @ y, list(range(len(b)))

    def sse(idx):
        g = np.linalg.solve(gram[np.ix_(idx, idx)], rhs[idx])
        return power - np.sum(g * rhs[idx])
    while kept:
        score, drop = min((sse([k for k in kept if k != d] + tail), d) for d in kept)
        if np.sqrt(max(score, 0) / power) > UNIT_ERROR:
            break
        kept.remove(drop)
    Wz, b = Wz[kept].copy(), b[kept].copy()
    n = len(kept)

    # 2. Drop small input weights, then small readout weights, refitting the readout each time.
    def attempt(cut_w, cut_v):
        W2 = np.where(np.abs(Wz) < cut_w * np.abs(Wz).max(axis=1, keepdims=True), 0, Wz) if n else Wz
        D = design(W2, b)
        coef = _masked_fit(D, y, np.ones((D.shape[1], 7), bool))
        size = np.abs(coef) * D.std(axis=0)[:, None]
        size[-1] = np.abs(coef[-1])
        mask = size >= cut_v
        coef = _masked_fit(D, y, mask)
        return W2, coef, error(D, coef)
    best = None
    for cut_w in np.r_[0, np.geomspace(0.003, 0.3, 14)]:
        for cut_v in np.geomspace(1e-5, 0.1, 25):
            W2, coef, err = attempt(cut_w, cut_v)
            total = np.count_nonzero(W2) + np.count_nonzero(coef)
            if err <= MAX_ERROR and (best is None or total < best[0]):
                best = (total, W2, coef, err)
    if best is None:
        raise RuntimeError("reduction failed")
    _, W2, coef, err = best
    s = task.OUT_SCALE[:, None]
    return dict(W=W2 / task.BOX[i], b=b, V=coef[:n].T * s, J=coef[n:-1].T * s / task.BOX[i], c=coef[-1] * task.OUT_SCALE, error=err)


def fuse(parts, sensors=(0, 1, 2)):
    """One ReLU network. The 7 shared units carry every linear part and the flag-gated constants."""
    units = sum(len(parts[i]["b"]) for i in sensors)
    net, row, bound = zero_(mlp([N_IN, units + 7, 7])), 0, np.zeros(7)
    first, last = net[0], net[2]
    for i in sensors:
        p, cols = parts[i], slice(OFFSETS[i], OFFSETS[i + 1])
        s = slice(row, row + len(p["b"]))
        first.weight[s, cols], first.bias[s], last.weight[:, s] = (torch.as_tensor(p[k]) for k in ("W", "b", "V"))
        idle = p["V"] @ np.maximum(p["b"], 0)  # output of the kept units when the sensor sends zeros
        first.weight[units:, cols] = torch.as_tensor(p["J"])
        first.weight[units:, OFFSETS[-1] + i] = torch.as_tensor(p["c"] + idle)
        last.bias -= torch.as_tensor(idle)
        bound += np.abs(p["J"]) @ task.BOX[i] + np.abs(p["c"] + idle)
        row += len(p["b"])
    active = np.flatnonzero(bound)
    lift = torch.zeros(7, dtype=torch.float64)
    lift[active] = torch.as_tensor(np.ceil(bound[active]) + 1.0)  # shared units stay active for all inputs in range
    first.bias[units:] = lift
    for k in active:
        last.weight[k, units + k] = 1.0
    last.bias -= lift
    return net


def command_error(policy, clean, target, regime):
    z = np.column_stack([np.hstack([x * m for x, m in zip(clean, regime)]), np.tile(regime, (len(target[0]), 1))])
    want = sum(m * t for m, t in zip(regime, target))
    return float(np.sqrt(np.mean(((policy(z) - want) / task.OUT_SCALE) ** 2)))


def run(seed: int, pool_map=map, steps: int = 6000) -> dict:
    terms = task.Terms()
    data = training_data(seed, terms)
    nets = [train_expert(i, w, data[i], seed, steps) for i, w in enumerate(WIDTHS)]
    experts = [to_physical(n, i) for i, n in enumerate(nets)]
    pruned = [to_physical(n, i) for i, n in enumerate(pool_map(prune_expert, [(n, d, steps, seed) for n, d in zip(nets, data)]))]
    parallel, parts = stack(experts), [reduce_expert(e, i, seed) for i, e in enumerate(experts)]
    fused = fuse(parts)
    n_fused, n_experts = nnz(fused), [expert_nnz(e) for e in experts]
    # Control: experts of the fused size trained from scratch.
    ratio = n_fused / nnz(parallel)
    small = stack([to_physical(train_expert(i, max(1, round(w * ratio)), data[i], seed, steps), i) for i, w in enumerate(WIDTHS)])
    pruned_stack = stack(pruned)

    rng = np.random.default_rng([seed, 77])
    clean = [task.sample(i, 10000, rng) for i in range(3)]
    target = [terms(i, x) for i, x in enumerate(clean)]
    nets = dict(parallel=parallel, pruned_stack=pruned_stack, fused=fused, small_from_scratch=small)
    policies = {k: as_policy(n) for k, n in nets.items()}
    regimes = {"+".join(n for n, on in zip(task.NAMES, r) if on): {k: command_error(p, clean, target, r) for k, p in policies.items()} for r in task.REGIMES}
    raisim = {s: {k: task.simulate(p, terms.q0, seed, s)["metrics"] for k, p in policies.items()} for s in task.SCHEDULES}
    flags = rng.integers(0, 2, (10000, 3)).astype(float)
    z = np.column_stack([np.hstack([x * flags[:, [i]] for i, x in enumerate(clean)]), flags])
    a, b = policies["parallel"](z), policies["fused"](z)
    return dict(
        nnz=dict(experts=dict(zip(task.NAMES, n_experts)), sum_of_experts=sum(n_experts), router=nnz(parallel) - sum(n_experts) + 14,  # 14: three output biases stored as one
                 parallel=nnz(parallel), pruned_stack=nnz(pruned_stack), fused=n_fused, reduced_separately=sum(nnz(fuse(parts, (i,))) for i in range(3)), small_from_scratch=nnz(small)),
        hidden_units=dict(parallel=sum(WIDTHS), fused=fused[0].out_features), expert_fit_error=[p["error"] for p in parts],
        fused_minus_parallel_rms_scaled=float(np.sqrt(np.mean(((a - b) / task.OUT_SCALE) ** 2))), regimes=regimes, raisim=raisim,
        cpp={k: benchmark(n, z[:200]) for k, n in nets.items()}, nets=nets, q0=terms.q0)
