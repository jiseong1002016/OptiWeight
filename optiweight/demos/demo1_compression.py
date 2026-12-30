"""Demo 1: compress a trained grasp controller without collapse.

1. Train plain MLPs, residual nets and nets that get the limits as a fixed output layer, then prune
   them step by step (loss-aware, with fine-tuning). The lightest one that meets the rule is the baseline.
2. Prune that baseline to the compiled size and run it in RaiSim.
3. Compile: read a linear law out of the trained net, drop negligible gains, write the limits as exact weights.
"""
from __future__ import annotations

import numpy as np
import torch

from . import wrench_task as task
from .nets import apply_masks, as_policy, init, magnitude_prune, mlp, nnz, prune_chain, refine, residual_net, train, zero_

# Viability rule, fixed before any network was trained.
RULE = dict(max_tracking_ratio=1.25, box_scale=0.3, max_violation_pct=5.0, violation_tolerance=0.02)
KINDS = ("shake", "surge")
MLP_DIMS = [(w,) for w in (8, 12, 16, 24, 32, 64)] + [(16, 16), (32, 32)]
RESIDUAL = [(2, 12), (2, 16), (4, 16), (8, 24)]  # (2, 12) is the compiled layout
STAGE_FLOOR = {"mlp": 30, "residual": 30, "given limits": 8}
SNAP = 0.05


def write_limits(first, second):
    """42 weights: clip N to [N_MIN, CAP_IN * area], then each wrench part to +-ratio * N.

    State: [N, fx, fy, fz, tx, ty, tz, area]. Every unit outputs exactly 0 when the command is inside the limits.
    """
    w1, b1, w2 = first.w1.weight, first.w1.bias, first.w2.weight
    w1[0, 0], b1[0], w2[0, 0] = -1.0, task.N_MIN, 1.0
    w1[1, 0], w1[1, 7], w2[0, 1] = 1.0, -task.CAP_IN, -1.0
    for i, ratio in enumerate(task.RATIO_IN):
        for j, sign in ((2 * i, 1.0), (2 * i + 1, -1.0)):
            second.w1.weight[j, 1 + i], second.w1.weight[j, 0] = sign, -float(ratio)
            second.w2.weight[1 + i, j] = -sign


def compile_law(K, b):
    """Linear law plus limits in a network that starts from all zeros. Physical units, float64."""
    net = zero_(residual_net(14, 8, (2, 12), 7))
    net[0].weight[:7], net[0].bias[:7] = torch.as_tensor(K), torch.as_tensor(b)
    net[0].weight[7, 12] = 1.0
    write_limits(net[1], net[2])
    return net


def limits_given_template():
    """Trainable linear layer followed by the fixed limit weights, in training units."""
    net = zero_(residual_net(14, 8, (2, 12), 7))
    write_limits(net[1], net[2])
    s = torch.as_tensor(np.r_[task.U_SCALE, task.X_SCALE[12]])
    for block in (net[1], net[2]):
        block.w1.weight.mul_(s)
        block.w2.weight.div_(s[:, None])
    net[0].weight[7, 12] = 1.0
    net.float()
    net[0].weight.requires_grad_(True)
    net[0].bias.requires_grad_(True)
    return net


def penalty(out, x):
    """Squared excess over the compiled limits, in training units."""
    u = out * torch.tensor(task.U_SCALE, dtype=torch.float32)
    n, area = u[..., 0], x[..., 12] * float(task.X_SCALE[12])
    over = (u[..., 1:].abs() - torch.tensor(task.RATIO_IN, dtype=torch.float32) * n[..., None]) / torch.tensor(task.U_SCALE[1:], dtype=torch.float32)
    return (torch.relu(over) ** 2).sum(-1) + torch.relu((n - task.CAP_IN * area) / 15.0) ** 2


def training_set(seed, n=30000):
    rng = np.random.default_rng([seed, 1])
    visited = np.concatenate([task.simulate(task.reference_law, 100 + seed + i, k)["states"] for i in range(2) for k in KINDS])
    visited = visited[rng.choice(len(visited), n)] + rng.normal(size=(n, 14)) * 0.02 * task.X_SCALE
    x = np.concatenate([task.sample(n, rng), task.sample(n, rng, 0.3), visited])
    return x / task.X_SCALE, task.reference_law(x) / task.U_SCALE


def physical(net):
    return as_policy(net, task.X_SCALE, task.U_SCALE)


def offline(policy, seed) -> dict:
    out = {}
    for name, scale in (("small_box", RULE["box_scale"]), ("full_box", 1.0)):
        x = task.sample(50000, np.random.default_rng([seed, 2]), scale)
        u = policy(x)
        v = task.violation(u, x[:, 12])
        out[name] = dict(violation_pct=100.0 * float((v > RULE["violation_tolerance"]).mean()), strict_violation_pct=100.0 * float((v > 1e-6).mean()),
                         action_rmse_scaled=float(np.sqrt(np.mean(((u - task.reference_law(x)) / task.U_SCALE) ** 2))))
    return out


def closed_loop(policy, seed, reference=None, early_stop=False) -> dict:
    """One RaiSim run per kind. `pass` needs a safe grasp and tracking within the allowed ratio."""
    runs = {}
    for kind in KINDS:
        m = task.simulate(policy, seed, kind)["metrics"]
        limit = np.inf if reference is None else RULE["max_tracking_ratio"] * reference[kind]["tracking_rmse_mm"]
        m["pass"] = bool(m["safe"] and m["tracking_rmse_mm"] <= limit)
        runs[kind] = m
        if early_stop and not m["pass"]:
            break
    return runs


def candidates(job) -> list:
    """Train one shape from two starts and prune it. Returns (label, kind, network)."""
    torch.set_num_threads(1)
    kind, shape, seed, x, y, steps = job
    template = mlp([14, *shape, 7]) if kind == "mlp" else residual_net(14, 8, shape, 7) if kind == "residual" else limits_given_template()
    pen = None if kind == "given limits" else penalty
    found = []
    for s, net in zip((seed, seed + 1000), train([init(template, s) for s in (seed, seed + 1000)], x, y, steps, penalty=pen, seed=seed)):
        label = f"{kind} {'-'.join(map(str, shape))} start {s}".replace("  ", " ")
        found.append((label, kind, net))
        for stage in prune_chain(net, x, y, STAGE_FLOOR[kind], steps // 4, pen, seed=s):
            found.append((label + " pruned", kind, stage))
    return found


def viable(net, seed, reference) -> bool:
    policy = physical(net)
    if offline(policy, seed)["small_box"]["violation_pct"] > RULE["max_violation_pct"]:
        return False
    return all(m["pass"] for m in closed_loop(policy, seed, reference, early_stop=True).values())


def lightest(found, seed, reference, x, y, steps):
    """Smallest candidate that passes the rule, then pruned further in fine steps while it still passes."""
    for label, kind, net in sorted(found, key=lambda f: nnz(f[2])):
        if viable(net, seed, reference):
            pen = None if kind == "given limits" else penalty
            net = refine(net, x, y, steps // 3, lambda n: viable(n, seed, reference), pen, seed)
            return dict(label=label, kind=kind, net=net)
    return None


def extract_law(policy, seed, rounds=20):
    """Fit u = K x + b to the network's own outputs where the current fit is inside the limits."""
    rng = np.random.default_rng([seed, 3])
    x = np.concatenate([task.sample(40000, rng, s) for s in (0.02, 0.05, 0.15)])
    u, design = policy(x), np.column_stack([x, np.ones(len(x))])
    area, inside = x[:, 12], None
    raw = u
    for _ in range(rounds):
        n = np.minimum(np.maximum(raw[:, 0], task.N_MIN), task.CAP_IN * area)
        inside = np.column_stack([(raw[:, 0] > task.N_MIN) & (raw[:, 0] < task.CAP_IN * area), np.abs(raw[:, 1:]) < task.RATIO_IN * n[:, None]])
        coef = np.stack([np.linalg.lstsq(design[m], u[m, k], rcond=None)[0] if m.sum() > 100 else np.zeros(15) for k, m in enumerate(inside.T)])
        raw = design @ coef.T
    size = np.abs(coef) * np.r_[task.X_SCALE, 1.0]
    coef[size < SNAP * size.max(axis=1, keepdims=True)] = 0.0
    return coef[:, :14], coef[:, 14]


def summarize(label, net, policy, seed, reference) -> dict:
    return dict(label=label, nnz=nnz(net), offline=offline(policy, seed), raisim=closed_loop(policy, seed, reference))


def run(seed: int, pool_map=map, steps: int = 6000) -> dict:
    reference = closed_loop(task.reference_law, seed)
    x, y = training_set(seed)
    jobs = [("mlp", d, seed, x, y, steps) for d in MLP_DIMS] + [("residual", d, seed, x, y, steps) for d in RESIDUAL] + [("given limits", (), seed, x, y, steps)]
    found = [c for group in pool_map(candidates, jobs) for c in group]
    free = lightest([f for f in found if f[1] != "given limits"], seed, reference, x, y, steps)
    given = lightest([f for f in found if f[1] == "given limits"], seed, reference, x, y, steps)
    if free is None:
        raise RuntimeError("no trained network met the viability rule")
    base = free["net"]
    K, b = extract_law(physical(base), seed)
    compiled = compile_law(K, b)
    budget = nnz(compiled)
    pruned = magnitude_prune(base, min(budget, nnz(base)))
    rows = {"reference_law": dict(raisim=reference),
            "trained": summarize(free["label"], base, physical(base), seed, reference),
            "trained_with_given_limits": None if given is None else summarize(given["label"], given["net"], physical(given["net"]), seed, reference),
            "pruned_to_budget": summarize("lightest trained net pruned to the compiled size", pruned, physical(pruned), seed, reference),
            "optiweight": summarize("compiled", compiled, as_policy(compiled), seed, reference)}
    if nnz(base) > budget:
        masks = {n: (p != 0).float() for n, p in pruned.named_parameters()}
        tuned = train([pruned], x, y, steps, 2e-3, penalty, [masks], seed=seed)[0]
        rows["pruned_to_budget_finetuned"] = summarize("same, then fine-tuned", tuned, physical(tuned), seed, reference)
        if viable(tuned, seed, reference):
            base = refine(tuned, x, y, steps // 3, lambda n: viable(n, seed, reference), penalty, seed)
            rows["trained"] = summarize(free["label"] + ", cut to the compiled size, fine-tuned, refined", base, physical(base), seed, reference)
    return dict(rows=rows, n_candidates=len(found), nets=dict(trained=base, given=given and given["net"], pruned=pruned, optiweight=compiled),
                extracted_gain=K.tolist(), extracted_offset=b.tolist())
