"""Demo 2: write a multi-barrier safety filter into an all-zero network and compare it with trained filters.

Two compiled versions: a feed-forward priority filter, and the exact QP filter from `compile_spec`.
Both start with 0 nonzeros and use no gradient step and no training sample.
Trained networks learn the exact filter from 60,000 solved examples, then are pruned step by step.
"""
from __future__ import annotations

import numpy as np
import torch
from wsp_compile import certify_controller, compile_spec, verify_cpp_parity

from . import glass_task as task
from .nets import as_policy, init, magnitude_prune, mlp, nnz, prune_chain, refine, residual_net, train, zero_

# Viability rule, fixed before any network was trained.
RULE = dict(max_violation_pct=5.0, tolerance=task.TOL, max_path_rmse_mm=20.0)
MLP_DIMS = [(w,) for w in (8, 16, 24, 32, 64)] + [(16, 16), (32, 32)]
RESIDUAL = [(2, 2), (3, 3), (4, 4), (8, 8), (16, 16), (8, 8, 8)]  # (2, 2) is the priority filter's own layout. All start close to "pass the nominal command"
ORDER = np.r_[6:9, 0:6]  # trained nets read the nominal command first, so residual nets can pass it through
CERTIFIER_SEEDS = (101, 1, 2, 3, 4)


def penalty(out, x, margin=0.02):
    """Squared barrier excess, with a small margin inside the limit."""
    A, C = (torch.tensor(m, dtype=torch.float32) for m in (task.A, task.C))
    over = out @ A.T - x[..., 3:] @ C.T - torch.tensor(task.B, dtype=torch.float32) + margin
    return (torch.relu(over) ** 2).sum(-1)


def trained_policy(net):
    inner = as_policy(net)
    return lambda z: inner(z[:, ORDER])


def offline(policy, seed) -> dict:
    z = task.sample(30000, np.random.default_rng([seed, 2]))
    u = np.clip(policy(z), -task.U_MAX, task.U_MAX)
    v = task.excess(z, u)
    return dict(violation_pct=100.0 * float((v > task.TOL).mean()), strict_violation_pct=100.0 * float((v > 1e-4).mean()), max_excess=float(max(0.0, v.max())),
                action_rmse=float(np.sqrt(np.mean((u - task.exact_filter(z)) ** 2))), max_action_error=float(np.abs(u - task.exact_filter(z)).max()))


def closed_loop(policy, seed, reference) -> dict:
    run = task.simulate(policy, seed)
    m = run["metrics"]
    m["path_rmse_to_exact_filter_mm"] = 1e3 * float(np.sqrt(np.mean(np.sum((run["path"] - reference) ** 2, axis=1))))
    m["pass"] = bool(m["contact_steps"] == 0 and m["glasses_moved_over_2mm"] == 0 and m["path_rmse_to_exact_filter_mm"] <= RULE["max_path_rmse_mm"])
    return m


def candidates(job) -> list:
    """Train one shape from two starts and prune it. Returns (label, network)."""
    torch.set_num_threads(1)
    kind, shape, seed, x, y, steps = job
    template = mlp([9, *shape, 3]) if kind == "mlp" else residual_net(None, 9, shape, 3)
    starts = (seed, seed + 1000)
    nets = [init(template, s) for s in starts]
    if kind == "residual":
        for block in (b for net in nets for b in net[:-1]):
            block.w2.weight.data.mul_(0.1)
    found = []
    for s, net in zip(starts, train(nets, x, y, steps, penalty=penalty, seed=seed)):
        label = f"{kind} {'-'.join(map(str, shape))} start {s}"
        found.append((label, net))
        found += [(label + " pruned", stage) for stage in prune_chain(net, x, y, 12, steps // 4, penalty, seed=s)]
    return found


def priority_filter():
    """26 weights written into an all-zero residual net. Input order: nominal command, position, velocity.

    Block 1 caps ux at the end barrier and uz at the table barrier. Block 2 then clips uy between the two rows.
    The end barrier is always tighter than the point where the rows meet, so block 2 always has room.
    The result breaks no barrier while it stays inside the +-U_MAX actuator range, but it is not the closest safe command (the QP gives that).
    """
    net = zero_(residual_net(None, 9, (2, 2), 3))
    if task.OFFSETS[2] > (task.OFFSETS[0] + task.OFFSETS[1]) / (2 * task.NORMALS[0, 0]):
        raise ValueError("the end barrier must be tighter than the corner of the corridor")
    left, right, end, table = range(4)
    for block, rows in ((net[0], (end, table)), (net[1], (left, right))):
        for unit, row in enumerate(rows):
            axis = int(np.argmax(np.abs(task.A[row])))
            block.w1.weight[unit, :3] = torch.as_tensor(task.A[row])
            block.w1.weight[unit, 3:] = torch.as_tensor(-task.C[row])
            block.w1.bias[unit] = -float(task.B[row])
            block.w2.weight[axis, unit] = -1.0 / float(task.A[row, axis])
    return net


def viable(net, seed, reference) -> bool:
    p = trained_policy(net)
    return offline(p, seed)["violation_pct"] <= RULE["max_violation_pct"] and closed_loop(p, seed, reference)["pass"]


def lightest(found, seed, reference, x, y, steps):
    """Smallest candidate that passes the rule, then pruned further in fine steps while it still passes."""
    for label, net in sorted(found, key=lambda f: nnz(f[1])):
        if viable(net, seed, reference):
            return label, refine(net, x, y, steps // 3, lambda n: viable(n, seed, reference), penalty, seed)
    raise RuntimeError("no trained filter met the viability rule")


def summarize(label, n, policy, seed, reference) -> dict:
    return dict(label=label, nnz=n, offline=offline(policy, seed), raisim=closed_loop(policy, seed, reference))


def run(seed: int, pool_map=map, steps: int = 6000) -> dict:
    compiled = compile_spec(task.spec())
    policy = as_policy(compiled.module)
    direct = priority_filter()
    reports = [certify_controller(compiled, seed=s) for s in CERTIFIER_SEEDS]
    reference = task.simulate(task.exact_filter, seed)["path"]
    x = task.sample(60000, np.random.default_rng([seed, 1]))
    y = task.exact_filter(x)
    jobs = [("mlp", d, seed, x[:, ORDER], y, steps) for d in MLP_DIMS] + [("residual", d, seed, x[:, ORDER], y, steps) for d in RESIDUAL]
    found = [c for group in pool_map(candidates, jobs) for c in group]
    label, base = lightest(found, seed, reference, x[:, ORDER], y, steps)
    budget = nnz(direct)
    rows = {"unfiltered": summarize("nominal command, no filter", 0, lambda z: z[:, 6:], seed, reference),
            "trained": summarize(label, nnz(base), trained_policy(base), seed, reference),
            "optiweight": summarize("priority filter written from zero", budget, trained_policy(direct), seed, reference),
            "optiweight_exact_qp": summarize("exact QP filter from compile_spec", compiled.stats.nnz, policy, seed, reference)}
    pruned = magnitude_prune(base, min(budget, nnz(base)))
    rows["pruned_to_budget"] = summarize("lightest trained net pruned to the compiled size", nnz(pruned), trained_policy(pruned), seed, reference)
    masks = {n: (p != 0).float() for n, p in pruned.named_parameters()}
    tuned = train([pruned], x[:, ORDER], y, steps, 2e-3, penalty, [masks], seed=seed)[0]
    rows["pruned_to_budget_finetuned"] = summarize("same, then fine-tuned", nnz(tuned), trained_policy(tuned), seed, reference)
    if nnz(tuned) < nnz(base) and viable(tuned, seed, reference):  # then this is the lightest trained net: prune it further too
        base = refine(tuned, x[:, ORDER], y, steps // 3, lambda n: viable(n, seed, reference), penalty, seed)
        rows["trained"] = summarize(label + ", cut to the compiled size, fine-tuned, refined", nnz(base), trained_policy(base), seed, reference)
    return dict(rows=rows, start_nnz=nnz(zero_(compile_spec(task.spec()).module)), gradient_steps=0, training_samples=0, loops=task.spec().num_loops,
                certifier=[dict(seed=s, passed=bool(r.passed), max_barrier_excess=float(r.checks["kkt_max_barrier_viol"])) for s, r in zip(CERTIFIER_SEEDS, reports)],
                cpp=verify_cpp_parity(compiled, fp32_tol=1e-4).to_dict(), n_candidates=len(found),
                nets=dict(trained=base, pruned=pruned, pruned_tuned=tuned, optiweight=direct, exact_qp=compiled.module))
