"""Controls for Theorem 2: what gradient descent does with the compiled architecture itself.

Theorem 2 separates architectures. It says nothing about training a looped network, so this file
measures that directly: same loop, same loop count, same nonzero pattern, trained from random weights.
It also measures dead ReLUs under PyTorch's default initialisation instead of a chosen one.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn

LRS, SEEDS = (1e-3, 3e-3, 1e-2), (0, 1, 2, 3, 4)


def _solve(W: List[torch.Tensor], q: torch.Tensor, d: int, loops: int) -> torch.Tensor:
    """Batched copy of CompiledCoupledBoxPGNet.solve; W tensors carry a leading model axis."""
    w10, w20, w11, b11, w21 = W
    z = torch.cat([torch.zeros_like(q), q, torch.zeros_like(q[..., :1])], dim=-1)
    for _ in range(loops):
        z = z + torch.relu(z @ w10.transpose(1, 2)) @ w20.transpose(1, 2)
        z = z + torch.relu(z @ w11.transpose(1, 2) + b11.unsqueeze(1)) @ w21.transpose(1, 2)
    return z[..., :d]


def looped_gd_control(net: Any, loops: int = 12, steps: int = 4000, batch: int = 256) -> Dict[str, Any]:
    """Adam on the compiled architecture: once with the compiled sparsity pattern, once fully dense."""
    d = net.d
    exact = [torch.tensor(w, dtype=torch.float32).unsqueeze(0) for w in (net.W1_0, net.W2_0, net.W1_1, net.b1_1, net.W2_1)]
    gen = torch.Generator().manual_seed(77)
    draw = lambda n: 8.0 * torch.rand(1, n, d, generator=gen) - 4.0
    truth = lambda q: _solve(exact, q, d, 200)
    val, test = draw(2000), draw(4000)
    val_y, test_y = truth(val), truth(test)
    rmse = lambda y, t: torch.sqrt(torch.mean(torch.sum((y - t) ** 2, -1), -1))
    violation = lambda y: 100.0 * torch.mean((y.abs().amax(-1) > 1.0 + 1e-2).float(), -1)

    arms = [(mask, lr, s) for mask in ("same_sparsity", "dense") for lr in LRS for s in SEEDS]
    masks = [torch.cat([(e != 0).float() if a[0] == "same_sparsity" else torch.ones_like(e) for a in arms]) for e in exact]
    params = []
    for m in masks:
        fan_in = m.sum(-1, keepdim=True).clamp(min=1.0) if m.dim() == 3 else torch.full_like(m, 2 * d + 1)
        noise = torch.stack([2 * torch.rand(m.shape[1:], generator=torch.Generator().manual_seed(1000 + a[2])) - 1 for a in arms])
        params.append((noise / torch.sqrt(fan_in) * m).requires_grad_(True))  # PyTorch's default nn.Linear scale
    lr = torch.tensor([a[1] for a in arms])
    mom, var = [torch.zeros_like(p) for p in params], [torch.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        q = draw(batch)
        loss = torch.mean(torch.sum((_solve(params, q.expand(len(arms), -1, -1), d, loops) - truth(q)) ** 2, -1), -1)
        grads = torch.autograd.grad(loss.sum(), params)
        with torch.no_grad():  # one Adam per model, gradient norm clipped to 1, cosine decay
            grads = [g.nan_to_num(0.0, 0.0, 0.0) * m for g, m in zip(grads, masks)]
            norm = torch.sqrt(sum(g.flatten(1).pow(2).sum(1) for g in grads)).clamp(min=1e-12)
            clip = (1.0 / norm).clamp(max=1.0)
            rate = lr * 0.5 * (1 + math.cos(math.pi * t / steps))
            for p, g, a, v in zip(params, grads, mom, var):
                view = (-1,) + (1,) * (p.dim() - 1)
                g = g * clip.view(view)
                a.mul_(0.9).add_(g, alpha=0.1)
                v.mul_(0.999).addcmul_(g, g, value=0.001)
                p -= rate.view(view) * (a / (1 - 0.9**t)) / (torch.sqrt(v / (1 - 0.999**t)) + 1e-8)
    with torch.no_grad():
        expand = lambda q: q.expand(len(arms), -1, -1)
        val_e = rmse(_solve(params, expand(val), d, loops), val_y).nan_to_num(math.inf)
        y = _solve(params, expand(test), d, loops)
        test_e, test_v = rmse(y, test_y).nan_to_num(math.inf), violation(y)
        comp = _solve(exact, test, d, loops)
    out: Dict[str, Any] = {"d": d, "gamma": net.gamma, "loops": loops, "steps": steps, "learning_rates": list(LRS), "seeds": list(SEEDS),
                           "compiled": {"nnz": net.count_nnz(), "test_rmse": float(rmse(comp, test_y)[0]), "box_violation_pct": float(violation(comp)[0])}}
    for mask in ("same_sparsity", "dense"):
        pick = lambda r: [i for i, a in enumerate(arms) if a[0] == mask and a[1] == r]
        best = min(LRS, key=lambda r: float(val_e[pick(r)].mean()))  # chosen on validation data only
        idx = pick(best)
        out["gd_" + mask] = {"weights": int(sum(int(m[idx[0]].sum()) for m in masks)), "selected_lr": best,
                             "test_rmse_per_seed": [float(test_e[i]) for i in idx], "test_rmse_mean": float(test_e[idx].mean()),
                             "test_rmse_best": float(test_e[idx].min()), "box_violation_pct_mean": float(test_v[idx].mean())}
    return out


def default_init_dead_relus(seeds: int = 1000) -> Dict[str, Any]:
    """Share of first-layer ReLUs that are off on all of [-1, 1]^n under torch.nn.Linear defaults."""
    rows = []
    for n_in, width in ((1, 2), (2, 16), (8, 32)):
        dead = 0
        for s in range(seeds):
            torch.manual_seed(s)
            layer = nn.Linear(n_in, width)
            dead += int((layer.bias + layer.weight.abs().sum(1) <= 0).sum())  # exact maximum over the box
        rows.append({"inputs": n_in, "width": width, "dead_pct": 100.0 * dead / (seeds * width)})
    return {"init": "torch.nn.Linear default", "seeds": seeds, "layers": rows}


def minimal_clamp_training(lr: float, seeds: int = 20, steps: int = 3000) -> Dict[str, Any]:
    """Two-ReLU residual network learning clip(x, -0.5, 0.5) from PyTorch's default initialisation.

    Two ReLUs represent the target exactly, so any remaining error comes from optimisation.
    """
    xs = torch.linspace(-1, 1, 200).unsqueeze(1)
    target, frozen, losses, started_dead = xs.clamp(-0.5, 0.5), 0, [], []
    for s in range(seeds):
        torch.manual_seed(s)
        a, b = nn.Linear(1, 2), nn.Linear(2, 1)
        dead = (a.bias + a.weight.abs().sum(1) <= 0).detach()
        before = torch.cat([a.weight, a.bias[:, None]], 1).detach().clone()
        opt = torch.optim.Adam([*a.parameters(), *b.parameters()], lr=lr)
        for _ in range(steps):
            loss = torch.mean((xs + b(torch.relu(a(xs))) - target) ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
        same = (torch.cat([a.weight, a.bias[:, None]], 1).detach() == before).all(1)
        frozen += int((dead & same).sum())
        losses.append(float(loss.detach()))
        started_dead.append(bool(dead.any()))
    return {"init": "torch.nn.Linear default", "optimizer": f"Adam, lr {lr:g}, {steps} steps", "seeds_tested": seeds, "neurons_tested": 2 * seeds,
            "dead_neurons_permanently_frozen": frozen, "seeds_reaching_mse_1e-4": int(sum(v < 1e-4 for v in losses)),
            "failed_seeds_without_initially_dead_unit": int(sum(v >= 1e-4 and not d for v, d in zip(losses, started_dead))),
            "median_final_mse": float(np.median(losses))}
