"""Demo 4: add the 42-weight limit layer after a frozen 851,590-parameter grasp policy.

The policy imitates the unclipped grasp law and has never seen the limits. It is a policy of the same size as our real grasp
controller, not that controller. Every patch unit outputs exactly 0 when the command is inside the limits.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from . import wrench_task as task
from .cpp import benchmark
from .demo1_compression import write_limits
from .nets import Take, init, mlp, nnz, residual_net, sha256, zero_

HIDDEN = (663, 642, 639)  # 14-663-642-639-7 has exactly 851,590 weights and biases
NOMINAL = np.r_[np.full(3, 0.004), np.full(3, 0.02), np.full(3, 0.02), np.full(3, 0.1)]  # state box, not chosen from outputs
NOMINAL_AREA, NOMINAL_REQUEST = (125.0, 140.0), (12.7, 13.3)


class Patched(nn.Module):
    """Frozen base, then the limit blocks on [command, pad overlap]."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.patch = zero_(residual_net(None, 8, (2, 12), 7))
        write_limits(self.patch[0], self.patch[1])
        self.patch.float()

    def forward(self, x):
        return self.patch(torch.cat([self.base(x), x[..., 12:13]], dim=-1))


class Physical(nn.Module):
    """MLP on scaled states with scaled outputs. The scales are fixed buffers."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("xs", torch.tensor(task.X_SCALE, dtype=torch.float32))
        self.register_buffer("us", torch.tensor(task.U_SCALE, dtype=torch.float32))

    def forward(self, x):
        return self.net(x / self.xs) * self.us


def policy_of(module):
    def f(x):
        with torch.inference_mode():
            return module(torch.as_tensor(x, dtype=torch.float32)).numpy().astype(float)
    return f


def train_base(seed, steps=4000):
    """Clone the unclipped law, on the GPU if there is one. Returned frozen on the CPU."""
    rng = np.random.default_rng([seed, 4])
    x = np.concatenate([task.sample(60000, rng, s) for s in (1.0, 0.3, 0.1)])
    y = task.nominal_law(x) / task.U_SCALE
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = init(mlp([14, *HIDDEN, 7]), seed).to(dev)
    x, y = (torch.as_tensor(v, dtype=torch.float32, device=dev) for v in (x / task.X_SCALE, y))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched, gen = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps), torch.Generator().manual_seed(seed)
    for _ in range(steps):
        i = torch.randint(0, len(x), (1024,), generator=gen).to(dev)
        loss = ((net(x[i]) - y[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    base = Physical(net.cpu())
    for p in base.parameters():
        p.requires_grad_(False)
    return base


def nominal_states(n, rng):
    return np.column_stack([rng.uniform(-1, 1, (n, 12)) * NOMINAL, rng.uniform(*NOMINAL_AREA, n), rng.uniform(*NOMINAL_REQUEST, n)])


def run(seed: int, pool_map=map) -> dict:
    base = train_base(seed)
    before = sha256(base)
    patched = Patched(base)
    f, g = policy_of(base), policy_of(patched)
    rng = np.random.default_rng([seed, 5])
    x = nominal_states(100000, rng)
    drift = np.abs(f(x) - g(x))
    wide = task.sample(100000, rng)
    v0, v1 = (task.violation(p(wide), wide[:, 12]) for p in (f, g))
    raisim = {k: {name: task.simulate(p, seed, k)["metrics"] for name, p in (("unpatched", f), ("patched", g))} for k in ("calm", "shake", "surge")}
    params = sum(p.numel() for p in base.parameters())
    cpp_x = np.column_stack([f(wide[:200]), wide[:200, 12]])
    return dict(base_params=params, base_nnz=nnz(base), patch_nnz=nnz(patched.patch), overhead_pct=100.0 * nnz(patched.patch) / params,
                requires_grad=any(p.requires_grad for p in base.parameters()), sha256_before=before,
                nominal=dict(n_states=len(x), max_action_drift=float(drift.max()), states_with_drift=int((drift.max(axis=1) > 0).sum()),
                             max_compiled_limit_use=float(np.max(limit_use(f(x), x[:, 12])))),
                wide=dict(n_states=len(wide), unpatched_violation_pct=100.0 * float((v0 > 1e-6).mean()), patched_violation_pct=100.0 * float((v1 > 1e-6).mean())),
                raisim=raisim, patch_cpp=benchmark(patched.patch, cpp_x), sha256_after=sha256(patched.base), nets=dict(base=base, patched=patched))


def limit_use(u, area):
    """Fraction of each compiled limit in use, worst per row. Below 1 the patch is silent."""
    return np.max(np.column_stack([task.N_MIN / u[:, 0], u[:, 0] / (task.CAP_IN * area), np.abs(u[:, 1:]) / (task.RATIO_IN * u[:, :1])]), axis=1)
