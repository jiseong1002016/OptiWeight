"""Small ReLU networks: batched Adam training, loss-aware pruning, and writing weights by hand."""
from __future__ import annotations

import copy
import hashlib
import math

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call, stack_module_state, vmap

from wsp_compile import ResidualReLUBlock


class Take(nn.Module):
    """Keep the first n channels."""

    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x):
        return x[..., :self.n]


def mlp(dims) -> nn.Sequential:
    layers = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


def residual_net(in_dim, state, hidden, out) -> nn.Sequential:
    first = [nn.Linear(in_dim, state)] if in_dim else []
    return nn.Sequential(*first, *[ResidualReLUBlock(state, h) for h in hidden], Take(out))


def zero_(module):
    """All weights and biases exactly 0, float64, no gradients."""
    module.double()
    for p in module.parameters():
        nn.init.zeros_(p)
        p.requires_grad_(False)
    return module


def nnz(module) -> int:
    """Nonzero stored weights and biases. Skip additions store nothing."""
    return int(sum((p != 0).sum().item() for p in module.parameters()))


def sha256(module) -> str:
    h = hashlib.sha256()
    for name, v in module.state_dict().items():
        h.update(name.encode())
        h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()


def as_policy(module, x_scale=1.0, u_scale=1.0):
    """Numpy policy in physical units around a network in scaled units."""
    dtype = next(module.parameters()).dtype

    def policy(x):
        with torch.inference_mode():
            return module(torch.as_tensor(np.asarray(x) / x_scale, dtype=dtype)).numpy().astype(float) * u_scale
    return policy


def init(template, seed):
    net, gen = copy.deepcopy(template).float(), torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in net.parameters():
            if p.requires_grad:
                p.copy_(torch.randn(p.shape, generator=gen) * math.sqrt(2.0 / p.shape[1]) if p.ndim == 2
                        else (torch.rand(p.shape, generator=gen) - 0.5) * 0.5)
    return net


def train(nets, x, y, steps, lr=3e-3, penalty=None, masks=None, batch=1024, seed=0):
    """Train same-shaped nets together. Parameters with requires_grad=False stay fixed.

    `penalty(out, x)` is added per sample. `masks` keep pruned weights at zero.
    """
    x, y = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
    frozen = {n for n, p in nets[0].named_parameters() if not p.requires_grad}
    params, _ = stack_module_state([copy.deepcopy(n).requires_grad_(True) for n in nets])
    params = {n: p.detach().clone().requires_grad_(n not in frozen) for n, p in params.items()}
    keep = None if masks is None else {n: torch.stack([m[n] for m in masks]) for n in params}
    base = copy.deepcopy(nets[0]).to("meta")
    fwd = vmap(lambda p, z: functional_call(base, p, (z,)), in_dims=(0, None))
    opt = torch.optim.Adam([p for p in params.values() if p.requires_grad], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gen = torch.Generator().manual_seed(seed)
    current = lambda: params if keep is None else {n: p * keep[n] for n, p in params.items()}
    for _ in range(steps):
        i = torch.randint(0, len(x), (batch,), generator=gen)
        out = fwd(current(), x[i])
        loss = ((out - y[i]) ** 2).mean((1, 2)).sum()
        if penalty is not None:
            loss = loss + penalty(out, x[i]).mean(-1).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    result, final = [], current()
    for i in range(len(nets)):
        net = copy.deepcopy(nets[i])
        net.load_state_dict({n: p[i].detach().clone() for n, p in final.items()})
        result.append(net)
    return result


def drop_masks(net, x, y, n_drop, penalty=None, chunk=128):
    """Masks after removing the n_drop weights whose individual removal raises the loss least."""
    x, y = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
    params = {n: p.detach() for n, p in net.named_parameters()}
    base = copy.deepcopy(net).to("meta")
    entries = [(n, tuple(i)) for n, p in net.named_parameters() if p.requires_grad for i in p.nonzero().tolist()]
    scores = []

    def loss(p):
        out = functional_call(base, p, (x,))
        value = ((out - y) ** 2).mean()
        return value if penalty is None else value + penalty(out, x).mean()
    for s in range(0, len(entries), chunk):
        part = entries[s:s + chunk]
        stacked = {n: p.expand(len(part), *p.shape).clone() for n, p in params.items()}
        for k, (n, i) in enumerate(part):
            stacked[n][(k, *i)] = 0.0
        with torch.no_grad():
            scores.append(vmap(loss)(stacked))
    masks = {n: (p != 0).float() for n, p in params.items()}
    for j in torch.cat(scores).argsort()[:n_drop].tolist():
        n, i = entries[j]
        masks[n][i] = 0.0
    return masks


def apply_masks(net, masks):
    net = copy.deepcopy(net)
    with torch.no_grad():
        for n, p in net.named_parameters():
            p.mul_(masks[n])
    return net


def magnitude_prune(net, keep):
    """Global magnitude pruning to `keep` nonzeros, no fine-tuning."""
    flat = torch.cat([p.detach().abs().flatten() for p in net.parameters()])
    cut = flat.sort(descending=True).values[keep - 1]
    return apply_masks(net, {n: (p.detach().abs() >= cut).float() for n, p in net.named_parameters()})


def refine(net, x, y, steps, valid, penalty=None, seed=0, patience=4):
    """Finer pruning from a valid net: 3% per stage until `patience` stages in a row fail. Returns the lightest valid net."""
    best, failed = net, 0
    for stage in prune_chain(net, x, y, 8, steps, penalty, rate=0.03, seed=seed):
        if valid(stage):
            best, failed = stage, 0
        else:
            failed += 1
        if failed >= patience:
            break
    return best


def prune_chain(net, x, y, floor, steps, penalty=None, rate=0.12, seed=0):
    """Repeat: drop ~12% of the weights by loss increase, fine-tune. Yields every stage down to `floor`."""
    trainable = lambda m: int(sum((p != 0).sum() for p in m.parameters() if p.requires_grad))
    rng = np.random.default_rng([seed, 21])
    while trainable(net) > floor:
        i = rng.choice(len(x), 512, replace=False)
        masks = drop_masks(net, x[i], y[i], max(1, int(rate * trainable(net))), penalty)
        net = train([apply_masks(net, masks)], x, y, steps, 2e-3, penalty, [masks], seed=seed)[0]
        yield net
