"""Which of (C1), (C2), (C3) in Theorem 4 matters where. Every condition is broken on its own.

(C1)  the readout patch ignores base activations        (C3)  the gate is exactly closed on X_base
(C2a) patch directions do not feed the base recurrence  (C2b) nor the original readout
"""
from __future__ import annotations

import copy
from typing import Any, Dict, Tuple

import numpy as np
import torch

HAZARD = slice(20, 25)  # ticks spent in X_haz; the sequence is back in X_base from tick 25


def _sequences(n_in: int) -> Tuple[torch.Tensor, torch.Tensor]:
    base = torch.rand(80, 1, n_in, generator=torch.Generator().manual_seed(4)) * 0.6 - 0.3
    hazard = base.clone()
    hazard[HAZARD, 0, 0] = 2.5
    return base, hazard


def gated_patch_cases(base_net: Any, comp_net: Any, n_base: int, target: np.ndarray) -> Dict[str, Any]:
    """Appended gated units inside one GRU container, compared on identical observation sequences."""
    H, unit = base_net.h_dim, slice(n_base, n_base + len(target))
    calm, hazard = _sequences(base_net.gru.input_size)

    def broken(edit) -> Any:
        net = copy.deepcopy(comp_net)
        with torch.no_grad():
            edit(net)
        return net

    def leak_recurrent(net):
        for g in range(3):
            net.gru.weight_hh_l0[g * H : g * H + n_base, unit] = 1.0

    def leak_readout(net):
        net.readout.weight[:, unit] += 0.3

    def leak_base(net):
        net.readout.weight[:, 0] += 0.05

    def open_gate(net):
        net.gru.bias_ih_l0[unit] = 1604.0

    def act(net, seq) -> torch.Tensor:
        return net.readout(net.gru(seq)[0])[:, 0]

    rows: Dict[str, Any] = {}
    with torch.no_grad():
        for name, edit in (("all_hold", lambda n: None), ("C1_fails", leak_base), ("C2a_recurrent_fails", leak_recurrent),
                           ("C2b_readout_fails", leak_readout), ("C3_fails", open_gate)):
            net = broken(edit)
            on_hazard = act(net, hazard) - act(base_net, hazard)
            rows[name] = {"drift_on_X_base": float((act(net, calm) - act(base_net, calm)).abs().max()),
                          "drift_after_returning": float(on_hazard[HAZARD.stop :].abs().max()),
                          "override_error_on_X_haz": float((on_hazard[HAZARD.start] - torch.tensor(target)).abs().max())}
    zero = lambda k, f: rows[k][f] == 0.0
    ok = (zero("all_hold", "drift_on_X_base") and zero("all_hold", "drift_after_returning") and rows["all_hold"]["override_error_on_X_haz"] < 1e-6
          and not zero("C1_fails", "drift_on_X_base") and not zero("C3_fails", "drift_on_X_base")
          and zero("C2a_recurrent_fails", "drift_on_X_base") and rows["C2a_recurrent_fails"]["drift_after_returning"] > 1e-4
          and zero("C2b_readout_fails", "drift_on_X_base") and zero("C2b_readout_fails", "drift_after_returning")
          and rows["C2b_readout_fails"]["override_error_on_X_haz"] > 1e-2)
    return {"cases": rows, "passed": bool(ok)}


def cancellation_example() -> Dict[str, Any]:
    """(C1) and (C3) both fail, yet they cancel: necessity needs the non-cancellation hypothesis (N)."""
    rng = np.random.default_rng(0)
    W, Wx, Wh, v, w = rng.normal(size=(3, 16)), rng.normal(size=(16, 4)), 0.3 * rng.normal(size=(16, 16)), rng.normal(size=16), rng.normal(size=3)
    h, leak, drift = np.zeros(16), 0.0, 0.0
    for _ in range(300):
        h = np.tanh(Wx @ rng.uniform(-1, 1, 4) + Wh @ h)
        p = -(v @ h)  # one patch unit whose gate never closes
        composed, base = np.tanh((W + np.outer(w, v)) @ h + w * p), np.tanh(W @ h)
        leak, drift = max(leak, float(np.abs(w * (v @ h)).max())), max(drift, float(np.abs(composed - base).max()))
    return {"C1_leak": leak, "drift": drift}


def unreachable_coupling() -> Dict[str, float]:
    """Two patch units that always fire together, coupled into the base with opposite signs: W_BS is large,
    W_BS p is zero for every reachable p, and the base never notices. Only reachable patch states matter."""
    rng = np.random.default_rng(2)
    Wx, Wh, w = rng.normal(size=(16, 4)), 0.3 * rng.normal(size=(16, 16)), 5 * rng.normal(size=16)
    W_BS = np.outer(w, [1.0, -1.0])
    a = b = np.zeros(16)
    p, drift = np.zeros(2), 0.0
    for t in range(60):
        x = rng.uniform(-1, 1, 4)
        a, b = np.tanh(Wx @ x + Wh @ a), np.tanh(Wx @ x + Wh @ b + W_BS @ p)
        p = np.ones(2) * (20 <= t < 25)
        drift = max(drift, float(np.abs(a - b).max()))
    return {"norm_W_BS": float(np.linalg.norm(W_BS, 2)), "drift": drift}


def recurrent_drift_bound(systems: int = 200, horizon: int = 25) -> Dict[str, float]:
    """Drift bound (12) with every leak open at once, for a recurrent base policy in closed loop."""
    rng, excess, tightest = np.random.default_rng(6), -np.inf, 0.0
    norm = lambda m: float(np.linalg.norm(m, 2))
    for _ in range(systems):
        scale = rng.uniform(0.05, 0.4)
        Wx, Wh, W, B = (scale * rng.normal(size=s) for s in ((8, 3), (8, 8), (2, 8), (3, 2)))
        dW, U, W_BS = 0.01 * rng.normal(size=(2, 8)), rng.normal(size=(2, 2)), 0.05 * rng.normal(size=(8, 2))
        x = y = rng.uniform(-1, 1, 3)
        h = g = np.zeros(8)
        prev, eps_g, eps_perp, trace = np.zeros(2), 0.0, 0.0, []
        for _ in range(horizon):
            h, g = np.tanh(Wx @ x + Wh @ h), np.tanh(Wx @ y + Wh @ g + W_BS @ prev)
            p = 0.02 * rng.uniform(-1, 1, 2)
            eps_g, eps_perp = max(eps_g, float(np.linalg.norm(p))), max(eps_perp, float(np.linalg.norm(dW @ g)))
            x, y = 0.7 * x + B @ np.tanh(W @ h), 0.7 * y + B @ np.tanh((W + dW) @ g + U @ p)
            prev = p
            trace.append(float(np.linalg.norm(x - y)))
        gain = 1 + norm(B) * norm(W)
        L_cl = max(0.7 + norm(Wx) * gain, norm(Wh) * gain)
        eps_rec = norm(W_BS)
        delta1 = norm(B) * (eps_perp + norm(U) * eps_g + norm(W + dW) * eps_rec * eps_g) + eps_rec * eps_g
        bounds = [delta1 * sum(L_cl**k for k in range(t)) for t in range(1, horizon + 1)]
        excess = max(excess, max(d - b for d, b in zip(trace, bounds)))
        tightest = max(tightest, max(d / b for d, b in zip(trace, bounds)))
    return {"systems": systems, "bound_excess": float(excess), "largest_drift_over_bound": float(tightest)}


def _reflector(x: np.ndarray) -> np.ndarray:
    v = x.copy()
    v[0] += np.copysign(np.linalg.norm(x), x[0])
    return np.eye(len(v)) - 2 * np.outer(v, v) / (v @ v)


def _bidiagonal_null_basis(readout: np.ndarray) -> np.ndarray:
    rows, cols = readout.shape
    reduced, basis = readout.copy(), np.eye(cols)
    for i in range(rows):
        right = _reflector(reduced[i, i:])
        reduced[i:, i:] = reduced[i:, i:] @ right
        basis[:, i:] = basis[:, i:] @ right
        if i + 2 < rows:
            left = _reflector(reduced[i + 1:, i])
            reduced[i + 1:, i:] = left @ reduced[i + 1:, i:]
    return basis[:, rows:]


def in_place_versus_appended() -> Dict[str, Any]:
    """Null space of a rank-5 readout, with 64 hidden units whose tanh activations span everything."""
    rng = np.random.default_rng(0)
    H, W = 64, rng.normal(size=(5, 64))
    h = np.tanh(rng.normal(size=(4000, 12)) @ rng.normal(size=(12, H)))
    null = _bidiagonal_null_basis(W)[:, :3]
    pinv = np.linalg.pinv(W)
    null -= pinv @ (W @ null)
    patch = rng.normal(size=(5, 3))
    in_row = h @ pinv @ W
    appended = np.hstack([h, np.zeros((len(h), 3))]) @ np.hstack([np.zeros((5, H)), patch]).T
    return {"hidden_units": H, "readout_rank": 5, "null_dim": H - 5, "activation_rank": int(np.linalg.matrix_rank(h)),
            "orthogonality_residual": float(np.abs(patch @ null.T @ W.T).max()),
            "in_place_drift_gate_closed": float(np.abs(h @ null @ patch.T).max()),
            "in_place_drift_if_activations_in_row_space": float(np.abs(in_row @ null @ patch.T).max()),
            "appended_drift_gate_closed": float(np.abs(appended).max())}


def skip_path_leak(unused_units: bool) -> float:
    """A GRU carries z * h elementwise. If the patch direction mixes in units the base network uses, that
    product leaves the null space and leaks after a hazard. Mixing only unused units is harmless."""
    rng = np.random.default_rng(1)
    H, n_in, r = 12, 4, 2
    if unused_units:  # one direction spread over two units with zero columns everywhere
        V = np.zeros((H, r))
        V[:2, 0] = V[2:4, 1] = 1 / np.sqrt(2)
        P = np.diag([0.0] * 4 + [1.0] * (H - 4))
    else:
        V = np.linalg.qr(rng.normal(size=(H, r)))[0]
        P = np.eye(H) - V @ V.T
    Wx, Wh, bias, out = rng.normal(size=(3, H, n_in)), rng.normal(size=(3, H, H)) @ P, rng.normal(size=(3, H)), rng.normal(size=(2, H)) @ P
    sig = lambda v: 1 / (1 + np.exp(-v))
    a = b = np.zeros(H)
    drift = 0.0
    for t in range(40):
        x = rng.uniform(-1, 1, n_in)
        if t == 20:
            b = b + V @ np.ones(r)  # the hazard module writes its state, then stays silent

        def gru(h):
            r_, z = sig(Wx[0] @ x + Wh[0] @ h + bias[0]), sig(Wx[1] @ x + Wh[1] @ h + bias[1])
            return (1 - z) * np.tanh(Wx[2] @ x + r_ * (Wh[2] @ h) + bias[2]) + z * h

        a, b = gru(a), gru(b)
        drift = max(drift, float(np.abs(out @ (a - b)).max()))
    return drift


def verify_conditions(base_net: Any, comp_net: Any, n_base: int, target: np.ndarray) -> Dict[str, Any]:
    gated, cancel, place = gated_patch_cases(base_net, comp_net, n_base, target), cancellation_example(), in_place_versus_appended()
    skip = {"unused_units": skip_path_leak(True), "rotated_directions": skip_path_leak(False)}
    coupling, bound = unreachable_coupling(), recurrent_drift_bound()
    ok = (gated["passed"] and cancel["drift"] < 1e-14 and cancel["C1_leak"] > 0.1 and coupling["drift"] == 0.0 and coupling["norm_W_BS"] > 1
          and bound["bound_excess"] <= 1e-12 and place["orthogonality_residual"] < 1e-12
          and place["in_place_drift_gate_closed"] > 0.1 and place["in_place_drift_if_activations_in_row_space"] < 1e-10
          and place["appended_drift_gate_closed"] == 0.0 and skip["unused_units"] < 1e-12 and skip["rotated_directions"] > 1e-3)
    return {**gated, "cancellation": cancel, "in_place_vs_appended": place, "gru_skip_path_drift": skip,
            "unreachable_coupling": coupling, "recurrent_drift_bound": bound, "passed": bool(ok)}
