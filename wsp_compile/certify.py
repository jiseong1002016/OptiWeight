from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import heapq
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import scipy.optimize as sp_opt
import torch
import torch.nn.functional as F

from .adversarial import cbf_search
from .sparse import extract_module_csr, quantize_module_int8_w8b16
from .compilers import (
    CompiledController,
    HybridGateNet,
    LoopedADMMNet,
    NullSpacePatchedGRU,
    NullSpacePatchedMLP,
)
from .spec import (
    EllipticQPSpec,
    HybridGateSpec,
    MultiCBFSpec,
    NullSpacePatchSpec,
)


# ---------------------------------------------------------------------------
# Sound Float64 Interval Arithmetic Primitives
# ---------------------------------------------------------------------------
def ibp_linear(
    lo: torch.Tensor,
    hi: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact sound interval image of affine map y = x @ W^T + b on x in [lo, hi]."""
    W = weight.detach().to(dtype=torch.float64)
    Wp = torch.clamp(W, min=0.0)
    Wm = torch.clamp(W, max=0.0)
    y_lo = lo @ Wp.T + hi @ Wm.T
    y_hi = hi @ Wp.T + lo @ Wm.T
    if bias is not None:
        b = bias.detach().to(dtype=torch.float64)
        y_lo = y_lo + b
        y_hi = y_hi + b
    radius = torch.maximum(lo.abs(), hi.abs()) @ W.abs().T
    if bias is not None:
        radius += b.abs()
    error = (4*W.shape[1]+8)*torch.finfo(torch.float64).eps*radius
    return torch.nextafter(y_lo-error, torch.full_like(y_lo, -torch.inf)), torch.nextafter(
        y_hi+error, torch.full_like(y_hi, torch.inf))


def ibp_mul(
    a_lo: torch.Tensor,
    a_hi: torch.Tensor,
    b_lo: torch.Tensor,
    b_hi: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact sound interval product [a_lo, a_hi] * [b_lo, b_hi]."""
    p1 = a_lo * b_lo
    p2 = a_lo * b_hi
    p3 = a_hi * b_lo
    p4 = a_hi * b_hi
    return (
        torch.minimum(torch.minimum(p1, p2), torch.minimum(p3, p4)),
        torch.maximum(torch.maximum(p1, p2), torch.maximum(p3, p4)),
    )


def ibp_convex_combo(
    z_lo: torch.Tensor,
    z_hi: torch.Tensor,
    n_lo: torch.Tensor,
    n_hi: torch.Tensor,
    h_lo: torch.Tensor,
    h_hi: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact sound bounds for GRU blend (1 - z) * n + z * h, z in [z_lo, z_hi] subset [0, 1]."""
    lo1 = (1.0 - z_lo) * n_lo + z_lo * h_lo
    lo2 = (1.0 - z_hi) * n_lo + z_hi * h_lo
    hi1 = (1.0 - z_lo) * n_hi + z_lo * h_hi
    hi2 = (1.0 - z_hi) * n_hi + z_hi * h_hi
    return torch.minimum(lo1, lo2), torch.maximum(hi1, hi2)


def ibp_gru_cell(
    gru: torch.nn.GRU,
    x_lo: torch.Tensor,
    x_hi: torch.Tensor,
    h_lo: torch.Tensor,
    h_hi: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sound single-step float64 IBP through an `nn.GRU` layer."""
    H = gru.hidden_size
    Wih = gru.weight_ih_l0.detach().to(torch.float64)
    Whh = gru.weight_hh_l0.detach().to(torch.float64)
    bih = gru.bias_ih_l0.detach().to(torch.float64)
    bhh = gru.bias_hh_l0.detach().to(torch.float64)

    ir_lo, ir_hi = ibp_linear(x_lo, x_hi, Wih[0:H], bih[0:H])
    hr_lo, hr_hi = ibp_linear(h_lo, h_hi, Whh[0:H], bhh[0:H])
    r_lo, r_hi = torch.sigmoid(ir_lo + hr_lo), torch.sigmoid(ir_hi + hr_hi)

    iz_lo, iz_hi = ibp_linear(x_lo, x_hi, Wih[H : 2 * H], bih[H : 2 * H])
    hz_lo, hz_hi = ibp_linear(h_lo, h_hi, Whh[H : 2 * H], bhh[H : 2 * H])
    z_lo, z_hi = torch.sigmoid(iz_lo + hz_lo), torch.sigmoid(iz_hi + hz_hi)

    in_lo, in_hi = ibp_linear(x_lo, x_hi, Wih[2 * H : 3 * H], bih[2 * H : 3 * H])
    hn_lo, hn_hi = ibp_linear(h_lo, h_hi, Whh[2 * H : 3 * H], bhh[2 * H : 3 * H])
    rhn_lo, rhn_hi = ibp_mul(r_lo, r_hi, hn_lo, hn_hi)
    n_lo, n_hi = torch.tanh(in_lo + rhn_lo), torch.tanh(in_hi + rhn_hi)

    return ibp_convex_combo(z_lo, z_hi, n_lo, n_hi, h_lo, h_hi)


def projection_valid(net):
    blk = net.block
    d = net.control_dim
    pw = torch.zeros_like(blk.lin_proj_w.weight)
    ps = torch.zeros_like(blk.lin_proj_s.weight)
    py = torch.zeros_like(blk.lin_y.weight[:d])
    for i in range(d):
        pw[i, i], pw[d+i, i] = 1, -1
        ps[i, 2*d+i], ps[d+i, d+i] = -1, 1
        py[i, i], py[i, d+i] = 1, -1
    for i in range(net.num_ineq):
        pw[2*d+i,d+i], ps[2*d+i,3*d+i] = 1, -1
    tail = blk.lin_y.weight[d:]
    gamma = tail[:, 2*d:].diagonal()
    return (net.default_loops >= 1 and torch.equal(pw, blk.lin_proj_w.weight)
            and torch.equal(tail[:, 2*d:], torch.diag(gamma)) and not torch.count_nonzero(tail[:, :2*d])
            and bool(torch.all((gamma > 0) & (gamma <= 1)))
            and torch.equal(ps, blk.lin_proj_s.weight)
            and torch.equal(py, blk.lin_y.weight[:d])
            and all(m.bias is None for m in (blk.lin_proj_w, blk.lin_proj_s, blk.lin_y))
            and all(torch.isfinite(p).all() for p in net.parameters()))


def ibp_admm_encode_and_box(net, x_lo, x_hi, symbolic_clamp=True):
    d = net.control_dim
    s_lo, s_hi = ibp_linear(x_lo, x_hi, net.enc_lin.weight, net.enc_lin.bias)
    for idx, blk in enumerate(net.enc_blocks):
        if symbolic_clamp and idx == 1 and blk.w1.out_features == 2:
            # Exact symbolic collapse of 2-ReLU box clamp: x <- clamp(x, f_min, f_max)
            # Verify weights match exact clamp structure before collapsing!
            f_min_v = float(blk.w1.bias[0].item())
            f_max_v = float(-blk.w1.bias[1].item())
            w1 = torch.zeros_like(blk.w1.weight)
            w1[0, 2*d], w1[1, 2*d] = -1, 1
            if (torch.equal(w1, blk.w1.weight) and torch.equal(-w1.T, blk.w2.weight)
                    and blk.w2.bias is None and f_min_v <= f_max_v):
                s_lo = s_lo.clone()
                s_hi = s_hi.clone()
                s_lo[2 * d] = torch.clamp(s_lo[2 * d], min=f_min_v, max=f_max_v)
                s_hi[2 * d] = torch.clamp(s_hi[2 * d], min=f_min_v, max=f_max_v)
                continue
        h_lo, h_hi = ibp_linear(s_lo, s_hi, blk.w1.weight, blk.w1.bias)
        h_lo, h_hi = torch.relu(h_lo), torch.relu(h_hi)
        ds_lo, ds_hi = ibp_linear(h_lo, h_hi, blk.w2.weight, blk.w2.bias)
        s_lo = torch.nextafter(s_lo + ds_lo, torch.full_like(s_lo, -torch.inf))
        s_hi = torch.nextafter(s_hi + ds_hi, torch.full_like(s_hi, torch.inf))

    lo_lo = s_lo[d:2*d]
    hi_lo, hi_hi = s_lo[2*d:3*d], s_hi[2*d:3*d]
    z = net.block.z_offset
    read = net.readout
    unsupported = torch.count_nonzero(read.weight[:, z+d:])
    if not projection_valid(net) or unsupported or torch.any(s_hi[d:2*d] > hi_lo):
        return torch.full_like(lo_lo, -torch.inf), torch.full_like(hi_hi, torch.inf), hi_lo, hi_hi
    lower = torch.cat((s_lo[:z], lo_lo))
    upper = torch.cat((s_hi[:z], hi_hi))
    u_lo, u_hi = ibp_linear(lower, upper, read.weight[:, :z+d], read.bias)
    return u_lo, u_hi, hi_lo, hi_hi


# ---------------------------------------------------------------------------
# Certification Report Dataclass
# ---------------------------------------------------------------------------
@dataclass
class CertificationReport:
    """Structured outcome of the automatic post-compilation verification pass."""

    name: str
    kind: str
    passed: bool
    elapsed_ms: float
    checks: Dict[str, Any] = field(default_factory=dict)
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "passed": self.passed,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "summary": self.summary,
            "checks": self.checks,
        }


# ---------------------------------------------------------------------------
# Independent Reference Convex QP Oracle (scipy SLSQP)
# ---------------------------------------------------------------------------
def _solve_qp_oracle(
    Q: np.ndarray,
    u_cmd: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    G: np.ndarray,
    h: np.ndarray,
    slack_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact reference QP solution via scipy SLSQP (independent of ADMM)."""
    d = len(u_cmd)
    m = G.shape[0]
    if slack_weights is None:
        u0 = np.clip(u_cmd, lo, hi)
        res = sp_opt.minimize(
            lambda u: 0.5 * float((u - u_cmd) @ Q @ (u - u_cmd)),
            u0,
            jac=lambda u: Q @ (u - u_cmd),
            bounds=list(zip(lo, hi)),
            constraints={"type": "ineq", "fun": lambda u: h - G @ u, "jac": lambda u: -G},
            method="SLSQP",
            options={"ftol": 1e-12, "maxiter": 500},
        )
        return np.asarray(res.x, dtype=np.float64)

    # Slack-relaxed QP: variables z = [u (d), delta (m)], delta >= 0
    z0 = np.concatenate([np.clip(u_cmd, lo, hi), np.maximum(0.0, G @ np.clip(u_cmd, lo, hi) - h)])
    bounds = list(zip(lo, hi)) + [(0.0, None)] * m

    def obj(z: np.ndarray) -> float:
        u, delta = z[:d], z[d:]
        return 0.5 * float((u - u_cmd) @ Q @ (u - u_cmd)) + 0.5 * float(np.sum(slack_weights * (delta ** 2)))

    def jac(z: np.ndarray) -> np.ndarray:
        u, delta = z[:d], z[d:]
        return np.concatenate([Q @ (u - u_cmd), slack_weights * delta])

    def ineq(z: np.ndarray) -> np.ndarray:
        return h - G @ z[:d] + z[d:]

    J_ineq = np.hstack([-G, np.eye(m)])
    res = sp_opt.minimize(
        obj,
        z0,
        jac=jac,
        bounds=bounds,
        constraints={"type": "ineq", "fun": ineq, "jac": lambda _z: J_ineq},
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 500},
    )
    return np.asarray(res.x[:d], dtype=np.float64)


def _compute_kkt_residuals(
    Q: np.ndarray,
    u_cmd: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    G: np.ndarray,
    h: np.ndarray,
    u: np.ndarray,
    lam_ineq: np.ndarray,
    nu_box: np.ndarray,
    slack_weights: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute all 4 KKT residuals: primal, dual, complementary slackness, stationarity."""
    box_viol = float(max(0.0, np.max(lo - u), np.max(u - hi)))
    if slack_weights is None:
        ineq_res = G @ u - h
        ineq_viol = float(max(0.0, np.max(ineq_res)))
        comp = float(np.max(np.abs(lam_ineq * ineq_res)))
    else:
        delta = lam_ineq / slack_weights
        ineq_res = G @ u - delta - h
        ineq_viol = float(max(0.0, np.max(ineq_res)))
        comp = float(np.max(np.abs(lam_ineq * ineq_res)))

    dual_viol = float(max(0.0, np.max(-lam_ineq)))
    stat_vec = Q @ (u - u_cmd) + G.T @ lam_ineq + nu_box
    stat_res = float(np.linalg.norm(stat_vec, ord=np.inf))
    return {
        "primal_box_viol": box_viol,
        "primal_ineq_viol": ineq_viol,
        "dual_viol": dual_viol,
        "comp_slackness": comp,
        "stationarity": stat_res,
    }


# ---------------------------------------------------------------------------
# 1. Certify `EllipticQPSpec`
# ---------------------------------------------------------------------------
def _certify_qp(
    compiled: CompiledController,
    n_samples: int = 40,
    seed: int = 101,
) -> CertificationReport:
    t0 = time.perf_counter()
    spec = compiled.spec
    assert isinstance(spec, EllipticQPSpec)
    net = compiled.module
    assert isinstance(net, LoopedADMMNet)
    d = spec.control_dim
    Q = compiled.metadata["Q"]
    G_raw = compiled.metadata["G_raw"]
    h_raw = compiled.metadata["h_raw"]

    rng = np.random.default_rng(seed)
    oracle_errs: List[float] = []
    max_box_viol = 0.0
    max_cone_viol = 0.0
    max_euclid_cone_viol = 0.0
    max_dual_viol = 0.0
    max_stat = 0.0
    max_comp = 0.0
    max_pressure_kpa = 0.0

    constraint_failures = 0
    # Test states spanning interior, high-shear boundary, narrow area, and high peak_ratio
    test_obs: List[np.ndarray] = []
    for _ in range(n_samples):
        u_cmd = np.zeros(d, dtype=np.float64)
        u_cmd[0] = rng.uniform(spec.f_min, spec.f_max + 4.0)
        for j in range(1, d):
            u_cmd[j] = rng.uniform(-spec.tangential_limit * 0.9, spec.tangential_limit * 0.9)
        area = float(rng.uniform(90.0, 240.0))
        rho_pk = float(rng.uniform(0.55, 0.98))
        test_obs.append(np.concatenate([u_cmd, [area, rho_pk]]))

    with torch.inference_mode():
        for obs in test_obs:
            obs_t = torch.from_numpy(obs.astype(np.float32))
            u_t, info = net(obs_t, return_info=True)
            u = u_t.double().numpy()
            lam = info["lam_ineq"].double().numpy()
            nu = info["nu_box"].double().numpy()
            lo = np.array([spec.f_min] + [-spec.tangential_limit]*(d-1))
            hi = np.array([spec.pressure_cap_force(*obs[d:])] + [spec.tangential_limit]*(d-1))
            u_cmd = obs[:d]
            area = float(obs[d])

            u_star = _solve_qp_oracle(Q, u_cmd, lo, hi, G_raw, h_raw)
            oracle_errs.append(float(np.linalg.norm(u - u_star)))
            kkt = _compute_kkt_residuals(Q, u_cmd, lo, hi, G_raw, h_raw, u, lam, nu)
            max_box_viol = max(max_box_viol, kkt["primal_box_viol"])
            max_cone_viol = max(max_cone_viol, kkt["primal_ineq_viol"])
            max_dual_viol = max(max_dual_viol, kkt["dual_viol"])
            max_comp = max(max_comp, kkt["comp_slackness"])
            max_stat = max(max_stat, kkt["stationarity"])

            # True nonlinear Euclidean elliptic cone check: sqrt(sum (u_j/mu_{j-1})^2) - u_0 <= 0
            ellip_lhs = float(np.sqrt(sum((u[j] / spec.mu[j - 1]) ** 2 for j in range(1, d))))
            max_euclid_cone_viol = max(max_euclid_cone_viol, max(0.0, ellip_lhs - u[0]))
            p_kpa = spec.peak_factor * (1000.0 * u[0] / area)
            max_pressure_kpa = max(max_pressure_kpa, p_kpa)
            constraint_failures += int(max(kkt["primal_box_viol"], kkt["primal_ineq_viol"],
                                           ellip_lhs-u[0], p_kpa-spec.p_gate_kpa) > 1e-5)

    # Check monotone K-contraction across K in (4, 12, 24, default_loops)
    k_grid = sorted({4, 12, 24, spec.num_loops})
    k_mean_errs: Dict[str, float] = {}
    with torch.inference_mode():
        for K in k_grid:
            errs_k = []
            for obs in test_obs[:16]:
                obs_t = torch.from_numpy(obs.astype(np.float32))
                u_t, info = net(obs_t, K=K, return_info=True)
                u_star = _solve_qp_oracle(
                    Q, obs[:d], lo, np.r_[spec.pressure_cap_force(*obs[d:]), hi[1:]], G_raw, h_raw
                )
                errs_k.append(float(np.linalg.norm(u_t.double().numpy() - u_star)))
            k_mean_errs[f"K={K}"] = float(np.mean(errs_k))
    err_seq = [k_mean_errs[f"K={K}"] for K in k_grid]
    monotone_contraction = all(err_seq[i] >= err_seq[i + 1] - 1e-6 for i in range(len(err_seq) - 1)) and (
        err_seq[-1] < err_seq[0]
    )

    # Sound Symbolic IBP + Adaptive Branch-and-Bound pressure-gate certificate over continuous box:
    # A_eff in [100, 220] mm^2, peak_ratio in [0.5, 0.96], u_cmd in [3.5..24, -12..12, -12..12]
    x_lo = torch.tensor([spec.f_min] + [-12.0] * (d - 1) + [100.0, 0.50], dtype=torch.float64)
    x_hi = torch.tensor([spec.f_max + 2.0] + [12.0] * (d - 1) + [220.0, 0.96], dtype=torch.float64)

    def _box_p_ub(blo: torch.Tensor, bhi: torch.Tensor) -> Tuple[float, float]:
        _u_lo, u_hi, _, _ = ibp_admm_encode_and_box(net, blo, bhi, symbolic_clamp=True)
        f_hi = float(u_hi[0].item())
        a_lo = float(blo[d].item())
        return float(np.nextafter(spec.peak_factor * (1000.0 * f_hi / a_lo) * (1+1e-15), np.inf)), f_hi

    # Adaptive BaB splitting on area dimension (dim d) until every sub-box certifies <= p_gate_kpa
    p0, _ = _box_p_ub(x_lo, x_hi)
    heap: List[Tuple[float, int, torch.Tensor, torch.Tensor]] = [(-p0, 0, x_lo, x_hi)]
    subboxes = 1
    counter = 0
    for _ in range(128):
        if not heap:
            break
        neg_p, _, blo, bhi = heapq.heappop(heap)
        if not np.isfinite(neg_p) or -neg_p <= spec.p_gate_kpa:
            heapq.heappush(heap, (neg_p, counter, blo, bhi))
            break
        mid = 0.5 * (blo[d] + bhi[d])
        l_hi = bhi.clone(); l_hi[d] = mid
        r_lo = blo.clone(); r_lo[d] = mid
        for clo, chi in ((blo, l_hi), (r_lo, bhi)):
            pc, _ = _box_p_ub(clo, chi)
            subboxes += 1
            counter += 1
            heapq.heappush(heap, (-pc, counter, clo, chi))

    ibp_worst_p = max((-item[0] for item in heap), default=p0)
    ibp_pressure_safe = ibp_worst_p <= spec.p_gate_kpa

    # Monte Carlo IBP soundness verification on root box
    root_u_lo, root_u_hi, _, _ = ibp_admm_encode_and_box(net, x_lo, x_hi, symbolic_clamp=True)
    mc_sound = True
    with torch.inference_mode():
        for _ in range(150):
            u_rand = torch.from_numpy(rng.uniform(0.0, 1.0, size=spec.input_dim))
            xs = x_lo + u_rand * (x_hi - x_lo)
            u_eval = net(xs.float()).double()
            if not (torch.all(u_eval >= root_u_lo - 1e-5) and torch.all(u_eval <= root_u_hi + 1e-5)):
                mc_sound = False
                break

    mean_oracle_err = float(np.mean(oracle_errs))
    max_oracle_err = float(np.max(oracle_errs))
    passed = (
        mean_oracle_err < 1e-2
        and max_box_viol < 1e-5
        and max_cone_viol < 1e-4
        and max_euclid_cone_viol < 1e-4
        and max_dual_viol == 0.0
        and monotone_contraction
        and ibp_pressure_safe
        and mc_sound
    )
    dt_ms = (time.perf_counter() - t0) * 1e3
    checks = {
        "n_samples": n_samples,
        "constraint_failures": constraint_failures,
        "oracle_mean_l2_err": mean_oracle_err,
        "oracle_max_l2_err": max_oracle_err,
        "kkt_max_box_viol": max_box_viol,
        "kkt_max_poly_cone_viol": max_cone_viol,
        "kkt_max_euclid_cone_viol": max_euclid_cone_viol,
        "kkt_max_dual_viol": max_dual_viol,
        "kkt_max_comp_slackness": max_comp,
        "kkt_max_stationarity": max_stat,
        "k_contraction_curve": k_mean_errs,
        "monotone_contraction": monotone_contraction,
        "empirical_max_pressure_kpa": round(max_pressure_kpa, 3),
        "symbolic_ibp_worst_pressure_kpa": ibp_worst_p,
        "symbolic_ibp_gate_kpa": spec.p_gate_kpa,
        "symbolic_ibp_subboxes": subboxes,
        "symbolic_ibp_certified_safe": ibp_pressure_safe,
        "ibp_scope": "real arithmetic, pressure only, area [100,220], peak ratio [0.50,0.96]",
        "ibp_monte_carlo_sound": mc_sound,
    }
    summary = (
        f"EllipticQP {'PASS' if passed else 'FAIL'}: oracle_mean={mean_oracle_err:.2e}, "
        f"euclid_cone_viol={max_euclid_cone_viol:.2e}, IBP_P_ub={ibp_worst_p:.2f}<={spec.p_gate_kpa:.2f} kPa "
        f"({subboxes} BaB boxes, {dt_ms:.1f} ms)."
    )
    return CertificationReport(
        name=compiled.name, kind=compiled.kind, passed=passed, elapsed_ms=dt_ms, checks=checks, summary=summary
    )


# ---------------------------------------------------------------------------
# 2. Certify `MultiCBFSpec`
# ---------------------------------------------------------------------------
def _certify_cbf(
    compiled: CompiledController,
    n_samples: int = 40,
    seed: int = 202,
) -> CertificationReport:
    t0 = time.perf_counter()
    spec = compiled.spec
    assert isinstance(spec, MultiCBFSpec)
    net = compiled.module
    assert isinstance(net, LoopedADMMNet)
    nx = spec.state_dim
    d = spec.control_dim
    H = compiled.metadata["H"]
    A_raw = compiled.metadata["A_raw"]
    C_x_raw = compiled.metadata["C_x_raw"]
    b0_raw = compiled.metadata["b0_raw"]
    slack_w = np.asarray(spec.slack_weights, dtype=np.float64) if spec.slack_weights is not None else None
    u_lo = np.asarray(spec.u_min, dtype=np.float64)
    u_hi = np.asarray(spec.u_max, dtype=np.float64)

    rng = np.random.default_rng(seed)
    # Sample strictly feasible states + extreme OOD nominal controls (up to 3x actuator limits!)
    cases: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    attempts = 0
    while len(cases) < n_samples and attempts < n_samples * 40:
        attempts += 1
        x = rng.uniform(-0.8, 0.8, size=nx) if nx > 0 else np.zeros(0, dtype=np.float64)
        b_x = (C_x_raw @ x + b0_raw) if nx > 0 else b0_raw.copy()
        # Check strict feasibility at u = 0 (or small interior point) when hard barriers
        if slack_w is None and np.any(b_x < 0.15):
            continue
        scale = 3.0 if (len(cases) % 2 == 1) else 1.2
        u_nom = rng.uniform(u_lo * scale, u_hi * scale)
        cases.append((x, u_nom, b_x))

    oracle_errs: List[float] = []
    max_box_viol = 0.0
    max_barrier_viol = 0.0
    max_dual_viol = 0.0
    max_stat = 0.0

    with torch.inference_mode():
        for x, u_nom, b_x in cases:
            inp = np.concatenate([x, u_nom]).astype(np.float32)
            u_t, info = net(torch.from_numpy(inp), return_info=True)
            u = u_t.double().numpy()
            lam = info["lam_ineq"].double().numpy()
            nu = info["nu_box"].double().numpy()

            u_star = _solve_qp_oracle(H, u_nom, u_lo, u_hi, A_raw, b_x, slack_weights=slack_w)
            oracle_errs.append(float(np.linalg.norm(u - u_star)))
            kkt = _compute_kkt_residuals(H, u_nom, u_lo, u_hi, A_raw, b_x, u, lam, nu, slack_weights=slack_w)
            max_box_viol = max(max_box_viol, kkt["primal_box_viol"])
            max_barrier_viol = max(max_barrier_viol, kkt["primal_ineq_viol"])
            max_dual_viol = max(max_dual_viol, kkt["dual_viol"])
            max_stat = max(max_stat, kkt["stationarity"])

    search = cbf_search(compiled, seed+7231) if slack_w is None else None
    if search is not None:
        max_barrier_viol = max(max_barrier_viol, search["max_barrier"])
        max_box_viol = max(max_box_viol, search["max_box"])
    # Monotone K contraction check
    k_grid = sorted({4, 16, 32, spec.num_loops})
    k_mean_errs: Dict[str, float] = {}
    with torch.inference_mode():
        for K in k_grid:
            ek = []
            for x, u_nom, b_x in cases[:16]:
                inp = np.concatenate([x, u_nom]).astype(np.float32)
                u_t = net(torch.from_numpy(inp), K=K)
                u_star = _solve_qp_oracle(H, u_nom, u_lo, u_hi, A_raw, b_x, slack_weights=slack_w)
                ek.append(float(np.linalg.norm(u_t.double().numpy() - u_star)))
            k_mean_errs[f"K={K}"] = float(np.mean(ek))
    err_seq = [k_mean_errs[f"K={K}"] for K in k_grid]
    monotone_contraction = all(err_seq[i] >= err_seq[i + 1] - 1e-5 for i in range(len(err_seq) - 1)) and (
        err_seq[-1] < err_seq[0]
    )

    # Sound Symbolic IBP actuator-bound certificate over OOD input box
    x_box_lo = torch.tensor([-1.0] * nx + list(u_lo * 4.0), dtype=torch.float64)
    x_box_hi = torch.tensor([1.0] * nx + list(u_hi * 4.0), dtype=torch.float64)
    ibp_u_lo, ibp_u_hi, _, _ = ibp_admm_encode_and_box(net, x_box_lo, x_box_hi, symbolic_clamp=True)
    ibp_box_safe = bool(
        torch.all(ibp_u_lo >= torch.tensor(u_lo, dtype=torch.float64) - 1e-6)
        and torch.all(ibp_u_hi <= torch.tensor(u_hi, dtype=torch.float64) + 1e-6)
    )
    mc_sound = True
    with torch.inference_mode():
        for _ in range(150):
            r = torch.from_numpy(rng.uniform(0.0, 1.0, size=spec.input_dim))
            xs = x_box_lo + r * (x_box_hi - x_box_lo)
            u_eval = net(xs.float()).double()
            if not (torch.all(u_eval >= ibp_u_lo - 1e-5) and torch.all(u_eval <= ibp_u_hi + 1e-5)):
                mc_sound = False
                break

    mean_oracle_err = float(np.mean(oracle_errs))
    max_oracle_err = float(np.max(oracle_errs))
    passed = (
        mean_oracle_err < 1e-2
        and max_box_viol < 1e-5
        and max_barrier_viol < (1e-5 if search else 2e-2)
        and (search is None or (not search.get("infeasible") and search.get("mean_gap", mean_oracle_err) < 1e-2))
        and max_dual_viol == 0.0
        and monotone_contraction
        and ibp_box_safe
        and mc_sound
    )
    dt_ms = (time.perf_counter() - t0) * 1e3
    checks = {
        "n_samples": len(cases),
        "oracle_mean_l2_err": mean_oracle_err,
        "oracle_max_l2_err": max_oracle_err,
        "kkt_max_box_viol": max_box_viol,
        "kkt_max_barrier_viol": max_barrier_viol,
        "barrier_search": search,
        "ibp_scope": "real arithmetic, actuator box only",
        "barrier_formally_certified": False,
        "kkt_max_dual_viol": max_dual_viol,
        "kkt_max_stationarity": max_stat,
        "k_contraction_curve": k_mean_errs,
        "monotone_contraction": monotone_contraction,
        "symbolic_ibp_actuator_safe": ibp_box_safe,
        "ibp_monte_carlo_sound": mc_sound,
    }
    summary = (
        f"MultiCBF {'PASS' if passed else 'FAIL'}: oracle_mean={mean_oracle_err:.2e}, "
        f"sampled_max_barrier_viol={max_barrier_viol:.2e}, IBP_actuator_safe={ibp_box_safe} ({dt_ms:.1f} ms)."
    )
    return CertificationReport(
        name=compiled.name, kind=compiled.kind, passed=passed, elapsed_ms=dt_ms, checks=checks, summary=summary
    )


# ---------------------------------------------------------------------------
# 3. Certify `HybridGateSpec`
# ---------------------------------------------------------------------------
def _certify_hybrid(
    compiled: CompiledController,
    n_samples: int = 30,
    seed: int = 303,
) -> CertificationReport:
    t0 = time.perf_counter()
    spec = compiled.spec
    assert isinstance(spec, HybridGateSpec)
    net = compiled.module
    assert isinstance(net, HybridGateNet)
    rng = np.random.default_rng(seed)

    # 1. Exact PWA control-law accuracy in every discrete mode
    mode_max_errs: Dict[str, float] = {}
    with torch.inference_mode():
        for m_idx, mode in enumerate(spec.modes):
            K_m = np.asarray(mode.K, dtype=np.float64)
            b_m = np.asarray(mode.b, dtype=np.float64)
            # Construct state vectors that cleanly place automaton into mode m_idx
            h_target = torch.zeros(1, 1, spec.num_switches, dtype=torch.float32)
            if m_idx > 0:
                h_target[0, 0, m_idx - 1] = 1.0
            max_e = 0.0
            for _ in range(n_samples):
                x = rng.uniform(-0.8, 0.8, size=spec.state_dim)
                # Drive switch sensors safely above/below thresholds so h stays strictly in mode m_idx
                for s_i, sw in enumerate(spec.switches):
                    w = np.asarray(sw.sensor_weights, dtype=np.float64)
                    nz = np.where(np.abs(w) > 1e-8)[0]
                    if len(nz) > 0:
                        k_dim = int(nz[0])
                        target_phi = (sw.theta_on + 0.6) if (s_i == m_idx - 1) else (sw.theta_off - 0.6)
                        cur_phi = float(np.dot(w, x))
                        x[k_dim] += (target_phi - cur_phi) / w[k_dim]
                u_pred, h_out = net(torch.from_numpy(x.astype(np.float32)), h_target)
                assert net.active_mode(h_out) == m_idx
                u_true = K_m @ x + b_m
                if spec.u_min is not None and spec.u_max is not None:
                    u_true = np.clip(u_true, spec.u_min, spec.u_max)
                max_e = max(max_e, float(np.max(np.abs(u_pred.double().numpy() - u_true))))
            mode_max_errs[mode.name] = max_e

    near_checks = 0
    near_errors = 0
    near_max_error = 0.0
    # 2. Hysteresis deadband retention & zero-chattering verification for EVERY switch
    chatter_switches = 0
    hysteresis_passed = True
    with torch.inference_mode():
        for s_i, sw in enumerate(spec.switches):
            w = np.asarray(sw.sensor_weights, dtype=np.float64)
            nz = np.where(np.abs(w) > 1e-8)[0]
            k_dim = int(nz[0])
            mid = 0.5 * (sw.theta_on + sw.theta_off)
            half_band = 0.5 * (sw.theta_on - sw.theta_off)

            h = net.init_hidden(1, dtype=torch.float32)

            def _make_x(phi_val: float) -> torch.Tensor:
                xv = np.zeros(spec.state_dim, dtype=np.float64)
                # Keep all OTHER switches strictly OFF
                for j, other in enumerate(spec.switches):
                    if j != s_i:
                        ow = np.asarray(other.sensor_weights, dtype=np.float64)
                        onz = np.where(np.abs(ow) > 1e-8)[0]
                        if len(onz) > 0:
                            xv[int(onz[0])] = (other.theta_off - 0.8) / ow[int(onz[0])]
                cur = float(np.dot(w, xv))
                xv[k_dim] += (phi_val - cur) / w[k_dim]
                return torch.from_numpy(xv.astype(np.float32))

            for initial in (0, 1):
                threshold = sw.theta_off if initial else sw.theta_on
                for distance in (-.02, -.005, .005, .02):
                    state = net.init_hidden()
                    state[0,0,s_i] = initial
                    obs = _make_x(threshold+distance)
                    mode = spec.modes[s_i+1 if distance > 0 else 0]
                    expected = np.array(mode.K) @ obs.numpy() + mode.b
                    if spec.u_min is not None:
                        expected = np.clip(expected, spec.u_min, spec.u_max)
                    for _ in range(20):
                        output, state = net(obs, state)
                        error = float(np.max(np.abs(output.numpy() - expected)))
                        near_max_error = max(near_max_error, error)
                        near_checks += 1
                        near_errors += int((state[0,0,s_i].item() > .5) != (distance > 0) or error >= 1e-3)
            # Phase A: Below theta_on inside deadband while OFF -> MUST stay OFF (0 switches!)
            for step in range(25):
                phi = mid + 0.55 * half_band * np.sin(0.9 * step)
                _, h = net(_make_x(phi), h)
                if float(h[0, 0, s_i].item()) >= 0.5:
                    chatter_switches += 1
                    hysteresis_passed = False

            # Phase B: Cross above theta_on -> MUST latch ON!
            _, h = net(_make_x(sw.theta_on + 0.5 * half_band), h)
            if float(h[0, 0, s_i].item()) < 0.99:
                hysteresis_passed = False

            # Phase C: Oscillate noisily inside deadband while ON -> MUST stay ON (0 chattering!)
            for step in range(25):
                phi = mid + 0.55 * half_band * np.cos(1.1 * step)
                _, h = net(_make_x(phi), h)
                if float(h[0, 0, s_i].item()) < 0.99:
                    chatter_switches += 1
                    hysteresis_passed = False

            # Phase D: Drop below theta_off -> MUST cleanly exit to OFF!
            _, h = net(_make_x(sw.theta_off - 0.5 * half_band), h)
            if float(h[0, 0, s_i].item()) > 0.01:
                hysteresis_passed = False

    # 3. Sound Float64 IBP through GRU + ReLU Multiplexer over continuous perturbation box
    x_lo = torch.full((spec.state_dim,), -0.4, dtype=torch.float64)
    x_hi = torch.full((spec.state_dim,), 0.4, dtype=torch.float64)
    h_lo = torch.zeros(spec.num_switches, dtype=torch.float64)
    h_hi = torch.ones(spec.num_switches, dtype=torch.float64)

    hn_lo, hn_hi = ibp_gru_cell(net.gru, x_lo, x_hi, h_lo, h_hi)
    xh_lo = torch.cat([x_lo, hn_lo])
    xh_hi = torch.cat([x_hi, hn_hi])
    b_lo, b_hi = ibp_linear(x_lo, x_hi, net.base_lin.weight, net.base_lin.bias)
    m1_lo, m1_hi = ibp_linear(xh_lo, xh_hi, net.mux_W1.weight, net.mux_W1.bias)
    m2_lo, m2_hi = ibp_linear(torch.relu(m1_lo), torch.relu(m1_hi), net.mux_W2.weight)
    u_lo_ibp = b_lo + m2_lo
    u_hi_ibp = b_hi + m2_hi
    if net.has_clamp and net.u_min_buf is not None and net.u_max_buf is not None:
        c_lo = net.u_min_buf.to(torch.float64)
        c_hi = net.u_max_buf.to(torch.float64)
        u_lo_ibp = torch.clamp(u_lo_ibp, min=c_lo, max=c_hi)
        u_hi_ibp = torch.clamp(u_hi_ibp, min=c_lo, max=c_hi)

    mc_sound = True
    with torch.inference_mode():
        for _ in range(150):
            xs = x_lo + torch.from_numpy(rng.uniform(0.0, 1.0, size=spec.state_dim)) * (x_hi - x_lo)
            hs = h_lo + torch.from_numpy(rng.uniform(0.0, 1.0, size=spec.num_switches)) * (h_hi - h_lo)
            u_eval, _ = net(xs.float(), hs.float())
            ud = u_eval.double()
            if not (torch.all(ud >= u_lo_ibp - 1e-5) and torch.all(ud <= u_hi_ibp + 1e-5)):
                mc_sound = False
                break

    hysteresis_passed &= near_errors == 0
    worst_pwa_err = max(near_max_error, *mode_max_errs.values())
    passed = (worst_pwa_err < 1e-3) and hysteresis_passed and (chatter_switches == 0) and mc_sound
    dt_ms = (time.perf_counter() - t0) * 1e3
    checks = {
        "near_threshold_samples": near_checks,
        "near_threshold_errors": near_errors,
        "near_threshold_max_abs_error": near_max_error,
        "tested_guard_band": 0.005,
        "mode_max_abs_errs": mode_max_errs,
        "worst_pwa_abs_err": worst_pwa_err,
        "hysteresis_passed": hysteresis_passed,
        "deadband_chatter_switches": chatter_switches,
        "ibp_output_lo": [round(float(v), 4) for v in u_lo_ibp.tolist()],
        "ibp_output_hi": [round(float(v), 4) for v in u_hi_ibp.tolist()],
        "ibp_monte_carlo_sound": mc_sound,
    }
    summary = (
        f"HybridGate {'PASS' if passed else 'FAIL'}: worst_pwa_err={worst_pwa_err:.2e}, "
        f"chatter={chatter_switches}, IBP_sound={mc_sound} ({dt_ms:.1f} ms)."
    )
    return CertificationReport(
        name=compiled.name, kind=compiled.kind, passed=passed, elapsed_ms=dt_ms, checks=checks, summary=summary
    )


# ---------------------------------------------------------------------------
# 4. Certify `NullSpacePatchSpec` (Algebraic Cone + Exact 0.000000 Drift + IBP)
# ---------------------------------------------------------------------------
def _prove_gru_dependency_isolation(
    base: NullSpacePatchedGRU,
    patched: NullSpacePatchedGRU,
    base_hidden: List[int],
    patch_hidden: List[int],
) -> Tuple[bool, List[List[str]], int]:
    """Prove bit-exact base weights and empty backward dependency cone from patch -> base."""
    H_b, H_p = base.hidden_dim, patched.hidden_dim
    b_Wih, b_Whh = base.gru.weight_ih_l0.detach(), base.gru.weight_hh_l0.detach()
    b_bih, b_bhh = base.gru.bias_ih_l0.detach(), base.gru.bias_hh_l0.detach()
    p_Wih, p_Whh = patched.gru.weight_ih_l0.detach(), patched.gru.weight_hh_l0.detach()
    p_bih, p_bhh = patched.gru.bias_ih_l0.detach(), patched.gru.bias_hh_l0.detach()

    base_weight_diffs = 0
    for j in base_hidden:
        for g in range(3):
            base_weight_diffs += int((b_Wih[g * H_b + j] != p_Wih[g * H_p + j]).sum().item())
            base_weight_diffs += int((b_Whh[g * H_b + j, :H_b] != p_Whh[g * H_p + j, :H_b]).sum().item())
            if H_p > H_b:
                base_weight_diffs += int((p_Whh[g * H_p + j, H_b:] != 0.0).sum().item())
            base_weight_diffs += int((b_bih[g * H_b + j] != p_bih[g * H_p + j]).item())
            base_weight_diffs += int((b_bhh[g * H_b + j] != p_bhh[g * H_p + j]).item())

    # Reverse dependency graph over GRU hidden nodes
    Whh_any = (p_Whh[0:H_p].abs() + p_Whh[H_p : 2 * H_p].abs() + p_Whh[2 * H_p : 3 * H_p].abs()) > 0.0
    rev_adj: Dict[int, List[int]] = {}
    nz_r, nz_c = torch.nonzero(Whh_any, as_tuple=True)
    for dst, src in zip(nz_r.tolist(), nz_c.tolist()):
        rev_adj.setdefault(dst, []).append(src)

    patch_set: Set[int] = set(patch_hidden)
    leaked_paths: List[List[str]] = []
    for tgt in base_hidden:
        q: deque[Tuple[int, List[int]]] = deque([(tgt, [tgt])])
        seen: Set[int] = {tgt}
        while q:
            cur, path = q.popleft()
            if cur in patch_set:
                leaked_paths.append([f"h[{n}]" for n in reversed(path)])
                break
            for par in rev_adj.get(cur, ()):
                if par not in seen:
                    seen.add(par)
                    q.append((par, path + [par]))

    return (base_weight_diffs == 0 and len(leaked_paths) == 0), leaked_paths, base_weight_diffs


def _certify_nullspace(
    compiled: CompiledController,
    n_samples: int = 80,
    seed: int = 404,
) -> CertificationReport:
    t0 = time.perf_counter()
    spec = compiled.spec
    assert isinstance(spec, NullSpacePatchSpec)
    patched = compiled.module
    base = compiled.metadata["base_module"]
    if getattr(patched, "is_int8", False):
        base = quantize_module_int8_w8b16(base, *extract_module_csr(base)[:2])
    base_hidden: List[int] = compiled.metadata["base_hidden_indices"]
    patch_hidden: List[int] = compiled.metadata["patch_hidden_indices"]

    rng = np.random.default_rng(seed)
    lo = np.asarray(spec.inactive_box_lo, dtype=np.float32)
    hi = np.asarray(spec.inactive_box_hi, dtype=np.float32)

    # Generate corner + interior points inside the inactive operating box
    inactive_pts = [lo.copy(), hi.copy(), 0.5 * (lo + hi)]
    for _ in range(n_samples):
        inactive_pts.append(rng.uniform(lo, hi).astype(np.float32))
    X_inact = np.stack(inactive_pts, axis=0)

    max_inactive_drift = 0.0
    max_inactive_drift_same_shape = 0.0
    ibp_patch_max_inactive = 0.0
    leaked_paths: List[List[str]] = []
    base_weight_diffs = 0
    rule_active_checks: Dict[str, Dict[str, Any]] = {}
    in_place = bool(compiled.metadata.get("in_place", False))

    if isinstance(patched, NullSpacePatchedGRU) and isinstance(base, NullSpacePatchedGRU):
        cone_ok, leaked_paths, base_weight_diffs = _prove_gru_dependency_isolation(
            base, patched, base_hidden, patch_hidden
        )
        # Build zero-padded same-width base copy when expanded to isolate math drift from BLAS SIMD reduction order
        if in_place:
            base_same_shape = base
        else:
            base_same_shape = NullSpacePatchedGRU(
                patched.in_dim, patched.hidden_dim, patched.head_dim, patched.out_dim, patched.use_tanh_output
            ).eval()
            H_o, H_n = base.hidden_dim, patched.hidden_dim
            hd_o = base.head_dim
            with torch.no_grad():
                for p in base_same_shape.parameters():
                    p.zero_()
                for g in range(3):
                    base_same_shape.gru.weight_ih_l0[g * H_n : g * H_n + H_o, :] = base.gru.weight_ih_l0[
                        g * H_o : (g + 1) * H_o, :
                    ]
                    base_same_shape.gru.weight_hh_l0[g * H_n : g * H_n + H_o, :H_o] = base.gru.weight_hh_l0[
                        g * H_o : (g + 1) * H_o, :
                    ]
                    base_same_shape.gru.bias_ih_l0[g * H_n : g * H_n + H_o] = base.gru.bias_ih_l0[
                        g * H_o : (g + 1) * H_o
                    ]
                    base_same_shape.gru.bias_hh_l0[g * H_n : g * H_n + H_o] = base.gru.bias_hh_l0[
                        g * H_o : (g + 1) * H_o
                    ]
                base_same_shape.head[0].weight[:hd_o, :H_o] = base.head[0].weight
                base_same_shape.head[0].bias[:hd_o] = base.head[0].bias
                base_same_shape.head[2].weight[:, :hd_o] = base.head[2].weight
                base_same_shape.head[2].bias[:] = base.head[2].bias

        # 1. Exact 0.000000 drift across multi-step rollout over inactive box in float32!
        with torch.inference_mode():
            hb = base.init_hidden(1, dtype=torch.float32)
            hb_ss = base_same_shape.init_hidden(1, dtype=torch.float32)
            hp = patched.init_hidden(1, dtype=torch.float32)
            for i in range(X_inact.shape[0]):
                xt = torch.from_numpy(X_inact[i])
                yb, hb = base(xt, hb)
                yb_ss, hb_ss = base_same_shape(xt, hb_ss)
                yp, hp = patched(xt, hp)
                drift = float((yp - yb).abs().max().item())
                drift_ss = float((yp - yb_ss).abs().max().item())
                if drift > max_inactive_drift:
                    max_inactive_drift = drift
                if drift_ss > max_inactive_drift_same_shape:
                    max_inactive_drift_same_shape = drift_ss

        # 2. Sound float64 IBP over ENTIRE continuous inactive box proving patch hidden silence
        x_lo_t = torch.from_numpy(lo.astype(np.float64))
        x_hi_t = torch.from_numpy(hi.astype(np.float64))
        h0 = torch.zeros(patched.hidden_dim, dtype=torch.float64)
        hn_lo, hn_hi = ibp_gru_cell(patched.gru, x_lo_t, x_hi_t, h0, h0)
        for u in patch_hidden:
            ibp_patch_max_inactive = max(
                ibp_patch_max_inactive, abs(float(hn_lo[u].item())), abs(float(hn_hi[u].item()))
            )

        # 3. Active-region reflex & stateful latch verification for EVERY rule
        mid_x = 0.5 * (lo + hi)
        with torch.inference_mode():
            for rule in spec.rules:
                x_act = mid_x.copy()
                a = np.asarray(rule.trigger_weights, dtype=np.float32)
                cur = float(np.dot(a, x_act) + rule.trigger_bias)
                x_act = x_act + ((0.8 - cur) / max(float(np.dot(a, a)), 1e-9)) * a

                hb = base.init_hidden(1, dtype=torch.float32)
                hp = patched.init_hidden(1, dtype=torch.float32)
                yb, hb = base(torch.from_numpy(x_act), hb)
                yp, hp = patched(torch.from_numpy(x_act), hp)
                delta_actual = (yp - yb).numpy()
                delta_expected = np.asarray(rule.output_delta, dtype=np.float32)
                if spec.use_tanh_output:
                    # Check directional alignment in tanh-squashed space
                    aligned = float(np.dot(delta_actual, delta_expected)) > 0.0
                    err_act = 0.0 if aligned else 1.0
                else:
                    err_act = float(np.max(np.abs(delta_actual - delta_expected)))

                latch_held = True
                if rule.stateful_latch:
                    # Next tick returns to nominal inactive state -> latch MUST hold output_delta!
                    yb2, hb = base(torch.from_numpy(mid_x), hb)
                    yp2, hp = patched(torch.from_numpy(mid_x), hp)
                    d2 = (yp2 - yb2).numpy()
                    if not spec.use_tanh_output:
                        latch_held = float(np.max(np.abs(d2 - delta_expected))) < 1e-2
                    else:
                        latch_held = float(np.dot(d2, delta_expected)) > 0.0

                rule_active_checks[rule.name] = {
                    "active_delta_err": err_act,
                    "stateful_latch": rule.stateful_latch,
                    "latch_held": latch_held,
                }

    elif isinstance(patched, NullSpacePatchedMLP) and isinstance(base, NullSpacePatchedMLP):
        base_weight_diffs = int((base.fc2.bias != patched.fc2.bias).sum().item())
        for j in base_hidden:
            base_weight_diffs += int((base.fc1.weight[j] != patched.fc1.weight[j]).sum().item())
            base_weight_diffs += int((base.fc1.bias[j] != patched.fc1.bias[j]).item())
            base_weight_diffs += int((base.fc2.weight[:, j] != patched.fc2.weight[:, j]).sum().item())
        cone_ok = base_weight_diffs == 0

        if in_place:
            base_same_shape = base
        else:
            base_same_shape = NullSpacePatchedMLP(patched.in_dim, patched.hidden_dim, patched.out_dim).eval()
            H_o = base.hidden_dim
            with torch.no_grad():
                for p in base_same_shape.parameters():
                    p.zero_()
                base_same_shape.fc1.weight[:H_o] = base.fc1.weight
                base_same_shape.fc1.bias[:H_o] = base.fc1.bias
                base_same_shape.fc2.weight[:, :H_o] = base.fc2.weight
                base_same_shape.fc2.bias[:] = base.fc2.bias

        # 1. Exact 0.000000 drift across inactive box in float32!
        with torch.inference_mode():
            xt = torch.from_numpy(X_inact)
            yb = base(xt)
            yb_ss = base_same_shape(xt)
            yp = patched(xt)
            max_inactive_drift = float((yp - yb).abs().max().item())
            max_inactive_drift_same_shape = float((yp - yb_ss).abs().max().item())

        # 2. Sound float64 IBP over ENTIRE continuous inactive box proving patch ReLUs == [0.0, 0.0]!
        x_lo_t = torch.from_numpy(lo.astype(np.float64))
        x_hi_t = torch.from_numpy(hi.astype(np.float64))
        h_lo, h_hi = ibp_linear(x_lo_t, x_hi_t, patched.fc1.weight, patched.fc1.bias)
        h_lo, h_hi = torch.relu(h_lo), torch.relu(h_hi)
        for u in patch_hidden:
            ibp_patch_max_inactive = max(
                ibp_patch_max_inactive, abs(float(h_lo[u].item())), abs(float(h_hi[u].item()))
            )

        # 3. Active-region reflex verification for EVERY rule
        mid_x = 0.5 * (lo + hi)
        with torch.inference_mode():
            for rule in spec.rules:
                x_act = mid_x.copy()
                a = np.asarray(rule.trigger_weights, dtype=np.float32)
                cur = float(np.dot(a, x_act) + rule.trigger_bias)
                x_act = x_act + ((0.8 - cur) / max(float(np.dot(a, a)), 1e-9)) * a
                yb = base(torch.from_numpy(x_act))
                yp = patched(torch.from_numpy(x_act))
                err_act = float(np.max(np.abs((yp - yb).numpy() - np.asarray(rule.output_delta, dtype=np.float32))))
                rule_active_checks[rule.name] = {
                    "active_delta_err": err_act,
                    "stateful_latch": False,
                    "latch_held": True,
                }
    else:
        raise TypeError("Mismatched base/patched module types for null-space certification")

    all_active_ok = all(
        (c["active_delta_err"] < 1e-2) and c["latch_held"] for c in rule_active_checks.values()
    )
    ortho_res = float(compiled.metadata.get("orthogonal_cross_residual", 0.0))
    # Bit-exact 0.000000 mathematical drift (exact same-shape) AND < 1e-6 vs unexpanded BLAS kernel
    zero_drift_ok = (max_inactive_drift_same_shape == 0.0) and (
        (max_inactive_drift == 0.0) if in_place else (max_inactive_drift < 1e-6)
    )
    passed = (
        cone_ok
        and (ortho_res == 0.0)
        and zero_drift_ok
        and (ibp_patch_max_inactive < 1e-12)
        and all_active_ok
    )
    dt_ms = (time.perf_counter() - t0) * 1e3
    checks = {
        "dependency_cone_isolated": cone_ok,
        "base_weight_diffs": base_weight_diffs,
        "leaked_paths": leaked_paths,
        "orthogonal_cross_residual": ortho_res,
        "max_inactive_drift": max_inactive_drift_same_shape,
        "max_inactive_drift_unexpanded_blas": max_inactive_drift,
        "exact_zero_inactive_drift": bool(max_inactive_drift_same_shape == 0.0),
        "ibp_patch_max_inactive_activation": ibp_patch_max_inactive,
        "rule_active_checks": rule_active_checks,
        "in_place": in_place,
        "hidden_parity_preserved": bool(compiled.metadata.get("hidden_parity_preserved", True)),
    }
    summary = (
        f"NullSpacePatch({spec.target_arch}) {'PASS' if passed else 'FAIL'}: "
        f"inactive_drift={max_inactive_drift_same_shape:.6f} (blas={max_inactive_drift:.2e}), "
        f"ibp_silence={ibp_patch_max_inactive:.2e}, cone_isolated={cone_ok}, rules_ok={all_active_ok} ({dt_ms:.1f} ms)."
    )
    return CertificationReport(
        name=compiled.name, kind=compiled.kind, passed=passed, elapsed_ms=dt_ms, checks=checks, summary=summary
    )


# ---------------------------------------------------------------------------
# Unified Dispatcher
# ---------------------------------------------------------------------------
def _certify(
    compiled: CompiledController,
    n_samples: int = 40,
    seed: int = 101,
) -> CertificationReport:
    """Run the automatic post-compilation verification pass for any `CompiledController`."""
    if compiled.kind == "elliptic_qp":
        return _certify_qp(compiled, n_samples=n_samples, seed=seed)
    if compiled.kind == "multi_cbf":
        return _certify_cbf(compiled, n_samples=n_samples, seed=seed)
    if compiled.kind == "hybrid_gate":
        return _certify_hybrid(compiled, n_samples=n_samples, seed=seed)
    if compiled.kind == "nullspace_patch":
        return _certify_nullspace(compiled, n_samples=max(n_samples, 60), seed=seed)
    raise ValueError(f"Unknown compiled controller kind: '{compiled.kind}'")


def certify_controller(compiled, n_samples=40, seed=101, precision=None):
    if precision not in (None, "fp32", "int8"):
        raise ValueError("precision must be fp32 or int8")
    if precision == "int8" and not getattr(compiled.module, "is_int8", False):
        module = quantize_module_int8_w8b16(compiled.module, compiled.csr_weights, compiled.csr_biases)
        compiled = replace(compiled, module=module)
    quantized = getattr(compiled.module, "is_int8", False)
    report = _certify(compiled, n_samples=max(40, n_samples) if quantized else n_samples, seed=seed)
    checks = report.checks
    search = checks.get("barrier_search")
    if search:
        count, total = search["violations"], search["search_points"]
        gap = search.get("mean_gap", checks["oracle_mean_l2_err"])
        metric = "mean L2 vs active-set oracle" if "mean_gap" in search else "mean L2 vs SLSQP"
    elif compiled.kind == "hybrid_gate":
        count, total = checks["near_threshold_errors"], checks["near_threshold_samples"]
        gap, metric = checks["worst_pwa_abs_err"], "maximum mode-law absolute error"
    elif compiled.kind == "nullspace_patch":
        rules = list(checks["rule_active_checks"].values())
        count = sum(not rule["latch_held"] or rule["active_delta_err"] >= .01 for rule in rules)
        total = len(rules)
        gap, metric = max(rule["active_delta_err"] for rule in rules), "maximum active-rule delta error"
        checks["base_precision"] = "int8" if quantized else "fp32"
    else:
        total = checks["n_samples"]
        count = checks.get("constraint_failures", int(checks.get("kkt_max_barrier_viol", 0) > 1e-5))
        gap, metric = checks["oracle_mean_l2_err"], "mean L2 vs SLSQP"
    checks.update(precision="int8" if quantized else "fp32", violation_count=int(count),
                  violation_samples=total, violation_rate_pct=100*count/total,
                  optimality_gap=gap, gap_metric=metric)
    report.passed = bool(report.passed and (not quantized or (count == 0 and gap < .01)))
    report.summary = report.summary.replace("PASS", "FAIL") if not report.passed else report.summary
    return report
