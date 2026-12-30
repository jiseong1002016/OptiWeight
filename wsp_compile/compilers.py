"""Analytical weight-space compilers (`compile_qp`, `compile_cbf`, `compile_hybrid`, `compile_nullspace`).

Compiles declarative optimal-control specifications directly into minimal-NNZ,
exact-equivalent standard PyTorch neural networks (`nn.Linear`, `nn.GRU`, `ReLU`,
`tanh`, `sigmoid`) with ZERO gradient descent, alongside CSR sparse tables and
exact FP32 / INT8 W8-B16 ROM footprint accounting.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .sparse import (
    CompileStats,
    SparseBiasVector,
    SparseCsrMatrix,
    extract_module_csr,
    tensor_to_csr,
)
from .spec import (
    EllipticQPSpec,
    HybridGateSpec,
    MultiCBFSpec,
    NullSpacePatchSpec,
    SpecType,
)

# Threshold below which trigonometric/matrix-inverse numerical dust is snapped to exact 0.0
_ZERO_SNAP_TOL = 1e-12


def _clean_zero(arr: np.ndarray, tol: float = _ZERO_SNAP_TOL) -> np.ndarray:
    out = np.array(arr, dtype=np.float64, copy=True)
    out[np.abs(out) < tol] = 0.0
    return out


# ---------------------------------------------------------------------------
# Common Compiled Controller Container
# ---------------------------------------------------------------------------
@dataclass
class CompiledController:
    """Output bundle of any analytical WSP compiler."""

    kind: str
    name: str
    spec: SpecType
    module: nn.Module
    csr_weights: Dict[str, SparseCsrMatrix]
    csr_biases: Dict[str, SparseBiasVector]
    stats: CompileStats
    metadata: Dict[str, Any] = field(default_factory=dict)

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "stats": self.stats.to_dict(),
            "metadata": {
                k: v
                for k, v in self.metadata.items()
                if not isinstance(v, (nn.Module, torch.Tensor, np.ndarray))
            },
        }


# ---------------------------------------------------------------------------
# 1 & 2. Looped ADMM ReLU Network (`compile_qp` & `compile_cbf`)
# ---------------------------------------------------------------------------
class ResidualReLUBlock(nn.Module):
    """Minimal residual 2-layer ReLU block: s <- s + w2(ReLU(w1(s)))."""

    def __init__(self, state_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(state_dim, hidden_dim, bias=True)
        self.w2 = nn.Linear(hidden_dim, state_dim, bias=False)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return s + self.w2(torch.relu(self.w1(s)))


class LoopedADMMBlock(nn.Module):
    """Weight-tied pure Linear+ReLU block executing one exact over-relaxed ADMM QP iteration.

    State layout s in R^state_dim:
      [u_cmd (d), lo (d), hi (d), h_rhs (m), z (d+m), y (d+m), aux (aux_dim)]
    Every iteration uses ONLY 2d + m ReLU neurons to compute BOTH:
      y_next = [ReLU(w_box - hi) - ReLU(lo - w_box),  gamma * ReLU(w_ineq - h_rhs)]
      z_next = w - y_next  (guaranteeing exact anytime box safety z_next[:d] in [lo, hi]!)
    """

    def __init__(self, state_dim: int, control_dim: int, num_ineq: int, aux_dim: int = 0) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.control_dim = control_dim
        self.num_ineq = num_ineq
        self.n_c = control_dim + num_ineq
        self.proj_dim = 2 * control_dim + num_ineq
        self.aux_dim = aux_dim
        self.z_offset = 3 * control_dim + num_ineq
        self.y_offset = self.z_offset + self.n_c

        self.lin_u = nn.Linear(state_dim, control_dim, bias=False)
        self.lin_w_u = nn.Linear(control_dim, self.n_c, bias=False)
        self.lin_w_s = nn.Linear(state_dim, self.n_c, bias=False)
        self.lin_proj_w = nn.Linear(self.n_c, self.proj_dim, bias=False)
        self.lin_proj_s = nn.Linear(state_dim, self.proj_dim, bias=False)
        self.lin_y = nn.Linear(self.proj_dim, self.n_c, bias=False)

    def forward(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u = self.lin_u(s)
        w = self.lin_w_u(u) + self.lin_w_s(s)
        p = torch.relu(self.lin_proj_w(w) + self.lin_proj_s(s))
        y_next = self.lin_y(p)
        z_next = w - y_next
        prefix = s[..., : self.z_offset]
        if self.aux_dim > 0:
            suffix = s[..., self.y_offset + self.n_c :]
            s_next = torch.cat([prefix, z_next, y_next, suffix], dim=-1)
        else:
            s_next = torch.cat([prefix, z_next, y_next], dim=-1)
        return s_next, u


class LoopedADMMNet(nn.Module):
    """Exact-equivalent standard PyTorch Looped ReLU Network for convex QP & Multi-CBF-QP."""

    def __init__(
        self,
        in_dim: int,
        control_dim: int,
        num_ineq: int,
        enc_hidden_dims: Sequence[int] = (),
        aux_dim: int = 0,
        default_loops: int = 48,
        default_elastic: bool = False,
        default_eps_halt: float = 1e-4,
        admm_rho: float = 1.5,
        row_norms: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.control_dim = control_dim
        self.num_ineq = num_ineq
        self.n_c = control_dim + num_ineq
        self.aux_dim = aux_dim
        self.state_dim = 5 * control_dim + 3 * num_ineq + aux_dim
        self.default_loops = default_loops
        self.default_elastic = default_elastic
        self.default_eps_halt = default_eps_halt
        self.admm_rho = float(admm_rho)
        self.row_norms = [float(v) for v in (row_norms if row_norms is not None else [1.0] * num_ineq)]

        self.enc_lin = nn.Linear(in_dim, self.state_dim, bias=True)
        self.enc_blocks = nn.ModuleList(
            [ResidualReLUBlock(self.state_dim, h) for h in enc_hidden_dims]
        )
        self.block = LoopedADMMBlock(self.state_dim, control_dim, num_ineq, aux_dim=aux_dim)
        self.readout = nn.Linear(self.state_dim, control_dim, bias=False)
        self.x_limits = None
        self.y_limits = None

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        s = self.enc_lin(obs)
        for blk in self.enc_blocks:
            s = blk(s)
        return s

    def forward(
        self,
        obs: torch.Tensor,
        K: Optional[int] = None,
        elastic: Optional[bool] = None,
        eps_halt: Optional[float] = None,
        return_info: bool = False,
    ) -> Any:
        squeeze = False
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
            squeeze = True

        n_loops = self.default_loops if K is None else int(K)
        use_elastic = self.default_elastic if elastic is None else bool(elastic)
        halt_tol = self.default_eps_halt if eps_halt is None else float(eps_halt)

        s = self.encode(obs)
        z_off = self.block.z_offset
        y_off = self.block.y_offset
        n_c = self.n_c

        loops_used = 0
        u_last = s[..., z_off : z_off + self.control_dim]
        for k in range(n_loops):
            s_next, u_last = self.block(s)
            loops_used = k + 1
            if use_elastic and loops_used >= 2:
                diff = (s_next[..., z_off : y_off + n_c] - s[..., z_off : y_off + n_c]).abs().max().item()
                s = s_next
                if diff < halt_tol:
                    break
            else:
                s = s_next

        if self.x_limits is not None:
            rhs = s[..., 6:z_off]
            xb = self.x_limits(torch.cat((rhs, s[..., 3:4]), -1))
            x = s[..., z_off:z_off+1]
            for i, upper in enumerate(self.upper_x):
                bound = xb[..., i:i+1]
                x = torch.minimum(x, bound) if upper else torch.maximum(x, bound)
            x = torch.maximum(s[..., 2:3], torch.minimum(x, s[..., 4:5]))
            yb = self.y_limits(torch.cat((rhs, x), -1))
            y = torch.minimum(s[..., z_off+1:z_off+2], yb.amin(-1, keepdim=True))
            y = torch.maximum(s[..., 3:4], torch.minimum(y, s[..., 5:6]))
            s = torch.cat((s[..., :z_off], x, y, s[..., z_off+2:]), -1)
        u_out = self.readout(s)
        if not return_info:
            return u_out.squeeze(0) if squeeze else u_out

        d = self.control_dim
        m = self.num_ineq
        z_final = s[..., z_off : z_off + n_c]
        y_final = s[..., y_off : y_off + n_c]
        row_norms_t = torch.tensor(self.row_norms, dtype=s.dtype, device=s.device)
        lam_ineq = (self.admm_rho * y_final[..., d:]) / row_norms_t
        nu_box = self.admm_rho * y_final[..., :d]

        info = {
            "loops_used": loops_used,
            "u_cmd": s[..., 0:d].detach(),
            "lo": s[..., d : 2 * d].detach(),
            "hi": s[..., 2 * d : 3 * d].detach(),
            "h_rhs_norm": s[..., 3 * d : 3 * d + m].detach(),
            "z": z_final.detach(),
            "y": y_final.detach(),
            "u_primal": u_last.detach(),
            "lam_ineq": lam_ineq.detach(),
            "nu_box": nu_box.detach(),
        }
        if squeeze:
            u_out = u_out.squeeze(0)
            info = {k: (v.squeeze(0) if isinstance(v, torch.Tensor) else v) for k, v in info.items()}
        return u_out, info


def _populate_admm_block(
    net: LoopedADMMNet,
    Q: np.ndarray,
    G_norm: np.ndarray,
    rho: float,
    alpha: float,
    ineq_gammas: np.ndarray,
) -> Dict[str, Any]:
    """Analytically compile exact ADMM QP weights into `net.block` and `net.readout`."""
    d = net.control_dim
    m = net.num_ineq
    n_c = d + m
    A_all = np.vstack([np.eye(d, dtype=np.float64), G_norm])  # (n_c, d)
    P_mat = Q + rho * (A_all.T @ A_all)
    P_inv = np.linalg.inv(P_mat)

    M_cmd = _clean_zero(P_inv @ Q)
    M_zy = _clean_zero(rho * (P_inv @ A_all.T))
    A_alpha = _clean_zero(alpha * A_all)

    z_off = net.block.z_offset
    y_off = net.block.y_offset

    with torch.no_grad():
        blk = net.block
        # 1. lin_u: u = (P_inv Q) u_cmd + (rho P_inv A^T) z - (rho P_inv A^T) y
        blk.lin_u.weight[:, 0:d] = torch.from_numpy(M_cmd).float()
        blk.lin_u.weight[:, z_off : z_off + n_c] = torch.from_numpy(M_zy).float()
        blk.lin_u.weight[:, y_off : y_off + n_c] = torch.from_numpy(-M_zy).float()

        # 2. lin_w_u & lin_w_s: w = alpha * A_all * u + (1 - alpha) * z + y
        blk.lin_w_u.weight.copy_(torch.from_numpy(A_alpha).float())
        one_minus_a = 0.0 if abs(1.0 - alpha) < _ZERO_SNAP_TOL else (1.0 - alpha)
        for i in range(n_c):
            if one_minus_a != 0.0:
                blk.lin_w_s.weight[i, z_off + i] = float(one_minus_a)
            blk.lin_w_s.weight[i, y_off + i] = 1.0

        # 3. lin_proj_w & lin_proj_s:
        #    p[0:d]      = ReLU(w[0:d] - hi)
        #    p[d:2d]     = ReLU(lo - w[0:d])
        #    p[2d:2d+m]  = ReLU(w[d:d+m] - h_rhs)
        for i in range(d):
            blk.lin_proj_w.weight[i, i] = 1.0
            blk.lin_proj_s.weight[i, 2 * d + i] = -1.0  # -hi[i]
            blk.lin_proj_w.weight[d + i, i] = -1.0
            blk.lin_proj_s.weight[d + i, d + i] = 1.0   # +lo[i]
        for j in range(m):
            blk.lin_proj_w.weight[2 * d + j, d + j] = 1.0
            blk.lin_proj_s.weight[2 * d + j, 3 * d + j] = -1.0  # -h_rhs[j]

        # 4. lin_y: y_next[:d] = p[:d] - p[d:2d],  y_next[d:] = gamma * p[2d:]
        for i in range(d):
            blk.lin_y.weight[i, i] = 1.0
            blk.lin_y.weight[i, d + i] = -1.0
        for j in range(m):
            blk.lin_y.weight[d + j, 2 * d + j] = float(ineq_gammas[j])

        # 5. readout: u_out = z[:d] (anytime hard box feasible!)
        for i in range(d):
            net.readout.weight[i, z_off + i] = 1.0

    # Spectral contraction estimate of the ADMM fixed-point operator
    eigs_Q = np.linalg.eigvalsh(0.5 * (Q + Q.T))
    cond_P = float(np.linalg.cond(P_mat))
    return {
        "admm_rho": float(rho),
        "admm_alpha": float(alpha),
        "cond_P": round(cond_P, 4),
        "q_eig_min": float(eigs_Q.min()),
        "q_eig_max": float(eigs_Q.max()),
        "state_dim": net.state_dim,
        "num_ineq": m,
        "z_offset": z_off,
        "y_offset": y_off,
    }


def _auto_select_admm_rho(Q: np.ndarray) -> float:
    eigs = np.linalg.eigvalsh(0.5 * (Q + Q.T))
    return float(1.5 * math.sqrt(max(float(eigs.min()), 1e-6) * float(eigs.max())))


def _deployment_bias(net, spec, meta):
    d = net.control_dim
    bias = net.enc_lin.bias.detach().numpy().copy()
    enc = net.enc_lin.weight.detach()
    diff = np.abs(tensor_to_csr("enc_lin.weight", enc).to_dense_int8_dequant() - enc.numpy())
    if isinstance(spec, MultiCBFSpec):
        radius = np.maximum(np.abs(spec.u_min), np.abs(spec.u_max))
        margin = diff[3*d:3*d+net.num_ineq].sum(1)
        margin += np.abs(bias[3*d:3*d+net.num_ineq])*2**-11
        if net.x_limits is not None:
            for name, layer in (("x_limits.weight", net.x_limits), ("y_limits.weight", net.y_limits)):
                w = layer.weight.detach()
                error = np.abs(tensor_to_csr(name, w).to_dense_int8_dequant() - w.numpy())
                h_bound = np.abs(bias[3*d:3*d+net.num_ineq]) + enc[3*d:3*d+net.num_ineq].abs().sum(1).numpy()
                margin += error @ np.r_[h_bound, radius.max()]
        margin += 2**-13
    else:
        backoff = net.enc_blocks[0].w1.bias.detach().numpy()
        loss = np.abs(backoff.astype(np.float16).astype(np.float32)-backoff)
        cap_error = diff[2*d, d]*240 + loss @ [spec.k_rho_guard, spec.k_rho_back]
        bias[2*d] -= cap_error + 2**-13
        meta["cap_margin"] = float(-bias[2*d])
        w = net.block.lin_w_u.weight.detach()
        delta = tensor_to_csr("block.lin_w_u.weight", w).to_dense_int8_dequant() - w.numpy()
        radius = np.r_[spec.f_max, np.full(d-1, spec.tangential_limit)]
        row_error = np.abs(delta[d:]) @ radius / spec.admm_alpha
        margin = np.exp2(np.ceil(np.log2(row_error + 2**-10)))
        meta["quant_row_error"] = row_error.tolist()
    if spec.quant_margin is not None:
        if spec.quant_margin < 0:
            raise ValueError("quant_margin must be nonnegative")
        margin[:] = spec.quant_margin
    bias[3*d:3*d+net.num_ineq] -= margin
    meta["quant_margin"] = margin.tolist()
    return bias


def compile_qp(spec: EllipticQPSpec) -> CompiledController:
    """Analytically compile an `EllipticQPSpec` into a minimal-NNZ `LoopedADMMNet` (ZERO GD)."""
    t0 = time.perf_counter()
    d = spec.control_dim
    Q = spec.cost_matrix()
    G_raw, h_raw = spec.build_inequality_system()
    m = G_raw.shape[0]

    row_norms = np.linalg.norm(G_raw, axis=1)
    G_norm = _clean_zero(G_raw / row_norms[:, None])
    h_norm = _clean_zero(h_raw / row_norms)

    rho = spec.admm_rho if spec.admm_rho is not None else _auto_select_admm_rho(Q)
    net = LoopedADMMNet(
        in_dim=spec.input_dim,
        control_dim=d,
        num_ineq=m,
        enc_hidden_dims=(2, 2),  # Block 0: peak-ratio backoff (2 ReLUs); Block 1: [f_min, f_max] clamp (2 ReLUs)
        aux_dim=1,               # Aux register storing peak_ratio for Block 0
        default_loops=spec.num_loops,
        default_elastic=spec.elastic,
        default_eps_halt=spec.eps_halt,
        admm_rho=rho,
        row_norms=row_norms.tolist(),
    )

    with torch.no_grad():
        for p in net.parameters():
            p.zero_()

        z_off = net.block.z_offset
        rho_reg = net.state_dim - 1
        idx_area = d
        idx_rho = d + 1

        # Encoder linear: obs = [u_cmd (d), area_mm2, peak_ratio]
        for i in range(d):
            net.enc_lin.weight[i, i] = 1.0          # u_cmd[i]
            net.enc_lin.weight[z_off + i, i] = 1.0  # warm-start z[:d] = u_cmd
        # Warm-start z[d:] = G_norm @ u_cmd so strictly feasible inputs hit exact fixed point at K=1!
        net.enc_lin.weight[z_off + d : z_off + d + m, :d] = torch.from_numpy(G_norm).float()
        # Box lower bounds: [f_min, -tangential_limit, ...]
        net.enc_lin.bias[d + 0] = float(spec.f_min)
        for i in range(1, d):
            net.enc_lin.bias[d + i] = float(-spec.tangential_limit)
        # Box upper bounds: hi[0] starts as area_cap_gain * area_mm2; hi[1:] = +tangential_limit
        net.enc_lin.weight[2 * d + 0, idx_area] = float(spec.area_cap_gain)
        for i in range(1, d):
            net.enc_lin.bias[2 * d + i] = float(spec.tangential_limit)
        # Normalized inequality RHS
        for j in range(m):
            if h_norm[j] != 0.0:
                net.enc_lin.bias[3 * d + j] = float(h_norm[j])
        # Store peak_ratio into aux register
        net.enc_lin.weight[rho_reg, idx_rho] = 1.0

        # Encoder Block 0: anticipatory peak-ratio backoff on hi[0]
        # hi[0] -= k_rho_guard * ReLU(rho - rho_guard) + k_rho_back * ReLU(rho - rho_back)
        b0 = net.enc_blocks[0]
        b0.w1.weight[0, rho_reg] = 1.0
        b0.w1.bias[0] = float(-spec.rho_guard)
        b0.w2.weight[2 * d + 0, 0] = float(-spec.k_rho_guard)
        b0.w1.weight[1, rho_reg] = 1.0
        b0.w1.bias[1] = float(-spec.rho_back)
        b0.w2.weight[2 * d + 0, 1] = float(-spec.k_rho_back)

        # Encoder Block 1: exact 2-ReLU clamp of hi[0] onto [f_min, f_max]
        # hi[0] += ReLU(f_min - hi[0]) - ReLU(hi[0] - f_max)
        b1 = net.enc_blocks[1]
        b1.w1.weight[0, 2 * d + 0] = -1.0
        b1.w1.bias[0] = float(spec.f_min)
        b1.w2.weight[2 * d + 0, 0] = 1.0
        b1.w1.weight[1, 2 * d + 0] = 1.0
        b1.w1.bias[1] = float(-spec.f_max)
        b1.w2.weight[2 * d + 0, 1] = -1.0

    meta = _populate_admm_block(
        net, Q=Q, G_norm=G_norm, rho=rho, alpha=spec.admm_alpha, ineq_gammas=np.ones(m, dtype=np.float64)
    )
    meta["row_norms"] = row_norms.tolist()
    meta["G_raw"] = G_raw
    meta["h_raw"] = h_raw
    meta["G_norm"] = G_norm
    meta["h_norm"] = h_norm
    meta["Q"] = Q

    net.eval()
    dt_ms = (time.perf_counter() - t0) * 1e3
    adjusted = _deployment_bias(net, spec, meta)
    csr_w, csr_b, stats = extract_module_csr(net, compile_time_ms=dt_ms, quant_bias=adjusted)
    return CompiledController(
        kind="elliptic_qp",
        name=spec.name,
        spec=spec,
        module=net,
        csr_weights=csr_w,
        csr_biases=csr_b,
        stats=stats,
        metadata=meta,
    )


def compile_cbf(spec: MultiCBFSpec) -> CompiledController:
    """Analytically compile a `MultiCBFSpec` into a minimal-NNZ `LoopedADMMNet` (ZERO GD)."""
    t0 = time.perf_counter()
    nx = spec.state_dim
    d = spec.control_dim
    m = spec.num_barriers
    H = np.asarray(spec.H, dtype=np.float64)
    A_raw = np.asarray(spec.A_cbf, dtype=np.float64)
    C_x_raw = np.asarray(spec.C_x, dtype=np.float64) if nx > 0 else np.zeros((m, 0), dtype=np.float64)
    b0_raw = np.asarray(spec.b_0, dtype=np.float64)

    row_norms = np.linalg.norm(A_raw, axis=1)
    A_norm = _clean_zero(A_raw / row_norms[:, None])
    C_x_norm = _clean_zero(C_x_raw / row_norms[:, None]) if nx > 0 else C_x_raw
    b0_norm = _clean_zero(b0_raw / row_norms)

    rho = spec.admm_rho if spec.admm_rho is not None else max(2.0, _auto_select_admm_rho(H))

    if spec.slack_weights is None:
        ineq_gammas = np.ones(m, dtype=np.float64)
    else:
        p_raw = np.asarray(spec.slack_weights, dtype=np.float64)
        p_tilde = p_raw * (row_norms ** 2)
        ineq_gammas = p_tilde / (p_tilde + rho)

    net = LoopedADMMNet(
        in_dim=spec.input_dim,
        control_dim=d,
        num_ineq=m,
        enc_hidden_dims=(),
        aux_dim=0,
        default_loops=spec.num_loops,
        default_elastic=spec.elastic,
        default_eps_halt=spec.eps_halt,
        admm_rho=rho,
        row_norms=row_norms.tolist(),
    )

    triangular = d == 2 and spec.slack_weights is None and np.all(A_norm[:, 1] > 0) and np.all(A_norm[:, 0] != 0)
    extent = np.maximum(np.abs(spec.u_min), np.abs(spec.u_max))
    gamma = (2*d + 2*m + 4)*2**-24
    trunc_margin = gamma/(1-gamma) * (np.abs(A_norm) @ extent + np.abs(b0_norm) + np.abs(C_x_norm).sum(1))
    if spec.slack_weights is not None:
        trunc_margin.fill(0)
    if triangular:
        net.x_limits = nn.Linear(m+1, m, bias=False)
        net.y_limits = nn.Linear(m+1, m, bias=False)
        net.upper_x = (A_norm[:, 0] > 0).tolist()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        z_off = net.block.z_offset
        # Input inp = [x (nx), u_nom (d)]
        for i in range(d):
            net.enc_lin.weight[i, nx + i] = 1.0          # u_cmd = u_nom
            net.enc_lin.weight[z_off + i, nx + i] = 1.0  # warm-start z[:d] = u_nom
            net.enc_lin.bias[d + i] = float(spec.u_min[i])
            net.enc_lin.bias[2 * d + i] = float(spec.u_max[i])
        if triangular:
            net.enc_lin.weight[z_off:z_off+d].zero_()
            for j, layer in enumerate((net.x_limits, net.y_limits)):
                layer.weight[:, :m].copy_(torch.from_numpy(np.diag(1 / A_norm[:, j])))
                layer.weight[:, m].copy_(torch.from_numpy(-A_norm[:, 1-j] / A_norm[:, j]))
        else:
            net.enc_lin.weight[z_off + d : z_off + d + m, nx : nx + d] = torch.from_numpy(A_norm).float()
        for j in range(m):
            if nx > 0:
                net.enc_lin.weight[3 * d + j, :nx] = torch.from_numpy(C_x_norm[j]).float()
            net.enc_lin.bias[3 * d + j] = float(b0_norm[j] - trunc_margin[j])

    meta = _populate_admm_block(
        net, Q=H, G_norm=A_norm, rho=rho, alpha=spec.admm_alpha, ineq_gammas=ineq_gammas
    )
    meta["row_norms"] = row_norms.tolist()
    meta["truncation_margin_normalized"] = trunc_margin.tolist()
    meta["triangular_closure"] = bool(triangular)
    meta["A_raw"] = A_raw
    meta["C_x_raw"] = C_x_raw
    meta["b0_raw"] = b0_raw
    meta["H"] = H
    meta["ineq_gammas"] = ineq_gammas.tolist()

    net.eval()
    dt_ms = (time.perf_counter() - t0) * 1e3
    adjusted = _deployment_bias(net, spec, meta)
    csr_w, csr_b, stats = extract_module_csr(net, compile_time_ms=dt_ms, quant_bias=adjusted)
    return CompiledController(
        kind="multi_cbf",
        name=spec.name,
        spec=spec,
        module=net,
        csr_weights=csr_w,
        csr_biases=csr_b,
        stats=stats,
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# 3. Piecewise-Affine Hysteresis Contact-Mode Automaton (`compile_hybrid`)
# ---------------------------------------------------------------------------
class HybridGateNet(nn.Module):
    """Exact sparse `nn.GRU` + ReLU Multiplexer compiling a hysteresis PWA automaton."""

    def __init__(
        self,
        state_dim: int,
        control_dim: int,
        num_switches: int,
        u_min: Optional[Sequence[float]] = None,
        u_max: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.control_dim = control_dim
        self.num_switches = num_switches
        self.mux_hidden = 2 * num_switches * control_dim

        self.gru = nn.GRU(state_dim, num_switches, batch_first=False)
        self.base_lin = nn.Linear(state_dim, control_dim, bias=True)
        self.mux_W1 = nn.Linear(state_dim + num_switches, self.mux_hidden, bias=True)
        self.mux_W2 = nn.Linear(self.mux_hidden, control_dim, bias=False)

        if u_min is not None and u_max is not None:
            self.register_buffer("u_min_buf", torch.tensor(u_min, dtype=torch.float32))
            self.register_buffer("u_max_buf", torch.tensor(u_max, dtype=torch.float32))
            self.has_clamp = True
        else:
            self.u_min_buf = None
            self.u_max_buf = None
            self.has_clamp = False

    def init_hidden(self, batch_size: int = 1, dtype: torch.dtype = torch.float32, device: Any = None) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.num_switches, dtype=dtype, device=device)

    def forward(
        self,
        x: torch.Tensor,
        h_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass supporting 1D [nx], 2D [B, nx], or 3D sequence [T, B, nx]."""
        orig_dim = x.dim()
        if orig_dim == 1:
            x_seq = x.unsqueeze(0).unsqueeze(0)  # [1, 1, nx]
        elif orig_dim == 2:
            x_seq = x.unsqueeze(0)               # [1, B, nx]
        elif orig_dim == 3:
            x_seq = x                            # [T, B, nx]
        else:
            raise ValueError(f"Expected 1D, 2D, or 3D input, got shape {tuple(x.shape)}")

        B = x_seq.shape[1]
        if h_prev is None:
            h_prev = self.init_hidden(B, dtype=x_seq.dtype, device=x_seq.device)
        elif h_prev.dim() == 1:
            h_prev = h_prev.view(1, 1, self.num_switches)
        elif h_prev.dim() == 2:
            h_prev = h_prev.unsqueeze(0)

        h_seq, h_next = self.gru(x_seq, h_prev)
        xh = torch.cat([x_seq, h_seq], dim=-1)
        u_seq = self.base_lin(x_seq) + self.mux_W2(torch.relu(self.mux_W1(xh)))
        if self.has_clamp and self.u_min_buf is not None and self.u_max_buf is not None:
            lo = self.u_min_buf.to(dtype=u_seq.dtype, device=u_seq.device)
            hi = self.u_max_buf.to(dtype=u_seq.dtype, device=u_seq.device)
            u_seq = torch.clamp(u_seq, min=lo, max=hi)

        if orig_dim == 1:
            return u_seq[0, 0], h_next
        if orig_dim == 2:
            return u_seq[0], h_next
        return u_seq, h_next

    def active_mode(self, h: torch.Tensor) -> int:
        """Decode highest-priority active discrete mode index from GRU hidden state h."""
        hv = h.reshape(-1)
        for i in range(self.num_switches - 1, -1, -1):
            if float(hv[i].item()) >= 0.5:
                return i + 1
        return 0


def compile_hybrid(spec: HybridGateSpec) -> CompiledController:
    """Analytically compile a `HybridGateSpec` into a minimal-NNZ `HybridGateNet` (ZERO GD)."""
    t0 = time.perf_counter()
    nx = spec.state_dim
    d = spec.control_dim
    S = spec.num_switches
    beta = float(spec.gate_sharpness)
    B = float(spec.delta_bound)

    net = HybridGateNet(
        state_dim=nx,
        control_dim=d,
        num_switches=S,
        u_min=spec.u_min,
        u_max=spec.u_max,
    )

    with torch.no_grad():
        for p in net.parameters():
            p.zero_()

        # 1. Compile each Schmitt-trigger hysteresis switch into 1 exact GRU hidden neuron!
        #    r_t = sigmoid(beta * (w^T x - theta_on + (theta_on - theta_off) * h_{t-1}))
        #    z_t = sigmoid(-110) == 0.0 (bit-exact in float32)
        #    n_t = tanh(12.0 * r_t)  ->  0.0 (OFF) or 1.0 (ON, bit-exact in float32!)
        Wih = net.gru.weight_ih_l0
        Whh = net.gru.weight_hh_l0
        bih = net.gru.bias_ih_l0
        bhh = net.gru.bias_hh_l0
        for i, sw in enumerate(spec.switches):
            delta = float(sw.theta_on - sw.theta_off)
            w_arr = np.asarray(sw.sensor_weights, dtype=np.float64)
            for k in range(nx):
                if abs(w_arr[k]) > _ZERO_SNAP_TOL:
                    Wih[0 * S + i, k] = float(beta * w_arr[k])
            threshold = math.atanh(0.5) / 12.0
            offset = math.log(threshold / (1.0 - threshold))
            bih[0 * S + i] = float(-beta * sw.theta_on + offset)
            Whh[0 * S + i, i] = float(beta * delta)
            bih[1 * S + i] = -110.0  # z_t == 0.0 exact
            bhh[2 * S + i] = 12.0    # tanh(12.0) == 1.0 exact in float32

        # 2. Base mode (mode 0) affine law: u_0(x) = K_0 x + b_0
        K0 = np.asarray(spec.modes[0].K, dtype=np.float64)
        b0 = np.asarray(spec.modes[0].b, dtype=np.float64)
        net.base_lin.weight.copy_(torch.from_numpy(_clean_zero(K0)).float())
        net.base_lin.bias.copy_(torch.from_numpy(_clean_zero(b0)).float())

        # 3. Exact priority-resolved ReLU multiplexer for modes 1..M-1:
        #    e_m * Delta_m(x) = ReLU(Delta_m(x) - B*(1 - s_i) - B*sum_{j>i} s_j)
        #                     - ReLU(-Delta_m(x) - B*(1 - s_i) - B*sum_{j>i} s_j)
        row = 0
        for m_idx in range(1, spec.num_modes):
            sw_i = m_idx - 1
            dK = _clean_zero(np.asarray(spec.modes[m_idx].K, dtype=np.float64) - K0)
            db = _clean_zero(np.asarray(spec.modes[m_idx].b, dtype=np.float64) - b0)
            for c in range(d):
                # Positive branch
                net.mux_W1.weight[row, :nx] = torch.from_numpy(dK[c]).float()
                net.mux_W1.weight[row, nx + sw_i] = B
                for hi_sw in range(sw_i + 1, S):
                    net.mux_W1.weight[row, nx + hi_sw] = -B
                net.mux_W1.bias[row] = float(db[c] - B)
                net.mux_W2.weight[c, row] = 1.0
                row += 1

                # Negative branch
                net.mux_W1.weight[row, :nx] = torch.from_numpy(-dK[c]).float()
                net.mux_W1.weight[row, nx + sw_i] = B
                for hi_sw in range(sw_i + 1, S):
                    net.mux_W1.weight[row, nx + hi_sw] = -B
                net.mux_W1.bias[row] = float(-db[c] - B)
                net.mux_W2.weight[c, row] = -1.0
                row += 1
        assert row == net.mux_hidden

        net.mux_W1.weight.mul_(20)
        net.mux_W1.bias.mul_(20)
        net.mux_W2.weight.div_(20)

    net.eval()
    dt_ms = (time.perf_counter() - t0) * 1e3
    csr_w, csr_b, stats = extract_module_csr(net, compile_time_ms=dt_ms)
    meta = {
        "threshold_logit": offset,
        "num_modes": spec.num_modes,
        "num_switches": S,
        "mode_names": [m.name for m in spec.modes],
        "switch_names": [s.name for s in spec.switches],
        "gate_sharpness": beta,
        "delta_bound": B,
    }
    return CompiledController(
        kind="hybrid_gate",
        name=spec.name,
        spec=spec,
        module=net,
        csr_weights=csr_w,
        csr_biases=csr_b,
        stats=stats,
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# 4. Orthogonal Null-Space Safety / Adaptation Patch (`compile_nullspace`)
# ---------------------------------------------------------------------------
class NullSpacePatchedGRU(nn.Module):
    """Standard `ProprioGRUNet`-compatible GRU + LeakyReLU MLP container."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        head_dim: int,
        out_dim: int,
        use_tanh_output: bool = False,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.head_dim = head_dim
        self.out_dim = out_dim
        self.use_tanh_output = use_tanh_output
        self.gru = nn.GRU(in_dim, hidden_dim, batch_first=False)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Linear(head_dim, out_dim),
        )

    def init_hidden(self, batch_size: int = 1, dtype: torch.dtype = torch.float32, device: Any = None) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.hidden_dim, dtype=dtype, device=device)

    def forward(
        self,
        x: torch.Tensor,
        h_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_dim = x.dim()
        if orig_dim == 1:
            x_seq = x.unsqueeze(0).unsqueeze(0)
        elif orig_dim == 2:
            x_seq = x.unsqueeze(0)
        elif orig_dim == 3:
            x_seq = x
        else:
            raise ValueError(f"Expected 1D, 2D, or 3D input, got shape {tuple(x.shape)}")

        B = x_seq.shape[1]
        if h_prev is None:
            h_prev = self.init_hidden(B, dtype=x_seq.dtype, device=x_seq.device)
        elif h_prev.dim() == 1:
            h_prev = h_prev.view(1, 1, self.hidden_dim)
        elif h_prev.dim() == 2:
            h_prev = h_prev.unsqueeze(0)

        out, h_next = self.gru(x_seq, h_prev)
        y = self.head(out)
        if self.use_tanh_output:
            y = torch.tanh(y)

        if orig_dim == 1:
            return y[0, 0], h_next
        if orig_dim == 2:
            return y[0], h_next
        return y, h_next


class NullSpacePatchedMLP(nn.Module):
    """Standard 2-layer ReLU MLP container supporting exact orthogonal null-space patches."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, out_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def _spectral_nullspace_audit(mat: np.ndarray, abs_tol: float = 1e-6) -> Dict[str, Any]:
    """Exact float64 SVD rank & right null-space audit."""
    A = np.asarray(mat, dtype=np.float64)
    m, n = A.shape
    _, s, Vt = np.linalg.svd(A, full_matrices=True)
    rank = int(np.sum(s > abs_tol)) if len(s) else 0
    rnull = n - rank
    V_null = Vt[rank:].T
    null_res = float(np.max(np.abs(A @ V_null))) if rnull > 0 else 0.0
    zero_rows = [int(r) for r in range(m) if np.all(A[r] == 0.0)]
    zero_cols = [int(c) for c in range(n) if np.all(A[:, c] == 0.0)]
    return {
        "shape": [m, n],
        "rank": rank,
        "right_null_dim": rnull,
        "null_basis_max_residual": null_res,
        "zero_rows_count": len(zero_rows),
        "zero_cols_count": len(zero_cols),
    }


def _build_default_base_gru(spec: NullSpacePatchSpec, seed: int = 2027) -> NullSpacePatchedGRU:
    """Create a deterministic trained-like base GRU with reserved null-space slots zeroed."""
    H_base = spec.base_hidden_dim
    H_tot = H_base + spec.reserved_slots
    head_tot = spec.head_dim if spec.head_dim is not None else H_tot
    head_base = min(H_base, head_tot)

    rng = torch.Generator().manual_seed(seed)
    net = NullSpacePatchedGRU(
        in_dim=spec.in_dim,
        hidden_dim=H_tot,
        head_dim=head_tot,
        out_dim=spec.out_dim,
        use_tanh_output=spec.use_tanh_output,
    )
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        for g in range(3):
            w_ih = torch.randn(H_base, spec.in_dim, generator=rng) * (0.4 / math.sqrt(spec.in_dim))
            w_hh = torch.randn(H_base, H_base, generator=rng) * (0.3 / math.sqrt(H_base))
            net.gru.weight_ih_l0[g * H_tot : g * H_tot + H_base, :] = w_ih
            net.gru.weight_hh_l0[g * H_tot : g * H_tot + H_base, :H_base] = w_hh
            net.gru.bias_ih_l0[g * H_tot : g * H_tot + H_base] = torch.randn(H_base, generator=rng) * 0.1
        net.head[0].weight[:head_base, :H_base] = torch.randn(head_base, H_base, generator=rng) * 0.35
        net.head[0].bias[:head_base] = torch.randn(head_base, generator=rng) * 0.1
        net.head[2].weight[:, :head_base] = torch.randn(spec.out_dim, head_base, generator=rng) * 0.35
        net.head[2].bias[:] = torch.randn(spec.out_dim, generator=rng) * 0.05
    net.eval()
    return net


def _build_default_base_mlp(spec: NullSpacePatchSpec, seed: int = 2027) -> NullSpacePatchedMLP:
    """Create a deterministic trained-like base MLP with reserved null-space slots zeroed."""
    H_base = spec.base_hidden_dim
    H_tot = H_base + spec.reserved_slots
    rng = torch.Generator().manual_seed(seed)
    net = NullSpacePatchedMLP(spec.in_dim, H_tot, spec.out_dim)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.fc1.weight[:H_base, :] = torch.randn(H_base, spec.in_dim, generator=rng) * (0.6 / math.sqrt(spec.in_dim))
        net.fc1.bias[:H_base] = torch.randn(H_base, generator=rng) * 0.15
        net.fc2.weight[:, :H_base] = torch.randn(spec.out_dim, H_base, generator=rng) * (0.5 / math.sqrt(H_base))
        net.fc2.bias[:] = torch.randn(spec.out_dim, generator=rng) * 0.05
    net.eval()
    return net


def _inactive_box_max_score(weights: Sequence[float], bias: float, box_lo: Sequence[float], box_hi: Sequence[float]) -> float:
    """Exact worst-case upper bound of w^T x + b over box [box_lo, box_hi]."""
    total = float(bias)
    for w, lo, hi in zip(weights, box_lo, box_hi):
        total += max(float(w) * float(lo), float(w) * float(hi))
    return total


def _find_free_gru_slots(net: NullSpacePatchedGRU) -> Tuple[List[int], List[int]]:
    """Find hidden units and head.0 units completely unused (strict zero rows & cols) by the base GRU."""
    H = net.gru.hidden_size
    Wih = net.gru.weight_ih_l0.detach().cpu().numpy()
    Whh = net.gru.weight_hh_l0.detach().cpu().numpy()
    bih = net.gru.bias_ih_l0.detach().cpu().numpy()
    bhh = net.gru.bias_hh_l0.detach().cpu().numpy()
    HW0 = net.head[0].weight.detach().cpu().numpy()
    Hb0 = net.head[0].bias.detach().cpu().numpy()
    HW2 = net.head[2].weight.detach().cpu().numpy()

    free_h: List[int] = []
    for u in range(H):
        row_zero = all(
            np.all(Wih[g * H + u] == 0.0)
            and np.all(Whh[g * H + u] == 0.0)
            and bih[g * H + u] == 0.0
            and bhh[g * H + u] == 0.0
            for g in range(3)
        )
        col_zero = all(np.all(Whh[g * H : (g + 1) * H, u] == 0.0) for g in range(3)) and np.all(HW0[:, u] == 0.0)
        if row_zero and col_zero:
            free_h.append(u)

    free_head: List[int] = []
    for k in range(HW0.shape[0]):
        if np.all(HW0[k] == 0.0) and Hb0[k] == 0.0 and np.all(HW2[:, k] == 0.0):
            free_head.append(k)
    return free_h, free_head


def _find_free_mlp_slots(fc1: nn.Linear, fc2: nn.Linear) -> List[int]:
    W1 = fc1.weight.detach().cpu().numpy()
    b1 = fc1.bias.detach().cpu().numpy()
    W2 = fc2.weight.detach().cpu().numpy()
    free: List[int] = []
    for u in range(W1.shape[0]):
        if np.all(W1[u] == 0.0) and b1[u] == 0.0 and np.all(W2[:, u] == 0.0):
            free.append(u)
    return free


def _compile_nullspace_gru(
    spec: NullSpacePatchSpec,
    base_module: Optional[nn.Module],
) -> Tuple[NullSpacePatchedGRU, NullSpacePatchedGRU, Dict[str, Any]]:
    if base_module is None:
        base_net = _build_default_base_gru(spec)
    else:
        if not (hasattr(base_module, "gru") and hasattr(base_module, "head")):
            raise TypeError("GRU base_module must expose `.gru` (nn.GRU) and `.head` (Sequential Linear-Act-Linear)")
        # Wrap/clone into NullSpacePatchedGRU preserving bit-exact state
        H0 = base_module.gru.hidden_size
        head0_dim = base_module.head[0].out_features
        out0_dim = base_module.head[2].out_features
        use_tanh = getattr(base_module, "use_tanh_output", spec.use_tanh_output)
        base_net = NullSpacePatchedGRU(base_module.gru.input_size, H0, head0_dim, out0_dim, use_tanh_output=use_tanh)
        with torch.no_grad():
            base_net.gru.load_state_dict(base_module.gru.state_dict())
            base_net.head[0].load_state_dict(base_module.head[0].state_dict())
            base_net.head[2].load_state_dict(base_module.head[2].state_dict())
        base_net.eval()

    # Exact float64 SVD null-space audit of the base network BEFORE patching
    audit_whh = _spectral_nullspace_audit(base_net.gru.weight_hh_l0.detach().cpu().numpy())
    audit_head0 = _spectral_nullspace_audit(base_net.head[0].weight.detach().cpu().numpy())

    free_h, free_head = _find_free_gru_slots(base_net)
    needed_h = len(spec.rules)      # 1 exact GRU neuron per rule (even stateful_latch uses 1 neuron!)
    needed_head = len(spec.rules)   # 1 head readout neuron per rule

    H_orig = base_net.hidden_dim
    head_orig = base_net.head_dim

    if len(free_h) >= needed_h and len(free_head) >= needed_head:
        in_place = True
        patched = copy.deepcopy(base_net)
        alloc_h = free_h[:needed_h]
        alloc_head = free_head[:needed_head]
        base_hidden_indices = [i for i in range(H_orig) if i not in set(free_h)]
    else:
        in_place = False
        delta_h = max(0, needed_h - len(free_h))
        if spec.preserve_hidden_parity and (delta_h % 2 != 0):
            delta_h += 1
        delta_head = max(0, needed_head - len(free_head))
        H_new = H_orig + delta_h
        head_new = head_orig + delta_head
        patched = NullSpacePatchedGRU(
            in_dim=base_net.in_dim,
            hidden_dim=H_new,
            head_dim=head_new,
            out_dim=base_net.out_dim,
            use_tanh_output=base_net.use_tanh_output,
        )
        with torch.no_grad():
            for p in patched.parameters():
                p.zero_()
            for g in range(3):
                patched.gru.weight_ih_l0[g * H_new : g * H_new + H_orig, :] = base_net.gru.weight_ih_l0[
                    g * H_orig : (g + 1) * H_orig, :
                ]
                patched.gru.weight_hh_l0[g * H_new : g * H_new + H_orig, :H_orig] = base_net.gru.weight_hh_l0[
                    g * H_orig : (g + 1) * H_orig, :
                ]
                patched.gru.bias_ih_l0[g * H_new : g * H_new + H_orig] = base_net.gru.bias_ih_l0[
                    g * H_orig : (g + 1) * H_orig
                ]
                patched.gru.bias_hh_l0[g * H_new : g * H_new + H_orig] = base_net.gru.bias_hh_l0[
                    g * H_orig : (g + 1) * H_orig
                ]
            patched.head[0].weight[:head_orig, :H_orig] = base_net.head[0].weight
            patched.head[0].bias[:head_orig] = base_net.head[0].bias
            patched.head[2].weight[:, :head_orig] = base_net.head[2].weight
            patched.head[2].bias[:] = base_net.head[2].bias
        alloc_h = (free_h + list(range(H_orig, H_new)))[:needed_h]
        alloc_head = (free_head + list(range(head_orig, head_new)))[:needed_head]
        base_hidden_indices = [i for i in range(H_orig) if i not in set(free_h)]

    H = patched.hidden_dim
    Wih, Whh = patched.gru.weight_ih_l0, patched.gru.weight_hh_l0
    bih, bhh = patched.gru.bias_ih_l0, patched.gru.bias_hh_l0
    HW0, Hb0 = patched.head[0].weight, patched.head[0].bias
    HW2 = patched.head[2].weight

    amp = 3.0
    tanh_amp = math.tanh(amp)
    patch_nnz = 0
    rule_gains: Dict[str, float] = {}

    with torch.no_grad():
        for rule, u, hu in zip(spec.rules, alloc_h, alloc_head):
            max_inactive = _inactive_box_max_score(
                rule.trigger_weights, rule.trigger_bias, spec.inactive_box_lo, spec.inactive_box_hi
            )
            if max_inactive >= 0.0:
                raise ValueError(
                    f"Rule '{rule.name}' is NOT inactive over declared inactive_box "
                    f"(max trigger score = {max_inactive:.4f} >= 0)"
                )
            # Guarantee r_pre <= -110.0 across ENTIRE continuous inactive box => sigmoid(r_pre) == 0.0 BIT-EXACT!
            eff_gain = max(float(rule.gain), 112.0 / max(abs(max_inactive), 1e-6))
            rule_gains[rule.name] = eff_gain

            # Reset gate dead-zone trigger
            for k, w_val in enumerate(rule.trigger_weights):
                if abs(w_val) > _ZERO_SNAP_TOL:
                    Wih[0 * H + u, k] = float(eff_gain * w_val)
                    patch_nnz += 1
            bih[0 * H + u] = float(eff_gain * rule.trigger_bias)
            patch_nnz += 1

            # Update gate: 0-tick instant reflex (z == 0) OR 0-tick stateful hold-latch (z latches to 1 once h > 0.5)
            bih[1 * H + u] = -110.0
            patch_nnz += 1
            if rule.stateful_latch:
                Whh[1 * H + u, u] = 220.0
                patch_nnz += 1

            # Candidate gate: n = tanh(r * amp) -> 0.0 BIT-EXACT when r == 0.0, tanh(amp) when r == 1.0
            bhh[2 * H + u] = float(amp)
            patch_nnz += 1

            # Readout through orthogonal head slot hu (0.0 BIT-EXACT when h[u] == 0.0, even with LeakyReLU!)
            HW0[hu, u] = float(1.0 / tanh_amp)
            Hb0[hu] = 0.0
            patch_nnz += 1
            for o, d_val in enumerate(rule.output_delta):
                if abs(d_val) > _ZERO_SNAP_TOL:
                    HW2[o, hu] = float(d_val)
                    patch_nnz += 1

    # Verify algebraic orthogonality: base head.0 rows have zero overlap with patch hidden columns!
    hw0_np = patched.head[0].weight.detach().cpu().numpy()
    base_head_rows = [k for k in range(head_orig) if k not in set(free_head)]
    ortho_res = (
        float(np.max(np.abs(hw0_np[np.ix_(base_head_rows, alloc_h)])))
        if (base_head_rows and alloc_h)
        else 0.0
    )

    patched.eval()
    meta = {
        "target_arch": "gru",
        "in_place": in_place,
        "base_hidden_dim": H_orig,
        "patched_hidden_dim": H,
        "hidden_parity_preserved": (H_orig % 2) == (H % 2),
        "base_hidden_indices": base_hidden_indices,
        "patch_hidden_indices": alloc_h,
        "patch_head_indices": alloc_head,
        "patch_added_nnz": patch_nnz,
        "orthogonal_cross_residual": ortho_res,
        "effective_rule_gains": rule_gains,
        "spectral_audit": {
            "base_W_hh": audit_whh,
            "base_head_0": audit_head0,
        },
        "base_module": base_net,
    }
    return base_net, patched, meta


def _compile_nullspace_mlp(
    spec: NullSpacePatchSpec,
    base_module: Optional[nn.Module],
) -> Tuple[NullSpacePatchedMLP, NullSpacePatchedMLP, Dict[str, Any]]:
    if base_module is None:
        base_net = _build_default_base_mlp(spec)
    else:
        if hasattr(base_module, "fc1") and hasattr(base_module, "fc2"):
            fc1, fc2 = base_module.fc1, base_module.fc2
        elif isinstance(base_module, nn.Sequential) and len(base_module) >= 3:
            fc1, fc2 = base_module[0], base_module[2]
        else:
            raise TypeError("MLP base_module must expose `.fc1`/`.fc2` or be Sequential(Linear, ReLU, Linear)")
        base_net = NullSpacePatchedMLP(fc1.in_features, fc1.out_features, fc2.out_features)
        with torch.no_grad():
            base_net.fc1.load_state_dict(fc1.state_dict())
            base_net.fc2.load_state_dict(fc2.state_dict())
        base_net.eval()

    audit_fc2 = _spectral_nullspace_audit(base_net.fc2.weight.detach().cpu().numpy())
    audit_fc1 = _spectral_nullspace_audit(base_net.fc1.weight.detach().cpu().numpy())

    free_slots = _find_free_mlp_slots(base_net.fc1, base_net.fc2)
    needed_slots = 2 * len(spec.rules)  # 2 ReLU neurons per bounded-ramp rule
    H_orig = base_net.hidden_dim

    if len(free_slots) >= needed_slots:
        in_place = True
        patched = copy.deepcopy(base_net)
        alloc = free_slots[:needed_slots]
        base_hidden_indices = [i for i in range(H_orig) if i not in set(free_slots)]
    else:
        in_place = False
        delta_h = max(0, needed_slots - len(free_slots))
        if spec.preserve_hidden_parity and (delta_h % 2 != 0):
            delta_h += 1
        H_new = H_orig + delta_h
        patched = NullSpacePatchedMLP(base_net.in_dim, H_new, base_net.out_dim)
        with torch.no_grad():
            for p in patched.parameters():
                p.zero_()
            patched.fc1.weight[:H_orig, :] = base_net.fc1.weight
            patched.fc1.bias[:H_orig] = base_net.fc1.bias
            patched.fc2.weight[:, :H_orig] = base_net.fc2.weight
            patched.fc2.bias[:] = base_net.fc2.bias
        alloc = (free_slots + list(range(H_orig, H_new)))[:needed_slots]
        base_hidden_indices = [i for i in range(H_orig) if i not in set(free_slots)]

    patch_nnz = 0
    with torch.no_grad():
        for idx, rule in enumerate(spec.rules):
            max_inactive = _inactive_box_max_score(
                rule.trigger_weights, rule.trigger_bias, spec.inactive_box_lo, spec.inactive_box_hi
            )
            if max_inactive >= 0.0:
                raise ValueError(
                    f"Rule '{rule.name}' is NOT inactive over declared inactive_box "
                    f"(max trigger score = {max_inactive:.4f} >= 0)"
                )
            u_lo = alloc[2 * idx]
            u_hi = alloc[2 * idx + 1]
            gain = float(rule.gain)
            cap = float(rule.max_activation)

            # Bounded ramp: (ReLU(gain*(a^T x + c)) - ReLU(gain*(a^T x + c) - cap)) / cap in [0, 1]
            # Strictly 0.0 BIT-EXACT whenever a^T x + c <= 0!
            for k, w_val in enumerate(rule.trigger_weights):
                if abs(w_val) > _ZERO_SNAP_TOL:
                    patched.fc1.weight[u_lo, k] = float(gain * w_val)
                    patched.fc1.weight[u_hi, k] = float(gain * w_val)
                    patch_nnz += 2
            patched.fc1.bias[u_lo] = float(gain * rule.trigger_bias)
            patched.fc1.bias[u_hi] = float(gain * rule.trigger_bias - cap)
            patch_nnz += 2

            for o, d_val in enumerate(rule.output_delta):
                if abs(d_val) > _ZERO_SNAP_TOL:
                    patched.fc2.weight[o, u_lo] = float(d_val / cap)
                    patched.fc2.weight[o, u_hi] = float(-d_val / cap)
                    patch_nnz += 2

    # Base hidden rows are orthogonal to patch slots (zero overlap in fc1/fc2 columns)
    base_fc2_np = base_net.fc2.weight.detach().cpu().numpy()
    if in_place:
        ortho_res = float(np.max(np.abs(base_fc2_np[:, alloc]))) if alloc else 0.0
    else:
        ortho_res = 0.0

    patched.eval()
    meta = {
        "target_arch": "mlp",
        "in_place": in_place,
        "base_hidden_dim": H_orig,
        "patched_hidden_dim": patched.hidden_dim,
        "hidden_parity_preserved": (H_orig % 2) == (patched.hidden_dim % 2),
        "base_hidden_indices": base_hidden_indices,
        "patch_hidden_indices": alloc,
        "patch_added_nnz": patch_nnz,
        "orthogonal_cross_residual": ortho_res,
        "spectral_audit": {
            "base_fc1": audit_fc1,
            "base_fc2": audit_fc2,
        },
        "base_module": base_net,
    }
    return base_net, patched, meta


def compile_nullspace(
    spec: NullSpacePatchSpec,
    base_module: Optional[nn.Module] = None,
) -> CompiledController:
    """Analytically compile an orthogonal null-space patch onto a GRU or MLP (ZERO GD)."""
    t0 = time.perf_counter()
    if spec.target_arch == "gru":
        _base_net, patched, meta = _compile_nullspace_gru(spec, base_module)
    else:
        _base_net, patched, meta = _compile_nullspace_mlp(spec, base_module)

    dt_ms = (time.perf_counter() - t0) * 1e3
    csr_w, csr_b, stats = extract_module_csr(patched, compile_time_ms=dt_ms)
    return CompiledController(
        kind="nullspace_patch",
        name=spec.name,
        spec=spec,
        module=patched,
        csr_weights=csr_w,
        csr_biases=csr_b,
        stats=stats,
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Unified Dispatcher
# ---------------------------------------------------------------------------
def compile_spec(spec: SpecType, base_module: Optional[nn.Module] = None) -> CompiledController:
    """Compile any declarative WSP spec into a `CompiledController`."""
    if isinstance(spec, EllipticQPSpec):
        return compile_qp(spec)
    if isinstance(spec, MultiCBFSpec):
        return compile_cbf(spec)
    if isinstance(spec, HybridGateSpec):
        return compile_hybrid(spec)
    if isinstance(spec, NullSpacePatchSpec):
        return compile_nullspace(spec, base_module=base_module)
    raise TypeError(f"Unsupported spec type: {type(spec).__name__}")
