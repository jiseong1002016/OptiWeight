"""Numerical verification suite for Theorems 1-4 and Proposition 1.

Constructs actual sparse compiled ReLU looped networks (no black-box shortcuts),
checks every theoretical inequality across problem dimensions d in {2..32},
m in {2..16}, loop depths K in {1..32}, sound Symbolic IBP / BaB verification,
PyTorch GRU orthogonal null-space composition, and W8-B16 INT8 quantization,
and writes structured metrics to `theory_verification_results.json`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import lsq_linear, nnls
import torch
import torch.nn as nn

import admm_overconstrained
import composition_conditions
import hysteresis_guard
import looped_gd_control


THEORY_DIR = Path(__file__).resolve().parent
RESULTS_PATH = THEORY_DIR / "theory_verification_results.json"

# Largest disagreement between each reference solver and an independent algorithm, over one full run.
ORACLE_TOL = 1e-6
ORACLE_CHECKS: Dict[str, Dict[str, float]] = {}


def record_oracle_check(name: str, discrepancy: float, converged: bool) -> None:
    entry = ORACLE_CHECKS.setdefault(name, {"problems": 0, "max_discrepancy": 0.0, "independent_solver_failures": 0})
    entry["problems"] += 1
    entry["max_discrepancy"] = max(entry["max_discrepancy"], discrepancy)
    entry["independent_solver_failures"] += int(not converged)


# =============================================================================
# Core Primitives: ReLU, Quantization, Reference Exact QP Solver
# =============================================================================
def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def quantize_int8_per_row(W: np.ndarray) -> np.ndarray:
    """Symmetric per-row INT8 quantization (levels -127..127, scale = row_max / 127)."""
    out = np.zeros_like(W, dtype=np.float64)
    for r in range(W.shape[0]):
        row = W[r]
        amax = float(np.max(np.abs(row)))
        if amax > 0.0:
            scale = amax / 127.0
            q = np.clip(np.round(row / scale), -127.0, 127.0)
            out[r] = q * scale
    return out


def quantize_int8_per_tensor(v: np.ndarray) -> np.ndarray:
    """Naive symmetric per-tensor INT8 quantization (for W8-B8 comparison)."""
    amax = float(np.max(np.abs(v)))
    if amax == 0.0:
        return np.zeros_like(v, dtype=np.float64)
    scale = amax / 127.0
    return np.clip(np.round(v / scale), -127.0, 127.0) * scale


def quantize_fp16(v: np.ndarray) -> np.ndarray:
    """IEEE-754 binary16 round-to-nearest-even."""
    return v.astype(np.float16).astype(np.float64)


def quantize_fp16_conservative_bounds(
    l: np.ndarray, h: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Round lower bounds upward and upper bounds downward in FP16 so [l_hat, h_hat] subset [l, h]."""
    l16 = l.astype(np.float16)
    h16 = h.astype(np.float16)
    l_up = np.where(l16.astype(np.float64) < l, np.nextafter(l16, np.float16(np.inf)), l16)
    h_dn = np.where(h16.astype(np.float64) > h, np.nextafter(h16, np.float16(-np.inf)), h16)
    return l_up.astype(np.float64), h_dn.astype(np.float64)


def solve_box_qp_exact(
    Q: np.ndarray, q: np.ndarray, l: np.ndarray, h: np.ndarray, check: bool = True
) -> np.ndarray:
    """High-precision solution for min_{u in [l, h]} 0.5 u^T Q u + q^T u, checked against active-set BVLS."""
    eigs = np.linalg.eigvalsh(Q)
    mu, L = float(eigs[0]), float(eigs[-1])
    eta = 2.0 / (mu + L)
    u = np.clip(-np.linalg.solve(Q, q), l, h)
    for _ in range(10000):
        u_next = np.clip(u - eta * (Q @ u + q), l, h)
        if float(np.max(np.abs(u_next - u))) < 1e-15:
            u = u_next
            break
        u = u_next
    if check:  # the iteration above is the network's own algorithm, so it needs an unrelated witness
        R = np.linalg.cholesky(Q).T
        ref = lsq_linear(R, -np.linalg.solve(R.T, q), bounds=(l, h), method="bvls", tol=1e-14)
        record_oracle_check("box_qp_vs_bvls", float(np.max(np.abs(ref.x - u))), bool(ref.success))
    return u


def solve_constrained_qp_exact(
    Q_diag: np.ndarray,
    q: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    l: np.ndarray | None = None,
    h: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """High-precision primal-dual reference solver for diagonal-Q QP with A u <= b and optional box [l, h]."""
    d = Q_diag.shape[0]
    m = A.shape[0]
    Q_inv = 1.0 / Q_diag
    Q_inv_half = 1.0 / np.sqrt(Q_diag)
    M = A @ np.diag(Q_inv) @ A.T
    L_d = float(np.linalg.norm(A * Q_inv_half[None, :], ord=2) ** 2)
    alpha = 1.0 / L_d

    def primal_of_lam(lam: np.ndarray) -> np.ndarray:
        u = -Q_inv * (q + A.T @ lam)
        if l is not None and h is not None:
            u = np.clip(u, l, h)
        return u

    # Fast FISTA on convex dual objective psi(lam) for machine-precision reference
    lam = np.zeros(m, dtype=np.float64)
    y = lam.copy()
    t = 1.0
    for _ in range(30000):
        u_y = primal_of_lam(y)
        lam_next = relu(y + alpha * (A @ u_y - b))
        # Adaptive restart when gradient opposes momentum
        if float(np.dot(y - lam_next, lam_next - lam)) > 0.0:
            t = 1.0
            y = lam_next.copy()
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            y = lam_next + ((t - 1.0) / t_next) * (lam_next - lam)
            t = t_next
        if float(np.linalg.norm(lam_next - lam)) < 1e-14:
            lam = lam_next
            break
        lam = lam_next

    # Independent witness: Lawson-Hanson least-distance programming, a finite active-set method.
    # With x = Q^{1/2} (u + Q^{-1} q) the QP is min |x| s.t. H x >= g, solved by one NNLS problem.
    u_ref = primal_of_lam(lam)
    G, rhs = A, b
    if l is not None and h is not None:
        G, rhs = np.vstack([A, np.eye(d), -np.eye(d)]), np.concatenate([b, h, -l])
    H_ldp, g_ldp = -G * Q_inv_half, -(rhs + G @ (Q_inv * q))
    E = np.vstack([H_ldp.T, g_ldp])
    y_nnls, _ = nnls(E, np.append(np.zeros(d), 1.0))
    r = E @ y_nnls - np.append(np.zeros(d), 1.0)
    feasible = abs(r[-1]) > 1e-12
    u_ldp = Q_inv_half * (-r[:-1] / r[-1]) - Q_inv * q if feasible else np.full(d, np.inf)
    record_oracle_check("constrained_qp_vs_nnls", float(np.max(np.abs(u_ldp - u_ref))), feasible)
    return u_ref, lam


def dual_objective(
    lam: np.ndarray,
    Q_diag: np.ndarray,
    q: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    l: np.ndarray | None = None,
    h: np.ndarray | None = None,
) -> float:
    """Convex negative dual objective psi(lam) = -min_{u in B} {0.5 u^T Q u + q^T u + lam^T (A u - b)}."""
    u = -(1.0 / Q_diag) * (q + A.T @ lam)
    if l is not None and h is not None:
        u = np.clip(u, l, h)
    lag = 0.5 * float(np.sum(Q_diag * u * u)) + float(np.dot(q, u)) + float(np.dot(lam, A @ u - b))
    return -lag


# =============================================================================
# Compiled Sparse ReLU Looped Networks (Exact Realization of Theorem 1 & Thm 2)
# =============================================================================
class CompiledBoxPGNet:
    """Weight-tied 1-layer residual ReLU block implementing exact Box Projected Gradient (Thm 1 Part 1).

    Residual stream z = [u; q; l; h] in R^{4d}.
    Update: z <- z + W2 @ ReLU(W1 @ z) with exact zero compilation error.
    """

    def __init__(self, Q: np.ndarray) -> None:
        self.Q = np.asarray(Q, dtype=np.float64)
        self.d = self.Q.shape[0]
        eigs = np.linalg.eigvalsh(self.Q)
        self.mu = float(eigs[0])
        self.L = float(eigs[-1])
        self.eta = 2.0 / (self.mu + self.L)
        self.rho = (self.L - self.mu) / (self.L + self.mu)
        self.W_P = np.eye(self.d) - self.eta * self.Q

        d = self.d
        # z = [u (0:d), q (d:2d), l (2d:3d), h (3d:4d)]
        W1 = np.zeros((4 * d, 4 * d), dtype=np.float64)
        W2 = np.zeros((4 * d, 4 * d), dtype=np.float64)
        I_d = np.eye(d)

        # Block 0: ReLU(l - u)
        W1[0:d, 0:d] = -I_d
        W1[0:d, 2 * d : 3 * d] = I_d
        W2[0:d, 0:d] = I_d

        # Block 1: -ReLU(u - l)
        W1[d : 2 * d, 0:d] = I_d
        W1[d : 2 * d, 2 * d : 3 * d] = -I_d
        W2[0:d, d : 2 * d] = -I_d

        # Block 2: +ReLU((I - eta Q) u - eta q - l)
        W1[2 * d : 3 * d, 0:d] = self.W_P
        W1[2 * d : 3 * d, d : 2 * d] = -self.eta * I_d
        W1[2 * d : 3 * d, 2 * d : 3 * d] = -I_d
        W2[0:d, 2 * d : 3 * d] = I_d

        # Block 3: -ReLU((I - eta Q) u - eta q - h)
        W1[3 * d : 4 * d, 0:d] = self.W_P
        W1[3 * d : 4 * d, d : 2 * d] = -self.eta * I_d
        W1[3 * d : 4 * d, 3 * d : 4 * d] = -I_d
        W2[0:d, 3 * d : 4 * d] = -I_d

        self.W1 = W1
        self.W2 = W2

    def count_nnz(self) -> int:
        return int(np.count_nonzero(self.W1) + np.count_nonzero(self.W2))

    def theoretical_nnz(self) -> int:
        return int(2 * np.count_nonzero(self.W_P) + 12 * self.d)

    def forward_step(self, z: np.ndarray) -> np.ndarray:
        return z + self.W2 @ relu(self.W1 @ z)

    def solve(
        self, u0: np.ndarray, q: np.ndarray, l: np.ndarray, h: np.ndarray, K: int
    ) -> np.ndarray:
        z = np.concatenate([u0, q, l, h]).astype(np.float64)
        traj = [z[: self.d].copy()]
        for _ in range(K):
            z = self.forward_step(z)
            traj.append(z[: self.d].copy())
        return np.asarray(traj)


class CompiledDualPGNet:
    """Weight-tied 2-sublayer residual ReLU block implementing exact Dual PG (Thm 1 Part 2).

    Residual stream z = [u (d); lam (m); q (d); b (m); l (d); h (d)] in R^{4d + 2m}.
    Layer 0: Dual projected ascent lam <- ReLU(lam + alpha (A u - b)) via 3m ReLUs.
    Layer 1: Primal box solve u <- Pi_{[l,h]}(-Q^{-1}(q + A^T lam)) via 4d ReLUs.
    """

    def __init__(
        self,
        Q_diag: np.ndarray,
        A: np.ndarray,
        alpha: float,
        has_box: bool = True,
    ) -> None:
        self.Q_diag = np.asarray(Q_diag, dtype=np.float64)
        self.A = np.asarray(A, dtype=np.float64)
        self.alpha = float(alpha)
        self.has_box = has_box
        self.d = self.Q_diag.shape[0]
        self.m = self.A.shape[0]
        self.Q_inv = 1.0 / self.Q_diag

        d, m = self.d, self.m
        dim = 4 * d + 2 * m
        # Slices in z:
        self.s_u = slice(0, d)
        self.s_lam = slice(d, d + m)
        self.s_q = slice(d + m, 2 * d + m)
        self.s_b = slice(2 * d + m, 2 * d + 2 * m)
        self.s_l = slice(2 * d + 2 * m, 3 * d + 2 * m)
        self.s_h = slice(3 * d + 2 * m, 4 * d + 2 * m)

        # Layer 0: Dual update (3m ReLUs)
        W1_0 = np.zeros((3 * m, dim), dtype=np.float64)
        W2_0 = np.zeros((dim, 3 * m), dtype=np.float64)
        I_m = np.eye(m)
        # -ReLU(lam)
        W1_0[0:m, self.s_lam] = I_m
        W2_0[self.s_lam, 0:m] = -I_m
        # +ReLU(-lam)
        W1_0[m : 2 * m, self.s_lam] = -I_m
        W2_0[self.s_lam, m : 2 * m] = I_m
        # +ReLU(lam + alpha A u - alpha b)
        W1_0[2 * m : 3 * m, self.s_lam] = I_m
        W1_0[2 * m : 3 * m, self.s_u] = self.alpha * self.A
        W1_0[2 * m : 3 * m, self.s_b] = -self.alpha * I_m
        W2_0[self.s_lam, 2 * m : 3 * m] = I_m

        # Layer 1: Primal update (4d ReLUs)
        W1_1 = np.zeros((4 * d, dim), dtype=np.float64)
        W2_1 = np.zeros((dim, 4 * d), dtype=np.float64)
        I_d = np.eye(d)
        Q_inv_AT = self.Q_inv[:, None] * self.A.T
        Q_inv_mat = np.diag(self.Q_inv)

        if has_box:
            # +ReLU(l - u) - ReLU(u - l) + ReLU(u_tilde - l) - ReLU(u_tilde - h)
            W1_1[0:d, self.s_u] = -I_d
            W1_1[0:d, self.s_l] = I_d
            W2_1[self.s_u, 0:d] = I_d

            W1_1[d : 2 * d, self.s_u] = I_d
            W1_1[d : 2 * d, self.s_l] = -I_d
            W2_1[self.s_u, d : 2 * d] = -I_d

            W1_1[2 * d : 3 * d, self.s_lam] = -Q_inv_AT
            W1_1[2 * d : 3 * d, self.s_q] = -Q_inv_mat
            W1_1[2 * d : 3 * d, self.s_l] = -I_d
            W2_1[self.s_u, 2 * d : 3 * d] = I_d

            W1_1[3 * d : 4 * d, self.s_lam] = -Q_inv_AT
            W1_1[3 * d : 4 * d, self.s_q] = -Q_inv_mat
            W1_1[3 * d : 4 * d, self.s_h] = -I_d
            W2_1[self.s_u, 3 * d : 4 * d] = -I_d
        else:
            # Unconstrained primal: -ReLU(u) + ReLU(-u) + ReLU(u_tilde) - ReLU(-u_tilde)
            W1_1[0:d, self.s_u] = I_d
            W2_1[self.s_u, 0:d] = -I_d

            W1_1[d : 2 * d, self.s_u] = -I_d
            W2_1[self.s_u, d : 2 * d] = I_d

            W1_1[2 * d : 3 * d, self.s_lam] = -Q_inv_AT
            W1_1[2 * d : 3 * d, self.s_q] = -Q_inv_mat
            W2_1[self.s_u, 2 * d : 3 * d] = I_d

            W1_1[3 * d : 4 * d, self.s_lam] = Q_inv_AT
            W1_1[3 * d : 4 * d, self.s_q] = Q_inv_mat
            W2_1[self.s_u, 3 * d : 4 * d] = -I_d

        self.W1_0, self.W2_0 = W1_0, W2_0
        self.W1_1, self.W2_1 = W1_1, W2_1

    def count_nnz(self) -> int:
        return int(
            np.count_nonzero(self.W1_0)
            + np.count_nonzero(self.W2_0)
            + np.count_nonzero(self.W1_1)
            + np.count_nonzero(self.W2_1)
        )

    def theoretical_nnz(self) -> int:
        nnz_A = int(np.count_nonzero(self.A))
        if self.has_box:
            return 3 * nnz_A + 12 * self.d + 7 * self.m
        return 3 * nnz_A + 8 * self.d + 7 * self.m

    def forward_layer0(self, z: np.ndarray) -> np.ndarray:
        return z + self.W2_0 @ relu(self.W1_0 @ z)

    def forward_layer1(self, z: np.ndarray) -> np.ndarray:
        return z + self.W2_1 @ relu(self.W1_1 @ z)

    def solve(
        self,
        q: np.ndarray,
        b: np.ndarray,
        l: np.ndarray,
        h: np.ndarray,
        K: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        z = np.zeros(4 * self.d + 2 * self.m, dtype=np.float64)
        z[self.s_q] = q
        z[self.s_b] = b
        z[self.s_l] = l
        z[self.s_h] = h
        # Initialize u^(0) = u(lam^(0) = 0) using Layer 1 directly
        z = self.forward_layer1(z)

        u_traj = [z[self.s_u].copy()]
        lam_traj = [z[self.s_lam].copy()]
        for _ in range(K):
            z = self.forward_layer0(z)
            z = self.forward_layer1(z)
            u_traj.append(z[self.s_u].copy())
            lam_traj.append(z[self.s_lam].copy())
        return np.asarray(u_traj), np.asarray(lam_traj)


class CompiledCoupledBoxPGNet:
    """Exact 18d + 6 NNZ Looped ReLU solver for Theorem 2 Part 2 coupled QP Q = I + gamma 1 1^T on [-1, 1]^d."""

    def __init__(self, d: int, gamma: float) -> None:
        self.d = d
        self.gamma = float(gamma)
        self.mu = 1.0
        self.L = 1.0 + self.gamma * d
        self.eta = 2.0 / (self.mu + self.L)
        self.rho = (self.L - self.mu) / (self.L + self.mu)

        dim = 2 * d + 1  # z = [u (d); q (d); s (1)]
        s_u = slice(0, d)
        s_q = slice(d, 2 * d)
        idx_s = 2 * d

        # Sub-layer 0: s <- sum(u) via 4 ReLUs (2d + 6 NNZ)
        W1_0 = np.zeros((4, dim), dtype=np.float64)
        W2_0 = np.zeros((dim, 4), dtype=np.float64)
        W1_0[0, idx_s] = 1.0
        W2_0[idx_s, 0] = -1.0
        W1_0[1, idx_s] = -1.0
        W2_0[idx_s, 1] = 1.0
        W1_0[2, s_u] = 1.0
        W2_0[idx_s, 2] = 1.0
        W1_0[3, s_u] = -1.0
        W2_0[idx_s, 3] = -1.0

        # Sub-layer 1: u <- Pi_{[-1, 1]}((1 - eta)u - eta*gamma*s - eta*q) via 4d ReLUs (16d NNZ)
        W1_1 = np.zeros((4 * d, dim), dtype=np.float64)
        b1_1 = np.zeros(4 * d, dtype=np.float64)
        W2_1 = np.zeros((dim, 4 * d), dtype=np.float64)
        I_d = np.eye(d)

        # +ReLU(-1 - u)
        W1_1[0:d, s_u] = -I_d
        b1_1[0:d] = -1.0
        W2_1[s_u, 0:d] = I_d

        # -ReLU(u + 1)
        W1_1[d : 2 * d, s_u] = I_d
        b1_1[d : 2 * d] = 1.0
        W2_1[s_u, d : 2 * d] = -I_d

        # +ReLU((1-eta)u - eta*gamma*s - eta*q + 1)
        W1_1[2 * d : 3 * d, s_u] = (1.0 - self.eta) * I_d
        W1_1[2 * d : 3 * d, idx_s] = -self.eta * self.gamma
        W1_1[2 * d : 3 * d, s_q] = -self.eta * I_d
        b1_1[2 * d : 3 * d] = 1.0
        W2_1[s_u, 2 * d : 3 * d] = I_d

        # -ReLU((1-eta)u - eta*gamma*s - eta*q - 1)
        W1_1[3 * d : 4 * d, s_u] = (1.0 - self.eta) * I_d
        W1_1[3 * d : 4 * d, idx_s] = -self.eta * self.gamma
        W1_1[3 * d : 4 * d, s_q] = -self.eta * I_d
        b1_1[3 * d : 4 * d] = -1.0
        W2_1[s_u, 3 * d : 4 * d] = -I_d

        self.W1_0, self.W2_0 = W1_0, W2_0
        self.W1_1, self.b1_1, self.W2_1 = W1_1, b1_1, W2_1

    def count_nnz(self) -> int:
        return int(
            np.count_nonzero(self.W1_0)
            + np.count_nonzero(self.W2_0)
            + np.count_nonzero(self.W1_1)
            + np.count_nonzero(self.b1_1)
            + np.count_nonzero(self.W2_1)
        )

    def solve(self, q: np.ndarray, K: int, u0: np.ndarray | None = None) -> np.ndarray:
        z = np.zeros(2 * self.d + 1, dtype=np.float64)
        if u0 is not None:
            z[: self.d] = u0
        z[self.d : 2 * self.d] = q
        for _ in range(K):
            z = z + self.W2_0 @ relu(self.W1_0 @ z)
            z = z + self.W2_1 @ relu(self.W1_1 @ z + self.b1_1)
        return z[: self.d].copy()


def build_inscribed_elliptic_cone(mu_x: float, mu_y: float, p: int) -> np.ndarray:
    """Construct p-facet inscribed polyhedral friction cone A_cone u <= 0 for u = [u_x, u_y, u_n]."""
    angles = 2.0 * np.pi * np.arange(p) / p
    c_pi = math.cos(math.pi / p)
    A = np.zeros((p, 3), dtype=np.float64)
    A[:, 0] = np.cos(angles) / mu_x
    A[:, 1] = np.sin(angles) / mu_y
    A[:, 2] = -c_pi
    return A


def build_sparse_constraints(d: int, m: int, s_A: int = 2, seed: int = 0) -> np.ndarray:
    """Build deterministic s_A-row-sparse constraint matrix A in R^{m x d}."""
    rng = np.random.default_rng(seed)
    A = np.zeros((m, d), dtype=np.float64)
    k = min(s_A, d)
    for i in range(m):
        cols = [(i + j) % d for j in range(k)]
        vals = rng.uniform(0.4, 1.2, size=k) * rng.choice([-1.0, 1.0], size=k)
        A[i, cols] = vals
    return A


# =============================================================================
# Verification 1: Theorem 1 (Exact Compilation, Contraction, NNZ Scaling, Cone)
# =============================================================================
def verify_theorem1() -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    K_max = 32
    violations = 0

    # --- 1a. Box-PG across d in {2, 4, 8, 16, 32} ---
    box_results: List[Dict[str, Any]] = []
    for d in [2, 4, 8, 16, 32]:
        # Sparse tridiagonal SPD Q
        diag = rng.uniform(2.0, 5.0, size=d)
        off = rng.uniform(-0.35, 0.35, size=d - 1)
        Q = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
        q = rng.uniform(-4.0, 4.0, size=d)
        l = rng.uniform(-1.5, -0.5, size=d)
        h = rng.uniform(0.5, 1.5, size=d)
        u0 = rng.uniform(-3.0, 3.0, size=d)

        net = CompiledBoxPGNet(Q)
        u_star = solve_box_qp_exact(Q, q, l, h)
        traj_wsp = net.solve(u0, q, l, h, K_max)

        # Direct reference PG trajectory
        u_pg = u0.copy()
        traj_pg = [u_pg.copy()]
        for _ in range(K_max):
            u_pg = np.clip(u_pg - net.eta * (Q @ u_pg + q), l, h)
            traj_pg.append(u_pg.copy())
        traj_pg = np.asarray(traj_pg)

        compile_err = float(np.max(np.abs(traj_wsp - traj_pg)))
        box_viol = float(np.max(np.maximum(0.0, np.maximum(l - traj_wsp[1:], traj_wsp[1:] - h))))

        init_err = float(np.linalg.norm(u0 - u_star))
        errs = [float(np.linalg.norm(traj_wsp[k] - u_star)) for k in range(K_max + 1)]
        bounds = [float((net.rho**k) * init_err) for k in range(K_max + 1)]
        max_bound_margin = max(errs[k] - bounds[k] for k in range(1, K_max + 1))

        ok = (
            compile_err < 1e-12
            and box_viol < 1e-13
            and max_bound_margin <= 1e-11
            and net.count_nnz() == net.theoretical_nnz()
        )
        if not ok:
            violations += 1
        box_results.append(
            {
                "d": d,
                "nnz_actual": net.count_nnz(),
                "nnz_formula": net.theoretical_nnz(),
                "rho_pg": net.rho,
                "max_compile_err": compile_err,
                "max_box_viol": box_viol,
                "err_k1": errs[1],
                "err_k8": errs[8],
                "err_k16": errs[16],
                "err_k32": errs[32],
                "bound_k32": bounds[32],
                "max_bound_excess": max_bound_margin,
                "passed": ok,
            }
        )

    # --- 1b. Dual-PG Full-Row-Rank (m <= d, A4) ---
    dpg_fullrank_results: List[Dict[str, Any]] = []
    for d, m in [(4, 2), (8, 4), (16, 8), (32, 16)]:
        Q_diag = rng.uniform(1.5, 3.5, size=d)
        # Sparse row-orthogonal / full-row-rank A (2 nonzeros per row on disjoint blocks)
        A = np.zeros((m, d), dtype=np.float64)
        for i in range(m):
            A[i, 2 * i] = rng.uniform(0.7, 1.2)
            A[i, 2 * i + 1] = rng.uniform(-0.8, 0.8)
        u_slater = np.zeros(d)
        b = A @ u_slater + rng.uniform(0.2, 0.8, size=m)
        # Push unconstrained optimum outside several constraints so duals are strictly active
        q = -Q_diag * rng.uniform(1.2, 2.5, size=d)

        M = A @ np.diag(1.0 / Q_diag) @ A.T
        eigs_M = np.linalg.eigvalsh(M)
        mu_d, L_d = float(eigs_M[0]), float(eigs_M[-1])
        alpha = 2.0 / (mu_d + L_d)
        rho_dual = (L_d - mu_d) / (L_d + mu_d)
        mu = float(np.min(Q_diag))
        AQ_norm = float(np.linalg.norm(A / np.sqrt(Q_diag)[None, :], ord=2))

        net = CompiledDualPGNet(Q_diag, A, alpha=alpha, has_box=False)
        l_dummy = np.full(d, -1e6)
        h_dummy = np.full(d, 1e6)
        u_wsp, lam_wsp = net.solve(q, b, l_dummy, h_dummy, K_max)
        u_star, lam_star = solve_constrained_qp_exact(Q_diag, q, A, b, l=None, h=None)

        # Direct DPG reference check
        lam_ref = np.zeros(m)
        u_ref0 = -(1.0 / Q_diag) * q
        u_refs, lam_refs = [u_ref0], [lam_ref.copy()]
        for _ in range(K_max):
            lam_ref = relu(lam_ref + alpha * (A @ u_refs[-1] - b))
            u_ref = -(1.0 / Q_diag) * (q + A.T @ lam_ref)
            u_refs.append(u_ref)
            lam_refs.append(lam_ref.copy())
        compile_err = max(
            float(np.max(np.abs(u_wsp - np.asarray(u_refs)))),
            float(np.max(np.abs(lam_wsp - np.asarray(lam_refs)))),
        )

        # Natural KKT residual at each k
        r_kkt = [
            float(np.linalg.norm(lam_wsp[k] - relu(lam_wsp[k] + alpha * (A @ u_wsp[k] - b))) / alpha)
            for k in range(K_max + 1)
        ]
        prim_viol = [float(np.linalg.norm(relu(A @ u_wsp[k] - b))) for k in range(K_max + 1)]
        lam_err0 = float(np.linalg.norm(lam_wsp[0] - lam_star))

        dual_excess = max(
            float(np.linalg.norm(lam_wsp[k] - lam_star)) - (rho_dual**k) * lam_err0
            for k in range(1, K_max + 1)
        )
        primal_excess = max(
            float(np.linalg.norm(u_wsp[k] - u_star)) - (AQ_norm / math.sqrt(mu)) * (rho_dual**k) * lam_err0
            for k in range(1, K_max + 1)
        )
        kkt_excess = max(r_kkt[k] - (rho_dual**k) * r_kkt[0] for k in range(1, K_max + 1))
        viol_excess = max(prim_viol[k] - r_kkt[k] for k in range(1, K_max + 1))

        ok = (
            compile_err < 1e-11
            and dual_excess <= 1e-10
            and primal_excess <= 1e-10
            and kkt_excess <= 1e-10
            and viol_excess <= 1e-12
            and net.count_nnz() == net.theoretical_nnz()
        )
        if not ok:
            violations += 1
        dpg_fullrank_results.append(
            {
                "d": d,
                "m": m,
                "nnz_actual": net.count_nnz(),
                "nnz_formula": net.theoretical_nnz(),
                "rho_dual": rho_dual,
                "max_compile_err": compile_err,
                "kkt_k0": r_kkt[0],
                "kkt_k8": r_kkt[8],
                "kkt_k16": r_kkt[16],
                "kkt_k32": r_kkt[32],
                "dual_bound_excess": dual_excess,
                "primal_bound_excess": primal_excess,
                "kkt_bound_excess": kkt_excess,
                "passed": ok,
            }
        )

    # --- 1c. General m > d + Box + Inscribed Elliptic Friction Cone ---
    cone_results: List[Dict[str, Any]] = []
    for p in [8, 16]:
        mu_x, mu_y = 0.6, 0.45
        A_cone = build_inscribed_elliptic_cone(mu_x, mu_y, p)
        Q_diag = np.array([1.2, 1.5, 1.0], dtype=np.float64)
        q = np.array([-3.2, -2.1, -2.5], dtype=np.float64)
        b_cone = np.zeros(p, dtype=np.float64)
        l_box = np.array([-5.0, -5.0, 0.5], dtype=np.float64)
        h_box = np.array([5.0, 5.0, 4.0], dtype=np.float64)
        L_d = float(np.linalg.norm(A_cone / np.sqrt(Q_diag)[None, :], ord=2) ** 2)
        alpha = 1.0 / L_d

        net = CompiledDualPGNet(Q_diag, A_cone, alpha=alpha, has_box=True)
        u_wsp, lam_wsp = net.solve(q, b_cone, l_box, h_box, K_max)
        u_star, lam_star = solve_constrained_qp_exact(Q_diag, q, A_cone, b_cone, l=l_box, h=h_box)
        psi_star = dual_objective(lam_star, Q_diag, q, A_cone, b_cone, l=l_box, h=h_box)
        mu = float(np.min(Q_diag))

        # Check all general A1-A2 inequalities at every k = 1..32
        primal_gap_excess = -np.inf
        kkt_gap_excess = -np.inf
        rate_1_over_k_excess = -np.inf
        box_viol = float(np.max(np.maximum(0.0, np.maximum(l_box - u_wsp[1:], u_wsp[1:] - h_box))))
        dist0 = float(np.linalg.norm(lam_wsp[0] - lam_star))
        psi_vals = [dual_objective(lam_wsp[k], Q_diag, q, A_cone, b_cone, l=l_box, h=h_box) for k in range(K_max + 1)]
        for k in range(1, K_max + 1):
            gap = max(0.0, psi_vals[k] - psi_star)
            u_err = float(np.linalg.norm(u_wsp[k] - u_star))
            r_k = float(np.linalg.norm(lam_wsp[k] - relu(lam_wsp[k] + alpha * (A_cone @ u_wsp[k] - b_cone))) / alpha)
            primal_gap_excess = max(primal_gap_excess, u_err - math.sqrt(2.0 * gap / mu))
            kkt_gap_excess = max(kkt_gap_excess, r_k - math.sqrt(2.0 * L_d * gap))
            rate_1_over_k_excess = max(rate_1_over_k_excess, (psi_vals[k] - psi_star) - L_d * (dist0**2) / (2.0 * k))

        # True smooth elliptic cone check at u_star
        elliptic_lhs = math.sqrt((u_star[0] / mu_x) ** 2 + (u_star[1] / mu_y) ** 2)
        elliptic_viol = max(0.0, elliptic_lhs - u_star[2])
        tightness_gap = 1.0 - math.cos(math.pi / p)
        tightness_bound = (math.pi**2) / (2.0 * p * p)

        ok = (
            box_viol < 1e-13
            and elliptic_viol <= 1e-10
            and tightness_gap <= tightness_bound + 1e-15
            and primal_gap_excess <= 1e-7
            and kkt_gap_excess <= 1e-6
            and rate_1_over_k_excess <= 1e-10
            and net.count_nnz() == net.theoretical_nnz()
        )
        if not ok:
            violations += 1
        cone_results.append(
            {
                "p_facets": p,
                "nnz_actual": net.count_nnz(),
                "nnz_formula": net.theoretical_nnz(),
                "elliptic_cone_viol": elliptic_viol,
                "tightness_gap": tightness_gap,
                "tightness_bound": tightness_bound,
                "primal_gap_excess": float(primal_gap_excess),
                "kkt_gap_excess": float(kkt_gap_excess),
                "rate_1_over_k_excess": float(rate_1_over_k_excess),
                "passed": ok,
            }
        )

    # --- 1d. Full NNZ Scaling Grid d in {2,4,8,16,32} x m in {2,4,8,16} ---
    nnz_grid: List[Dict[str, Any]] = []
    s_A = 2
    for d in [2, 4, 8, 16, 32]:
        for m in [2, 4, 8, 16]:
            Q_diag = np.ones(d)
            A = build_sparse_constraints(d, m, s_A=s_A, seed=100 * d + m)
            net = CompiledDualPGNet(Q_diag, A, alpha=0.1, has_box=True)
            actual = net.count_nnz()
            exact_formula = net.theoretical_nnz()
            upper_bound = 12 * d + (3 * s_A + 7) * m
            lower_bound = d + m
            ok = (actual == exact_formula) and (lower_bound <= actual <= upper_bound)
            if not ok:
                violations += 1
            nnz_grid.append(
                {
                    "d": d,
                    "m": m,
                    "nnz_A": int(np.count_nonzero(A)),
                    "nnz_actual": actual,
                    "nnz_exact_formula": exact_formula,
                    "nnz_upper_O_d_plus_m": upper_bound,
                    "nnz_lower_omega_d_plus_m": lower_bound,
                    "passed": ok,
                }
            )

    # --- 1e. m > d: Dual-PG loses its contraction factor; over-relaxed ADMM bounds instead ---
    overconstrained = admm_overconstrained.verify_overconstrained()
    violations += int(not overconstrained["passed"])

    return {
        "theorem": "Theorem 1 (Exact Analytical Compilation & Geometric Contraction)",
        "violations": violations,
        "passed": violations == 0,
        "box_pg": box_results,
        "dual_pg_full_rank": dpg_fullrank_results,
        "elliptic_cone_overconstrained": cone_results,
        "nnz_scaling_grid": nnz_grid,
        "overconstrained_m_gt_d": overconstrained,
    }


# =============================================================================
# Verification 2: Theorem 2 (NNZ Bounds, Depth-2 and Smooth Separation, GD Controls)
# =============================================================================
def verify_theorem2() -> Dict[str, Any]:
    violations = 0

    # --- 2a. Coordinate-sensitivity Omega(d + m) verification ---
    d_test, m_test = 6, 4
    Q_diag = np.array([1.2, 1.5, 1.8, 2.0, 1.3, 1.7])
    L_val = float(np.max(Q_diag))
    A = np.zeros((m_test, d_test))
    for i in range(m_test):
        A[i, i] = 1.0
        A[i, (i + 1) % d_test] = 0.25
    r_ball = 0.2
    q_inv_norm_ratios = [
        float(np.linalg.norm(A[i] / Q_diag) / float(np.dot(A[i], A[i] / Q_diag)))
        for i in range(m_test)
    ]
    eps0 = r_ball * min(1.0 / L_val, min(q_inv_norm_ratios))
    min_q_shift = min(r_ball / float(Q_diag[j]) for j in range(d_test))
    min_b_shift = min(r_ball * ratio for ratio in q_inv_norm_ratios)
    coord_lb_ok = (min_q_shift >= eps0 - 1e-12) and (min_b_shift >= eps0 - 1e-12)
    if not coord_lb_ok:
        violations += 1

    # --- 2b. Exponential Depth-2 Facet Separation (d in {2,3,4,5,6}, gamma = 0.5) ---
    gamma = 0.5
    facet_results: List[Dict[str, Any]] = []
    for d in [2, 3, 4, 5, 6]:
        Q = np.eye(d) + gamma * np.ones((d, d))
        l_box = -np.ones(d)
        h_box = np.ones(d)
        expected_facets = d * (2 ** (d - 1))
        normals: List[np.ndarray] = []
        max_jac_err = 0.0
        min_jump_norm = float("inf")
        jump_lower_bound = 1.0 / (1.0 + gamma)

        # Enumerate ALL d * 2^{d-1} pairs (F, i) with i in F subset {0..d-1}
        for mask in range(1, 1 << d):
            F_idx = [j for j in range(d) if (mask >> j) & 1]
            k = len(F_idx)
            for i in F_idx:
                u_star = np.ones(d)
                lam_plus = np.ones(d)
                for j in F_idx:
                    lam_plus[j] = 0.0
                    if j != i:
                        u_star[j] = 0.0
                q_pt = -(Q @ u_star + lam_plus)

                # Analytical normal n(F, i) and exact rank-1 Jacobian jump
                n_vec = np.zeros(d)
                n_vec[F_idx] = -gamma / (1.0 + gamma * k)
                n_vec[i] += 1.0
                n_unit = n_vec / np.linalg.norm(n_vec)
                normals.append(n_unit)

                dJ_exact = ((1.0 + gamma * k) / (1.0 + gamma * (k - 1))) * np.outer(n_vec, n_vec)
                jump_norm = float(np.linalg.norm(dJ_exact, ord=2))
                min_jump_norm = min(min_jump_norm, jump_norm)

                # Finite-difference Jacobian on the free side vs saturated side of the facet
                eps_shift = 1e-3 / (1.0 + gamma * d)
                eps_fd = 1e-6 / (1.0 + gamma * d)
                q_free = q_pt + eps_shift * n_unit
                q_sat = q_pt - eps_shift * n_unit

                J_free = np.zeros((d, d))
                J_sat = np.zeros((d, d))
                for col in range(d):
                    e_c = np.zeros(d)
                    e_c[col] = eps_fd
                    J_free[:, col] = (
                        solve_box_qp_exact(Q, q_free + e_c, l_box, h_box, check=False)
                        - solve_box_qp_exact(Q, q_free - e_c, l_box, h_box, check=False)
                    ) / (2.0 * eps_fd)
                    J_sat[:, col] = (
                        solve_box_qp_exact(Q, q_sat + e_c, l_box, h_box, check=False)
                        - solve_box_qp_exact(Q, q_sat - e_c, l_box, h_box, check=False)
                    ) / (2.0 * eps_fd)
                dJ_num = J_sat - J_free
                max_jac_err = max(max_jac_err, float(np.linalg.norm(dJ_num - dJ_exact, ord=2)))

        # Check pairwise non-collinearity across all d * 2^{d-1} normals
        N_mat = np.asarray(normals)
        gram = np.abs(N_mat @ N_mat.T)
        np.fill_diagonal(gram, 0.0)
        max_abs_cos = float(np.max(gram))

        # Check compiled WSP looped network NNZ = 18d + 6 and accuracy
        wsp_net = CompiledCoupledBoxPGNet(d, gamma)
        q_rand = np.linspace(-2.0, 2.0, d)
        K_test = int(math.ceil(math.log(1e-10 / (2.0 * math.sqrt(d))) / math.log(wsp_net.rho))) + 5
        u_wsp = wsp_net.solve(q_rand, K=K_test)
        u_ref = solve_box_qp_exact(Q, q_rand, l_box, h_box)
        wsp_err = float(np.linalg.norm(u_wsp - u_ref))

        ok = (
            len(normals) == expected_facets
            and max_abs_cos < 1.0 - 1e-4
            and max_jac_err < 1e-5
            and min_jump_norm >= jump_lower_bound - 1e-12
            and wsp_net.count_nnz() == 18 * d + 6
            and wsp_err < 1e-8
        )
        if not ok:
            violations += 1
        facet_results.append(
            {
                "d": d,
                "depth2_min_width_d_2pow_dm1": expected_facets,
                "wsp_nnz_18d_plus_6": wsp_net.count_nnz(),
                "separation_ratio_W_over_NNZ": expected_facets / wsp_net.count_nnz(),
                "max_pairwise_abs_cosine": max_abs_cos,
                "max_jacobian_jump_err": max_jac_err,
                "min_jump_norm": min_jump_norm,
                "jump_norm_lower_bound": jump_lower_bound,
                "wsp_qp_err": wsp_err,
                "passed": ok,
            }
        )

    # --- 2c. Sharp C2 Kink Violation Bound eps >= (Delta s)^2 / (16 M_2) ---
    c2_results: List[Dict[str, Any]] = []
    for ds in [1.0, 2.0]:
        for M2 in [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
            h_star = ds / (2.0 * M2)
            delta = 1.5 * h_star
            ts = np.linspace(-delta, delta, 4001)
            phi_star = np.where(ts <= 0.0, ds * ts, 0.0)
            bound = (ds**2) / (16.0 * M2)

            # 1) Exact extremal quadratic spline (achieves equality!)
            phi_ext = np.where(
                ts < -h_star,
                ds * ts + bound,
                np.where(
                    ts <= h_star,
                    ds * ts - 0.5 * M2 * (ts + h_star) ** 2 + bound,
                    bound,
                ),
            )
            err_ext = float(np.max(np.abs(phi_ext - phi_star)))

            # 2) Softplus smooth surrogate with max |phi''| = ds * beta / 4 = M2 => beta = 4 M2 / ds
            beta = 4.0 * M2 / ds
            # phi_sp(t) = -ds/beta * log(1 + exp(-beta t)) has phi_sp''(t) = -ds * beta * sig(beta t)(1-sig(beta t))
            # Shift vertically by optimal constant to minimize L_inf error on [-delta, delta]
            raw_sp = -(ds / beta) * np.logaddexp(0.0, -beta * ts)
            diff_sp = raw_sp - phi_star
            err_sp = 0.5 * float(np.max(diff_sp) - np.min(diff_sp))

            # 3) Tanh-integral smooth surrogate: phi_th'(t) = 0.5*ds*(1 - tanh(a t)), max|phi''| = 0.5*ds*a = M2 => a = 2 M2 / ds
            a = 2.0 * M2 / ds
            raw_th = 0.5 * ds * (ts - (1.0 / a) * np.log(np.cosh(np.clip(a * ts, -50.0, 50.0))))
            # Stable log(cosh(x)) = |x| + log(1 + exp(-2|x|)) - log(2)
            ax = np.abs(a * ts)
            log_cosh = ax + np.log1p(np.exp(-2.0 * ax)) - math.log(2.0)
            raw_th = 0.5 * ds * (ts - log_cosh / a)
            diff_th = raw_th - phi_star
            err_th = 0.5 * float(np.max(diff_th) - np.min(diff_th))

            ok = (
                abs(err_ext - bound) < 1e-11
                and err_sp >= bound - 1e-12
                and err_th >= bound - 1e-12
            )
            if not ok:
                violations += 1
            c2_results.append(
                {
                    "delta_s": ds,
                    "M2": M2,
                    "theoretical_lower_bound": bound,
                    "extremal_spline_err": err_ext,
                    "softplus_optimal_err": err_sp,
                    "tanh_integral_optimal_err": err_th,
                    "passed": ok,
                }
            )

    # --- 2d. Controls outside the theorem: GD on small and looped networks, default initialisation ---
    # These are measurements. They do not count as verified inequalities and cannot fail the run.
    clamp = looped_gd_control.minimal_clamp_training(lr=3e-2)
    clamp_slow = looped_gd_control.minimal_clamp_training(lr=1e-2)
    looped = looped_gd_control.looped_gd_control(CompiledCoupledBoxPGNet(4, gamma))

    return {
        "theorem": "Theorem 2 (Minimal NNZ Complexity & Architectural Separation from Depth-2 and Smooth Policies)",
        "violations": violations,
        "passed": violations == 0,
        "coord_sensitivity_lb": {
            "eps0": eps0,
            "min_q_shift": min_q_shift,
            "min_b_shift": min_b_shift,
            "passed": coord_lb_ok,
        },
        "exponential_facet_separation": facet_results,
        "c2_kink_lower_bound": c2_results,
        "gd_dead_relu_basin": {**clamp, "lower_learning_rate": clamp_slow},  # key kept for existing readers
        "default_init_dead_relus": looped_gd_control.default_init_dead_relus(),
        "looped_gd_control": looped,
    }


# =============================================================================
# Verification 3: Theorem 3 (Sound Certification Complexity & 0% False-Safe)
# =============================================================================
def ibp_affine(
    lo: np.ndarray, hi: np.ndarray, W: np.ndarray, b: np.ndarray | None = None
) -> Tuple[np.ndarray, np.ndarray]:
    Wp = np.maximum(W, 0.0)
    Wm = np.minimum(W, 0.0)
    y_lo = Wp @ lo + Wm @ hi
    y_hi = Wp @ hi + Wm @ lo
    if b is not None:
        y_lo = y_lo + b
        y_hi = y_hi + b
    return y_lo, y_hi


def verify_theorem3() -> Dict[str, Any]:
    rng = np.random.default_rng(7)
    violations = 0

    # --- 3a. Naive Monolithic IBP (2^K blowup) vs Circuit-Aware Symbolic IBP (Eq. 9) ---
    ibp_results: List[Dict[str, Any]] = []
    K_max = 16
    for d in [2, 4, 8, 16]:
        Q_diag = rng.uniform(1.5, 3.5, size=d)
        Q = np.diag(Q_diag)
        mu, L = float(np.min(Q_diag)), float(np.max(Q_diag))
        eta = 1.0 / L  # ensures I - eta Q >= 0 entrywise (Theorem 3 Eq. 9)
        net = CompiledBoxPGNet(Q)
        # Override step size to eta = 1/L for Eq. (9) non-negative matrix check
        W_P = np.eye(d) - eta * Q

        # Build exact compiled W1, W2 at eta = 1/L
        I_d = np.eye(d)
        W1 = np.zeros((4 * d, 4 * d))
        W2 = np.zeros((4 * d, 4 * d))
        W1[0:d, 0:d], W1[0:d, 2 * d : 3 * d], W2[0:d, 0:d] = -I_d, I_d, I_d
        W1[d : 2 * d, 0:d], W1[d : 2 * d, 2 * d : 3 * d], W2[0:d, d : 2 * d] = I_d, -I_d, -I_d
        W1[2 * d : 3 * d, 0:d], W1[2 * d : 3 * d, d : 2 * d], W1[2 * d : 3 * d, 2 * d : 3 * d] = W_P, -eta * I_d, -I_d
        W2[0:d, 2 * d : 3 * d] = I_d
        W1[3 * d : 4 * d, 0:d], W1[3 * d : 4 * d, d : 2 * d], W1[3 * d : 4 * d, 3 * d : 4 * d] = W_P, -eta * I_d, -I_d
        W2[0:d, 3 * d : 4 * d] = -I_d

        # Perturbation box around nominal (u0, q, l, h)
        u0_c = rng.uniform(0.3, 0.8, size=d)
        q_c = rng.uniform(-1.5, -0.5, size=d)
        l_c = np.full(d, -1.0)
        h_c = np.full(d, 1.2)
        eps_u, eps_q, eps_l, eps_h = 0.05, 0.04, 0.01, 0.01

        z_lo = np.concatenate([u0_c - eps_u, q_c - eps_q, l_c - eps_l, h_c - eps_h])
        z_hi = np.concatenate([u0_c + eps_u, q_c + eps_q, l_c + eps_l, h_c + eps_h])

        # Naive monolithic IBP: evaluates z + W2 @ ReLU(W1 @ z) without collapsing 2-ReLU zeroing
        n_lo, n_hi = z_lo.copy(), z_hi.copy()
        naive_widths = [float(np.max(n_hi[:d] - n_lo[:d]))]
        for _ in range(K_max):
            pre_lo, pre_hi = ibp_affine(n_lo, n_hi, W1)
            r_lo, r_hi = relu(pre_lo), relu(pre_hi)
            du_lo, du_hi = ibp_affine(r_lo, r_hi, W2)
            n_lo = n_lo + du_lo
            n_hi = n_hi + du_hi
            naive_widths.append(float(np.max(n_hi[:d] - n_lo[:d])))

        # Circuit-Aware Symbolic IBP: collapses verified 2-ReLU zeroing + monotone box clip
        u_lo, u_hi = z_lo[:d].copy(), z_hi[:d].copy()
        q_lo, q_hi = z_lo[d : 2 * d], z_hi[d : 2 * d]
        l_lo, l_hi = z_lo[2 * d : 3 * d], z_hi[2 * d : 3 * d]
        h_lo, h_hi = z_lo[3 * d : 4 * d], z_hi[3 * d : 4 * d]

        sym_widths = [float(np.max(u_hi - u_lo))]
        eq9_excess = -np.inf
        w0_vec = u_hi - u_lo
        dq_vec = q_hi - q_lo
        dl_vec = l_hi - l_lo
        dh_vec = h_hi - h_lo

        for k in range(1, K_max + 1):
            t_lo = W_P @ u_lo - eta * q_hi  # W_P >= 0, -eta < 0
            t_hi = W_P @ u_hi - eta * q_lo
            u_lo = np.clip(t_lo, l_lo, h_lo)
            u_hi = np.clip(t_hi, l_hi, h_hi)
            w_k = u_hi - u_lo
            sym_widths.append(float(np.max(w_k)))
            # Exact sharper Eq. (9) bound via translation equivariance of clip:
            # w_k <= (1 - eta*mu)^k w0 + max(dq / mu, dl, dh)
            B_vec = np.maximum(dq_vec / mu, np.maximum(dl_vec, dh_vec))
            rhs_exact = ((1.0 - eta * mu) ** k) * w0_vec + B_vec
            eq9_excess = max(eq9_excess, float(np.max(w_k - rhs_exact)))

        # Soundness Monte Carlo + extreme corners (1,000 samples)
        false_safe_count = 0
        n_mc = 1000
        for s in range(n_mc):
            if s < 100:
                bits = rng.integers(0, 2, size=4 * d)
                z_s = np.where(bits == 0, z_lo, z_hi)
            else:
                z_s = rng.uniform(z_lo, z_hi)
            for _ in range(K_max):
                z_s = z_s + W2 @ relu(W1 @ z_s)
            if np.any(z_s[:d] < u_lo - 1e-12) or np.any(z_s[:d] > u_hi + 1e-12):
                false_safe_count += 1

        naive_blowup_ratio = naive_widths[K_max] / naive_widths[0]
        ok = (
            false_safe_count == 0
            and naive_blowup_ratio >= (2.0**K_max) * 0.99
            and sym_widths[K_max] < 10.0 * sym_widths[0]
            and eq9_excess <= 1e-12
        )
        if not ok:
            violations += 1
        ibp_results.append(
            {
                "d": d,
                "K": K_max,
                "naive_width_k0": naive_widths[0],
                "naive_width_k16": naive_widths[K_max],
                "naive_blowup_ratio": naive_blowup_ratio,
                "symbolic_width_k16": sym_widths[K_max],
                "eq9_excess": float(eq9_excess),
                "mc_samples": n_mc,
                "false_safe_count": false_safe_count,
                "passed": ok,
            }
        )

    # --- 3b. Dual-PG Symbolic IBP Uniform Boundedness (Eq. 10) ---
    d_dp, m_dp = 8, 4
    Q_diag = np.full(d_dp, 2.0)
    A_orth = np.zeros((m_dp, d_dp))
    for i in range(m_dp):
        A_orth[i, 2 * i] = 1.0
        A_orth[i, 2 * i + 1] = 0.5
    M_dual = A_orth @ np.diag(1.0 / Q_diag) @ A_orth.T
    L_d = float(np.max(np.linalg.eigvalsh(M_dual)))
    alpha = 0.8 / L_d
    M_sym = np.abs(np.eye(m_dp) - alpha * M_dual)
    rho_msym = float(np.max(np.abs(np.linalg.eigvals(M_sym))))

    dq = np.full(d_dp, 0.04)
    db = np.full(m_dp, 0.02)
    q_c = np.full(d_dp, -2.5)
    b_c = np.full(m_dp, 0.5)
    l_lo, l_hi = np.zeros(m_dp), np.zeros(m_dp)
    # Propagate symbolic composed dual iteration for K = 32
    W_lin = np.eye(m_dp) - alpha * M_dual
    W_q = -alpha * A_orth @ np.diag(1.0 / Q_diag)
    b_lo, b_hi = b_c - 0.5 * db, b_c + 0.5 * db
    q_lo, q_hi = q_c - 0.5 * dq, q_c + 0.5 * dq
    K_dp = 32
    eq10_bound = np.linalg.solve(np.eye(m_dp) - M_sym, alpha * (np.abs(A_orth @ np.diag(1.0 / Q_diag)) @ dq + db))
    eq10_excess = -np.inf
    for _ in range(K_dp):
        t_lo, t_hi = ibp_affine(l_lo, l_hi, W_lin)
        tq_lo, tq_hi = ibp_affine(q_lo, q_hi, W_q)
        l_lo = relu(t_lo + tq_lo - alpha * b_hi)
        l_hi = relu(t_hi + tq_hi - alpha * b_lo)
        eq10_excess = max(eq10_excess, float(np.max((l_hi - l_lo) - eq10_bound)))

    # Soundness check on 500 samples
    dp_false_safe = 0
    for _ in range(500):
        qs = rng.uniform(q_lo, q_hi)
        bs = rng.uniform(b_lo, b_hi)
        ls = np.zeros(m_dp)
        for _ in range(K_dp):
            us = -(1.0 / Q_diag) * (qs + A_orth.T @ ls)
            ls = relu(ls + alpha * (A_orth @ us - bs))
        if np.any(ls < l_lo - 1e-12) or np.any(ls > l_hi + 1e-12):
            dp_false_safe += 1

    dp_ibp_ok = rho_msym < 1.0 and eq10_excess <= 1e-12 and dp_false_safe == 0
    if not dp_ibp_ok:
        violations += 1

    # --- 3c. Sensitivity-Driven 2D BaB Certification & Box Bound (Eq. 11) ---
    # Model compiled bilateral pressure safety: F(A_L, A_R) = 0.115 * 0.5*(A_L + A_R) + 0.01*sum(x_mon)
    # P(A_L, A_R, x_mon) = 1000 * 1.15 * F / min(A_L, A_R) <= P_gate = 147.13 kPa
    # Monotone coords x_mon in [0, 1]^8 (8 dims), coupled non-monotone coords (A_L, A_R) in [150, 250]^2 (d_eff = 2)
    P_gate = 147.13
    k_peak = 1.15
    c_cap = 0.112
    # Wait: check actual peak pressure at corner (A_L=150, A_R=250):
    # F = 0.112 * 200 + 0.08 = 22.48 => P = 1000 * 1.15 * 22.48 / 150 = 172.3 kPa (unsafe if averaged!)
    # With conservative min-area compiled cap F = 0.112 * min(A_L, A_R) + 0.08 * sum(x_mon):
    # Actually let's use coupled symmetric pad-area with narrow spread [160, 200]^2 so true max P < 147.13 kPa!
    # At (160, 200): F = 0.105 * 180 + 0.08 = 18.98 => P = 1150 * 18.98 / 160 = 136.42 kPa < 147.13 kPa!
    # While un-split box [160, 200]^2 IBP gives: F_hi = 0.105*200 + 0.08 = 21.08, A_lo = 160 => P_hi = 151.51 > 147.13!
    # So BaB MUST split along the 2 coupled dims (A_L, A_R) and needs ZERO splits on the 8 monotone dims!
    def eval_pressure_exact(AL: float, AR: float, x_mon: np.ndarray) -> float:
        F_val = 0.105 * 0.5 * (AL + AR) + 0.01 * float(np.sum(x_mon))
        return 1000.0 * k_peak * F_val / min(AL, AR)

    def eval_pressure_ibp(AL_lo: float, AL_hi: float, AR_lo: float, AR_hi: float) -> float:
        # Monotone dims maximized at x_mon = 1.0 (sum = 8)
        F_hi = 0.105 * 0.5 * (AL_hi + AR_hi) + 0.08
        A_lo = min(AL_lo, AR_lo)
        return 1000.0 * k_peak * F_hi / A_lo

    def run_2d_bab(AL_range: Tuple[float, float], AR_range: Tuple[float, float], p_limit: float) -> Tuple[str, int, float]:
        # Worst-first priority queue on 2D coupled box (AL, AR)
        import heapq

        ub0 = eval_pressure_ibp(AL_range[0], AL_range[1], AR_range[0], AR_range[1])
        heap = [(-ub0, AL_range[0], AL_range[1], AR_range[0], AR_range[1])]
        boxes_visited = 0
        worst_certified = 0.0
        x_mon_max = np.ones(8)
        while heap and boxes_visited < 2000:
            neg_ub, al0, al1, ar0, ar1 = heapq.heappop(heap)
            ub = -neg_ub
            boxes_visited += 1
            if ub <= p_limit:
                worst_certified = max(worst_certified, ub)
                continue
            # Check midpoint and corners for concrete falsification
            for al_c in (al0, 0.5 * (al0 + al1), al1):
                for ar_c in (ar0, 0.5 * (ar0 + ar1), ar1):
                    p_ex = eval_pressure_exact(al_c, ar_c, x_mon_max)
                    if p_ex > p_limit:
                        return "FALSIFIED", boxes_visited, p_ex
            # Split widest coupled dimension
            if (al1 - al0) >= (ar1 - ar0):
                mid = 0.5 * (al0 + al1)
                for b_al0, b_al1 in [(al0, mid), (mid, al1)]:
                    c_ub = eval_pressure_ibp(b_al0, b_al1, ar0, ar1)
                    heapq.heappush(heap, (-c_ub, b_al0, b_al1, ar0, ar1))
            else:
                mid = 0.5 * (ar0 + ar1)
                for b_ar0, b_ar1 in [(ar0, mid), (mid, ar1)]:
                    c_ub = eval_pressure_ibp(al0, al1, b_ar0, b_ar1)
                    heapq.heappush(heap, (-c_ub, al0, al1, b_ar0, b_ar1))
        return ("CERTIFIED_SAFE" if not heap else "UNKNOWN"), boxes_visited, worst_certified

    # Safe regime: [160, 200]^2 -> true max P at (160, 200) = 136.42 kPa, margin delta_safe = 10.71 kPa
    true_max_safe = eval_pressure_exact(160.0, 200.0, np.ones(8))
    delta_safe = P_gate - true_max_safe
    # Lipschitz over-approx gap constant L_gap <= d(P)/d(A_hi) + |d(P)/d(A_lo)| over [160, 200]^2
    # P_ub - P_mid <= (1150 * 0.105 / 160) * diam + (1150 * 21.08 / 160^2) * diam
    L_gap = (1150.0 * 0.105 / 160.0) + (1150.0 * 21.08 / (160.0**2))
    diam = 40.0
    s_req = math.ceil(L_gap * diam / delta_safe)
    # Tree nodes <= 2 * s^{d_eff} (leaves <= s^{d_eff})
    bab_box_bound = 2 * (s_req**2)
    status_safe, n_boxes_safe, cert_ub = run_2d_bab((160.0, 200.0), (160.0, 200.0), P_gate)

    # Unsafe regime: [140, 220]^2 -> true max P at (140, 220) > 147.13 kPa -> MUST falsify (0% false-safe!)
    status_unsafe, n_boxes_unsafe, witness_p = run_2d_bab((140.0, 220.0), (140.0, 220.0), P_gate)

    # Measured false-safe rate: points of the certified region whose exact pressure breaks the limit
    area = rng.uniform(160.0, 200.0, size=(20000, 2))
    area[:4] = [[160.0, 160.0], [160.0, 200.0], [200.0, 160.0], [200.0, 200.0]]
    mono = rng.uniform(0.0, 1.0, size=(20000, 8))
    mono[:4] = 1.0
    unsafe_points = sum(eval_pressure_exact(a[0], a[1], x) > P_gate for a, x in zip(area, mono))
    false_safe_rate = unsafe_points / len(area) if status_safe == "CERTIFIED_SAFE" else 0.0

    bab_ok = (
        status_safe == "CERTIFIED_SAFE"
        and unsafe_points == 0
        and cert_ub <= P_gate
        and n_boxes_safe <= bab_box_bound
        and status_unsafe == "FALSIFIED"
        and witness_p > P_gate
    )
    if not bab_ok:
        violations += 1

    return {
        "theorem": "Theorem 3 (Sound Pre-Deployment Certification Complexity)",
        "violations": violations,
        "passed": violations == 0,
        "box_ibp_vs_naive": ibp_results,
        "dual_pg_symbolic_ibp": {
            "d": d_dp,
            "m": m_dp,
            "K": K_dp,
            "rho_M_sym": rho_msym,
            "eq10_excess": float(eq10_excess),
            "false_safe_count": dp_false_safe,
            "passed": dp_ibp_ok,
        },
        "bab_2d_certification": {
            "ambient_input_dim": 10,
            "effective_coupled_dim": 2,
            "true_max_safe_kpa": true_max_safe,
            "delta_safe_kpa": delta_safe,
            "L_gap": L_gap,
            "theoretical_box_bound": bab_box_bound,
            "actual_boxes_safe": n_boxes_safe,
            "status_safe": status_safe,
            "certified_ub_kpa": cert_ub,
            "status_unsafe": status_unsafe,
            "falsified_witness_kpa": witness_p,
            "scope": "hand-written pressure formula, not a compiled network",
            "false_safe_samples": len(area),
            "false_safe_rate": false_safe_rate,
            "passed": bab_ok,
        },
    }


# =============================================================================
# Verification 4: Theorem 4 (Exact Zero-Forgetting Orthogonal Null-Space Comp.)
# =============================================================================
class BaseAndComposedGRU(nn.Module):
    """Standard nn.GRU + linear readout + tanh container matching ProprioGRUNet."""

    def __init__(self, n_in: int = 6, h_dim: int = 24, n_out: int = 3) -> None:
        super().__init__()
        self.h_dim = h_dim
        self.gru = nn.GRU(n_in, h_dim, batch_first=False)
        self.readout = nn.Linear(h_dim, n_out)

    def step(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out, h_next = self.gru(x_t.view(1, 1, -1), h_prev)
        act = torch.tanh(self.readout(out[0, 0]))
        return act, h_next


def verify_theorem4() -> Dict[str, Any]:
    torch.manual_seed(123)
    np.random.seed(123)
    violations = 0

    n_in, H, n_base, n_out = 6, 24, 8, 3
    base_net = BaseAndComposedGRU(n_in=n_in, h_dim=H, n_out=n_out).eval()
    with torch.no_grad():
        for p in base_net.parameters():
            p.zero_()
        # Populate base subspace h[0:8] with realistic learned weights; h[8:24] in exact joint null space
        for g in range(3):
            base_net.gru.weight_ih_l0[g * H : g * H + n_base, :].normal_(0.0, 0.35)
            base_net.gru.weight_hh_l0[g * H : g * H + n_base, :n_base].normal_(0.0, 0.25)
            base_net.gru.bias_ih_l0[g * H : g * H + n_base].normal_(0.0, 0.1)
        base_net.readout.weight[:, :n_base].normal_(0.0, 0.4)
        base_net.readout.bias.normal_(0.0, 0.05)

    # Extract joint right null-space N = ker(W_base) intersect ker(W_hh_base) via SVD
    W_base = base_net.readout.weight.detach().to(torch.float64).numpy()
    W_hh_base = base_net.gru.weight_hh_l0.detach().to(torch.float64).numpy()
    stacked = np.vstack([W_base, W_hh_base])
    _, S_vals, Vt = np.linalg.svd(stacked, full_matrices=True)
    rank = int(np.sum(S_vals > 1e-12))
    V_null = Vt[rank:, :].T  # shape [H, H - rank], orthonormal columns
    null_dim = V_null.shape[1]
    null_residual = float(np.linalg.norm(stacked @ V_null, ord=2))

    # Build composed net with orthogonal override in reserved null-space rows h[8:11] (r = 3 dims)
    # Using exact IEEE-754 float32 reset-gate silencing: trigger score g_u = 1000*(x[0] - 1.5) - 104
    # On base envelope x[0] <= 1.0 => g_u <= -604 <= -104 => sigmoid(g_u) == +0.0f bit-exactly!
    # On hazard region x[0] >= 2.0 => g_u >= +396 => sigmoid(g_u) == 1.0f => exact override!
    comp_net = BaseAndComposedGRU(n_in=n_in, h_dim=H, n_out=n_out).eval()
    comp_net.load_state_dict(base_net.state_dict())
    r_ov = 3
    ov_rows = slice(n_base, n_base + r_ov)
    # Desired override target in hazard region: u_ov = [0.35, -0.25, 0.40]
    u_ov_target = np.array([0.35, -0.25, 0.40], dtype=np.float32)
    with torch.no_grad():
        # Reset gate r_t[u] = sigmoid(1000 * x[0] - 1604) => 0.0f on x[0] <= 1.0, 1.0f on x[0] >= 2.0
        comp_net.gru.weight_ih_l0[ov_rows, 0] = 1000.0
        comp_net.gru.bias_ih_l0[ov_rows] = -1604.0
        # Update gate z_t[u] = sigmoid(-104) == 0.0f => h_t[u] = n_t[u]
        comp_net.gru.bias_ih_l0[H + n_base : H + n_base + r_ov] = -104.0
        # Candidate gate n_t[u] = tanh(0 + r_t[u] * b_hn[u]): choose b_hn so tanh(b_hn) = 0.5 => b_hn = atanh(0.5)
        b_hn_val = float(np.arctanh(0.5))
        comp_net.gru.bias_hh_l0[2 * H + n_base : 2 * H + n_base + r_ov] = b_hn_val
        # Readout patch Delta W_out strictly in null-space columns [n_base : n_base + r_ov]
        # Produces pre-activation override = Delta W_out[:, ov_rows] @ (0.5 * 1) = u_ov_target
        dW_out_block = torch.diag(torch.tensor(2.0 * u_ov_target, dtype=torch.float32))
        comp_net.readout.weight[:, ov_rows] = dW_out_block

    W_comp = comp_net.readout.weight.detach().to(torch.float64).numpy()
    dW_out = W_comp - W_base
    orth_inner_norm = float(np.linalg.norm(dW_out @ W_base.T, ord=2))

    # Pythagorean spectral bound check: sigma_max(W_comp) <= sqrt(sigma_max(W_base)^2 + sigma_max(dW)^2)
    s_base = float(np.linalg.svd(W_base, compute_uv=False)[0])
    s_dw = float(np.linalg.svd(dW_out, compute_uv=False)[0])
    s_comp = float(np.linalg.svd(W_comp, compute_uv=False)[0])
    pythag_rhs = math.sqrt(s_base**2 + s_dw**2)
    # Restricted singular value invariance on row(W_base)
    _, S_b, Vt_b = np.linalg.svd(W_base, full_matrices=False)
    P_row_basis = Vt_b[:n_out, :].T
    sv_restricted_diff = float(
        np.max(np.abs(np.linalg.svd(W_comp @ P_row_basis, compute_uv=False) - S_b))
    )
    spectral_ok = (
        orth_inner_norm < 1e-14
        and s_comp <= pythag_rhs + 1e-12
        and sv_restricted_diff < 1e-12
    )
    if not spectral_ok:
        violations += 1

    # Closed-loop plant: x_{t+1} = 0.85 x_t + B a_t + 0.05 sin(x_t) + d_t  (L_{F,x} = 0.90, L_{F,a} = ||B||_2)
    B_plant = np.array(
        [
            [0.08, 0.0, 0.0],
            [0.0, 0.12, 0.0],
            [0.0, 0.0, 0.10],
            [0.05, 0.05, 0.0],
            [0.0, 0.05, -0.05],
            [-0.04, 0.0, 0.06],
        ],
        dtype=np.float64,
    )
    L_Fx = 0.90
    L_Fa = float(np.linalg.norm(B_plant, ord=2))

    def plant_step(x: np.ndarray, a: np.ndarray, dist: np.ndarray) -> np.ndarray:
        return 0.85 * x + B_plant @ a + 0.05 * np.sin(x) + dist

    # --- 4a. Exact 0.000000 Closed-Loop Drift on X_base (10 seeds x T=100 ticks) ---
    max_base_act_drift = 0.0
    max_base_state_drift = 0.0
    rng_cl = np.random.default_rng(2027)
    with torch.no_grad():
        for seed in range(10):
            x_b = rng_cl.uniform(-0.3, 0.3, size=n_in)
            x_c = x_b.copy()
            h_b = torch.zeros(1, 1, H, dtype=torch.float32)
            h_c = torch.zeros(1, 1, H, dtype=torch.float32)
            for _ in range(100):
                dist = rng_cl.uniform(-0.02, 0.02, size=n_in)
                dist[0] = min(dist[0], 0.0)  # keep x[0] strictly in base envelope <= 1.0
                a_b_t, h_b = base_net.step(torch.tensor(x_b, dtype=torch.float32), h_b)
                a_c_t, h_c = comp_net.step(torch.tensor(x_c, dtype=torch.float32), h_c)
                a_b = a_b_t.numpy().astype(np.float64)
                a_c = a_c_t.numpy().astype(np.float64)
                max_base_act_drift = max(max_base_act_drift, float(np.max(np.abs(a_c - a_b))))
                x_b = plant_step(x_b, a_b, dist)
                x_c = plant_step(x_c, a_c, dist)
                max_base_state_drift = max(max_base_state_drift, float(np.linalg.norm(x_c - x_b)))

    zero_drift_ok = (max_base_act_drift == 0.0) and (max_base_state_drift == 0.0)
    if not zero_drift_ok:
        violations += 1

    # --- 4b. Exact Compiled Override in Active Hazard Region X_haz ---
    with torch.no_grad():
        x_haz = torch.tensor([2.5, 0.2, -0.1, 0.3, -0.2, 0.1], dtype=torch.float32)
        h0 = torch.zeros(1, 1, H, dtype=torch.float32)
        out_b, _ = base_net.gru(x_haz.view(1, 1, -1), h0)
        out_c, _ = comp_net.gru(x_haz.view(1, 1, -1), h0)
        pre_b = base_net.readout(out_b[0, 0]).numpy()
        pre_c = comp_net.readout(out_c[0, 0]).numpy()
        override_err = float(np.max(np.abs((pre_c - pre_b) - u_ov_target)))
    override_ok = override_err < 1e-6
    if not override_ok:
        violations += 1

    # --- 4b'. Break (C1), (C2) and (C3) one at a time; in-place versus appended units ---
    conditions = composition_conditions.verify_conditions(base_net, comp_net, n_base, u_ov_target)
    violations += int(not conditions["passed"])

    # --- 4c. Leak size & Closed-Loop Gronwall Perturbation Bound (Eq. 12) ---
    # Use a single-step (memoryless / stateless-h0) Lipschitz readout evaluation for exact computable L_pi
    # Policy: a(x) = tanh(W_base @ tanh(W_enc x) + b), L_phi = 1.0
    W_enc = np.zeros((H, n_in), dtype=np.float64)
    W_enc[:n_base, :] = base_net.gru.weight_ih_l0[2 * H : 2 * H + n_base, :].detach().numpy()
    b_read = base_net.readout.bias.detach().numpy().astype(np.float64)
    L_pi = float(np.linalg.norm(W_base, ord=2) * np.linalg.norm(W_enc, ord=2))
    L_cl = L_Fx + L_Fa * L_pi
    B_h = math.sqrt(n_base)  # ||tanh(W_enc x)||_2 <= sqrt(n_base)
    T_gron = 30
    x0_g = np.array([0.2, -0.1, 0.15, -0.2, 0.05, 0.1], dtype=np.float64)
    dists_g = rng_cl.uniform(-0.01, 0.01, size=(T_gron, n_in))

    perturbation_tests: List[Dict[str, Any]] = []
    # Unit direction in base row-space for controlled orthogonality leak
    u_row_leak = P_row_basis[:, 0]  # unit vector in row(W_base)
    u_out_dir = np.array([1.0, 0.0, 0.0])
    # Unit direction in null-space for controlled gate leak
    v_null_dir = np.zeros(H)
    v_null_dir[n_base] = 1.0

    for eps_perp, eps_g in [(0.0, 0.0), (1e-6, 0.0), (1e-4, 0.0), (1e-2, 0.0), (0.0, 1e-4), (1e-3, 1e-3)]:
        dW_pert = dW_out + eps_perp * np.outer(u_out_dir, u_row_leak)
        W_test = W_base + dW_pert
        dh_leak = eps_g * v_null_dir

        # Exact Theorem 4 Eq. (12) single-step residual delta_0 (with L_phi = 1, eps_out = eps_rec = 0)
        delta_0 = eps_perp * B_h + float(np.linalg.norm(dW_pert, ord=2)) * eps_g

        x_b, x_c = x0_g.copy(), x0_g.copy()
        max_excess = -np.inf
        final_drift = 0.0
        final_bound = 0.0
        for t in range(1, T_gron + 1):
            h_b = np.zeros(H)
            h_b[:n_base] = np.tanh(W_enc[:n_base] @ x_b)
            h_c = np.zeros(H)
            h_c[:n_base] = np.tanh(W_enc[:n_base] @ x_c)
            h_c = h_c + dh_leak

            a_b = np.tanh(W_base @ h_b + b_read)
            a_c = np.tanh(W_test @ h_c + b_read)
            x_b = plant_step(x_b, a_b, dists_g[t - 1])
            x_c = plant_step(x_c, a_c, dists_g[t - 1])

            drift_t = float(np.linalg.norm(x_c - x_b))
            geom = (L_cl**t - 1.0) / (L_cl - 1.0) if abs(L_cl - 1.0) > 1e-12 else float(t)
            bound_t = L_Fa * delta_0 * geom
            max_excess = max(max_excess, drift_t - bound_t)
            final_drift, final_bound = drift_t, bound_t

        # Leaking (C1) or (C3) in this instance produces drift; no leak gives exactly 0. (C2) is tested in 4b'.
        drift_iff_leak = (final_drift == 0.0) if (eps_perp == 0.0 and eps_g == 0.0) else (final_drift > 0.0)
        bound_ok = max_excess <= 1e-12
        ok = drift_iff_leak and bound_ok
        if not ok:
            violations += 1
        perturbation_tests.append(
            {
                "eps_perp": eps_perp,
                "eps_gate": eps_g,
                "final_drift_T30": final_drift,
                "gronwall_bound_T30": final_bound,
                "max_bound_excess": float(max_excess),
                "drift_iff_leak": drift_iff_leak,
                "passed": ok,
            }
        )

    return {
        "theorem": "Theorem 4 (Zero-Forgetting Composition with Gated Units)",
        "violations": violations,
        "passed": violations == 0,
        "svd_null_space": {
            "hidden_dim": H,
            "joint_null_dim": null_dim,
            "svd_null_residual": null_residual,
            "orth_inner_product_norm": orth_inner_norm,
            "sigma_max_base": s_base,
            "sigma_max_dW": s_dw,
            "sigma_max_composed": s_comp,
            "pythagorean_bound": pythag_rhs,
            "restricted_sv_diff": sv_restricted_diff,
            "passed": spectral_ok,
        },
        "exact_zero_forgetting": {
            "seeds": 10,
            "ticks_per_seed": 100,
            "max_action_drift_linf": max_base_act_drift,
            "max_closed_loop_state_drift_l2": max_base_state_drift,
            "passed": zero_drift_ok,
        },
        "hazard_override": {
            "max_override_err": override_err,
            "passed": override_ok,
        },
        "condition_tests": conditions,
        "gronwall_perturbation": perturbation_tests,
    }


# =============================================================================
# Verification 5: Proposition 1 (Fixed-Point INT8 W8-B16 Quantization Bound)
# =============================================================================
def verify_proposition1() -> Dict[str, Any]:
    rng = np.random.default_rng(99)
    violations = 0
    K_max = 32
    u16 = 2.0 ** (-11)

    # --- 5a. Box-PG W8-B16 across d in {2, 4, 8, 16} ---
    box_quant_results: List[Dict[str, Any]] = []
    for d in [2, 4, 8, 16]:
        diag = rng.uniform(2.0, 4.5, size=d)
        off = rng.uniform(-0.3, 0.3, size=d - 1)
        Q = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
        q = rng.uniform(-3.0, 3.0, size=d)
        l = rng.uniform(-1.5, -0.6, size=d)
        h = rng.uniform(0.6, 1.5, size=d)
        u0 = rng.uniform(-1.0, 1.0, size=d)

        net = CompiledBoxPGNet(Q)
        u_star = solve_box_qp_exact(Q, q, l, h)
        W_P = net.W_P
        W_q = -net.eta * np.eye(d)

        W_P_hat = quantize_int8_per_row(W_P)
        W_q_hat = quantize_int8_per_row(W_q)
        l_hat = quantize_fp16(l)
        h_hat = quantize_fp16(h)
        l_cons, h_cons = quantize_fp16_conservative_bounds(l, h)

        # Analytical Proposition 1 bound using exact B_u over invariant ball
        dWP = float(np.linalg.norm(W_P_hat - W_P, ord=2))
        dWq = float(np.linalg.norm(W_q_hat - W_q, ord=2))
        # Also verify the closed-form 1/254 Frobenius bound upper-bounds dWP
        frob_ub_WP = (1.0 / 254.0) * math.sqrt(
            sum(int(np.count_nonzero(W_P[r])) * (float(np.max(np.abs(W_P[r]))) ** 2) for r in range(d))
        )
        # Box invariant bound B_u = ||max(|l|, |h|)||_2 (every iterate stays in [l_hat, h_hat])
        B_u = float(np.linalg.norm(np.maximum(np.abs(l_hat), np.abs(h_hat))))
        eps_quant = dWP * B_u + dWq * float(np.linalg.norm(q)) + u16 * (
            float(np.linalg.norm(l)) + float(np.linalg.norm(h))
        )
        eps_quant_closed = frob_ub_WP * B_u + (1.0 / 254.0) * math.sqrt(d) * net.eta * float(
            np.linalg.norm(q)
        ) + u16 * (float(np.linalg.norm(l)) + float(np.linalg.norm(h)))

        # Run quantized W8-B16 iterates & conservative-rounded iterates
        u_hat = np.clip(u0.copy(), l_hat, h_hat)
        u_cons = np.clip(u0.copy(), l_cons, h_cons)
        init_err = float(np.linalg.norm(u_hat - u_star))
        max_traj_excess = -np.inf
        max_cons_viol = 0.0
        u_hat_traj = [u_hat.copy()]
        for k in range(1, K_max + 1):
            u_hat = np.clip(W_P_hat @ u_hat + W_q_hat @ q, l_hat, h_hat)
            u_cons = np.clip(W_P_hat @ u_cons + W_q_hat @ q, l_cons, h_cons)
            u_hat_traj.append(u_hat.copy())
            emp_err = float(np.linalg.norm(u_hat - u_star))
            bound_k = (net.rho**k) * init_err + ((1.0 - net.rho**k) / (1.0 - net.rho)) * eps_quant
            max_traj_excess = max(max_traj_excess, emp_err - bound_k)
            max_cons_viol = max(
                max_cons_viol,
                float(np.max(np.maximum(0.0, np.maximum(l - u_cons, u_cons - h)))),
            )

        # Quantized fixed point (run 200 extra steps)
        u_fp = u_hat.copy()
        for _ in range(200):
            u_fp = np.clip(W_P_hat @ u_fp + W_q_hat @ q, l_hat, h_hat)
        fp_err = float(np.linalg.norm(u_fp - u_star))
        fp_bound = eps_quant / (1.0 - net.rho)
        fp_bound_closed = eps_quant_closed / (1.0 - net.rho)

        ok = (
            dWP <= frob_ub_WP + 1e-15
            and max_traj_excess <= 1e-12
            and fp_err <= fp_bound + 1e-12
            and fp_err <= fp_bound_closed + 1e-12
            and max_cons_viol == 0.0
        )
        if not ok:
            violations += 1
        box_quant_results.append(
            {
                "d": d,
                "rho": net.rho,
                "eps_quant_spectral": eps_quant,
                "eps_quant_closed_1_over_254": eps_quant_closed,
                "empirical_fp_err": fp_err,
                "bound_fp_spectral": fp_bound,
                "bound_fp_closed": fp_bound_closed,
                "max_traj_excess": float(max_traj_excess),
                "conservative_fp16_box_viol": max_cons_viol,
                "passed": ok,
            }
        )

    # Proposition 1 needs rho < 1, i.e. m <= d with full row rank and no active box.
    # --- 5b. Dual-PG W8-B16 (Eqs. 16, 17, 18) + W8-B8 Comparison ---
    dpg_quant_results: List[Dict[str, Any]] = []
    for d, m in [(8, 4), (16, 8)]:
        Q_diag = rng.uniform(1.5, 3.0, size=d)
        # Banded full-row-rank A with overlapping columns so rows of BOTH A and A^T have >=2 distinct nonzeros (eps_u > 0)
        A = np.zeros((m, d))
        for i in range(m):
            A[i, 2 * i] = rng.uniform(0.9, 1.3)
            A[i, 2 * i + 1] = rng.uniform(-0.5, -0.25)
            A[i, (2 * (i + 1)) % d] = rng.uniform(0.15, 0.35)
        b = rng.uniform(0.3, 0.8, size=m)
        q = -Q_diag * rng.uniform(1.4, 2.2, size=d)

        M = A @ np.diag(1.0 / Q_diag) @ A.T
        eigs_M = np.linalg.eigvalsh(M)
        mu_d, L_d = float(eigs_M[0]), float(eigs_M[-1])
        alpha = 2.0 / (mu_d + L_d)
        rho_dual = (L_d - mu_d) / (L_d + mu_d)
        mu = float(np.min(Q_diag))
        AQ_norm = float(np.linalg.norm(A / np.sqrt(Q_diag)[None, :], ord=2))

        u_star, lam_star = solve_constrained_qp_exact(Q_diag, q, A, b, l=None, h=None)

        W_ulam = -(1.0 / Q_diag)[:, None] * A.T
        W_uq = -np.diag(1.0 / Q_diag)
        W_lamu = alpha * A
        b_dual = alpha * b

        W_ulam_hat = quantize_int8_per_row(W_ulam)
        W_uq_hat = quantize_int8_per_row(W_uq)
        W_lamu_hat = quantize_int8_per_row(W_lamu)
        b_dual_hat = quantize_fp16(b_dual)

        # Invariant radius R covering lambda^(0) = 0 and quantized trajectory
        lam_hat = np.zeros(m)
        lam_traj_q = [lam_hat.copy()]
        u_traj_q = [W_ulam_hat @ lam_hat + W_uq_hat @ q]
        for _ in range(K_max):
            u_cur = u_traj_q[-1]
            lam_hat = relu(lam_hat + W_lamu_hat @ u_cur - b_dual_hat)
            u_next = W_ulam_hat @ lam_hat + W_uq_hat @ q
            lam_traj_q.append(lam_hat.copy())
            u_traj_q.append(u_next.copy())

        B_lam = max(float(np.linalg.norm(v)) for v in lam_traj_q)
        B_u = max(float(np.linalg.norm(W_ulam @ v + W_uq @ q)) for v in lam_traj_q)
        eps_u = (
            float(np.linalg.norm(W_ulam_hat - W_ulam, ord=2)) * B_lam
            + float(np.linalg.norm(W_uq_hat - W_uq, ord=2)) * float(np.linalg.norm(q))
        )
        eps_quant_dpg = (
            float(np.linalg.norm(W_lamu_hat - W_lamu, ord=2)) * B_u
            + float(np.linalg.norm(W_lamu_hat, ord=2)) * eps_u
            + u16 * float(np.linalg.norm(b_dual))
        )

        lam_err0 = float(np.linalg.norm(lam_traj_q[0] - lam_star))
        max_lam_excess = -np.inf
        max_kkt_excess = -np.inf
        max_u_excess = -np.inf
        for k in range(1, K_max + 1):
            lam_err_k = float(np.linalg.norm(lam_traj_q[k] - lam_star))
            bound_lam_k = (rho_dual**k) * lam_err0 + (
                (1.0 - rho_dual**k) / (1.0 - rho_dual)
            ) * eps_quant_dpg
            max_lam_excess = max(max_lam_excess, lam_err_k - bound_lam_k)

            # Exact KKT residual r_KKT(lam_hat^(k)) = ||T(lam_hat^(k)) - lam_hat^(k)||_2 / alpha
            u_exact_of_lam = -(1.0 / Q_diag) * (q + A.T @ lam_traj_q[k])
            T_lam_k = relu(lam_traj_q[k] + alpha * (A @ u_exact_of_lam - b))
            r_kkt_k = float(np.linalg.norm(T_lam_k - lam_traj_q[k])) / alpha
            bound_kkt_k = ((1.0 + rho_dual) / alpha) * bound_lam_k
            max_kkt_excess = max(max_kkt_excess, r_kkt_k - bound_kkt_k)

            u_err_k = float(np.linalg.norm(u_traj_q[k] - u_star))
            bound_u_k = eps_u + (AQ_norm / math.sqrt(mu)) * bound_lam_k
            max_u_excess = max(max_u_excess, u_err_k - bound_u_k)

        ok = max_lam_excess <= 1e-10 and max_kkt_excess <= 1e-9 and max_u_excess <= 1e-10
        if not ok:
            violations += 1
        dpg_quant_results.append(
            {
                "d": d,
                "m": m,
                "rho_dual": rho_dual,
                "eps_u": eps_u,
                "eps_quant_dpg": eps_quant_dpg,
                "empirical_u_err_k32": float(np.linalg.norm(u_traj_q[K_max] - u_star)),
                "bound_u_err_k32": eps_u
                + (AQ_norm / math.sqrt(mu))
                * ((rho_dual**K_max) * lam_err0 + ((1.0 - rho_dual**K_max) / (1.0 - rho_dual)) * eps_quant_dpg),
                "max_lam_excess": float(max_lam_excess),
                "max_kkt_excess": float(max_kkt_excess),
                "max_u_excess": float(max_u_excess),
                "passed": ok,
            }
        )

    # --- 5c. W8-B16 Masked vs Naive W8-B8 Token-Mask Contrast ---
    # Mask-offset mechanism: row with M_mask = 60 and small weight 0.1125 + bias [1.0, -60.0]
    row_w = np.array([[60.0, 0.1125, -0.25, 0.45]], dtype=np.float64)
    bias_v = np.array([1.0, -60.0], dtype=np.float64)
    # Naive W8-B8 (mixes M_mask=60 into row & quantizes biases to 8 bits)
    row_w_naive = quantize_int8_per_row(row_w)
    bias_naive = quantize_int8_per_tensor(bias_v)
    err_small_weight_naive = abs(float(row_w_naive[0, 1] - row_w[0, 1]))
    err_tok_bias_naive = abs(float(bias_naive[0] - bias_v[0])) * 60.0  # -60 * bias_err!
    # W8-B16 Masked (separates M_mask=60 as 1-bit mask, quantizes remaining weights & FP16 biases)
    row_w_masked = row_w.copy()
    row_w_masked[:, 1:] = quantize_int8_per_row(row_w[:, 1:])
    bias_fp16 = quantize_fp16(bias_v)
    err_small_weight_masked = abs(float(row_w_masked[0, 1] - row_w[0, 1]))
    err_tok_bias_masked = abs(float(bias_fp16[0] - bias_v[0])) * 60.0

    mask_contrast_ok = (err_small_weight_masked < 0.05 * err_small_weight_naive) and (
        err_tok_bias_masked < 1e-6 and err_tok_bias_naive > 2.0
    )
    if not mask_contrast_ok:
        violations += 1

    return {
        "proposition": "Proposition 1 (Fixed-Point INT8 W8-B16 Quantization Stability Bound)",
        "violations": violations,
        "passed": violations == 0,
        "box_pg_w8_b16": box_quant_results,
        "dual_pg_w8_b16": dpg_quant_results,
        "w8_b16_masked_vs_w8_b8": {
            "naive_w8_b8_small_weight_err": err_small_weight_naive,
            "w8_b16_masked_small_weight_err": err_small_weight_masked,
            "naive_w8_b8_mask_offset_err_N": err_tok_bias_naive,
            "w8_b16_masked_offset_err_N": err_tok_bias_masked,
            "passed": mask_contrast_ok,
        },
    }


def run_all_verifications(write_json: bool = True, path: Path = RESULTS_PATH) -> Dict[str, Any]:
    ORACLE_CHECKS.clear()
    res = {
        "theorem_1": verify_theorem1(),
        "theorem_2": verify_theorem2(),
        "theorem_3": verify_theorem3(),
        "theorem_4": verify_theorem4(),
        "proposition_1": verify_proposition1(),
        "hysteresis_guard": hysteresis_guard.verify_hysteresis(),
    }
    oracle_ok = all(c["max_discrepancy"] <= ORACLE_TOL and c["independent_solver_failures"] == 0 for c in ORACLE_CHECKS.values())
    res["reference_solvers"] = {
        "description": "Reference solutions compared with an unrelated algorithm",
        "tolerance": ORACLE_TOL,
        "checks": {k: dict(v) for k, v in ORACLE_CHECKS.items()},
        "violations": int(not oracle_ok),
        "passed": oracle_ok,
    }
    total_violations = sum(int(v["violations"]) for v in res.values())
    summary = {
        "all_passed": total_violations == 0,
        "total_violations": total_violations,
        "pass_map": {k: bool(v["passed"]) for k, v in res.items()},
    }
    payload = {"summary": summary, "results": res}
    if write_json:
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    payload = run_all_verifications(write_json=True)
    print("=" * 72)
    print("WSP — Theoretical Bounds Numerical Verification")
    print("=" * 72)
    for k, passed in payload["summary"]["pass_map"].items():
        v = payload["results"][k]["violations"]
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {k:18s} (violations = {v})")
    print("-" * 72)
    print(f"  OVERALL: {'ALL PASSED (0 violations)' if payload['summary']['all_passed'] else 'FAILED'}")
    print(f"  Written: {RESULTS_PATH}")
    if not payload["summary"]["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
