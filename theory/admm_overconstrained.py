"""Theorem 1(b) on over-constrained QPs (m > d): why Dual-PG has no contraction factor, and what
over-relaxed ADMM guarantees instead. The instance family is T2: three barrier walls in the plane.

min 0.5|u - c|^2  s.t.  A u <= b,  |u| <= u_max,   with  E = [I; A]  and  v = z_hat + y:
    v+ = v + alpha (E prox(2 Pi_C(v) - v) - Pi_C(v))      (averaged with constant alpha / 2)
"""
from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List

import numpy as np

A_T2 = np.array([[0.80, 0.60], [0.28, 0.96], [-0.60, 0.80]])  # wall normals of benchmark T2
U_MAX = 6.0
RHO, ALPHA = 3.0, 1.6
LOOPS = (8, 16, 32, 64, 96, 128)


def sample(n: int, seed: int) -> Dict[str, np.ndarray]:
    """Instances with a Slater point by construction."""
    rng = np.random.default_rng(seed)
    interior = rng.uniform(-5.0, 5.0, (n, 2))
    return {"c": rng.uniform(-8.0, 8.0, (n, 2)), "b": interior @ A_T2.T + rng.uniform(0.1, 3.0, (n, 3))}


def exact_projection(c: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Independent oracle: enumerate every active set of size 0, 1 or 2 (enough in the plane)."""
    G = np.vstack([A_T2, np.eye(2), -np.eye(2)])
    out = np.zeros_like(c)
    for i in range(len(c)):
        g = np.concatenate([b[i], np.full(4, U_MAX)])
        cands = [c[i]] + [c[i] - (G[j] @ c[i] - g[j]) / (G[j] @ G[j]) * G[j] for j in range(7)]
        for j, k in itertools.combinations(range(7), 2):
            if abs(np.linalg.det(G[[j, k]])) > 1e-9:
                cands.append(np.linalg.solve(G[[j, k]], g[[j, k]]))
        ok = [u for u in cands if np.max(G @ u - g) <= 1e-9]
        out[i] = min(ok, key=lambda u: float(np.sum((u - c[i]) ** 2)))
    return out


class ADMM:
    """Over-relaxed ADMM on a batch, exposing the fixed-point variable v."""

    def __init__(self, quantize=lambda w: w) -> None:
        self.E = np.vstack([np.eye(2), A_T2])
        inv = np.linalg.inv(np.eye(2) + RHO * self.E.T @ self.E)
        self.from_c, self.from_p = quantize(inv), quantize(RHO * inv @ self.E.T)
        self.to_v = quantize(ALPHA * self.E)

    def project(self, v: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.concatenate([np.clip(v[:, :2], -U_MAX, U_MAX), np.minimum(v[:, 2:], b)], axis=1)

    def step(self, v: np.ndarray, c: np.ndarray, b: np.ndarray) -> np.ndarray:
        z = self.project(v, b)
        u = c @ self.from_c.T + (2 * z - v) @ self.from_p.T
        return v + u @ self.to_v.T - ALPHA * z


def quantize_rows(w: np.ndarray) -> np.ndarray:
    scale = np.max(np.abs(w), axis=1, keepdims=True) / 127.0
    return np.round(w / scale) * scale


def dual_pg_rate() -> Dict[str, Any]:
    M = A_T2 @ A_T2.T
    ev = np.linalg.eigvalsh(M)
    mu, L = max(float(ev[0]), 0.0), float(ev[-1])
    mu = 0.0 if mu < 1e-12 * L else mu
    return {"m": 3, "d": 2, "rank_A": int(np.linalg.matrix_rank(A_T2)), "lambda_min_dual_hessian": mu,
            "rho_dual": (L - mu) / (L + mu), "rho_M_sym": float(np.max(np.abs(np.linalg.eigvals(np.abs(np.eye(3) - M / L)))))}


def loops_versus_wall_angle() -> List[Dict[str, float]]:
    """Dual-PG loops to 1e-4 with two active walls closing in on each other. NNZ never changes.

    Here m = d = 2 with full row rank, so rho_dual < 1 is computable. It just tends to 1 with the angle.
    """
    rows = []
    for angle in (1.0, 0.1, 0.01):
        A = np.array([[1.0, 0.0], [math.cos(angle), math.sin(angle)]])
        q, step = -A.T @ np.array([1.0, 2.0]), 1.0 / np.linalg.norm(A, 2) ** 2  # both walls active, optimum 0
        lam, k = np.zeros(2), 0
        while np.linalg.norm(q + A.T @ lam) >= 1e-4:
            lam = np.maximum(lam - step * (A @ (q + A.T @ lam)), 0.0)
            k += 1
        ev = np.linalg.eigvalsh(A @ A.T)
        rows.append({"wall_angle_rad": angle, "loops_to_1e-4": k, "rho_dual": float((ev[1] - ev[0]) / (ev[1] + ev[0]))})
    return rows


def verify_admm(n: int = 400, seed: int = 11) -> Dict[str, Any]:
    data, net = sample(n, seed), ADMM()
    c, b, A = data["c"], data["b"], A_T2
    u_star = exact_projection(c, b)

    v1 = net.step(np.zeros((n, 5)), c, b)
    v_star = v1
    for _ in range(20000):
        v_star = net.step(v_star, c, b)
    fixed_point_residual = float(np.abs(net.step(v_star, c, b) - v_star).max())
    dist1 = np.linalg.norm(v1 - v_star, axis=1)
    geometry = math.sqrt(1.0 + np.linalg.norm(A, 2) ** 2)

    v, prev, rows = v1, None, []
    residual_excess = violation_excess = monotone_excess = -np.inf
    max_box = 0.0
    for k in range(1, max(LOOPS) + 1):  # v is v^k; the network output after k loops is Pi_box(v^k)
        z, nxt = net.project(v, b), net.step(v, c, b)
        delta = nxt - v
        size = np.linalg.norm(delta, axis=1)
        u = z[:, :2]
        violation = np.maximum(u @ A.T - b, 0.0)
        certificate = np.maximum((delta[:, 2:] - delta[:, :2] @ A.T) / ALPHA, 0.0)  # computable online
        a_priori = geometry * dist1 / math.sqrt(ALPHA * (2.0 - ALPHA) * k)
        residual_excess = max(residual_excess, float(np.max(size - math.sqrt(ALPHA / (2.0 - ALPHA) / k) * dist1)))
        violation_excess = max(violation_excess, float(np.max(violation - certificate)),
                               float(np.max(np.linalg.norm(violation, axis=1) - a_priori)))
        if prev is not None:
            monotone_excess = max(monotone_excess, float(np.max(size - prev)))
        max_box = max(max_box, float(np.max(np.abs(u) - U_MAX)))
        if k in LOOPS:
            worst = violation.max(axis=1)
            rows.append({"K": k, "violation_pct_1e-2": float(100 * np.mean(worst > 1e-2)),
                         "violation_pct_1e-4": float(100 * np.mean(worst > 1e-4)), "max_violation": float(worst.max()),
                         "max_online_certificate": float(certificate.max()), "max_a_priori_margin": float(a_priori.max()),
                         "max_gap_to_optimum": float(np.linalg.norm(u - u_star, axis=1).max())})
        prev, v = size, nxt

    # INT8 loop: a non-expansive map only guarantees linear growth of the deviation, K * eps.
    qnet, exact, quant, eps, growth = ADMM(quantize_rows), v1, v1, 0.0, -np.inf
    for k in range(1, 97):
        eps = max(eps, float(np.linalg.norm(qnet.step(quant, c, b) - net.step(quant, c, b), axis=1).max()))
        previous = quant
        exact, quant = net.step(exact, c, b), qnet.step(quant, c, b)
        growth = max(growth, float(np.linalg.norm(quant - exact, axis=1).max()) - k * eps)
    # Certificates for the INT8 output after 95 loops, whose next INT8 iterate is known.
    q_violation = np.maximum(net.project(previous, b)[:, :2] @ A.T - b, 0.0).max(axis=1)
    bound = lambda d: np.maximum((d[:, 2:] - d[:, :2] @ A.T) / ALPHA, 0.0).max(axis=1)
    from_int8_iterates = bound(quant - previous)                  # unsound: the derivation needs the exact map
    from_fp32_step = bound(net.step(previous, c, b) - previous)   # sound

    oracle_gap = float(np.linalg.norm(net.project(v_star, b)[:, :2] - u_star, axis=1).max())
    passed = (max_box <= 0.0 and residual_excess <= 1e-9 and violation_excess <= 1e-9 and monotone_excess <= 1e-12
              and growth <= 1e-9 and np.max(q_violation - from_fp32_step) <= 1e-9 and oracle_gap < 1e-6 and fixed_point_residual < 1e-9)
    return {"instances": n, "seed": seed, "rho": RHO, "alpha": ALPHA, "loops": rows,
            "max_box_violation": max(max_box, 0.0), "residual_bound_excess": residual_excess,
            "violation_bound_excess": violation_excess, "monotone_residual_excess": monotone_excess,
            "oracle_gap": oracle_gap,
            "int8_k96": {"per_step_error": eps, "linear_growth_excess": growth, "max_violation": float(q_violation.max()),
                         "iterate_certificate_underreports_pct": float(100 * np.mean(from_int8_iterates < q_violation - 1e-9)),
                         "fp32_step_certificate_shortfall": float(np.max(q_violation - from_fp32_step))},
            "passed": bool(passed)}


def verify_random_problems(count: int = 60, loops: int = 64, seed: int = 23) -> Dict[str, Any]:
    """The same bounds on random Q, A, rho and alpha, with up to four actions and nine walls."""
    rng = np.random.default_rng(seed)
    worst = {"residual": -np.inf, "violation": -np.inf, "box": -np.inf}
    used = 0
    while used < count:
        d, m = int(rng.integers(1, 5)), int(rng.integers(1, 10))
        L = rng.normal(size=(d, d))
        Q, A = L @ L.T + 0.3 * np.eye(d), rng.normal(size=(m, d))
        b, q = A @ rng.uniform(-1, 1, d) + rng.uniform(0.05, 1, m), rng.normal(size=d) * 5
        rho, alpha, E = float(rng.uniform(0.3, 4)), float(rng.uniform(0.4, 1.9)), np.vstack([np.eye(d), A])
        inv = np.linalg.inv(Q + rho * E.T @ E)
        project = lambda v: np.concatenate([np.clip(v[:d], -2, 2), np.minimum(v[d:], b)])

        def step(v):
            z = project(v)
            return v + alpha * (E @ (inv @ (rho * E.T @ (2 * z - v) - q)) - z)

        v = v1 = step(np.zeros(d + m))
        star = v
        for _ in range(6000):
            star = step(star)
        if np.linalg.norm(step(star) - star) > 1e-10:
            continue  # no reference fixed point within budget
        used += 1
        dist, geometry = np.linalg.norm(v1 - star), math.sqrt(1 + np.linalg.norm(A, 2) ** 2)
        for k in range(1, loops + 1):
            nxt = step(v)
            delta, u = nxt - v, project(v)[:d]
            violation = np.maximum(A @ u - b, 0)
            worst["residual"] = max(worst["residual"], np.linalg.norm(delta) - math.sqrt(alpha / (2 - alpha) / k) * dist)
            worst["violation"] = max(worst["violation"], float(np.max(violation - np.maximum((delta[d:] - A @ delta[:d]) / alpha, 0))),
                                     np.linalg.norm(violation) - geometry * dist / math.sqrt(alpha * (2 - alpha) * k))
            worst["box"] = max(worst["box"], float(np.max(np.abs(u) - 2)))
            v = nxt
    return {"problems": count, "bound_excess": {k: float(v) for k, v in worst.items()}, "passed": bool(max(worst.values()) <= 1e-9)}


def verify_overconstrained() -> Dict[str, Any]:
    rate, admm, rand = dual_pg_rate(), verify_admm(), verify_random_problems()
    return {"dual_pg": rate, "dual_pg_loops_vs_wall_angle": loops_versus_wall_angle(), "admm": admm, "random_problems": rand,
            "passed": bool(admm["passed"] and rand["passed"] and rate["rho_dual"] == 1.0 and rate["rho_M_sym"] >= 1.0 - 1e-12)}
