from itertools import combinations, product

import numpy as np
import torch


def active_set_projection(H, A, rhs, command):
    n, d = command.shape
    inverse = np.linalg.inv(H)
    best_cost = np.full(n, np.inf)
    best = np.full_like(command, np.nan)
    for size in range(d+1):
        for active in combinations(range(len(A)), size):
            if size:
                rows = A[list(active)]
                if np.linalg.matrix_rank(rows) < size:
                    continue
                basis = inverse @ rows.T
                multipliers = (command @ rows.T - rhs[:, active]) @ np.linalg.inv(rows @ basis).T
                point = command - multipliers @ basis.T
            else:
                point = command
            feasible = (point @ A.T <= rhs + 1e-8).all(1)
            delta = point - command
            cost = ((delta @ H) * delta).sum(1)
            take = feasible & (cost < best_cost)
            best_cost[take] = cost[take]
            best[take] = point[take]
    return best


@torch.inference_mode()
def cbf_search(compiled, seed):
    s = compiled.spec
    nx, d = s.state_dim, s.control_dim
    rng = np.random.default_rng(seed)
    a, c, b = (compiled.metadata[k] for k in ("A_raw", "C_x_raw", "b0_raw"))
    lo, hi = np.array(s.u_min), np.array(s.u_max)
    lower = np.r_[np.full(nx, -.8), 3*lo]
    upper = np.r_[np.full(nx, .8), 3*hi]
    corners = np.array(list(product(*zip(lower, upper)))) if nx+d <= 12 else np.array([lower, upper])
    samples = rng.uniform(lower, upper, (50000, nx+d))
    samples[:20000, nx:] = rng.choice([0, 1], (20000, d)) * (3*(hi-lo)) + 3*lo
    A = np.vstack([a, np.eye(d), -np.eye(d)])
    vertices = []
    if d == 2:
        for j, k in combinations(range(len(A)), 2):
            pair = A[[j,k]]
            if abs(np.linalg.det(pair)) < 1e-10:
                continue
            state = rng.uniform(-.8, .8, (128, nx))
            rhs = np.column_stack([state @ c.T+b, np.tile(np.r_[hi, -lo], (128,1))])
            v = rhs[:, [j,k]] @ np.linalg.inv(pair).T
            cmd = v + rng.uniform(0, 10, v.shape) @ pair @ np.linalg.inv(s.H)
            vertices.append(np.column_stack([state, np.clip(cmd, 3*lo, 3*hi)]))
    obs = np.vstack([corners, samples, *vertices]).astype(np.float32)
    out = torch.cat([compiled.module(t) for t in torch.from_numpy(obs).split(4096)]).double().numpy()
    rhs = obs[:, :nx] @ c.T + b
    residual = (out @ a.T - rhs).max(1)
    box = np.maximum(out-hi, lo-out).max(1)
    result = dict(search_points=len(obs), domain_corners=len(corners), vertex_probes=sum(map(len, vertices)),
                  barrier_proof=False, barrier_method="sampled corners, active pairs and random stress",
                  max_barrier=float(max(residual.max(), 0)), max_box=float(max(box.max(), 0)),
                  corner_max=float(max(residual[:len(corners)].max(), 0)),
                  worst_input=obs[residual.argmax()].tolist(),
                  violations=int((np.maximum(residual, box) > 1e-5).sum()))
    if d <= 2:
        bounds = np.column_stack([rhs, np.tile(np.r_[hi, -lo], (len(obs),1))])
        opt = active_set_projection(np.array(s.H), A, bounds, obs[:, nx:].astype(float))
        ok = np.isfinite(opt).all(1)
        result["infeasible"] = int((~ok).sum())
        if ok.any():
            gaps = np.linalg.norm(out[ok] - opt[ok], axis=1)
            result.update(mean_gap=float(gaps.mean()), max_gap=float(gaps.max()))
    return result
