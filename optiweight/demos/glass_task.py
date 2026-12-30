"""Demo 2 task: move the hand in 3D between two rows of standing glasses that close into a V.

Input: position (3) and velocity (3) of the hand and the nominal acceleration (3), all scaled. Output: safe acceleration (3).
Four acceleration barriers: left row, right row, end of the corridor, table.
"""
from __future__ import annotations

import itertools

import numpy as np

from wsp_compile import MultiCBFSpec

from .rig import CTRL, FINGER_BOX, FINGER_X, FINGER_Z, Rig, min_jerk, raisim

ORIGIN = np.array([0.26, 0.0, 0.12])  # filter origin, m
LP, LV, LA, ALPHA = 0.30, 0.50, 4.0, 6.25  # position, speed and acceleration units, barrier rate (1/s)
ANGLE = np.deg2rad(20.0)
HALF_X, HALF_Y, MARGIN = 0.068, 0.042, 0.020  # hand half size with visible fingers, extra gap, m
BASE_R, STEM_R, BOWL_R, HEIGHTS, GLASS_MASS = 0.032, 0.006, 0.034, (0.008, 0.075, 0.085), 0.16
NORMALS = np.array([[np.sin(ANGLE), np.cos(ANGLE), 0], [np.sin(ANGLE), -np.cos(ANGLE), 0], [1.0, 0, 0], [0, 0, -1.0]])
OFFSETS = np.array([0.09, 0.09, 0.22, 0.07])  # n . p <= offset, m, relative to ORIGIN
ROW = OFFSETS[0] + HALF_X * NORMALS[0, 0] + HALF_Y * NORMALS[0, 1] + MARGIN + BOWL_R  # glass centre line
A = NORMALS
C = np.hstack([-ALPHA ** 2 * LP / LA * NORMALS, -2 * ALPHA * LV / LA * NORMALS])
B = ALPHA ** 2 / LA * OFFSETS
U_MAX, NOMINAL_MAX = 5.0, 1.5
TOL = 0.05  # accepted barrier excess in offline tests (0.2 m/s2)


def spec(rho=30.0, loops=600, alpha=1.5):
    return MultiCBFSpec(name="glass_corridor", state_dim=6, control_dim=3, H=np.eye(3).tolist(), A_cbf=A.tolist(), C_x=C.tolist(), b_0=B.tolist(),
                        u_min=[-U_MAX] * 3, u_max=[U_MAX] * 3, barrier_names=["left_row", "right_row", "end", "table"],
                        num_loops=loops, admm_rho=rho, admm_alpha=alpha)


def excess(z, u):
    """Largest barrier excess per row, acceleration units."""
    return (u @ A.T - z[:, :6] @ C.T - B).max(axis=1)


def exact_filter(z):
    """Closest feasible acceleration by listing active sets. Independent of the compiler. NaN if infeasible."""
    G = np.vstack([A, np.eye(3), -np.eye(3)])
    h = np.hstack([z[:, :6] @ C.T + B, np.full((len(z), 6), U_MAX)])
    want, best, cost = z[:, 6:], np.full((len(z), 3), np.nan), np.full(len(z), np.inf)
    for size in range(4):
        for idx in map(list, itertools.combinations(range(10), size)):
            if size:
                Ga = G[idx]
                gram = Ga @ Ga.T
                if np.linalg.cond(gram) > 1e8:
                    continue
                u = want - (want @ Ga.T - h[:, idx]) @ np.linalg.inv(gram) @ Ga
            else:
                u = want
            c = np.where((u @ G.T <= h + 1e-9).all(axis=1), ((u - want) ** 2).sum(axis=1), np.inf)
            better = c < cost
            best[better], cost[better] = u[better], c[better]
    return best


def sample(n, rng):
    """Feasible states around and slightly past the corridor."""
    p = np.column_stack([rng.uniform(-0.1, 0.27, 4 * n), rng.uniform(-0.12, 0.12, 4 * n), rng.uniform(-0.09, 0.08, 4 * n)])
    z = np.hstack([p / LP, rng.uniform(-1, 1, (4 * n, 3)), rng.uniform(-NOMINAL_MAX, NOMINAL_MAX, (4 * n, 3))])
    z = z[(p @ NORMALS.T <= OFFSETS + 0.01).all(axis=1)]
    z = z[~np.isnan(exact_filter(z)).any(axis=1)]
    if len(z) < n:
        raise RuntimeError("too few feasible samples")
    return z[:n]


def glass_urdf():
    z, parts = 0.0, ""
    for r, h in zip((BASE_R, STEM_R, BOWL_R), HEIGHTS):
        parts += f'<collision><origin xyz="0 0 {z + h / 2 - 0.09}"/><geometry><cylinder radius="{r}" length="{h}"/></geometry></collision>'
        z += h
    return (f'<robot name="glass"><link name="glass"><inertial><mass value="{GLASS_MASS}"/>'
            f'<inertia ixx="5e-4" iyy="5e-4" izz="8e-5" ixy="0" ixz="0" iyz="0"/></inertial>{parts}</link></robot>')


def glass_positions():
    out = []
    for side in (1, -1):
        for i in range(5):
            along = -0.02 + 0.075 * i
            out.append([ORIGIN[0] + along * np.cos(ANGLE) + ROW * NORMALS[0, 0], side * (ROW * np.cos(ANGLE) - along * np.sin(ANGLE))])
    return out


def keys(seed):
    """Nominal path of an operator who ignores the glasses: into each row, down to the table, past the end."""
    r = np.random.default_rng([seed, 12]).uniform(0.9, 1.1, 5)
    return [(0.0, [-0.04, 0, 0]), (0.4, [-0.04, 0, 0]), (1.3, [0.06, 0.20 * r[0], 0.0]), (1.7, [0.06, 0.20 * r[0], 0.0]), (2.9, [0.12, -0.20 * r[1], -0.02]),
            (3.3, [0.12, -0.20 * r[2], -0.02]), (4.2, [0.30 * r[3], 0.02, -0.10 * r[4]]), (4.7, [0.30 * r[3], 0.02, -0.10 * r[4]]), (5.7, [0, 0, 0]), (99, [0, 0, 0])]


def _box_points():
    """Surface points of one finger collision box, in the tip frame without the x offset."""
    g = [np.linspace(-s / 2, s / 2, max(2, int(np.ceil(s / 0.004)) + 1)) for s in FINGER_BOX]
    p = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    return p[(np.abs(p) >= np.array(FINGER_BOX) / 2 - 1e-9).any(axis=1)] + [0, 0, FINGER_Z]


_a, _h = np.meshgrid(np.linspace(0, 2 * np.pi, 64), np.linspace(0, 0.07, 18))
BASE_POINTS = np.column_stack([0.039 * np.cos(_a).ravel(), 0.039 * np.sin(_a).ravel(), _h.ravel()])  # gripper body cylinder
FINGER_POINTS = [_box_points() + [s * FINGER_X, 0, 0] for s in (-1, 1)]


def clearance(rig, glasses):
    """Smallest distance from the finger boxes and gripper body (collision shapes) to any glass, m. Negative means overlap."""
    body = dict(rig.links)["robotiq_85_base_link"]
    pts = np.vstack([p @ np.array(rig.r.getFrameOrientation(i)).reshape(3, 3).T + np.array(rig.r.getFramePosition(i)).ravel()
                     for p, i in zip(FINGER_POINTS + [BASE_POINTS], rig.tip_frames + [body])])
    best = np.inf
    for g in glasses:
        o, R = rig.pose(g)
        q = (pts - o) @ R
        rad, z = np.hypot(q[:, 0], q[:, 1]), -0.09
        for r, h in zip((BASE_R, STEM_R, BOWL_R), HEIGHTS):
            dr, dz = rad - r, np.abs(q[:, 2] - z - h / 2) - h / 2
            best = min(best, float((np.hypot(np.maximum(dr, 0), np.maximum(dz, 0)) + np.minimum(np.maximum(dr, dz), 0)).min()))
            z += h
    return best


def simulate(policy, seed=42, log=False, T=6.0) -> dict:
    """Closed loop in RaiSim. `policy` maps (1, 9) to (1, 3); None passes the nominal command through."""
    rig = Rig(finger_collision=True)
    glasses = [rig.add(f"glass_{i:02d}", rig.w.addArticulatedSystem(glass_urdf())) for i in range(10)]
    for g, (x, y) in zip(glasses, glass_positions()):
        g.setState(np.array([x, y, 0.09, 1, 0, 0, 0]), np.zeros(6))
        g.setControlMode(raisim.ControlMode.FORCE_AND_TORQUE)
    path = keys(seed)
    rig.ik(ORIGIN + path[0][1], 0.70)
    home = [rig.pose(g)[0] for g in glasses]
    u, un, z = np.zeros(3), np.zeros(3), np.zeros(9)
    hits, gap, hand, over, margin, tilt, moved = 0, np.inf, [], [], np.inf, np.zeros(10), np.zeros(10)
    while rig.t < T:
        if rig.k % CTRL == 0:
            p, v = rig.hand_pos() - ORIGIN, rig.hand_vel()[:3]
            goal, vgoal = min_jerk(path, rig.t)
            un = np.clip((90 * (goal - p) + 17 * (vgoal - v)) / LA, -NOMINAL_MAX, NOMINAL_MAX)
            z = np.r_[p / LP, v / LV, un]
            u = un if policy is None else np.clip(np.asarray(policy(z[None]), float).ravel(), -U_MAX, U_MAX)
            over.append(float(excess(z[None], u[None])[0]))
            margin = min(margin, float((OFFSETS - NORMALS @ p).min()))
            hand.append(p)
            poses = [rig.pose(g) for g in glasses]
            tilt = np.maximum(tilt, [np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))) for _, R in poses])
            moved = np.maximum(moved, [np.linalg.norm(o - h) for (o, _), h in zip(poses, home)])
            if rig.k % (5 * CTRL) == 0:
                last = clearance(rig, glasses)
                gap = min(gap, last)
            if log:
                rig.snap(z=z, u=u * LA, u_nominal=un * LA, ghost_target=ORIGIN + goal, hand_pos=ORIGIN + p, glass_tilt_deg=np.array([np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))) for _, R in poses]), clearance_m=last)
        rig.step(u * LA, 400 * _level(rig) - 40 * rig.hand_vel()[3:], 0.0, damping=0.0)
        hits += rig.robot_contacts() > 0
    m = dict(seed=seed, contact_steps=int(hits), glasses_toppled=int((tilt > 30).sum()), glasses_moved_over_2mm=int((moved > 2e-3).sum()),
             min_clearance_mm=1e3 * gap, min_barrier_mm=1e3 * margin, max_barrier_excess=max(over), torque_limited_steps=rig.saturated)
    return dict(metrics=m, path=np.array(hand), arrays=rig.arrays() if log else None)


def _level(rig):
    from .rig import R_to_rotvec
    return R_to_rotvec(rig.R0 @ rig.hand_R().T)
