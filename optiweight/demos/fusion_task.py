"""Demo 3 task: carry a block with three sensors, 38 inputs, 7 outputs.

Proprioception (14): joint angles relative to the start pose and joint speeds, 6 arm joints and the gripper knuckle.
Touch (12): force (N) and moment (N mm) on each pad, hand frame.
Vision (12): position (m) and rotation (rad) of the block, then of the target.
Output: hand acceleration (3, m/s2), angular acceleration (3, rad/s2), grip force (N).
The command is a sum of one term per sensor. A missing sensor sends zeros and flag 0, and its term must vanish.
"""
from __future__ import annotations

import itertools

import numpy as np

from .rig import CTRL, DT, G, MIMIC, PAD_H, Rig, R_to_rotvec, min_jerk, rotvec_to_R

NAMES, DIMS = ("proprio", "touch", "vision"), (14, 12, 12)
SIZE, MASS, MU, XY = (0.050, 0.050, 0.060), 0.40, 0.5, np.array([0.45, 0.0])
KP, KD, A_MAX, W_MAX, GRIP = 100.0, 20.0, 8.0, 30.0, 9.0
BOX = (np.r_[np.full(6, 0.45), 0.4, np.full(6, 1.0), 0.5], np.tile([25.0, 10.0, 10.0, 300.0, 300.0, 300.0], 2),
       np.r_[[0.12, 0.12, 0.16], np.full(3, 0.2), [0.12, 0.12, 0.16], np.full(3, 0.2)])
OUT_SCALE = np.array([8.0, 8.0, 8.0, 20.0, 20.0, 20.0, 5.0])
REGIMES = [r for r in itertools.product((1, 0), repeat=3) if any(r)]


class Terms:
    """The three target terms. Proprioception needs the arm Jacobian, taken from RaiSim."""

    def __init__(self):
        self.rig = Rig()
        self.rig.ik_pad_height(XY, 0.035, 0.24, 0.30)
        self.q0 = np.array(self.rig.r.getGeneralizedCoordinate()).ravel().copy()

    def proprio(self, x):
        out, rig = np.zeros((len(x), 7)), self.rig
        for i, row in enumerate(x):
            q = self.q0.copy()
            q[:6] += row[:6]
            for name, sign in MIMIC.items():
                q[rig.vi[f"robotiq_85_{name}_joint"]] += sign * row[6]
            rig.r.setState(q, np.zeros(rig.n))
            out[i, :6] = -KD * rig.jac()[:, :6] @ row[7:13]
        out[:, 6] = GRIP
        return out

    @staticmethod
    def touch(x):
        f, m = x[:, :3] + x[:, 6:9], x[:, 3:6] + x[:, 9:12]
        out = np.zeros((len(x), 7))
        out[:, 6] = 1.5 * np.maximum(np.hypot(f[:, 1], f[:, 2]) - 3.0, 0.0)
        out[:, 3:6] = 0.005 * m
        return out

    @staticmethod
    def vision(x):
        e = x[:, 6:] - x[:, :6]
        return np.column_stack([A_MAX * np.tanh(KP * e[:, :3] / A_MAX), W_MAX * np.tanh(KP * e[:, 3:] / W_MAX), np.zeros(len(x))])

    def __call__(self, i, x):
        return (self.proprio, self.touch, self.vision)[i](x)


def sample(i, n, rng):
    x = rng.uniform(-1, 1, (n, DIMS[i])) * BOX[i]
    if i == 2:  # the block is usually near the target
        near = rng.random(n) < 0.7
        x[near, 6:] = np.clip(x[near, :6] + rng.normal(size=(near.sum(), 6)) * np.r_[np.full(3, 0.04), np.full(3, 0.08)], -BOX[2][6:], BOX[2][6:])
    return x


SCHEDULES = {"all sensors": [], "vision off 2.0-2.5 s": [(2.0, 2.5, 2)], "touch off 3.0-3.6 s": [(3.0, 3.6, 1)],
             "vision, then touch": [(2.0, 2.5, 2), (3.0, 3.6, 1)]}


def simulate(policy, q0, seed=42, schedule="vision, then touch", log=False, T=5.0) -> dict:
    """Closed loop in RaiSim. `policy` maps (1, 41) sensors and flags to (1, 7)."""
    rng = np.random.default_rng([seed, 13])
    rig = Rig(mu=MU * rng.uniform(1.0, 1.1))
    mass = MASS * rng.uniform(0.95, 1.05)
    block = rig.add("block", rig.w.addBox(*SIZE, mass))
    block.setPosition(XY[0], XY[1], SIZE[2] / 2)
    rig.ik_pad_height(XY, 0.035, 0.24, 0.30)
    keys, t = [(0, np.zeros(6)), (0.8, np.zeros(6)), (1.6, np.r_[0, 0, 0.10, 0, 0, 0])], 1.6
    for i in range(5):
        t += 0.6
        keys.append((t, np.r_[0, 0, 0.10, 0, 0, 0] + np.array([0.05, 0.06, 0.02, 0.08, 0.08, 0.12]) * rng.uniform(0.5, 1, 6) * rng.choice([-1, 1], 6)))
    keys.append((99.0, keys[-1][1]))
    home, touch, f_pad, start, slip, grip, u = np.r_[XY, SIZE[2] / 2], np.zeros(12), 0.0, None, 0.0, 0.0, np.zeros(7)
    err, seen, outside = [], [], 0
    push = [(3.2, 0.1, rng.uniform(-1, 1, 3) * 1.5)]
    while rig.t < T:
        if rig.k % CTRL == 0:
            R = rig.hand_R()
            raw = rig.pad_wrenches()
            w = np.concatenate([np.r_[R.T @ p[:3], 1e3 * R.T @ p[3:]] for p in raw])
            touch += DT * CTRL / 0.01 * (w - touch)
            f_pad += DT * CTRL / 0.02 * (float(np.mean(np.abs(raw[:, :3] @ R[:, 0]))) - f_pad)
            q, qd = (np.array(v).ravel() for v in (rig.r.getGeneralizedCoordinate(), rig.r.getGeneralizedVelocity()))
            p_block, R_block = rig.pose(block)
            target = min_jerk(keys, rig.t)[0]
            sensors = [np.r_[q[:6] - q0[:6], q[rig.knuckle] - q0[rig.knuckle], qd[:6], qd[rig.knuckle]], touch,
                       np.r_[p_block - home, R_to_rotvec(R_block), target]]
            outside += any((np.abs(s) > b).any() for s, b in zip(sensors, BOX))
            flags = np.array([float(not any(a <= rig.t < b and i == k for a, b, k in SCHEDULES[schedule])) for i in range(3)])
            z = np.r_[np.concatenate([np.clip(s, -b, b) * f for s, b, f in zip(sensors, BOX, flags)]), flags]
            u = np.asarray(policy(z[None]), float).ravel()
            grip = rig.servo(max(u[6], 0.0) * min(1.0, rig.t / 0.3), f_pad)
            rel = R.T @ (p_block - rig.pad_centre())
            if rig.t >= 0.8:
                start = rel if start is None else start
                slip = max(slip, 1e3 * float(np.linalg.norm(rel - start)))
                err.append(1e3 * np.linalg.norm(p_block - home - target[:3]))
                seen.append(z)
            force = sum((f for s, d, f in push if s <= rig.t < s + d), np.zeros(3))
            if log:
                rig.snap(sensors=z, flags=flags, u=u, pad_force=f_pad, slip_mm=slip, target_pos=home + target[:3], target_rotvec=target[3:], push=force)
        lifted = rig.t > 0.8 and f_pad > 0.5
        if force.any():
            block.setExternalForce(0, force)
        rig.step(np.clip(u[:3], -40, 40) * (rig.t > 0.5), np.clip(u[3:6], -150, 150) * (rig.t > 0.5), grip,
                 load=np.r_[0, 0, MASS * G * lifted, 0, 0, 0])
    m = dict(schedule=schedule, seed=seed, held=bool(rig.pose(block)[0][2] > 0.08), tracking_rmse_mm=float(np.sqrt(np.mean(np.square(err)))),
             final_error_mm=float(err[-1]), max_slip_mm=slip, steps_outside_sensor_range=int(outside), torque_limited_steps=rig.saturated)
    return dict(metrics=m, states=np.array(seen), arrays=rig.arrays() if log else None)
