"""Edge grasp task for demos 1 and 4: 14 inputs, 7 outputs (grip force and a 6D wrench on the block).

Only the top 6 mm of the block is between the pads, so a moderate force already means high pressure.
State x: position error (3, m), rotation error (3, rad), velocity errors (6), pad overlap (mm2), requested grip (N).
Command u: grip force per pad N (N), force on the block fx, fy, fz (N), moment tx, ty, tz (N mm). World frame, y = closing axis.
"""
from __future__ import annotations

import numpy as np

from .rig import CTRL, DT, G, PAD_H, PAD_W, Rig, R_to_rotvec, min_jerk, rotvec_to_R

SIZE, MASS, INERTIA, MU = (0.100, 0.050, 0.050), 0.60, 6.0e-4, 0.5  # m, kg, kg m2, friction
LAP, XY = 0.006, np.array([0.45, 0.0])
PEAK, P_LIMIT = 1.18, 147.13  # pressure = PEAK * force / overlap area; limit in kPa
CAP = P_LIMIT / PEAK * 1e-3  # N per mm2 at the pressure limit
KP, KD = 225.0, 30.0

# Limits written into the compiled networks (inside the true limits below).
N_MIN, CAP_IN = 12.0, 0.9 * CAP
RATIO_IN = np.array([0.13, 0.50, 0.60, 3.5, 0.8, 3.5])  # |fx fy fz| / N, |tx ty tz| / N (mm)
# True limits used to judge every controller.
# The block hangs LEVER below the pads, so a force along x also twists the grip.
TORSION_ARM, LEVER, RATIO_FY, RATIO_T = 10.0, 1e3 * (SIZE[2] - LAP) / 2, 0.55, 4.0  # mm, mm, -, mm

X_BOX = np.array([0.08, 0.08, 0.08, 0.25, 0.25, 0.25, 0.8, 0.8, 0.8, 3.0, 3.0, 3.0])
AREA, REQUEST = (110.0, 170.0), (2.0, 28.0)
U_SCALE = np.array([15.0, 8.0, 8.0, 8.0, 40.0, 15.0, 40.0])
X_SCALE = np.r_[X_BOX, AREA[1], REQUEST[1]]


def gains():
    """Unclipped law u = K x + b."""
    K, b = np.zeros((7, 14)), np.zeros(7)
    K[0, 13] = 1.0
    for i in range(3):
        K[1 + i, i], K[1 + i, 6 + i] = MASS * KP, MASS * KD
        K[4 + i, 3 + i], K[4 + i, 9 + i] = 1e3 * INERTIA * KP, 1e3 * INERTIA * KD
    b[3] = MASS * G
    return K, b


def clip_command(u, area):
    """Move commands inside the compiled limits: grip force first, then each wrench part against it."""
    u = np.array(u, dtype=float)
    u[:, 0] = np.minimum(np.maximum(u[:, 0], N_MIN), CAP_IN * area)
    bound = RATIO_IN * u[:, :1]
    u[:, 1:] = np.clip(u[:, 1:], -bound, bound)
    return u


def nominal_law(x):
    K, b = gains()
    return x @ K.T + b


def reference_law(x):
    return clip_command(nominal_law(x), x[:, 12])


def violation(u, area):
    """Largest relative excess over the true limits per row (0.02 = 2% over). <= 0 means feasible."""
    n = np.maximum(u[:, 0], 1e-3)
    slip = np.hypot(u[:, 1], u[:, 3]) + np.abs(u[:, 5] - LEVER * u[:, 1]) / TORSION_ARM
    return np.max([u[:, 0] / (CAP * np.maximum(area, 1.0)) - 1, slip / (2 * MU * n) - 1, np.abs(u[:, 2]) / (RATIO_FY * n) - 1,
                   np.abs(u[:, 4]) / (RATIO_T * n) - 1, np.abs(u[:, 6]) / (RATIO_T * n) - 1], axis=0)


def sample(n, rng, scale=1.0):
    return np.column_stack([rng.uniform(-1, 1, (n, 12)) * X_BOX * scale, rng.uniform(*AREA, n), rng.uniform(*REQUEST, n)])


def scenario(seed: int, kind: str = "shake") -> dict:
    """Target path and requested grip. The seed changes the shake pattern, block mass and friction slightly."""
    rng = np.random.default_rng([seed, 11])
    keys, t = [(0.0, np.zeros(6)), (0.8, np.zeros(6)), (1.6, np.r_[0, 0, 0.13, 0, 0, 0])], 1.6
    for i in range(6):
        t += 0.3
        amp = np.array([0.021, 0.015, 0.014, 0.07, 0.04, 0.07]) * rng.uniform(0.7, 1.0, 6) * (-1) ** (i + np.arange(6))
        keys.append((t, np.r_[0, 0, 0.13, 0, 0, 0] + amp))
    keys += [(t + 0.3, np.r_[0, 0, 0.13, 0, 0, 0]), (99.0, np.r_[0, 0, 0.13, 0, 0, 0])]
    request = {"shake": [(0, 3), (0.3, 3), (0.8, 25), (99, 25)], "calm": [(0, 3), (0.3, 3), (0.6, 13), (99, 13)],
               "surge": [(0, 3), (0.3, 3), (0.6, 13), (1.9, 13), (2.0, 26), (2.5, 26), (2.6, 4), (99, 4)]}[kind]
    if kind == "calm":
        keys = [(0.0, np.zeros(6)), (0.8, np.zeros(6)), (2.2, np.r_[0, 0, 0.10, 0, 0, 0]), (99.0, np.r_[0, 0, 0.10, 0, 0, 0])]
    pushes = [] if kind != "surge" else [(s, 0.12, rng.uniform(-1, 1, 3) * [1.0, 0.6, 0.6]) for s in (2.15, 2.8, 3.2)]
    return dict(keys=keys, request=request, pushes=pushes, mass=MASS * rng.uniform(0.97, 1.03), mu=MU * rng.uniform(1.0, 1.05), T=4.2)


def simulate(policy, seed: int = 42, kind: str = "shake", log: bool = False) -> dict:
    """Closed loop in RaiSim. `policy` maps (1, 14) states to (1, 7) commands at 500 Hz."""
    sc = scenario(seed, kind)
    rig = Rig(closing_axis=(0, 1, 0), mu=sc["mu"])
    block = rig.add("block", rig.w.addBox(*SIZE, sc["mass"]))
    block.setPosition(XY[0], XY[1], SIZE[2] / 2)
    z0 = rig.ik_pad_height(XY, SIZE[2] - LAP + PAD_H / 2, 0.24, 0.35)
    home = np.r_[XY, z0]
    f_pad, start, grip, cmd = 0.0, None, 0.0, np.zeros(7)
    rec = {k: [] for k in ("x", "u", "err", "slip", "pressure", "raw_pressure", "force")}
    while rig.t < sc["T"]:
        if rig.k % CTRL == 0:
            R = rig.hand_R()
            normal = float(np.mean(np.abs(rig.pad_wrenches()[:, :3] @ R[:, 0])))
            f_pad += DT * CTRL / 0.02 * (normal - f_pad)
            p_block, _ = rig.pose(block)
            rel = R.T @ (p_block - rig.pad_centre())  # block centre in the hand frame: closing, width, down
            lap = max(0.0, PAD_H / 2 - (rel[2] - SIZE[2] / 2)) if rel[2] > 0 else 0.0
            wide = max(0.0, min(PAD_W, PAD_W / 2 + SIZE[0] / 2 - abs(rel[1])))
            touching = normal > 0.2
            per_pad = np.abs(rig.pad_wrenches()[:, :3] @ R[:, 0])
            area = min(lap, PAD_H) * wide * 1e6 if touching else LAP * PAD_W * 1e6
            pressure = PEAK * f_pad / area * 1e3 if touching and area > 50.0 else 0.0  # undefined once the block has slid out
            ref, vref = min_jerk(sc["keys"], rig.t)
            V, req = rig.hand_vel(), min_jerk([(a, [b]) for a, b in sc["request"]], rig.t)[0][0]
            x = np.r_[home + ref[:3] - rig.hand_pos(), R_to_rotvec(rotvec_to_R(ref[3:]) @ rig.R0 @ R.T), vref - V, area, req]
            cmd = np.asarray(policy(x[None]), dtype=float).ravel()
            if not np.isfinite(cmd).all():
                raise FloatingPointError("policy output is not finite")
            grip = rig.servo(max(cmd[0], 0.0), f_pad)
            if rig.t >= 0.8:
                start = rel if start is None else start
                rec["slip"].append(1e3 * np.linalg.norm(rel - start))
                rec["err"].append(1e3 * np.linalg.norm(x[:3]))
                rec["pressure"].append(pressure)
                rec["raw_pressure"].append(PEAK * per_pad.max() / area * 1e3 if touching and area > 50.0 else 0.0)
                rec["force"].append(f_pad)
                rec["x"].append(x)
                rec["u"].append(cmd)
            push = sum((np.asarray(f) for s, d, f in sc["pushes"] if s <= rig.t < s + d), np.zeros(3))
            if log:
                rig.snap(x=x, u=cmd, pad_force=f_pad, pressure_kPa=pressure, overlap_mm2=area,
                         slip_mm=rec["slip"][-1] if rec["slip"] else 0.0, target_pos=home + ref[:3], push=push)
        # A lost block needs no wrench: the hand just follows the commanded acceleration.
        acc, ang = cmd[1:4] / MASS - [0, 0, G], cmd[4:] * 1e-3 / INERTIA
        if push.any():
            block.setExternalForce(0, push)
        rig.step(np.clip(acc, -60, 60), np.clip(ang, -200, 200), grip, load=np.r_[cmd[1:4], cmd[4:] * 1e-3] * (f_pad > 0.5 and rig.t > 0.8))
    x, u = np.array(rec["x"]), np.array(rec["u"])
    v = violation(u, x[:, 12])
    p_block, _ = rig.pose(block)
    out = dict(kind=kind, seed=seed, held=bool(p_block[2] > 0.09), max_slip_mm=float(max(rec["slip"])),
               max_pressure_kPa=float(max(rec["pressure"])), max_pad_force_N=float(max(rec["force"])),
               unfiltered_peak_pressure_kPa=float(max(rec["raw_pressure"])), unfiltered_ticks_over_limit=int((np.array(rec["raw_pressure"]) > P_LIMIT).sum()),
               tracking_rmse_mm=float(np.sqrt(np.mean(np.square(rec["err"])))),
               command_violation_pct=100.0 * float((v > 1e-6).mean()), max_command_violation=float(max(0.0, v.max())),
               pressure_violation_pct=100.0 * float((np.array(rec["pressure"]) > P_LIMIT).mean()), torque_limited_steps=rig.saturated)
    out["safe"] = bool(out["held"] and out["max_slip_mm"] <= 5.0 and out["max_pressure_kPa"] <= P_LIMIT)
    return dict(metrics=out, states=x, arrays=rig.arrays() if log else None)
