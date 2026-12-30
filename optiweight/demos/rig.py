"""RaiSim world with a Kinova 6-joint arm and a Robotiq 2F-85: 7 actuated DOF, torque control.

Physics runs at 2 kHz, the network and the pose log at 500 Hz. All motion comes from integrate().
OPTIWEIGHT_RAISIM_RSC must point to the RaiSim `rsc` folder, which holds the robot model.
Set OPTIWEIGHT_RAISIMPY to the folder with the raisimpy module if it is not on the Python path.
"""
from __future__ import annotations

import os
import re
import sys
import tempfile

import numpy as np

if "OPTIWEIGHT_RAISIMPY" in os.environ:
    sys.path.insert(0, os.environ["OPTIWEIGHT_RAISIMPY"])
RSC = os.environ.get("OPTIWEIGHT_RAISIM_RSC")
import raisimpy as raisim  # noqa: E402

DT, CTRL = 0.0005, 4  # s, physics steps per control tick
PAD_W, PAD_H, PAD_DROP = 0.022, 0.038, 0.032  # pad collision box (URDF) and its offset below the tip joint, m
G = 9.81
SIDES = ("left", "right")
MIMIC = {"left_knuckle": 1, "left_finger_tip": -1, "right_knuckle": -1, "right_finger_tip": 1,
         "left_inner_knuckle": 1, "right_inner_knuckle": -1}
# Extra finger boxes: (centre x sign, size). Used when the whole hand must be able to touch obstacles.
FINGER_BOX, FINGER_X, FINGER_Z = (0.026, 0.022, 0.05), 0.008, 0.018


def _urdf(finger_collision: bool) -> str:
    if RSC is None:
        raise RuntimeError("set OPTIWEIGHT_RAISIM_RSC to the RaiSim rsc folder")
    s = open(RSC + "/robotiq_2f85/kinova_robotiq.urdf").read()
    s = s.replace("../kinova/meshes/", RSC + "/kinova/meshes/")
    s = s.replace('filename="meshes/', f'filename="{RSC}/robotiq_2f85/meshes/')
    if finger_collision:
        for side, sign in zip(SIDES, (-1, 1)):
            tag = f'<link name="robotiq_85_{side}_finger_tip_link">'
            box = (f'<collision><origin xyz="{sign * FINGER_X} 0 {FINGER_Z}" rpy="0 0 0"/><geometry>'
                   f'<box size="{" ".join(map(str, FINGER_BOX))}"/></geometry></collision>')
            if tag not in s:
                raise RuntimeError("unexpected robot URDF")
            s = s.replace(tag, tag + box)
    return s


def quat(R) -> list:
    """Rotation matrix to (w, x, y, z)."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2 * (1 if R[2, 1] >= R[1, 2] else -1)
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2 * (1 if R[0, 2] >= R[2, 0] else -1)
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2 * (1 if R[1, 0] >= R[0, 1] else -1)
    return [w, x, y, z]


def rotvec_to_R(r) -> np.ndarray:
    a = np.linalg.norm(r)
    if a < 1e-12:
        return np.eye(3)
    k = np.asarray(r) / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def R_to_rotvec(D) -> np.ndarray:
    v = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]) / 2
    n = np.linalg.norm(v)
    return v * (np.arctan2(n, (np.trace(D) - 1) / 2) / n) if n > 1e-9 else v


def min_jerk(keys, t):
    """Piecewise minimum-jerk path through (time, vector) keys: position and velocity."""
    if t <= keys[0][0]:
        return np.array(keys[0][1], float), np.zeros(len(keys[0][1]))
    for (t0, a), (t1, b) in zip(keys, keys[1:]):
        if t <= t1:
            s, d = (t - t0) / (t1 - t0), np.subtract(b, a)
            return a + d * s ** 3 * (10 - 15 * s + 6 * s * s), d * 30 * s * s * (1 - s) ** 2 / (t1 - t0)
    return np.array(keys[-1][1], float), np.zeros(len(keys[-1][1]))


class Rig:
    def __init__(self, closing_axis=(1, 0, 0), finger_collision=False, mu=0.5):
        self.w = raisim.World()
        self.w.setTimeStep(DT)
        self.w.setContactSolverParam(1.0, 1.0, 1.0, 1000, 1e-12)
        self.w.setGravity(np.array([0, 0, -G]))
        self.w.setDefaultMaterial(mu, 0.0, 0.01)
        self.w.addGround(0.0)
        text = _urdf(finger_collision)
        with tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False) as f:
            f.write(text)
        self.r = self.w.addArticulatedSystem(f.name)
        os.unlink(f.name)
        self.r.setName("robot")
        self.r.setControlMode(raisim.ControlMode.FORCE_AND_TORQUE)
        self.effort = np.array([float(re.search(rf'<joint name="kinova_joint_{i}".*?effort="([0-9.]+)"', text, re.S).group(1))
                                for i in range(1, 7)])
        self.n, self.t, self.k = self.r.getDOF(), 0.0, 0
        x, z = np.array(closing_axis, float), np.array([0, 0, -1.0])
        self.R0 = np.stack([x, np.cross(z, x), z], axis=1)
        frames = {f.name for f in self.r.getFrames()}
        joints = re.findall(r'<joint name="([^"]+)"[^>]*>.*?<child link="([^"]+)"', text, re.S)
        self.links = [(c, self.r.getFrameIdxByName(j)) for j, c in joints if j in frames]
        self.tips = [self.r.getBodyIdx(f"robotiq_85_{s}_finger_tip_link") for s in SIDES]
        self.tip_frames = [self.r.getFrameIdxByName(f"robotiq_85_{s}_finger_tip_joint") for s in SIDES]
        self.vi = {j: self.r.getGeneralizedVelocityIndex(j) for j in self.r.getMovableJointNames()}
        self.knuckle = self.vi["robotiq_85_left_knuckle_joint"]
        self.tip_joint = self.vi["robotiq_85_left_finger_tip_joint"]
        self.hand = self.r.getFrameIdxByName("grasp_frame_joint")
        self.objs, self.frames, self.trim, self.saturated = {}, [], 0.0, 0
        self._J = None

    # ---- objects and kinematics
    def add(self, name, obj):
        obj.setName(name)
        self.objs[name] = obj
        return obj

    def pose(self, obj):
        if hasattr(obj, "getGeneralizedCoordinate"):
            return np.array(obj.getBodyPosition(0)).ravel(), np.array(obj.getBodyOrientation(0)).reshape(3, 3)
        return np.array(obj.getPosition()).ravel(), np.array(obj.getOrientation()).reshape(3, 3)

    def hand_pos(self):
        return np.array(self.r.getFramePosition(self.hand)).ravel()

    def hand_R(self):
        return np.array(self.r.getFrameOrientation(self.hand)).reshape(3, 3)

    def jac(self):
        return np.vstack([np.array(self.r.getDenseFrameJacobian("grasp_frame_joint")),
                          np.array(self.r.getDenseFrameRotationalJacobian("grasp_frame_joint"))])

    def hand_vel(self):
        return self.jac() @ self.r.getGeneralizedVelocity()

    def pad_centre(self):
        """Mean pad centre in the world."""
        tips = [np.array(self.r.getFramePosition(i)).ravel() for i in self.tip_frames]
        return np.mean(tips, axis=0) + PAD_DROP * self.hand_R()[:, 2]

    def ik(self, pos, grip, q0=(0.0, 2.9, 1.3, 4.2, 1.4, 0.0)):
        """Place the hand at pos, pointing down, elbow up."""
        q, best, rng = np.zeros(self.n), None, np.random.default_rng(0)
        for name, sign in MIMIC.items():
            q[self.vi[f"robotiq_85_{name}_joint"]] = sign * grip
        for trial in range(60):
            q[:6] = np.array(q0) + (rng.normal(size=6) * 0.6 if trial else 0)
            for _ in range(300):
                self.r.setState(q, np.zeros(self.n))
                e = np.r_[pos - self.hand_pos(), R_to_rotvec(self.R0 @ self.hand_R().T)]
                if np.linalg.norm(e) < 1e-9:
                    break
                J = self.jac()[:, :6]
                q[:6] += np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), e), -0.2, 0.2)
            low = min(self.r.getFramePosition(i)[2] for c, i in self.links if c in ("kinova_link_3", "kinova_link_4", "kinova_link_5"))
            if np.linalg.norm(e) < 1e-6 and low > 0.28 and (best is None or low > best[0]):
                best = (low, q.copy())
        if best is None:
            raise RuntimeError("no inverse kinematics solution")
        self.r.setState(best[1], np.zeros(self.n))
        self._J = None
        return best[1]

    def ik_pad_height(self, xy, pad_z, grip, closed):
        """Place the hand so the pads are at pad_z once closed to the knuckle angle `closed`."""
        self.ik(np.array([*xy, 0.25]), closed)
        z = pad_z - (self.pad_centre()[2] - self.hand_pos()[2])
        self.ik(np.array([*xy, z]), grip)
        return z

    # ---- control
    def step(self, acc, ang_acc, grip_force, load=np.zeros(6), damping=0.25):
        """One physics step. Joint torques realise a hand acceleration and carry the `load` wrench."""
        J, qd = self.jac(), np.array(self.r.getGeneralizedVelocity()).ravel()
        Jdqd = np.zeros(6) if self._J is None else (J - self._J) @ qd / DT
        self._J = J
        Ja = J[:, :6]
        a = np.r_[acc, ang_acc] - Jdqd
        M = np.array(self.r.getMassMatrix())
        tau = np.array(self.r.getNonlinearities(np.array([0, 0, -G]))).ravel().copy()
        tau[:6] += M[:6, :6] @ (Ja.T @ np.linalg.solve(Ja @ Ja.T + 1e-6 * np.eye(6), a)) + Ja.T @ load
        Jt = np.array(self.r.getDenseJacobian(self.tips[0], np.array(self.r.getBodyPosition(self.tips[0])).ravel()))
        arm = abs(float(self.hand_R()[:, 0] @ (Jt[:, self.knuckle] - Jt[:, self.tip_joint])))  # pad travel per knuckle rad
        tau[self.knuckle] += 2 * grip_force * arm - damping * qd[self.knuckle]
        self.saturated += int(np.any(np.abs(tau[:6]) > self.effort))
        tau[:6] = np.clip(tau[:6], -self.effort, self.effort)
        self.tau = tau
        self.r.setGeneralizedForce(tau)
        self.w.integrate()
        self.t += DT
        self.k += 1

    def servo(self, ref, measured):
        """Slow integral trim, the same for every controller, so commanded and measured pad force agree."""
        if measured > 0.5:
            self.trim = float(np.clip(self.trim + 8 * DT * CTRL * (ref - measured), -0.25 * abs(ref), 0.25 * abs(ref)))
        return max(0.0, ref + self.trim)

    # ---- sensing
    def pad_wrenches(self):
        """Contact force (N) and moment about the pad centre (N m) on each pad, world frame. Shape (2, 6)."""
        out, centre = np.zeros((2, 6)), [np.array(self.r.getFramePosition(i)).ravel() + PAD_DROP * self.hand_R()[:, 2] for i in self.tip_frames]
        for c in self.r.getContacts():
            b = c.getlocalBodyIndex()
            if b not in self.tips or c.skip() or c.isSelfCollision():
                continue
            f = np.array(c.getContactFrame()).reshape(3, 3).T @ np.array(c.getImpulse()).ravel() / DT
            f = f if c.isObjectA() else -f
            i = self.tips.index(b)
            out[i] += np.r_[f, np.cross(np.array(c.getPosition()).ravel() - centre[i], f)]
        return out

    def robot_contacts(self) -> int:
        return sum(1 for c in self.r.getContacts() if not c.skip() and not c.isSelfCollision())

    # ---- log
    def snap(self, **signals):
        link = [(np.array(self.r.getFramePosition(i)).ravel(), quat(np.array(self.r.getFrameOrientation(i)).reshape(3, 3))) for _, i in self.links]
        obj = [self.pose(o) for o in self.objs.values()]
        self.frames.append(dict(
            t=self.t, link_pos=[p for p, _ in link], link_quat=[q for _, q in link],
            obj_pos=[p for p, _ in obj], obj_quat=[quat(R) for _, R in obj],
            q=np.array(self.r.getGeneralizedCoordinate()).ravel(), qd=np.array(self.r.getGeneralizedVelocity()).ravel(),
            tau=getattr(self, "tau", np.zeros(self.n)).copy(), pad_wrench=self.pad_wrenches(), robot_contacts=self.robot_contacts(), **signals))

    def arrays(self) -> dict:
        out = {k: np.array([f[k] for f in self.frames]) for k in self.frames[0]}
        out["link_names"], out["obj_names"] = np.array([c for c, _ in self.links]), np.array(list(self.objs))
        return out


def raisim_version() -> str:
    return raisim.__version__


def save_log(path, arrays: dict, meta: dict) -> None:
    import json
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)
