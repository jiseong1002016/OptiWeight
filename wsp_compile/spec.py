"""Declarative specifications and YAML/JSON serialization for `wsp_compile`.

Defines four optimal-control specification dataclasses that can be analytically
compiled into minimal-NNZ exact-equivalent standard neural networks without
gradient descent:
  1. EllipticQPSpec      — Convex/elliptic friction-cone + pressure-cap grasp QP
  2. MultiCBFSpec        — Multi-barrier Control Barrier Function QP
  3. HybridGateSpec      — Piecewise-affine / hysteresis stiffness-switch automaton
  4. NullSpacePatchSpec  — Orthogonal null-space safety/adaptation patch (GRU/MLP)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import yaml

SpecType = Union[
    "EllipticQPSpec",
    "MultiCBFSpec",
    "HybridGateSpec",
    "NullSpacePatchSpec",
]


def _is_spd(mat: np.ndarray, tol: float = 1e-9) -> bool:
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        return False
    if not np.allclose(mat, mat.T, atol=1e-8):
        return False
    eigs = np.linalg.eigvalsh(0.5 * (mat + mat.T))
    return bool(np.min(eigs) > tol)


# ---------------------------------------------------------------------------
# 1. Convex / Elliptic Friction-Cone + Pressure-Cap Grasp QP
# ---------------------------------------------------------------------------
@dataclass
class EllipticQPSpec:
    """Declarative spec for an elliptic friction-cone + pressure-cap grasp QP.

    Decision variable: u = [f_n, f_tx, f_ty, ...] in R^d (d >= 2).
    Input observation: obs = [u_cmd (d), area_mm2 (1), peak_ratio (1)] in R^{d+2}.

    Objective:
        min_{u}  0.5 * (u - u_cmd)^T Q (u - u_cmd)
    Subject to:
        f_min <= u_0 <= f_cap(area_mm2, peak_ratio) <= f_max
        -tangential_limit <= u_j <= tangential_limit     (j = 1..d-1)
        Inscribed polyhedral elliptic friction cone:
            sum_{j=1}^{d-1} (v_{k,j} / mu_j) * u_j - cos(pi/N_f) * u_0 <= 0
        plus optional extra linear constraints extra_G @ u <= extra_h.
    """

    name: str = "elliptic_grasp_qp"
    control_dim: int = 3
    Q_diag: Optional[List[float]] = None
    Q: Optional[List[List[float]]] = None
    mu: List[float] = field(default_factory=lambda: [0.45, 0.35])
    cone_facets: int = 8
    f_min: float = 3.5
    f_max: float = 23.5
    tangential_limit: float = 15.0
    p_gate_kpa: float = 147.13
    peak_factor: float = 1.18
    area_cap_gain: float = 0.122
    rho_guard: float = 0.90
    rho_back: float = 0.95
    k_rho_guard: float = 18.0
    k_rho_back: float = 45.0
    extra_G: Optional[List[List[float]]] = None
    extra_h: Optional[List[float]] = None
    num_loops: int = 48
    admm_rho: Optional[float] = None
    admm_alpha: float = 1.6
    elastic: bool = False
    eps_halt: float = 1e-4
    quant_margin: Optional[float] = None

    def __post_init__(self) -> None:
        if self.control_dim < 2:
            raise ValueError(f"EllipticQPSpec requires control_dim >= 2, got {self.control_dim}")
        if self.Q is None and self.Q_diag is None:
            self.Q_diag = [1.0] + [2.0] * (self.control_dim - 1)
        q_mat = self.cost_matrix()
        if q_mat.shape != (self.control_dim, self.control_dim) or not _is_spd(q_mat):
            raise ValueError("Cost matrix Q must be symmetric positive definite of shape (d, d)")
        if len(self.mu) != self.control_dim - 1:
            raise ValueError(f"len(mu) must equal control_dim - 1 ({self.control_dim - 1}), got {len(self.mu)}")
        if any(m <= 0.0 for m in self.mu):
            raise ValueError("All friction coefficients mu must be strictly positive")
        if self.control_dim == 3 and self.cone_facets < 4:
            raise ValueError("cone_facets must be >= 4 for 3D elliptic cone")
        if not (0.0 < self.f_min < self.f_max):
            raise ValueError(f"Require 0 < f_min < f_max, got f_min={self.f_min}, f_max={self.f_max}")
        if self.tangential_limit <= 0.0:
            raise ValueError("tangential_limit must be positive")
        if self.extra_G is not None:
            if self.extra_h is None or len(self.extra_G) != len(self.extra_h):
                raise ValueError("extra_G and extra_h must have matching row count")
            for row in self.extra_G:
                if len(row) != self.control_dim:
                    raise ValueError(f"Each row of extra_G must have length {self.control_dim}")
        if not (1.0 <= self.admm_alpha <= 1.95):
            raise ValueError(f"admm_alpha must be in [1.0, 1.95], got {self.admm_alpha}")
        if self.num_loops < 1:
            raise ValueError("num_loops must be >= 1")

    @property
    def kind(self) -> str:
        return "elliptic_qp"

    @property
    def input_dim(self) -> int:
        return self.control_dim + 2

    def cost_matrix(self) -> np.ndarray:
        if self.Q is not None:
            return np.asarray(self.Q, dtype=np.float64)
        assert self.Q_diag is not None
        return np.diag(np.asarray(self.Q_diag, dtype=np.float64))

    def build_inequality_system(self) -> tuple[np.ndarray, np.ndarray]:
        """Build exact polyhedral elliptic friction-cone matrix G and RHS h (G u <= h)."""
        d = self.control_dim
        rows: List[np.ndarray] = []
        rhs: List[float] = []

        if d == 2:
            # Exact 2D friction cone: |u_1| <= mu_0 * u_0
            r_pos = np.array([-self.mu[0], 1.0], dtype=np.float64)
            r_neg = np.array([-self.mu[0], -1.0], dtype=np.float64)
            rows.extend([r_pos, r_neg])
            rhs.extend([0.0, 0.0])
        elif d == 3:
            # Inscribed N_f-gon inside elliptic cone (u_1/mu_0)^2 + (u_2/mu_1)^2 <= u_0^2
            # Every point satisfying G u <= 0 is provably strictly inside the Euclidean cone!
            c_in = float(np.cos(np.pi / self.cone_facets))
            thetas = np.linspace(0.0, 2.0 * np.pi, self.cone_facets, endpoint=False)
            for th in thetas:
                row = np.array(
                    [-c_in, float(np.cos(th)) / self.mu[0], float(np.sin(th)) / self.mu[1]],
                    dtype=np.float64,
                )
                rows.append(row)
                rhs.append(0.0)
        else:
            # Inscribed L1 cross-polytope inside d-dim elliptic cone:
            # sum_{j=1}^{d-1} |u_j / mu_{j-1}| <= u_0  ==>  ||u_t / mu||_2 <= ||u_t / mu||_1 <= u_0
            # Plus axis-aligned 2*(d-1) faces scaled by 1/sqrt(d-1) for exact inner containment.
            scale = 1.0 / float(np.sqrt(d - 1))
            for j in range(1, d):
                for sgn in (1.0, -1.0):
                    row = np.zeros(d, dtype=np.float64)
                    row[0] = -scale
                    row[j] = sgn / self.mu[j - 1]
                    rows.append(row)
                    rhs.append(0.0)

        if self.extra_G is not None and self.extra_h is not None:
            for g_row, h_val in zip(self.extra_G, self.extra_h):
                rows.append(np.asarray(g_row, dtype=np.float64))
                rhs.append(float(h_val))

        return np.vstack(rows), np.asarray(rhs, dtype=np.float64)

    def pressure_cap_force(self, area_mm2: float, peak_ratio: float) -> float:
        """Exact piecewise-linear pressure-safe normal force ceiling f_cap [N]."""
        raw = self.area_cap_gain * float(area_mm2)
        backoff = (
            self.k_rho_guard * max(0.0, float(peak_ratio) - self.rho_guard)
            + self.k_rho_back * max(0.0, float(peak_ratio) - self.rho_back)
        )
        return float(np.clip(raw - backoff, self.f_min, self.f_max))


# ---------------------------------------------------------------------------
# 2. Multi-Barrier Control Barrier Function QP (Multi-CBF-QP)
# ---------------------------------------------------------------------------
@dataclass
class MultiCBFSpec:
    """Declarative spec for a Multi-Barrier CBF-QP safety filter.

    Input: inp = [x (state_dim), u_nom (control_dim)] in R^{state_dim + control_dim}.
    Solves:
        min_{u in [u_min, u_max], delta >= 0}
            0.5 * (u - u_nom)^T H (u - u_nom) + 0.5 * sum_i p_i * delta_i^2
        s.t.  A_cbf @ u - delta <= C_x @ x + b_0
    where slack_weights=None sets delta == 0 (exact hard barriers).
    """

    name: str = "multi_cbf_safety_filter"
    state_dim: int = 4
    control_dim: int = 2
    H: List[List[float]] = field(default_factory=lambda: [[1.0, 0.0], [0.0, 1.0]])
    A_cbf: List[List[float]] = field(default_factory=list)
    C_x: List[List[float]] = field(default_factory=list)
    b_0: List[float] = field(default_factory=list)
    u_min: List[float] = field(default_factory=lambda: [-5.0, -5.0])
    u_max: List[float] = field(default_factory=lambda: [5.0, 5.0])
    slack_weights: Optional[List[float]] = None
    barrier_names: Optional[List[str]] = None
    num_loops: int = 128
    admm_rho: Optional[float] = None
    admm_alpha: float = 1.6
    elastic: bool = False
    eps_halt: float = 1e-4
    quant_margin: Optional[float] = None

    def __post_init__(self) -> None:
        if self.state_dim < 0:
            raise ValueError("state_dim must be >= 0")
        if self.control_dim < 1:
            raise ValueError("control_dim must be >= 1")
        h_mat = np.asarray(self.H, dtype=np.float64)
        if h_mat.shape != (self.control_dim, self.control_dim) or not _is_spd(h_mat):
            raise ValueError("H must be SPD of shape (control_dim, control_dim)")
        m = len(self.A_cbf)
        if m < 1:
            raise ValueError("MultiCBFSpec requires at least 1 barrier row in A_cbf")
        a_mat = np.asarray(self.A_cbf, dtype=np.float64)
        if a_mat.shape != (m, self.control_dim):
            raise ValueError(f"A_cbf must have shape ({m}, {self.control_dim}), got {a_mat.shape}")
        if np.any(np.linalg.norm(a_mat, axis=1) < 1e-12):
            raise ValueError("Every row of A_cbf must have nonzero norm")
        if self.state_dim > 0:
            cx_mat = np.asarray(self.C_x, dtype=np.float64)
            if cx_mat.shape != (m, self.state_dim):
                raise ValueError(f"C_x must have shape ({m}, {self.state_dim}), got {cx_mat.shape}")
        if len(self.b_0) != m:
            raise ValueError(f"len(b_0) must equal num_barriers ({m})")
        if len(self.u_min) != self.control_dim or len(self.u_max) != self.control_dim:
            raise ValueError("u_min and u_max must have length control_dim")
        if any(lo >= hi for lo, hi in zip(self.u_min, self.u_max)):
            raise ValueError("Require strictly u_min[i] < u_max[i] for all control dims")
        if self.slack_weights is not None:
            if len(self.slack_weights) != m or any(w <= 0.0 for w in self.slack_weights):
                raise ValueError("slack_weights must have length m with strictly positive values")
        if self.barrier_names is None:
            self.barrier_names = [f"barrier_{i}" for i in range(m)]
        elif len(self.barrier_names) != m:
            raise ValueError("barrier_names must match number of barriers")

    @property
    def kind(self) -> str:
        return "multi_cbf"

    @property
    def num_barriers(self) -> int:
        return len(self.A_cbf)

    @property
    def input_dim(self) -> int:
        return self.state_dim + self.control_dim

    @classmethod
    def from_linear_system(
        cls,
        F: Sequence[Sequence[float]],
        G_dyn: Sequence[Sequence[float]],
        barrier_normals: Sequence[Sequence[float]],
        barrier_offsets: Sequence[float],
        alphas: Sequence[float],
        H: Sequence[Sequence[float]],
        u_min: Sequence[float],
        u_max: Sequence[float],
        name: str = "linear_system_multi_cbf",
        slack_weights: Optional[Sequence[float]] = None,
        barrier_names: Optional[Sequence[str]] = None,
        num_loops: int = 128,
    ) -> "MultiCBFSpec":
        """Derive exact CBF constraints from linear control-affine dynamics xdot = F x + G_dyn u.

        For affine barriers h_i(x) = c_i^T x + d_i >= 0 with Nagumo condition
            L_f h_i + L_g h_i u + alpha_i h_i(x) >= 0:
            (-c_i^T G_dyn) u <= c_i^T (F + alpha_i I) x + alpha_i d_i.
        """
        F_arr = np.asarray(F, dtype=np.float64)
        G_arr = np.asarray(G_dyn, dtype=np.float64)
        nx, d = G_arr.shape
        A_rows, Cx_rows, b0_list = [], [], []
        for c, offset, alpha in zip(barrier_normals, barrier_offsets, alphas):
            c_vec = np.asarray(c, dtype=np.float64)
            A_rows.append((-c_vec @ G_arr).tolist())
            Cx_rows.append((c_vec @ (F_arr + float(alpha) * np.eye(nx))).tolist())
            b0_list.append(float(alpha) * float(offset))
        return cls(
            name=name,
            state_dim=nx,
            control_dim=d,
            H=[list(map(float, row)) for row in H],
            A_cbf=A_rows,
            C_x=Cx_rows,
            b_0=b0_list,
            u_min=[float(v) for v in u_min],
            u_max=[float(v) for v in u_max],
            slack_weights=[float(v) for v in slack_weights] if slack_weights is not None else None,
            barrier_names=list(barrier_names) if barrier_names is not None else None,
            num_loops=num_loops,
        )


# ---------------------------------------------------------------------------
# 3. Piecewise-Affine / Hysteresis Contact-Mode Automaton
# ---------------------------------------------------------------------------
@dataclass
class HybridMode:
    """Affine control law u = K @ x + b active in a single contact mode."""

    name: str
    K: List[List[float]]
    b: List[float]


@dataclass
class HysteresisSwitch:
    """Schmitt-trigger hysteresis transition on scalar feature phi(x) = w^T x."""

    name: str
    sensor_weights: List[float]
    theta_on: float
    theta_off: float

    def __post_init__(self) -> None:
        if not (self.theta_off < self.theta_on):
            raise ValueError(
                f"HysteresisSwitch '{self.name}' requires theta_off < theta_on, "
                f"got theta_off={self.theta_off}, theta_on={self.theta_on}"
            )


@dataclass
class HybridGateSpec:
    """Declarative spec for a piecewise-affine hysteresis stiffness-switch automaton.

    Modes are ordered by ascending priority (0 = default base mode, M-1 = highest priority).
    Switch i in {0..M-2} latches mode i+1 with Schmitt-trigger thresholds (theta_off, theta_on).
    """

    name: str = "hybrid_stiffness_automaton"
    state_dim: int = 4
    control_dim: int = 2
    modes: List[HybridMode] = field(default_factory=list)
    switches: List[HysteresisSwitch] = field(default_factory=list)
    gate_sharpness: float = 100.0
    delta_bound: Optional[float] = None
    state_lo: Optional[List[float]] = None
    state_hi: Optional[List[float]] = None
    u_min: Optional[List[float]] = None
    u_max: Optional[List[float]] = None

    def __post_init__(self) -> None:
        if self.state_dim < 1 or self.control_dim < 1:
            raise ValueError("state_dim and control_dim must be >= 1")
        if len(self.modes) < 2:
            raise ValueError("HybridGateSpec requires at least 2 modes")
        if len(self.switches) != len(self.modes) - 1:
            raise ValueError(
                f"Expected len(switches) == len(modes) - 1 ({len(self.modes) - 1}), got {len(self.switches)}"
            )
        for m in self.modes:
            k_arr = np.asarray(m.K, dtype=np.float64)
            if k_arr.shape != (self.control_dim, self.state_dim):
                raise ValueError(f"Mode '{m.name}' K must have shape ({self.control_dim}, {self.state_dim})")
            if len(m.b) != self.control_dim:
                raise ValueError(f"Mode '{m.name}' b must have length {self.control_dim}")
        for sw in self.switches:
            if len(sw.sensor_weights) != self.state_dim:
                raise ValueError(f"Switch '{sw.name}' sensor_weights must have length {self.state_dim}")
        if self.state_lo is None and self.state_hi is None:
            self.state_lo = [-10.0] * self.state_dim
            self.state_hi = [10.0] * self.state_dim
        lo, hi = np.asarray(self.state_lo), np.asarray(self.state_hi)
        if lo.shape != (self.state_dim,) or hi.shape != lo.shape or not np.all(lo < hi):
            raise ValueError("Invalid hybrid state box")
        bounds = []
        for mode in self.modes[1:]:
            dk = np.asarray(mode.K) - self.modes[0].K
            db = np.asarray(mode.b) - self.modes[0].b
            bounds.append(np.abs(dk @ ((lo+hi)/2) + db) + np.abs(dk) @ ((hi-lo)/2))
        required = float(np.ceil(np.max(bounds))) + 1.0
        if self.delta_bound is None:
            self.delta_bound = required
        if self.delta_bound < required:
            raise ValueError(f"delta_bound must cover the state box (>= {required})")
        if self.gate_sharpness <= 0.0 or self.delta_bound <= 0.0:
            raise ValueError("gate_sharpness and delta_bound must be strictly positive")
        if (self.u_min is None) != (self.u_max is None):
            raise ValueError("u_min and u_max must both be set or both be None")
        if self.u_min is not None and self.u_max is not None:
            if len(self.u_min) != self.control_dim or len(self.u_max) != self.control_dim:
                raise ValueError("u_min/u_max must have length control_dim")

    @property
    def kind(self) -> str:
        return "hybrid_gate"

    @property
    def input_dim(self) -> int:
        return self.state_dim

    @property
    def num_modes(self) -> int:
        return len(self.modes)

    @property
    def num_switches(self) -> int:
        return len(self.switches)


# ---------------------------------------------------------------------------
# 4. Orthogonal Null-Space Safety / Adaptation Patch (GRU / MLP)
# ---------------------------------------------------------------------------
@dataclass
class NullSpacePatchRule:
    """One declarative reflex rule injected into the orthogonal null-space.

    Triggers when trigger_weights^T x + trigger_bias > 0.
    Guaranteed inactive (exact 0.000000 drift) whenever
        trigger_weights^T x + trigger_bias <= -inactive_margin.
    """

    name: str
    trigger_weights: List[float]
    trigger_bias: float
    output_delta: List[float]
    gain: float = 120.0
    max_activation: float = 1.0
    stateful_latch: bool = False
    inactive_margin: float = 0.8

    def __post_init__(self) -> None:
        if len(self.trigger_weights) == 0 or len(self.output_delta) == 0:
            raise ValueError("trigger_weights and output_delta must be non-empty")
        if self.gain <= 0.0 or self.max_activation <= 0.0 or self.inactive_margin <= 0.0:
            raise ValueError("gain, max_activation, and inactive_margin must be strictly positive")


@dataclass
class NullSpacePatchSpec:
    """Declarative spec for orthogonal null-space patching of a trained GRU or MLP."""

    name: str = "nullspace_safety_patch"
    target_arch: str = "gru"  # "gru" or "mlp"
    in_dim: int = 8
    base_hidden_dim: int = 16
    out_dim: int = 3
    head_dim: Optional[int] = None
    reserved_slots: int = 8
    preserve_hidden_parity: bool = True
    use_tanh_output: bool = False
    rules: List[NullSpacePatchRule] = field(default_factory=list)
    inactive_box_lo: List[float] = field(default_factory=list)
    inactive_box_hi: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.target_arch not in ("gru", "mlp"):
            raise ValueError(f"target_arch must be 'gru' or 'mlp', got '{self.target_arch}'")
        if self.in_dim < 1 or self.base_hidden_dim < 1 or self.out_dim < 1:
            raise ValueError("in_dim, base_hidden_dim, and out_dim must be >= 1")
        if self.reserved_slots < 0:
            raise ValueError("reserved_slots must be >= 0")
        if len(self.rules) < 1:
            raise ValueError("NullSpacePatchSpec requires at least 1 patch rule")
        for r in self.rules:
            if len(r.trigger_weights) != self.in_dim:
                raise ValueError(f"Rule '{r.name}' trigger_weights must have length {self.in_dim}")
            if len(r.output_delta) != self.out_dim:
                raise ValueError(f"Rule '{r.name}' output_delta must have length {self.out_dim}")
            if self.target_arch == "mlp" and r.stateful_latch:
                raise ValueError(f"Rule '{r.name}' stateful_latch=True is only supported for target_arch='gru'")
        if not self.inactive_box_lo:
            self.inactive_box_lo = [-0.5] * self.in_dim
        if not self.inactive_box_hi:
            self.inactive_box_hi = [0.5] * self.in_dim
        if len(self.inactive_box_lo) != self.in_dim or len(self.inactive_box_hi) != self.in_dim:
            raise ValueError("inactive_box_lo and inactive_box_hi must have length in_dim")
        if any(lo > hi for lo, hi in zip(self.inactive_box_lo, self.inactive_box_hi)):
            raise ValueError("Require inactive_box_lo[i] <= inactive_box_hi[i]")

    @property
    def kind(self) -> str:
        return "nullspace_patch"

    @property
    def input_dim(self) -> int:
        return self.in_dim

    @property
    def control_dim(self) -> int:
        return self.out_dim


# ---------------------------------------------------------------------------
# Serialization (YAML / JSON)
# ---------------------------------------------------------------------------
def spec_to_dict(spec: SpecType) -> Dict[str, Any]:
    data = asdict(spec)
    return {"kind": spec.kind, **data}


def spec_from_dict(data: Dict[str, Any]) -> SpecType:
    if "kind" not in data:
        raise ValueError("Spec dictionary must contain a 'kind' field")
    payload = dict(data)
    kind = payload.pop("kind")
    if kind == "elliptic_qp":
        return EllipticQPSpec(**payload)
    if kind == "multi_cbf":
        return MultiCBFSpec(**payload)
    if kind == "hybrid_gate":
        modes = [m if isinstance(m, HybridMode) else HybridMode(**m) for m in payload.pop("modes")]
        switches = [
            s if isinstance(s, HysteresisSwitch) else HysteresisSwitch(**s) for s in payload.pop("switches")
        ]
        return HybridGateSpec(modes=modes, switches=switches, **payload)
    if kind == "nullspace_patch":
        rules = [
            r if isinstance(r, NullSpacePatchRule) else NullSpacePatchRule(**r) for r in payload.pop("rules")
        ]
        return NullSpacePatchSpec(rules=rules, **payload)
    raise ValueError(f"Unknown spec kind '{kind}'. Expected one of: elliptic_qp, multi_cbf, hybrid_gate, nullspace_patch")


def load_spec(path: Union[str, Path]) -> SpecType:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of {p}, got {type(data).__name__}")
    return spec_from_dict(data)


def save_spec(spec: SpecType, path: Union[str, Path]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = spec_to_dict(spec)
    if p.suffix.lower() == ".json":
        p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    else:
        p.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Default Paper-2 Benchmark Spec Factories (T1 ~ T4)
# ---------------------------------------------------------------------------
def default_elliptic_qp_spec() -> EllipticQPSpec:
    """T1: 3D anisotropic elliptic friction-cone + 147.13 kPa pressure-cap grasp QP."""
    return EllipticQPSpec(
        name="t1_elliptic_grasp_qp",
        control_dim=3,
        Q_diag=[1.0, 2.0, 2.0],
        mu=[0.45, 0.35],
        cone_facets=8,
        f_min=3.5,
        f_max=23.5,
        tangential_limit=15.0,
        p_gate_kpa=147.13,
        peak_factor=1.18,
        area_cap_gain=0.122,
        rho_guard=0.90,
        rho_back=0.95,
        k_rho_guard=18.0,
        k_rho_back=45.0,
        num_loops=96,
        admm_rho=1.5,
        admm_alpha=1.5,
    )


def default_multi_cbf_spec() -> MultiCBFSpec:
    """T2: 4-barrier coupled Multi-CBF-QP (workspace + diagonal obstacle + thermal coupling)."""
    return MultiCBFSpec(
        name="t2_multi_cbf_safety_filter",
        state_dim=4,
        control_dim=2,
        H=[[1.0, 0.0], [0.0, 1.0]],
        A_cbf=[
            [1.0, 0.2],         # Right workspace + coupled shear wall
            [-0.2, 1.0],        # Upper workspace wall
            [0.70710678, 0.70710678],  # Diagonal obstacle barrier
            [-0.8, 0.6],        # Thermal / power coupling barrier
        ],
        C_x=[
            [-1.5, 0.0, -2.0, 0.0],
            [0.0, -1.5, 0.0, -2.0],
            [-1.0, -1.0, -1.5, -1.5],
            [0.5, -0.5, 1.0, -1.0],
        ],
        b_0=[3.0, 3.0, 2.8, 3.2],
        u_min=[-5.0, -5.0],
        u_max=[5.0, 5.0],
        barrier_names=["wall_right", "wall_upper", "diag_obstacle", "thermal_power"],
        num_loops=128,
        admm_rho=2.0,
        admm_alpha=1.5,
    )


def default_hybrid_gate_spec() -> HybridGateSpec:
    """T3: 3-mode stiffness-switching hysteresis contact automaton.

    State x = [pos_err, vel, contact_force, compliance_index] in R^4.
    Control u = [force_cmd, impedance_torque] in R^2.
      - Mode 0 (FREE_APPROACH):  fast approach, low stiffness
      - Mode 1 (RIGID_CONTACT):  latches on contact_force > 2.0 (exits < 1.0), high stiffness
      - Mode 2 (SOFT_COMPLIANT): latches on compliance_index > 1.5 (exits < 0.7), soft force-limited grip
    """
    return HybridGateSpec(
        name="t3_hybrid_stiffness_automaton",
        state_dim=4,
        control_dim=2,
        modes=[
            HybridMode(
                name="free_approach",
                K=[[0.8, -0.3, 0.0, 0.0], [0.2, -0.1, 0.0, 0.0]],
                b=[1.5, 0.0],
            ),
            HybridMode(
                name="rigid_contact",
                K=[[4.0, -1.2, -0.25, 0.0], [1.5, -0.6, 0.0, 0.0]],
                b=[8.0, 0.5],
            ),
            HybridMode(
                name="soft_compliant",
                K=[[1.2, -0.8, -0.5, -0.4], [0.4, -0.4, 0.0, -0.2]],
                b=[4.5, -0.2],
            ),
        ],
        switches=[
            HysteresisSwitch(
                name="contact_engage",
                sensor_weights=[0.0, 0.0, 1.0, 0.0],
                theta_on=2.0,
                theta_off=1.0,
            ),
            HysteresisSwitch(
                name="soft_compliance",
                sensor_weights=[0.0, 0.0, 0.0, 1.0],
                theta_on=1.5,
                theta_off=0.7,
            ),
        ],
        gate_sharpness=4096.0,
        state_lo=[-10., -10., -2., -2.],
        state_hi=[10., 10., 5., 4.],
        u_min=[-20.0, -10.0],
        u_max=[25.0, 10.0],
    )


def default_nullspace_patch_spec(target_arch: str = "gru") -> NullSpacePatchSpec:
    """T4: Orthogonal null-space safety/adaptation patch with exact 0.000000 inactive drift.

    Input x in R^8:
      x[0..4]: nominal proprioceptive/tracking features in [-0.5, 0.5]
      x[5]   : inertial acceleration surge indicator (<= 0.1 in nominal, > 1.0 in surge)
      x[6]   : tactile peak pressure ratio excess (<= 0.1 in nominal, > 1.0 near 147 kPa gate)
      x[7]   : soft-object compliance indentation (<= 0.1 in nominal, > 1.0 on 30 kPa soft object)
    """
    gain = 150.0 if target_arch == "gru" else 10.0
    rules = [
        NullSpacePatchRule(
            name="high_accel_stabilize",
            trigger_weights=[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            trigger_bias=-0.9,
            output_delta=[0.8, 0.4, 0.35],
            gain=gain,
            max_activation=1.0,
            stateful_latch=False,
            inactive_margin=0.8,
        ),
        NullSpacePatchRule(
            name="pressure_gate_backoff",
            trigger_weights=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            trigger_bias=-0.9,
            output_delta=[0.0, 0.0, -0.65],
            gain=gain,
            max_activation=1.0,
            stateful_latch=False,
            inactive_margin=0.8,
        ),
        NullSpacePatchRule(
            name="soft_crush_latch",
            trigger_weights=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            trigger_bias=-0.9,
            output_delta=[0.0, -0.2, -1.10],
            gain=gain,
            max_activation=1.0,
            stateful_latch=(target_arch == "gru"),
            inactive_margin=0.8,
        ),
    ]
    return NullSpacePatchSpec(
        name=f"t4_nullspace_patch_{target_arch}",
        target_arch=target_arch,
        in_dim=8,
        base_hidden_dim=16,
        out_dim=3,
        head_dim=24 if target_arch == "gru" else None,
        reserved_slots=8,
        preserve_hidden_parity=True,
        use_tanh_output=False,
        rules=rules,
        inactive_box_lo=[-0.5, -0.5, -0.5, -0.5, -0.5, -0.2, -0.2, -0.2],
        inactive_box_hi=[0.5, 0.5, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1],
    )
