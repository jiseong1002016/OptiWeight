"""Guard band and declared state box for the compiled GRU hysteresis automaton.

One switch is one GRU unit with update gate 0:  h+ = tanh(c sigmoid(beta (phi - theta_on + gap h))),
where gap = theta_on - theta_off. Its output drives ReLU multiplexer branches of offset B.
"""
from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

C, ON, OFF = 12.0, 2.0, 1.0
# The first compiler version, and the current one, which shifts the threshold so that h+ = 0.5 exactly at it.
_HALF = math.atanh(0.5) / C
GATES = {"uncompensated": (100.0, 0.0), "compensated": (4096.0, -math.log(_HALF / (1.0 - _HALF)) / 4096.0)}


def guard_band(eta: float, beta: float, c: float = C, gap: float = ON - OFF) -> float:
    """Distance below a threshold that guarantees the correct mode to within eta, for all time."""
    return gap * eta + math.log(c / eta) / beta


def step(h: np.ndarray, phi: np.ndarray, beta: float, offset: float) -> np.ndarray:
    x = np.clip(beta * (phi - ON - offset + (ON - OFF) * h), -700.0, 700.0)
    return np.tanh(C / (1.0 + np.exp(-x)))


def hold(h0: float, phi: np.ndarray, beta: float, offset: float, ticks: int = 2000) -> np.ndarray:
    """Largest and smallest h seen while phi is held constant."""
    h, lo, hi = np.full_like(phi, h0), np.full_like(phi, np.inf), np.full_like(phi, -np.inf)
    for _ in range(ticks):
        h = step(h, phi, beta, offset)
        lo, hi = np.minimum(lo, h), np.maximum(hi, h)
    return np.stack([lo, hi])


def multiplex(delta: np.ndarray, own: float, higher: float, B: float) -> np.ndarray:
    relu = lambda v: np.maximum(v, 0.0)
    return relu(delta - B * (1 - own) - B * higher) - relu(-delta - B * (1 - own) - B * higher)


def check_gate(beta: float, s: float, eta: float) -> Dict[str, Any]:
    delta, gap = guard_band(eta, beta), ON - OFF
    on, off = ON + s, OFF + s
    errors = {"stays_off_below_on_threshold": float(hold(0.0, np.linspace(off - 1.0, on - delta, 400), beta, s)[1].max()),
              "switches_on_at_threshold": float(1 - hold(0.0, np.linspace(on, on + 2.0, 400), beta, s)[0].min()),
              "stays_on_above_off_threshold": float(1 - hold(1.0, np.linspace(off + gap * eta, on + 2.0, 400), beta, s)[0].min()),
              "switches_off_below_off_threshold": float(hold(1.0, np.linspace(off - 2.0, off - delta, 400), beta, s)[1].max())}

    # Noise that never crosses the whole dead band cannot make the switch chatter.
    rng, amplitude = np.random.default_rng(5), gap - delta - gap * eta
    phi = off + gap * eta + amplitude * rng.uniform(0, 1, (200, 3000))
    h, switches = np.repeat([0.0, 1.0], 100), 0  # half the runs start on
    for t in range(phi.shape[1]):
        nxt = step(h, phi[:, t], beta, s)
        switches += int(np.sum((nxt > 0.5) != (h > 0.5)))
        h = nxt

    # The guarantee is a hypothesis, not a formality: just below the threshold the unit may latch wrongly.
    inside = {str(d): float(hold(0.0, np.array([ON - d]), beta, s, 50)[1][0]) for d in (0.0005, 0.02, 0.05, 0.10, 0.15)}
    return {"beta": beta, "offset": s, "guard_band": delta, "worst_mode_error": errors, "chatter_switches": switches,
            "noise_peak_to_peak": amplitude, "h_after_50_ticks_below_threshold": inside,
            "passed": bool(max(errors.values()) <= eta and switches == 0)}


def verify_hysteresis(eta: float = 1e-4) -> Dict[str, Any]:
    floor = 2.0 * math.exp(-C)  # 1 - tanh(c / 2) is below this, so eta must not be smaller
    gates = {name: check_gate(beta, s, eta) for name, (beta, s) in GATES.items()}

    # Mode leakage: an inactive branch is silent exactly while |delta| <= B (1 - eta).
    B = 25.0
    in_box, out_box = np.linspace(-B * (1 - eta), B * (1 - eta), 2001), np.array([B + 13.5])
    leak_in = float(np.abs(multiplex(in_box, eta, 0.0, B)).max())
    leak_out = float(np.abs(multiplex(out_box, 0.0, 0.0, B)).max())
    overridden = float(np.abs(multiplex(in_box, 1.0, 1 - eta, B)).max())  # a higher-priority mode is on
    on_error = float(np.abs(multiplex(in_box, 1 - eta, eta, B) - in_box).max())
    passed = (eta >= floor and all(g["passed"] for g in gates.values()) and max(leak_in, overridden) <= 1e-12 and leak_out > 0
              and on_error <= 2 * B * eta + 1e-12 and gates["uncompensated"]["h_after_50_ticks_below_threshold"]["0.02"] > 0.5)
    return {"corollary": "Guard band and state box for the compiled hysteresis automaton", "violations": int(not passed),
            "passed": bool(passed), "c": C, "deadband": ON - OFF, "eta": eta, "gates": gates,
            "delta_bound": {"B": B, "leak_inside_box": leak_in, "leak_when_overridden": overridden, "leak_outside_box": leak_out, "active_branch_error": on_error,
                            "active_branch_error_bound": 2 * B * eta}}
