"""Pytest suite verifying every mathematical inequality of Theorems 1-4 & Proposition 1."""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

THEORY_DIR = Path(__file__).resolve().parent.parent
if str(THEORY_DIR) not in sys.path:
    sys.path.insert(0, str(THEORY_DIR))

import verify_bounds as vb  # noqa: E402

RETRACTED = ("GD Separation", "if and only if** on", r"\emph{if and only if}", "Dead-ReLU Stationary Basin", "0/448", "GD-Trained Policies")


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> dict:
    """One full verification. It writes to a temporary file, so testing never rewrites the published receipt."""
    before = vb.RESULTS_PATH.read_bytes()
    path = tmp_path_factory.mktemp("theory") / "results.json"
    vb.run_all_verifications(write_json=True, path=path)
    assert vb.RESULTS_PATH.read_bytes() == before, "the published receipt was modified"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def results(run) -> dict:
    return run["results"]


# =============================================================================
# Theorem 1: Exact Analytical Compilation, Contraction, Elliptic Cone, NNZ
# =============================================================================
def test_theorem1_box_pg_exact_compilation_and_contraction(results) -> None:
    res = results["theorem_1"]
    assert res["passed"], f"Theorem 1 had {res['violations']} violations"
    for row in res["box_pg"]:
        assert row["passed"]
        assert row["nnz_actual"] == row["nnz_formula"]
        assert row["max_compile_err"] < 1e-12
        assert row["max_box_viol"] < 1e-13
        assert row["max_bound_excess"] <= 1e-11
        assert row["err_k32"] < row["err_k8"] < row["err_k1"]


def test_theorem1_dual_pg_full_rank_kkt_contraction(results) -> None:
    res = results["theorem_1"]
    for row in res["dual_pg_full_rank"]:
        assert row["passed"]
        assert row["nnz_actual"] == row["nnz_formula"]
        assert row["max_compile_err"] < 1e-11
        assert row["dual_bound_excess"] <= 1e-10
        assert row["primal_bound_excess"] <= 1e-10
        assert row["kkt_bound_excess"] <= 1e-10
        assert row["kkt_k32"] <= row["kkt_k16"] <= row["kkt_k8"] <= row["kkt_k0"]


def test_theorem1_elliptic_cone_overconstrained_and_nnz_grid(results) -> None:
    res = results["theorem_1"]
    for row in res["elliptic_cone_overconstrained"]:
        assert row["passed"]
        assert row["elliptic_cone_viol"] <= 1e-10
        assert row["tightness_gap"] <= row["tightness_bound"] + 1e-15
        assert row["primal_gap_excess"] <= 1e-7
        assert row["kkt_gap_excess"] <= 1e-6
        assert row["rate_1_over_k_excess"] <= 1e-10

    grid = res["nnz_scaling_grid"]
    assert len(grid) == 20  # 5 dims x 4 constraint counts
    for cell in grid:
        assert cell["passed"]
        assert cell["nnz_lower_omega_d_plus_m"] <= cell["nnz_actual"] <= cell["nnz_upper_O_d_plus_m"]
        assert cell["nnz_actual"] == cell["nnz_exact_formula"]


def test_theorem1_overconstrained_scope(results) -> None:
    res = results["theorem_1"]["overconstrained_m_gt_d"]
    assert res["passed"]
    assert res["dual_pg"]["m"] > res["dual_pg"]["d"]
    assert res["dual_pg"]["rho_dual"] == 1.0 and res["dual_pg"]["rho_M_sym"] >= 1.0 - 1e-12
    loops = [r["loops_to_1e-4"] for r in res["dual_pg_loops_vs_wall_angle"]]
    assert loops[0] < 100 < 1000 < loops[1] < 100_000 < loops[2]

    admm = res["admm"]
    assert admm["max_box_violation"] == 0.0
    assert admm["residual_bound_excess"] <= 1e-9 and admm["violation_bound_excess"] <= 1e-9
    assert admm["oracle_gap"] < 1e-6
    assert admm["int8_k96"]["linear_growth_excess"] <= 1e-9
    assert admm["int8_k96"]["fp32_step_certificate_shortfall"] <= 1e-9
    assert admm["int8_k96"]["iterate_certificate_underreports_pct"] > 1, "the documented INT8 misuse must stay visible"
    assert res["random_problems"]["problems"] >= 50 and max(res["random_problems"]["bound_excess"].values()) <= 1e-9
    rows = {r["K"]: r for r in admm["loops"]}
    assert rows[8]["max_violation"] > 1e-2, "finite K must be shown to violate A u <= b"
    assert rows[96]["max_violation"] < 1e-4
    for r in rows.values():
        assert r["max_violation"] <= r["max_online_certificate"] + 1e-9 <= r["max_a_priori_margin"] + 1e-9


def test_reference_solvers_agree_with_independent_algorithms(results) -> None:
    ref = results["reference_solvers"]
    assert ref["passed"]
    assert set(ref["checks"]) == {"box_qp_vs_bvls", "constrained_qp_vs_nnls"}
    for check in ref["checks"].values():
        assert check["problems"] > 0 and check["max_discrepancy"] < 1e-9 and check["independent_solver_failures"] == 0


def test_reference_solver_check_can_fail(monkeypatch) -> None:
    """A wrong reference solution must be noticed (it was silently accepted before)."""
    monkeypatch.setattr(vb, "ORACLE_CHECKS", {})
    monkeypatch.setattr(vb, "relu", lambda v: np.maximum(v, 0.0) * 0.5)
    vb.solve_constrained_qp_exact(np.ones(2), np.array([-2.0, -2.0]), np.array([[1.0, 1.0]]), np.array([1.0]))
    assert vb.ORACLE_CHECKS["constrained_qp_vs_nnls"]["max_discrepancy"] > 1e-2


# =============================================================================
# =============================================================================
def test_coordinate_sensitivity_and_active_set_facets(results) -> None:
    res = results["theorem_2"]
    assert res["passed"], f"Theorem 2 had {res['violations']} violations"
    assert res["coord_sensitivity_lb"]["passed"]

    for row in res["active_set_facets"]:
        d = row["d"]
        assert row["passed"]
        assert row["facet_count"] == d * (2 ** (d - 1))
        assert row["wsp_nnz_18d_plus_6"] == 18 * d + 6
        assert row["max_pairwise_abs_cosine"] < 1.0 - 1e-4
        assert row["max_jacobian_jump_err"] < 1e-5
        assert row["min_jump_norm"] >= row["jump_norm_lower_bound"] - 1e-12
        assert row["wsp_qp_err"] < 1e-8


@pytest.mark.parametrize("t, jump", [(0.0, 5 / 6), (2.0, 0.0)])
def test_box_qp_kink_terminates_at_saturation(t: float, jump: float) -> None:
    Q = np.array([[2.0, 1.0], [1.0, 2.0]])
    q = np.array([-2 - t, -1 - 2 * t])
    normal = np.array([2.0, -1.0]) / math.sqrt(5)
    h = 1e-5
    box = np.ones(2)
    left, center, right = (
        vb.solve_box_qp_exact(Q, q + step * normal, -box, box) for step in (-h, 0.0, h)
    )
    assert np.linalg.norm(right - 2 * center + left) / h == pytest.approx(jump, abs=1e-8)


def test_theorem2_c2_kink_bound(results) -> None:
    res = results["theorem_2"]
    for row in res["c2_kink_lower_bound"]:
        assert row["passed"]
        lb = row["theoretical_lower_bound"]
        assert math.isclose(row["extremal_spline_err"], lb, rel_tol=1e-9, abs_tol=1e-11)
        assert row["softplus_optimal_err"] >= lb - 1e-12
        assert row["tanh_integral_optimal_err"] >= lb - 1e-12


def test_theorem2_gd_controls_are_honest_measurements(results) -> None:
    """The controls must use default initialisation and tuned, seeded training. No outcome is required of GD."""
    res = results["theorem_2"]
    assert "Smooth-policy error at a kink" in res["theorem"]
    assert res["gd_dead_relu_basin"]["init"] == "torch.nn.Linear default"
    assert res["gd_dead_relu_basin"]["neurons_tested"] == 2 * res["gd_dead_relu_basin"]["seeds_tested"]
    assert "wsp_exact_mse" not in json.dumps(res), "constants must not be stored as measurements"
    dead = {(r["inputs"], r["width"]): r["dead_pct"] for r in res["default_init_dead_relus"]["layers"]}
    assert dead[(8, 32)] < 1.0 < dead[(1, 2)]

    ctl = res["looped_gd_control"]
    assert len(ctl["seeds"]) >= 5 and len(ctl["learning_rates"]) >= 3
    assert ctl["gd_same_sparsity"]["weights"] == ctl["compiled"]["nnz"] < ctl["gd_dense"]["weights"]
    for arm in ("gd_same_sparsity", "gd_dense"):
        assert all(math.isfinite(e) for e in ctl[arm]["test_rmse_per_seed"])
    assert ctl["gd_dense"]["test_rmse_mean"] < 0.2, "the trained loop must be a working baseline (target RMS is about 1)"
    assert ctl["compiled"]["test_rmse"] < 1e-3


# =============================================================================
# Theorem 3: Sound Pre-Deployment Certification Complexity & 0% False-Safe Rate
# =============================================================================
def test_theorem3_symbolic_ibp_vs_naive_blowup_and_soundness(results) -> None:
    res = results["theorem_3"]
    assert res["passed"], f"Theorem 3 had {res['violations']} violations"

    for row in res["box_ibp_vs_naive"]:
        assert row["passed"]
        assert row["false_safe_count"] == 0
        assert row["naive_blowup_ratio"] >= (2.0 ** row["K"]) * 0.99
        assert row["symbolic_width_k16"] < 10.0 * row["naive_width_k0"]
        assert row["eq9_excess"] <= 1e-12

    dp = res["dual_pg_symbolic_ibp"]
    assert dp["passed"]
    assert dp["rho_M_sym"] < 1.0
    assert dp["eq10_excess"] <= 1e-12
    assert dp["false_safe_count"] == 0


def test_theorem3_2d_bab_certification_complexity_and_zero_false_safe(results) -> None:
    res = results["theorem_3"]
    bab = res["bab_2d_certification"]
    assert bab["passed"]
    assert bab["status_safe"] == "CERTIFIED_SAFE"
    assert bab["actual_boxes_safe"] <= bab["theoretical_box_bound"]
    assert bab["status_unsafe"] == "FALSIFIED"
    assert bab["false_safe_samples"] >= 10_000 and bab["false_safe_rate"] == 0.0


# =============================================================================
# =============================================================================
def test_theorem4_exact_zero_drift_override_and_spectral_bound(results) -> None:
    res = results["theorem_4"]
    assert res["passed"], f"Theorem 4 had {res['violations']} violations"

    svd_info = res["svd_null_space"]
    assert svd_info["passed"]
    assert svd_info["joint_null_dim"] >= 16
    assert svd_info["orth_inner_product_norm"] < 1e-14
    assert svd_info["sigma_max_composed"] <= svd_info["pythagorean_bound"] + 1e-12
    assert svd_info["restricted_sv_diff"] < 1e-12

    zf = res["base_preservation"]
    assert zf["passed"]
    assert zf["max_action_drift_linf"] == 0.0
    assert zf["max_closed_loop_state_drift_l2"] == 0.0

    assert res["hazard_override"]["passed"]
    assert res["hazard_override"]["max_override_err"] < 1e-6


def test_theorem4_gronwall_drift_bound(results) -> None:
    for row in results["theorem_4"]["gronwall_perturbation"]:
        assert row["passed"] and row["drift_iff_leak"]
        assert row["max_bound_excess"] <= 1e-12


def test_theorem4_each_condition_matters_only_where_stated(results) -> None:
    tests = results["theorem_4"]["condition_tests"]
    assert tests["passed"]
    case = tests["cases"]
    assert case["all_hold"]["drift_on_X_base"] == case["all_hold"]["drift_after_returning"] == 0.0
    # The audit's counterexample: (C2) fails, and drift on X_base alone is still exactly zero ...
    assert case["C2a_recurrent_fails"]["drift_on_X_base"] == 0.0
    # ... but it appears once the system has visited X_haz and returned.
    assert case["C2a_recurrent_fails"]["drift_after_returning"] > 1e-2
    # The readout half of (C2) affects the override only.
    assert case["C2b_readout_fails"]["drift_on_X_base"] == case["C2b_readout_fails"]["drift_after_returning"] == 0.0
    assert case["C2b_readout_fails"]["override_error_on_X_haz"] > 1e-2
    assert case["C1_fails"]["drift_on_X_base"] > 1e-4 and case["C3_fails"]["drift_on_X_base"] > 1e-4
    # Without the non-cancellation hypothesis, (C1) and (C3) can fail together at zero drift.
    assert tests["cancellation"]["C1_leak"] > 0.1 and tests["cancellation"]["drift"] < 1e-14
    # Only reachable patch states matter for (C2a): a large coupling can still be invisible.
    assert tests["unreachable_coupling"]["norm_W_BS"] > 1 and tests["unreachable_coupling"]["drift"] == 0.0
    # Drift bound (12) with every leak open, on recurrent systems, without being vacuously loose.
    assert tests["recurrent_drift_bound"]["bound_excess"] <= 1e-12
    assert tests["recurrent_drift_bound"]["largest_drift_over_bound"] > 0.1


def test_theorem4_in_place_injection_needs_more_than_a_null_space(results) -> None:
    tests = results["theorem_4"]["condition_tests"]
    place = tests["in_place_vs_appended"]
    assert place["activation_rank"] == place["hidden_units"] > place["readout_rank"]
    assert place["orthogonality_residual"] < 1e-12 and place["in_place_drift_gate_closed"] > 1.0
    assert place["in_place_drift_if_activations_in_row_space"] < 1e-10
    assert place["appended_drift_gate_closed"] == 0.0
    assert tests["gru_skip_path_drift"]["unused_units"] < 1e-12 < 1e-2 < tests["gru_skip_path_drift"]["rotated_directions"]


# =============================================================================
# Corollary 1: Guard band and state box of the compiled hysteresis automaton
# =============================================================================
def test_hysteresis_guard_band_and_state_box(results) -> None:
    res = results["hysteresis_guard"]
    assert res["passed"]
    for gate in res["gates"].values():
        assert max(gate["worst_mode_error"].values()) <= res["eta"]
        assert gate["chatter_switches"] == 0 and gate["noise_peak_to_peak"] > 0
        wrong = [float(d) for d, h in gate["h_after_50_ticks_below_threshold"].items() if h > 0.5]
        assert wrong and max(wrong) < gate["guard_band"], "wrong latching must occur, and only inside the guard band"
    box = res["delta_bound"]
    assert box["leak_inside_box"] == box["leak_when_overridden"] == 0.0 and box["leak_outside_box"] > 0
    assert box["active_branch_error"] <= box["active_branch_error_bound"] + 1e-12


def test_guard_band_holds_for_the_network_wsp_compile_ships() -> None:
    """Corollary 1 predicts the behaviour of the real T3 preset, not only of the scalar formula."""
    sys.path.insert(0, str(THEORY_DIR.parent))
    import torch
    from hysteresis_guard import guard_band
    from wsp_compile.compilers import compile_spec
    from wsp_compile.spec import default_hybrid_gate_spec

    spec, eta = default_hybrid_gate_spec(), 1e-4
    net = compile_spec(spec).module.double()
    logit = compile_spec(spec).metadata["threshold_logit"]
    for i, sw in enumerate(spec.switches):
        gap, offset = sw.theta_on - sw.theta_off, -logit / spec.gate_sharpness
        band = guard_band(eta, spec.gate_sharpness, gap=gap)
        x = torch.zeros(200, 1, spec.state_dim, dtype=torch.float64)

        def settle(level: float, start: float) -> float:
            x[..., :] = 0.0
            x[..., int(np.argmax(sw.sensor_weights))] = level
            h0 = torch.full((1, 1, spec.num_switches), start, dtype=torch.float64)
            return float(net.gru(x, h0)[0][-1, 0, i])

        # The shipped bias is a float32 near 8192, so the gate input is off by at most 2^-11.
        stored = eta * math.exp(2.0**-11) * (1 + 1e-6)
        assert settle(sw.theta_on + offset - band, 0.0) <= stored
        assert settle(sw.theta_on + offset, 0.0) >= 1 - eta
        assert settle(sw.theta_off + offset + gap * eta, 1.0) >= 1 - eta
        assert settle(sw.theta_off + offset - band, 1.0) <= stored


# =============================================================================
# Proposition 1: Fixed-Point INT8 W8-B16 Quantization Stability Bound
# =============================================================================
def test_proposition1_w8_b16_box_and_dual_bounds(results) -> None:
    res = results["proposition_1"]
    assert res["passed"], f"Proposition 1 had {res['violations']} violations"

    for row in res["box_pg_w8_b16"]:
        assert row["passed"]
        assert row["max_traj_excess"] <= 1e-12
        assert row["empirical_fp_err"] <= row["bound_fp_spectral"] + 1e-12
        assert row["empirical_fp_err"] <= row["bound_fp_closed"] + 1e-12
        assert row["conservative_fp16_box_viol"] == 0.0

    for row in res["dual_pg_w8_b16"]:
        assert row["passed"]
        assert row["eps_u"] > 0.0
        assert row["max_lam_excess"] <= 1e-10
        assert row["max_kkt_excess"] <= 1e-9
        assert row["max_u_excess"] <= 1e-10

    mc = res["w8_b16_masked_vs_w8_b8"]
    assert mc["passed"]
    assert mc["w8_b16_masked_offset_err_N"] < 1e-6
    assert mc["naive_w8_b8_mask_offset_err_N"] > 2.0


def _assert_close(new, old, path: str = "") -> None:
    if isinstance(old, dict):
        assert new.keys() == old.keys(), path
        for k in old:
            if k != "looped_gd_control" and not k.startswith("gd_"):  # training runs vary across machines
                _assert_close(new[k], old[k], f"{path}/{k}")
    elif isinstance(old, list):
        assert len(new) == len(old), path
        for i, (a, b) in enumerate(zip(new, old)):
            _assert_close(a, b, f"{path}/{i}")
    elif isinstance(old, float):
        assert new == pytest.approx(old, rel=1e-3, abs=1e-7), path
    else:
        assert new == old, path


def test_published_receipt_is_reproduced(run) -> None:
    assert run["summary"]["all_passed"] and run["summary"]["total_violations"] == 0
    _assert_close(run, json.loads(vb.RESULTS_PATH.read_text(encoding="utf-8")))


# =============================================================================
# Documents
# =============================================================================
@pytest.mark.parametrize("name", ["THEOREMS_AND_PROOFS.md", "theorems_paper2.tex"])
def test_documents_state_corrected_claims_and_measured_numbers(name: str) -> None:
    text = (THEORY_DIR / name).read_text(encoding="utf-8")
    for phrase in RETRACTED:
        assert phrase not in text, phrase
    assert "Remark (Terminating kinks in depth-2 ReLU networks)" in text
    assert "no finite-width depth-2 ReLU network" in text
    assert "5/6" in text and "He et al." in text and "2020" in text
    assert "Smooth-policy error at a kink" in text
    assert "Width Blow-Up" not in text
    assert re.search(r"forward[- ]invarian", text)
    res = json.loads(vb.RESULTS_PATH.read_text(encoding="utf-8"))["results"]
    over, cond = res["theorem_1"]["overconstrained_m_gt_d"], res["theorem_4"]["condition_tests"]
    k96 = next(r for r in over["admm"]["loops"] if r["K"] == 96)
    gd = res["theorem_2"]["looped_gd_control"]
    plain = text.replace("$", "")
    for value in [str(r["loops_to_1e-4"]) for r in over["dual_pg_loops_vs_wall_angle"]] + [
        f"{k96['max_a_priori_margin']:.1f}", f"{k96['max_violation'] * 1e6:.1f}",
        f"{cond['cases']['C2a_recurrent_fails']['drift_after_returning']:.3f}",
        f"{cond['in_place_vs_appended']['in_place_drift_gate_closed']:.1f}", f"{res['hysteresis_guard']['gates']['uncompensated']['guard_band']:.3f}",
        f"{res['hysteresis_guard']['gates']['compensated']['guard_band']:.4f}",
        f"{over['admm']['int8_k96']['iterate_certificate_underreports_pct']:.0f}",
        f"{min(gd['gd_dense']['test_rmse_per_seed']):.3f}", f"{max(gd['gd_dense']['test_rmse_per_seed']):.3f}",
        f"{min(gd['gd_same_sparsity']['test_rmse_per_seed']):.2f}", f"{max(gd['gd_same_sparsity']['test_rmse_per_seed']):.2f}"]:
        assert value in plain, f"{name} does not quote {value}"


def test_latex_compiles_cleanly_in_two_passes(tmp_path: Path) -> None:
    for name in ("theorems_paper2.tex", "theorems_standalone.tex"):
        shutil.copy(THEORY_DIR / name, tmp_path)
    for _ in range(2):
        p = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "theorems_standalone.tex"],
                           cwd=tmp_path, capture_output=True, text=True, timeout=120)
        assert p.returncode == 0, p.stdout[-2000:]
    log = (tmp_path / "theorems_standalone.log").read_text(encoding="utf-8", errors="replace")
    assert not re.findall(r"^.*(?:Warning|Overfull|Underfull|^!).*$", log, flags=re.M)
