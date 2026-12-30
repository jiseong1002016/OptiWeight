"""Comprehensive pytest suite for `wsp_compile`.

Covers:
  - Declarative YAML/JSON spec parsing & validation across all 4 control families
  - Exact analytical compilation (ZERO GD) for QP, Multi-CBF, HybridGate, NullSpacePatch (GRU & MLP)
  - KKT optimality residuals, convex oracle parity, and monotone K-contraction
  - Exact 0.000000 inactive-region drift, SVD orthogonality, and parity-preserving expansion
  - Hysteresis zero-chattering and exact mode-wise PWA laws
  - Zero-dependency C++17 CSR header export (FP32 & INT8 W8-B16) + g++ -Werror parity (<1e-5 FP32)
  - Post-compilation certification soundness + negative falsification tests
  - End-to-end CLI smoke tests
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from wsp_compile import (
    EllipticQPSpec,
    HybridGateSpec,
    HybridMode,
    HysteresisSwitch,
    MultiCBFSpec,
    NullSpacePatchedGRU,
    NullSpacePatchRule,
    NullSpacePatchSpec,
    certify_controller,
    compile_cbf,
    compile_hybrid,
    compile_nullspace,
    compile_qp,
    compile_spec,
    default_elliptic_qp_spec,
    default_hybrid_gate_spec,
    default_multi_cbf_spec,
    default_nullspace_patch_spec,
    export_cpp_header,
    load_spec,
    save_spec,
    spec_to_dict,
    verify_cpp_parity,
)
from wsp_compile.cli import main as cli_main


# ---------------------------------------------------------------------------
# 1. Spec Parsing, Round-Trip Serialization & Validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "factory",
    [
        default_elliptic_qp_spec,
        default_multi_cbf_spec,
        default_hybrid_gate_spec,
        lambda: default_nullspace_patch_spec("gru"),
        lambda: default_nullspace_patch_spec("mlp"),
    ],
)
@pytest.mark.parametrize("ext", [".yaml", ".json"])
def test_spec_yaml_json_roundtrip(tmp_path: Path, factory, ext: str):
    spec = factory()
    path = tmp_path / f"spec{ext}"
    save_spec(spec, path)
    loaded = load_spec(path)
    assert type(loaded) is type(spec)
    assert spec_to_dict(loaded) == spec_to_dict(spec)


def test_spec_validation_errors():
    with pytest.raises(ValueError):
        EllipticQPSpec(control_dim=3, Q=[[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError):
        EllipticQPSpec(control_dim=3, mu=[0.5, -0.1])
    with pytest.raises(ValueError):
        HysteresisSwitch(name="bad", sensor_weights=[1.0], theta_on=1.0, theta_off=1.5)
    with pytest.raises(ValueError):
        MultiCBFSpec(state_dim=2, control_dim=2, H=[[1.0, 0.0], [0.0, 0.0]], A_cbf=[[1.0, 0.0]], C_x=[[1.0, 0.0]], b_0=[1.0])
    with pytest.raises(ValueError):
        NullSpacePatchSpec(
            target_arch="mlp",
            in_dim=4,
            base_hidden_dim=8,
            out_dim=2,
            rules=[NullSpacePatchRule("bad_latch", [1, 0, 0, 0], -1.0, [0.5, 0.0], stateful_latch=True)],
        )


# ---------------------------------------------------------------------------
# 2. Elliptic Friction-Cone + Pressure-Cap QP Compiler (`compile_qp`)
# ---------------------------------------------------------------------------
def test_compile_qp_kkt_optimality_and_sub_1kb_rom():
    spec = default_elliptic_qp_spec()
    comp = compile_qp(spec)

    assert comp.stats.nnz < 200
    assert comp.stats.sparsity_pct > 90.0
    assert comp.stats.rom_int8_w8b16_bytes < 1024

    report = certify_controller(comp, n_samples=40, seed=11)
    assert report.passed, report.summary
    assert report.checks["oracle_mean_l2_err"] < 1e-4
    assert report.checks["kkt_max_box_viol"] < 1e-5
    assert report.checks["kkt_max_euclid_cone_viol"] < 1e-4
    assert report.checks["kkt_max_dual_viol"] == 0.0
    assert report.checks["monotone_contraction"] is True
    assert report.checks["symbolic_ibp_certified_safe"] is True
    assert report.checks["symbolic_ibp_worst_pressure_kpa"] <= spec.p_gate_kpa
    assert report.checks["ibp_monte_carlo_sound"] is True


def test_compile_qp_anytime_hard_safety_and_elastic_halting():
    spec = default_elliptic_qp_spec()
    comp = compile_qp(spec)
    net = comp.module
    rng = np.random.default_rng(7)

    with torch.inference_mode():
        for _ in range(25):
            area = float(rng.uniform(95.0, 220.0))
            rho = float(rng.uniform(0.55, 0.98))
            obs = torch.tensor(
                [rng.uniform(5.0, 28.0), rng.uniform(-14.0, 14.0), rng.uniform(-14.0, 14.0), area, rho],
                dtype=torch.float32,
            )
            f_cap_exact = spec.pressure_cap_force(area, rho)
            for K in (1, 4, 16, 48):
                u = net(obs, K=K)
                f_n = float(u[0].item())
                assert spec.f_min - 1e-4 <= f_n <= f_cap_exact + 1e-4
                p_kpa = spec.peak_factor * (1000.0 * f_n / area)
                assert p_kpa <= spec.p_gate_kpa + 1e-2

        # Easy interior state should halt well before K=48 under elastic mode
        easy_obs = torch.tensor([12.0, 0.5, -0.5, 200.0, 0.55], dtype=torch.float32)
        u_el, info_el = net(easy_obs, K=48, elastic=True, eps_halt=1e-4, return_info=True)
        u_full = net(easy_obs, K=48, elastic=False)
        assert info_el["loops_used"] < 12
        assert float((u_el - u_full).abs().max().item()) < 1e-3


def test_compile_qp_2d_and_nondiagonal_spd():
    spec = EllipticQPSpec(
        name="qp_2d_nondiag",
        control_dim=2,
        Q=[[2.0, 0.4], [0.4, 3.0]],
        mu=[0.4],
        f_min=3.0,
        f_max=20.0,
        extra_G=[[-1.0, 0.0]],
        extra_h=[-4.5],  # Extra slip floor u_0 >= 4.5
        num_loops=48,
    )
    comp = compile_qp(spec)
    report = certify_controller(comp, n_samples=25, seed=21)
    assert report.passed, report.summary
    assert report.checks["oracle_mean_l2_err"] < 1e-3


# ---------------------------------------------------------------------------
# 3. Multi-Barrier CBF-QP Compiler (`compile_cbf`)
# ---------------------------------------------------------------------------
def test_compile_cbf_coupled_barriers_ood_and_sub_512b_rom():
    spec = default_multi_cbf_spec()
    comp = compile_cbf(spec)

    assert comp.stats.nnz <= 120
    assert comp.stats.rom_int8_w8b16_bytes < 512

    report = certify_controller(comp, n_samples=40, seed=31)
    assert report.passed, report.summary
    assert report.checks["oracle_mean_l2_err"] < 1e-4
    assert report.checks["kkt_max_box_viol"] < 1e-5
    assert report.checks["kkt_max_barrier_viol"] < 1e-3
    assert report.checks["monotone_contraction"] is True
    assert report.checks["symbolic_ibp_actuator_safe"] is True
    assert report.checks["ibp_monte_carlo_sound"] is True


def test_compile_cbf_from_linear_system_and_slack_relaxation():
    # Double integrator-like linear system xdot = F x + G u with 3 affine barriers + slack relaxation
    F_dyn = [[0.0, 1.0], [0.0, -0.2]]
    G_dyn = [[0.0], [1.0]]
    spec = MultiCBFSpec.from_linear_system(
        F=F_dyn,
        G_dyn=G_dyn,
        barrier_normals=[[-1.0, -0.5], [1.0, 0.5], [0.0, -1.0]],
        barrier_offsets=[2.0, 2.0, 1.5],
        alphas=[1.5, 1.5, 2.0],
        H=[[1.0]],
        u_min=[-4.0],
        u_max=[4.0],
        slack_weights=[200.0, 200.0, 200.0],
        num_loops=48,
    )
    comp = compile_cbf(spec)
    report = certify_controller(comp, n_samples=25, seed=41)
    assert report.passed, report.summary
    assert report.checks["oracle_mean_l2_err"] < 1e-3


# ---------------------------------------------------------------------------
# 4. Piecewise-Affine Hysteresis Contact-Mode Compiler (`compile_hybrid`)
# ---------------------------------------------------------------------------
def test_compile_hybrid_pwa_exactness_and_zero_chattering():
    spec = default_hybrid_gate_spec()
    comp = compile_hybrid(spec)

    assert comp.stats.nnz < 100
    assert comp.stats.rom_int8_w8b16_bytes < 300

    report = certify_controller(comp, n_samples=30, seed=51)
    assert report.passed, report.summary
    assert report.checks["worst_pwa_abs_err"] < 1e-4
    assert report.checks["hysteresis_passed"] is True
    assert report.checks["deadband_chatter_switches"] == 0
    assert report.checks["ibp_monte_carlo_sound"] is True


def test_compile_hybrid_priority_override():
    """When BOTH switch 0 (rigid_contact) and switch 1 (soft_compliant) are active, higher-priority Mode 2 wins."""
    spec = default_hybrid_gate_spec()
    comp = compile_hybrid(spec)
    net = comp.module
    x = np.array([0.5, -0.2, 3.0, 2.5], dtype=np.float32)  # contact_force=3 > 2.0 AND compliance=2.5 > 1.5
    with torch.inference_mode():
        u, h = net(torch.from_numpy(x))
    assert net.active_mode(h) == 2
    u_mode2 = np.asarray(spec.modes[2].K) @ x + np.asarray(spec.modes[2].b)
    assert float(np.max(np.abs(u.numpy() - u_mode2))) < 1e-4


# ---------------------------------------------------------------------------
# 5. Orthogonal Null-Space Patch Compiler (`compile_nullspace`)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arch", ["gru", "mlp"])
def test_compile_nullspace_inplace_exact_zero_drift(arch: str):
    spec = default_nullspace_patch_spec(arch)
    comp = compile_nullspace(spec)

    assert comp.metadata["in_place"] is True
    assert comp.metadata["orthogonal_cross_residual"] == 0.0
    assert comp.metadata["patch_added_nnz"] <= 30

    # SVD audit confirms non-zero right null-space on base weights
    audit = comp.metadata["spectral_audit"]
    if arch == "gru":
        assert audit["base_head_0"]["right_null_dim"] >= spec.reserved_slots
        assert audit["base_head_0"]["null_basis_max_residual"] < 1e-12
    else:
        assert audit["base_fc2"]["right_null_dim"] >= spec.reserved_slots
        assert audit["base_fc2"]["null_basis_max_residual"] < 1e-12

    report = certify_controller(comp, n_samples=80, seed=61)
    assert report.passed, report.summary
    assert report.checks["exact_zero_inactive_drift"] is True
    assert report.checks["max_inactive_drift"] == 0.0
    assert report.checks["dependency_cone_isolated"] is True
    assert report.checks["ibp_patch_max_inactive_activation"] < 1e-12


def test_compile_nullspace_external_dense_odd_gru_parity_expansion():
    """Patching a fully dense external odd-H=15 GRU preserves odd parity (H=19) and exact 0.000000 drift."""
    torch.manual_seed(99)
    ext_base = NullSpacePatchedGRU(in_dim=8, hidden_dim=15, head_dim=15, out_dim=3, use_tanh_output=False).eval()
    spec = default_nullspace_patch_spec("gru")
    spec.base_hidden_dim = 15
    spec.reserved_slots = 0
    spec.head_dim = 15
    spec.preserve_hidden_parity = True

    comp = compile_nullspace(spec, base_module=ext_base)
    assert comp.metadata["in_place"] is False
    assert comp.metadata["patched_hidden_dim"] == 19  # 15 + 4 (3 rules + 1 for odd parity)
    assert comp.metadata["hidden_parity_preserved"] is True

    report = certify_controller(comp, n_samples=80, seed=71)
    assert report.passed, report.summary
    assert report.checks["max_inactive_drift"] == 0.0
    assert report.checks["rule_active_checks"]["soft_crush_latch"]["latch_held"] is True


def test_compile_nullspace_external_dense_sequential_mlp():
    """Patching an external dense nn.Sequential(Linear, ReLU, Linear) achieves exact 0.000000 inactive drift."""
    torch.manual_seed(123)
    ext_mlp = nn.Sequential(nn.Linear(8, 12), nn.ReLU(), nn.Linear(12, 3)).eval()
    spec = default_nullspace_patch_spec("mlp")
    spec.base_hidden_dim = 12
    spec.reserved_slots = 0

    comp = compile_nullspace(spec, base_module=ext_mlp)
    assert comp.metadata["in_place"] is False
    assert comp.metadata["patched_hidden_dim"] == 18  # 12 + 2 * 3 rules

    report = certify_controller(comp, n_samples=80, seed=81)
    assert report.passed, report.summary
    assert report.checks["max_inactive_drift"] == 0.0


def test_compile_nullspace_rejects_rule_leaking_into_inactive_box():
    spec = default_nullspace_patch_spec("gru")
    # Bias +0.5 causes rule to trigger inside inactive_box!
    spec.rules[0].trigger_bias = 0.5
    with pytest.raises(ValueError, match="NOT inactive"):
        compile_nullspace(spec)


# ---------------------------------------------------------------------------
# 6. C++17 CSR Header Export & g++ Compile-and-Run Parity (FP32 & INT8 W8-B16)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "factory",
    [
        default_elliptic_qp_spec,
        default_multi_cbf_spec,
        default_hybrid_gate_spec,
        lambda: default_nullspace_patch_spec("gru"),
        lambda: default_nullspace_patch_spec("mlp"),
    ],
)
@pytest.mark.parametrize("precision", ["fp32", "int8"])
def test_cpp17_export_and_gpp_parity(tmp_path: Path, factory, precision: str):
    spec = factory()
    comp = compile_spec(spec)
    hdr = tmp_path / f"{comp.name}_{precision}.hpp"
    parity = verify_cpp_parity(
        comp,
        precision=precision,
        n_samples=32,
        bench_iters=300,
        fp32_tol=1e-5,
        int8_ref_tol=1e-4,
        header_out_path=hdr,
    )
    assert hdr.exists()
    assert parity.passed, f"{comp.name} [{precision}] parity failed: {parity.to_dict()}"
    if precision == "fp32":
        assert parity.max_abs_diff < 1e-5
    else:
        assert parity.max_abs_diff < 1e-4
        assert parity.cpp_sizeof_rom_bytes < comp.stats.rom_fp32_bytes
    assert parity.mean_latency_us > 0.0


# ---------------------------------------------------------------------------
# 7. Certification Soundness & Negative Falsification Tests
# ---------------------------------------------------------------------------
def test_certify_falsifies_unsafe_qp_pressure_cap():
    """Perturbing area_cap_gain above the 147.13 kPa physical limit MUST fail Symbolic IBP certification."""
    spec = default_elliptic_qp_spec()
    comp = compile_qp(spec)
    with torch.no_grad():
        # Raise area_cap_gain from 0.122 to 0.160 -> P_peak ~ 188.8 kPa > 147.13 kPa!
        comp.module.enc_lin.weight[2 * spec.control_dim + 0, spec.control_dim] = 0.160
    report = certify_controller(comp, n_samples=20)
    assert not report.passed
    assert report.checks["symbolic_ibp_certified_safe"] is False
    assert report.checks["symbolic_ibp_worst_pressure_kpa"] > spec.p_gate_kpa


def test_certify_catches_nullspace_crosstalk_bug():
    """Injecting a recurrent cross-talk edge patch -> base MUST be caught by dependency-cone isolation."""
    spec = default_nullspace_patch_spec("gru")
    comp = compile_nullspace(spec)
    H = comp.module.hidden_dim
    base_u = comp.metadata["base_hidden_indices"][0]
    patch_u = comp.metadata["patch_hidden_indices"][0]
    with torch.no_grad():
        comp.module.gru.weight_hh_l0[0 * H + base_u, patch_u] = 0.25
    report = certify_controller(comp, n_samples=20)
    assert not report.passed
    assert report.checks["dependency_cone_isolated"] is False
    assert len(report.checks["leaked_paths"]) > 0


def test_certify_catches_nullspace_inactive_drift():
    """Shifting a patch trigger bias into the inactive box MUST fail exact 0.000000 drift certification."""
    spec = default_nullspace_patch_spec("mlp")
    comp = compile_nullspace(spec)
    patch_u = comp.metadata["patch_hidden_indices"][0]
    with torch.no_grad():
        comp.module.fc1.bias[patch_u] = 5.0
    report = certify_controller(comp, n_samples=30)
    assert not report.passed
    assert report.checks["exact_zero_inactive_drift"] is False
    assert report.checks["max_inactive_drift"] > 0.0


def test_certify_catches_broken_hybrid_hysteresis():
    """Zeroing the GRU hysteresis self-feedback weight MUST fail deadband hysteresis certification."""
    spec = default_hybrid_gate_spec()
    comp = compile_hybrid(spec)
    with torch.no_grad():
        comp.module.gru.weight_hh_l0[0, 0] = 0.0
    report = certify_controller(comp, n_samples=15)
    assert not report.passed
    assert report.checks["hysteresis_passed"] is False


# ---------------------------------------------------------------------------
# 8. CLI End-to-End Smoke Tests
# ---------------------------------------------------------------------------
def test_cli_compile_certify_export_and_demo(tmp_path: Path, capsys):
    # Save a YAML spec and invoke compile, certify, export-cpp --verify
    yaml_spec = tmp_path / "cbf.yaml"
    save_spec(default_multi_cbf_spec(), yaml_spec)
    pt_out = tmp_path / "cbf.pt"
    hpp_out = tmp_path / "cbf_int8.hpp"

    assert cli_main(["compile", "--spec", str(yaml_spec), "--save-pt", str(pt_out), "--json"]) == 0
    comp_out = json.loads(capsys.readouterr().out)
    assert comp_out["kind"] == "multi_cbf"
    assert pt_out.exists()

    assert cli_main(["certify", "--spec", str(yaml_spec), "--samples", "20", "--json"]) == 0
    cert_out = json.loads(capsys.readouterr().out)
    assert cert_out["certify"]["passed"] is True

    assert cli_main(["export-cpp", "--spec", "qp", "--precision", "int8", "--out", str(hpp_out), "--verify", "--json"]) == 0
    exp_out = json.loads(capsys.readouterr().out)
    assert exp_out["passed"] is True
    assert hpp_out.exists()

    demo_dir = tmp_path / "demo_headers"
    assert cli_main(["demo", "--samples", "16", "--out-dir", str(demo_dir), "--json"]) == 0
    demo_out = json.loads(capsys.readouterr().out)
    assert demo_out["all_passed"] is True
    assert len(list(demo_dir.glob("*.hpp"))) == 10


@pytest.mark.parametrize("mutation", ["scale", "bias", "projection", "residual", "extra_weight"])
def test_actual_ibp_path(mutation):
    compiled = compile_qp(default_elliptic_qp_spec())
    net = compiled.module
    with torch.no_grad():
        if mutation == "scale":
            net.readout.weight.mul_(1.5)
        elif mutation == "bias":
            net.readout.bias = nn.Parameter(torch.tensor([2., 0., 0.]))
        elif mutation == "projection":
            net.block.lin_proj_s.weight[0, 6] = 0
        elif mutation == "residual":
            net.block.lin_y.weight[0, 0] = .5
        else:
            net.enc_blocks[1].w1.weight[0, 0] = 1
    report = certify_controller(compiled, n_samples=6)
    assert report.checks["symbolic_ibp_certified_safe"] is False
    assert not report.passed


@pytest.mark.parametrize("precision", ["fp32", "int8"])
def test_cbf_vertex_search_and_audit_input(precision):
    c = compile_cbf(default_multi_cbf_spec())
    assert c.module.default_loops >= 96
    result = certify_controller(c, precision=precision)
    assert result.passed
    checks = result.checks
    assert checks["barrier_formally_certified"] is False
    search = checks["barrier_search"]
    assert search["domain_corners"] == 64 and search["vertex_probes"] > 0
    assert search["search_points"] >= 50000
    assert search["infeasible"] == search["violations"] == 0
    assert search["max_barrier"] == 0 and search["corner_max"] < 1e-4
    assert search["mean_gap"] < .01
    x = torch.tensor([-.7266757, .03576304, .07167024, .05857294, 14.982668, -14.433279])
    if precision == "int8":
        from wsp_compile import quantize_module_int8_w8b16
        c.module = quantize_module_int8_w8b16(c.module, c.csr_weights, c.csr_biases)
    y = c.module(x).detach().numpy()
    assert np.all(np.array(c.spec.A_cbf) @ y <= np.array(c.spec.C_x) @ x[:4].numpy() + c.spec.b_0)


def test_hybrid_reviewer_edges():
    spec = default_hybrid_gate_spec()
    net = compile_hybrid(spec).module
    assert spec.delta_bound > 25
    assert torch.allclose(net(torch.tensor([10., 0, 0, 0]))[0], torch.tensor([9.5, 2.]), atol=1e-5)
    h = net.init_hidden()
    for compliance, mode in [(1.48, 1), (1.505, 2), (.705, 2), (.695, 1)]:
        x = torch.tensor([0., 0., 2.5, compliance])
        expected = np.array(spec.modes[mode].K) @ x.numpy() + spec.modes[mode].b
        for _ in range(20):
            y, h = net(x, h)
            assert net.active_mode(h) == mode
            np.testing.assert_allclose(y.detach().numpy(), expected, atol=1e-4)


def test_int8_cli_and_negative_mutation(capsys):
    assert cli_main(["certify", "--spec", "qp", "--precision", "int8", "--json"]) == 0
    checks = json.loads(capsys.readouterr().out)["certify"]["checks"]
    assert checks["precision"] == "int8"
    assert checks["violation_count"] == 0 and 0 < checks["optimality_gap"] < .01
    c = compile_qp(default_elliptic_qp_spec())
    assert c.stats.nnz == sum(int(p.count_nonzero()) for p in c.module.parameters())
    assert c.stats.int8_nnz == c.stats.nnz + c.module.num_ineq + 1
    assert np.all(np.array(c.metadata["quant_margin"]) > c.metadata["quant_row_error"])
    c.csr_weights["readout.weight"].qvals[0] = 0
    assert not certify_controller(c, precision="int8").passed


@pytest.mark.parametrize("precision", ["fp32", "int8"])
def test_hybrid_state_box_corners(precision):
    from dataclasses import replace
    from itertools import product
    from wsp_compile import quantize_module_int8_w8b16

    spec = default_hybrid_gate_spec()
    with pytest.raises(ValueError, match="delta_bound"):
        replace(spec, delta_bound=25.)
    controller = compile_hybrid(spec)
    net = controller.module
    if precision == "int8":
        net = quantize_module_int8_w8b16(net, controller.csr_weights, controller.csr_biases)
    for x in product(*zip(spec.state_lo, spec.state_hi)):
        y, h = net(torch.tensor(x))
        idx = 2 if x[3] >= 1.5 else int(x[2] >= 2)
        assert net.active_mode(h) == idx
        law = spec.modes[idx]
        expected = np.clip(np.array(law.K) @ x + law.b, spec.u_min, spec.u_max)
        np.testing.assert_allclose(y.detach().numpy(), expected, atol=1e-3)
