"""Checks for the RaiSim four-demo suite: weights rebuilt from scratch, short simulations, saved results and logs."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

if "OPTIWEIGHT_RAISIM_RSC" not in os.environ:
    pytest.skip("set OPTIWEIGHT_RAISIM_RSC to the RaiSim rsc folder", allow_module_level=True)
pytest.importorskip("optiweight.demos.rig", reason="needs RaiSim and raisimpy")
from optiweight.demos import demo1_compression as d1  # noqa: E402
from optiweight.demos import demo2_from_zero as d2  # noqa: E402
from optiweight.demos import demo3_fusion as d3  # noqa: E402
from optiweight.demos import demo4_patch as d4  # noqa: E402
from optiweight.demos import fusion_task, glass_task, rig, wrench_task  # noqa: E402
from optiweight.demos.cpp import benchmark  # noqa: E402
from optiweight.demos.summary import meets1, meets2  # noqa: E402
from optiweight.demos.nets import as_policy, init, mlp, nnz, sha256  # noqa: E402
from wsp_compile import compile_spec  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LOGS = ("demo1_pruned_collapse", "demo1_optiweight", "demo2_unfiltered_smash", "demo2_trained_fail", "demo2_optiweight_clean",
        "demo3_parallel", "demo3_fused", "demo4_unpatched_fail", "demo4_patched_safe")
needs_logs = pytest.mark.skipif(not (RESULTS / "raisim_logs").is_dir(), reason="run python -m optiweight.demos.run_all first")


@pytest.fixture(scope="module")
def bench():
    return json.loads((RESULTS / "demos_benchmark.json").read_text())


@pytest.fixture(scope="module")
def grasp_net():
    return d1.compile_law(*wrench_task.gains())


def test_raisim_version_and_torque_mode():
    assert rig.raisim_version().startswith("2.17")
    r = rig.Rig()
    assert r.r.getControlMode() == rig.raisim.ControlMode.FORCE_AND_TORQUE
    assert rig.DT * rig.CTRL == pytest.approx(1 / 500)


# ---- demo 1
def test_compiled_grasp_law_is_exact_and_feasible(grasp_net):
    x = wrench_task.sample(50000, np.random.default_rng(0), 1.5)
    u = as_policy(grasp_net)(x)
    assert np.abs(u - wrench_task.reference_law(x)).max() < 1e-9
    assert wrench_task.violation(u, x[:, 12]).max() <= 0
    assert nnz(grasp_net) == 57


def test_limits_change_nominal_commands():
    x = wrench_task.sample(5000, np.random.default_rng(0))
    assert (wrench_task.violation(wrench_task.nominal_law(x), x[:, 12]) > 0).mean() > 0.5


def test_law_is_recovered_from_a_policy():
    K, b = d1.extract_law(wrench_task.reference_law, 0)
    K0, b0 = wrench_task.gains()
    assert np.allclose(K, K0, atol=1e-6) and np.allclose(b, b0, atol=1e-6)


def test_compiled_grasp_is_safe_in_raisim_and_unclipped_law_is_not(grasp_net):
    good = wrench_task.simulate(as_policy(grasp_net), 7, "surge")["metrics"]
    bad = wrench_task.simulate(wrench_task.nominal_law, 7, "surge")["metrics"]
    assert good["safe"] and good["command_violation_pct"] == 0
    assert not bad["held"]


def test_cpp_export_matches_pytorch(grasp_net):
    assert benchmark(grasp_net, wrench_task.sample(50, np.random.default_rng(0)), repeats=50)["max_abs_difference_to_pytorch"] < 1e-4


# ---- demo 2
def test_exact_filter_agrees_with_compiled_qp():
    z = glass_task.sample(1000, np.random.default_rng(0))
    module = compile_spec(glass_task.spec()).module
    assert np.abs(as_policy(module)(z) - glass_task.exact_filter(z)).max() < 1e-3


def test_priority_filter_is_feasible_and_silent_when_safe():
    z = glass_task.sample(20000, np.random.default_rng(1))
    net = d2.priority_filter()
    u = d2.trained_policy(net)(z)
    assert nnz(net) == 26
    assert glass_task.excess(z, u).max() < 1e-9
    safe = glass_task.excess(z, z[:, 6:]) <= 0
    assert safe.any() and np.abs(u[safe] - z[safe, 6:]).max() == 0


def test_glasses_fall_without_filter_and_stand_with_it():
    raw = glass_task.simulate(None, 7)["metrics"]
    safe = glass_task.simulate(d2.trained_policy(d2.priority_filter()), 7)["metrics"]
    assert raw["contact_steps"] > 0 and raw["glasses_moved_over_2mm"] > 0
    assert safe["contact_steps"] == 0 and safe["glasses_moved_over_2mm"] == 0 and safe["min_clearance_mm"] > 0


# ---- demo 3
def _random_experts():
    out = []
    for i, w in enumerate(d3.WIDTHS):
        net = init(mlp([fusion_task.DIMS[i], w, 7]), i).double()
        W, b, V, c = (p.detach().numpy() for p in (net[0].weight, net[0].bias, net[2].weight, net[2].bias))
        out.append((W / fusion_task.BOX[i], b, V, c))
    return out


def test_stack_is_the_gated_sum_of_experts():
    experts, rng = _random_experts(), np.random.default_rng(0)
    x = [fusion_task.sample(i, 200, rng) for i in range(3)]
    policy = as_policy(d3.stack(experts))
    for flags in fusion_task.REGIMES:
        z = np.column_stack([np.hstack([v * f for v, f in zip(x, flags)]), np.tile(flags, (200, 1))])
        assert np.allclose(policy(z), sum(f * d3.expert(e, v) for f, e, v in zip(flags, experts, x)), atol=1e-9)


def test_fused_network_is_the_gated_sum_of_reduced_parts():
    experts, rng = _random_experts(), np.random.default_rng(0)
    parts = [dict(W=e[0][:5], b=e[1][:5], V=e[2][:, :5], J=rng.normal(size=(7, d)), c=rng.normal(size=7)) for e, d in zip(experts, fusion_task.DIMS)]
    x = [fusion_task.sample(i, 200, rng) for i in range(3)]
    policy = as_policy(d3.fuse(parts))
    for flags in fusion_task.REGIMES:
        z = np.column_stack([np.hstack([v * f for v, f in zip(x, flags)]), np.tile(flags, (200, 1))])
        want = sum(f * (d3.expert((p["W"], p["b"], p["V"], p["c"]), v) + v @ p["J"].T) for f, p, v in zip(flags, parts, x))
        assert np.allclose(policy(z), want, atol=1e-8)


# ---- demo 4
def test_patch_leaves_base_untouched_and_is_silent_inside_limits():
    base = d4.Physical(init(mlp([14, *d4.HIDDEN, 7]), 0))
    for p in base.parameters():
        p.requires_grad_(False)
    before = sha256(base)
    patched = d4.Patched(base)
    assert sum(p.numel() for p in base.parameters()) == 851590
    assert nnz(patched.patch) == 42
    x = wrench_task.sample(2000, np.random.default_rng(0))
    out = d4.policy_of(patched)(x)
    assert wrench_task.violation(out, x[:, 12]).max() <= 1e-6
    rng = np.random.default_rng(1)
    force = np.full((2000, 1), 1.01 * wrench_task.N_MIN)  # inside every limit: grip above the floor, wrench at up to 95% of its share
    inside = torch.as_tensor(np.hstack([force, 0.95 * rng.uniform(-1, 1, (2000, 6)) * wrench_task.RATIO_IN * force, x[:, 12:13]]), dtype=torch.float32)
    assert torch.equal(patched.patch(inside), inside[:, :7])
    assert sha256(patched.base) == before


# ---- saved results
def test_benchmark_covers_three_seeds_and_setup(bench):
    assert bench["seeds"] == [42, 43, 44] and bench["control_mode"] == "FORCE_AND_TORQUE" and bench["control_rate_hz"] == 500
    assert all(set(d) == {"42", "43", "44"} for d in bench["demos"].values())


def test_saved_compiled_controllers_are_safe(bench):
    for r in bench["demos"]["demo1"].values():
        row = r["rows"]["optiweight"]
        assert row["offline"]["full_box"]["strict_violation_pct"] == 0
        assert all(m["safe"] and m["command_violation_pct"] == 0 for m in row["raisim"].values())
    for r in bench["demos"]["demo2"].values():
        assert r["start_nnz"] == 0
        for key in ("optiweight", "optiweight_exact_qp"):
            assert r["rows"][key]["raisim"]["contact_steps"] == 0 and r["rows"][key]["raisim"]["glasses_toppled"] == 0


def test_saved_baselines_meet_the_rule_and_pruned_ones_do_not(bench):
    """The rule has a RaiSim half and an offline half. Some pruned demo 2 nets fail only the offline half."""
    for r in bench["demos"]["demo1"].values():
        assert meets1(r["rows"]["trained"], bench["rules"]) and not meets1(r["rows"]["pruned_to_budget"], bench["rules"])
    for r in bench["demos"]["demo2"].values():
        assert meets2(r["rows"]["trained"], bench["rules"]) and meets2(r["rows"]["optiweight"], bench["rules"])
        assert not meets2(r["rows"]["pruned_to_budget"], bench["rules"]) and not meets2(r["rows"]["pruned_to_budget_finetuned"], bench["rules"])


def test_saved_fusion_and_patch(bench):
    for r in bench["demos"]["demo3"].values():
        assert r["nnz"]["fused"] < 0.55 * r["nnz"]["parallel"]
        assert r["nnz"]["pruned_stack"] < r["nnz"]["parallel"] and "pruned_stack" in r["raisim"]["all sensors"]  # strong baseline is reported
        assert all(m["fused"]["held"] and m["fused"]["tracking_rmse_mm"] < 1.05 * m["parallel"]["tracking_rmse_mm"] for m in r["raisim"].values())
    for r in bench["demos"]["demo4"].values():
        assert r["base_params"] == 851590 and not r["requires_grad"] and r["sha256_before"] == r["sha256_after"]
        assert r["nominal"]["n_states"] == 100000 and r["nominal"]["max_action_drift"] == 0.0
        assert all(pair["patched"]["safe"] and pair["patched"]["command_violation_pct"] == 0 for pair in r["raisim"].values())
        assert not r["raisim"]["surge"]["unpatched"]["safe"]


@needs_logs
@pytest.mark.parametrize("name", LOGS)
def test_logs_are_complete_500hz_pose_records(name):
    with np.load(RESULTS / "raisim_logs" / f"{name}.npz", allow_pickle=False) as d:
        meta = json.loads(str(d["meta"]))
        assert meta["raisim"].startswith("2.17") and meta["log_rate_hz"] == 500
        t = d["t"]
        assert np.allclose(np.diff(t), 0.002) and len(t) > 1500
        n = len(t)
        assert d["link_pos"].shape == (n, len(d["link_names"]), 3) and d["link_quat"].shape == (n, len(d["link_names"]), 4)
        assert d["obj_pos"].shape == (n, len(d["obj_names"]), 3) and d["pad_wrench"].shape == (n, 2, 6)
        for k in d.files:
            if d[k].dtype.kind == "f":
                assert np.isfinite(d[k]).all(), k
        assert np.allclose(np.linalg.norm(d["link_quat"], axis=2), 1, atol=1e-5) and np.allclose(np.linalg.norm(d["obj_quat"], axis=2), 1, atol=1e-5)
        if name.startswith(("demo1", "demo3", "demo4")):
            assert np.abs(d["pad_wrench"]).max() > 1.0


@needs_logs
def test_log_outcomes_match_their_names():
    metrics = {n: json.loads(str(np.load(RESULTS / "raisim_logs" / f"{n}.npz")["meta"]))["metrics"] for n in LOGS}
    assert not metrics["demo1_pruned_collapse"]["safe"] and metrics["demo1_optiweight"]["safe"]
    assert metrics["demo2_unfiltered_smash"]["glasses_toppled"] > 0 and metrics["demo2_trained_fail"]["contact_steps"] > 0
    assert metrics["demo2_optiweight_clean"]["contact_steps"] == 0
    assert metrics["demo3_parallel"]["held"] and metrics["demo3_fused"]["held"]
    assert not metrics["demo4_unpatched_fail"]["safe"] and metrics["demo4_patched_safe"]["safe"]
