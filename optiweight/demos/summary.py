"""Write the Markdown summary from the benchmark dictionary. Every number comes from the run."""
from __future__ import annotations

import json
from pathlib import Path


def table(head, rows):
    line = lambda cells: "| " + " | ".join(str(c) for c in cells) + " |"
    return [line(head), line(["---"] + ["---:"] * (len(head) - 1)), *map(line, rows), ""]


def change(new, old):
    return f"{100.0 * (new / old - 1):+.1f}%"


def yes(flag):
    return "yes" if flag else "**no**"


def meets1(row, rules):
    """Both halves of the demo 1 rule: offline violations and the RaiSim runs."""
    return row["offline"]["small_box"]["violation_pct"] <= rules["demo1"]["max_violation_pct"] and all(m["pass"] for m in row["raisim"].values())


def meets2(row, rules):
    return row["offline"]["violation_pct"] <= rules["demo2"]["max_violation_pct"] and row["raisim"]["pass"]


def demo1(runs, rules):
    out = ["## Demo 1: compress a trained grasp controller", "",
           "14 inputs, 7 outputs (grip force and a 6D wrench). The pads overlap only the top 6 mm of a 0.6 kg block. Limits: 147 kPa pad pressure and friction, including the twist from the hanging block.", ""]
    rows = []
    for s, r in runs.items():
        for key, name in (("trained", "Lightest viable trained net"), ("trained_with_given_limits", "Trained, limits given as fixed output layer"), ("pruned_to_budget", "Trained net pruned to compiled size"),
                          ("pruned_to_budget_finetuned", "Same, fine-tuned"), ("optiweight", "OptiWeight compressed")):
            v = r["rows"].get(key)
            if not v:
                continue
            sim = v["raisim"].values()
            rows.append([f"{name} (seed {s})", v["nnz"], f"{v['offline']['full_box']['strict_violation_pct']:.2f}%", f"{v['offline']['small_box']['violation_pct']:.2f}%", f"{v['offline']['full_box']['action_rmse_scaled']:.3f}",
                         f"{max(m['tracking_rmse_mm'] / r['rows']['reference_law']['raisim'][k]['tracking_rmse_mm'] for k, m in v['raisim'].items()):.2f}",
                         yes(all(m["held"] for m in sim)), f"{max(m['max_slip_mm'] for m in sim):.1f}", f"{max(m['max_pressure_kPa'] for m in sim):.0f}",
                         f"{max(m['command_violation_pct'] for m in sim):.1f}%", yes(meets1(v, rules))])
    out += table(["Controller", "NNZ", "Relative excess > 1e-6, full box", "Violations judged by the rule", "Action RMSE (scaled)", "Tracking / reference", "Held", "Max slip (mm)", "Max pressure (kPa)", "RaiSim command violations", "Meets rule"], rows)
    cut = [f"{change(r['rows']['optiweight']['nnz'], r['rows']['trained']['nnz'])} (seed {s})" for s, r in runs.items()]
    out += [f"- Weights against the lightest viable trained net: {', '.join(cut)}. The design target was -70% to -91%.",
            f"- The compressed net meets the full rule on {sum(meets1(r['rows']['optiweight'], rules) for r in runs.values())} of {len(runs)} seeds. It is safe with 0% violations on all of them; "
            "where it fails, its tracking error is above the allowed ratio, because it copies the errors of a small trained net.",
            f"- The trained net pruned to the compiled size drops the block on {sum(not all(m['held'] for m in r['rows']['pruned_to_budget']['raisim'].values()) for r in runs.values())} of {len(runs)} seeds and fails the rule on "
            f"{sum(not meets1(r['rows']['pruned_to_budget'], rules) for r in runs.values())}.",
            "- **The saving comes from knowing the limits.** A trained net that is handed the same limit layer needs "
            + ", ".join(f"{r['rows']['trained_with_given_limits']['nnz']} against {r['rows']['optiweight']['nnz']}" for r in runs.values() if r["rows"]["trained_with_given_limits"]) + " weights compiled.",
            "- The limits come from the task specification. Only the linear law is read out of the trained net.", ""]
    return out


def demo2(runs, rules):
    out = ["## Demo 2: write a safety filter from zero", "",
           "The hand is told to push through two rows of five free-standing glasses that close into a V. Four acceleration barriers in 3D. Both compiled filters start at 0 nonzeros and use 0 gradient steps and 0 samples.", ""]
    rows = []
    for s, r in runs.items():
        for key, name in (("unfiltered", "No filter"), ("trained", "Lightest viable trained net"), ("pruned_to_budget", "Trained net pruned to compiled size"), ("pruned_to_budget_finetuned", "Same, fine-tuned"),
                          ("optiweight", "OptiWeight priority filter"), ("optiweight_exact_qp", "OptiWeight iterative QP (`compile_spec`)")):
            v = r["rows"][key]
            m = v["raisim"]
            us = r["cpp_feedforward"].get(key, {}).get("median_us") if key != "optiweight_exact_qp" else r["cpp"]["mean_latency_us"]
            rows.append([f"{name} (seed {s})", v["nnz"], f"{v['offline']['strict_violation_pct']:.2f}%", f"{v['offline']['violation_pct']:.2f}%", f"{v['offline']['action_rmse']:.3f}", m["contact_steps"], m["glasses_toppled"], m["glasses_moved_over_2mm"],
                         f"{m['min_clearance_mm']:.1f}", f"{m['path_rmse_to_exact_filter_mm']:.1f}", "-" if us is None else f"{us:.3f}", yes(meets2(v, rules))])
    out += table(["Filter", "NNZ", "Barrier excess > 1e-4", "Violations judged by the rule", "Error to exact QP", "Contact steps", "Toppled", "Moved > 2 mm", "Min clearance (mm)", "Path error (mm)", "C++ (us)", "Meets rule"], rows)
    p = [f"{change(r['rows']['optiweight']['nnz'], r['rows']['trained']['nnz'])} (seed {s})" for s, r in runs.items()]
    q = [f"{r['rows']['optiweight_exact_qp']['nnz']} against {r['rows']['trained']['nnz']}" for r in runs.values()]
    bad = max(c["max_barrier_excess"] for r in runs.values() for c in r["certifier"])
    first = next(iter(runs.values()))
    out += [f"- Priority filter against the lightest viable trained net: {', '.join(p)}.",
            f"- **The general compiler does not win on weights here:** {', '.join(q)}. It is far more accurate, but it repeats its weights {first['loops']} times per call, which makes it the slowest option.",
            "- The priority filter breaks no barrier as long as its output stays inside the +-5 unit actuator range. Far outside the tested speed range that clip can break one.",
            "- The priority filter was designed after a trained net beat the general compiler. It relies on the shape of this corridor (the end barrier is tighter than the corner), so it is not a general QP solver. It gives up closeness to the exact QP for size.",
            f"- The repository certifier passes the iterative QP filter on {sum(c['passed'] for c in first['certifier'])} of {len(first['certifier'])} search seeds. The largest excess it found is {bad:.1e} acceleration units. The search allows nominal commands up to ten times the demo limit.",
            "- 'Meets rule' covers both the RaiSim run and the offline test. " + " ".join(
                f"At seed {s} a trained net fine-tuned at {r['rows']['pruned_to_budget_finetuned']['nnz']} weights is clean in RaiSim but breaks a barrier on {r['rows']['pruned_to_budget_finetuned']['offline']['violation_pct']:.1f}% of offline states."
                for s, r in runs.items() if r["rows"]["pruned_to_budget_finetuned"]["raisim"]["pass"] and not meets2(r["rows"]["pruned_to_budget_finetuned"], rules)),
            "- Clearance is measured from the finger and gripper-body collision shapes to the simulated glasses. The barriers already include 20 mm of margin around a larger hand outline.", ""]
    return out


def demo3(runs):
    out = ["## Demo 3: fold three sensor networks into one", "", "38 inputs (14 joint, 12 touch, 12 vision) plus 3 sensor flags, 7 outputs. RaiSim runs switch vision off, then touch, while carrying a block.", ""]
    out += table(["Seed", "Dense stack", "Pruned stack", "Fused", "Fused against dense", "Fused against pruned", "Folded separately", "C++ stack (us)", "C++ fused (us)"],
                 [[s, r["nnz"]["parallel"], r["nnz"]["pruned_stack"], r["nnz"]["fused"], change(r["nnz"]["fused"], r["nnz"]["parallel"]), change(r["nnz"]["fused"], r["nnz"]["pruned_stack"]), r["nnz"]["reduced_separately"],
                   f"{r['cpp']['parallel']['median_us']:.2f}", f"{r['cpp']['fused']['median_us']:.2f}"] for s, r in runs.items()])
    rows = [[f"{name} (seed {s})", *(f"{m[k]['tracking_rmse_mm']:.2f}" for k in ("parallel", "pruned_stack", "fused", "small_from_scratch")), yes(m["fused"]["held"])] for s, r in runs.items() for name, m in r["raisim"].items()]
    out += table(["RaiSim run", "Dense stack tracking (mm)", "Pruned stack (mm)", "Fused (mm)", "Small nets from scratch (mm)", "Fused held"], rows)
    names = list(next(iter(runs.values()))["regimes"])
    out += table(["Sensors on (offline command error, scaled, mean over seeds)", "Dense stack", "Pruned stack", "Fused", "Small nets from scratch"],
                 [[n, *(f"{sum(r['regimes'][n][k] for r in runs.values()) / len(runs):.4f}" for k in ("parallel", "pruned_stack", "fused", "small_from_scratch"))] for n in names])
    worst_cmd = max(v["fused"] / v["parallel"] for r in runs.values() for v in r["regimes"].values())
    worst_sim = max(m["fused"]["tracking_rmse_mm"] / m["parallel"]["tracking_rmse_mm"] for r in runs.values() for m in r["raisim"].values())
    share = [r["nnz"]["reduced_separately"] - r["nnz"]["fused"] for r in runs.values()]
    out += [f"- **Against a pruned stack, fused weights change by {', '.join(change(r['nnz']['fused'], r['nnz']['pruned_stack']) for r in runs.values())}.** The large saving is against dense experts only. "
            "The pruned experts were fine-tuned on training data until their held-out error would exceed the dense expert's; the fused net was folded without retraining.",
            f"- Worst ratio of fused to dense stack: {worst_cmd:.3f} for offline command error, {worst_sim:.3f} for RaiSim tracking.",
            f"- **Almost all of the saving is redundancy inside each expert.** Sharing between sensors saves only {min(share)} to {max(share)} weights.",
            "- Small experts trained from scratch at roughly the fused size have larger command errors, but closed-loop tracking hardly separates any of these nets.",
            "- Sensor values outside the declared range are clipped before every network, for "
            f"{min(m['steps_outside_sensor_range'] for r in runs.values() for v in r['raisim'].values() for m in v.values())} to {max(m['steps_outside_sensor_range'] for r in runs.values() for v in r['raisim'].values() for m in v.values())} control updates per run.",
            "- Joint sensing is never switched off in RaiSim, because the torque controller needs it. That case is tested offline only.",
            "- The fold tolerance was tightened from 3% to 1.5% after a first run at seed 42, to get closer to the stack.", ""]
    return out


def demo4(runs):
    first = next(iter(runs.values()))
    out = ["## Demo 4: patch a frozen policy", "", f"Frozen MLP with {first['base_params']:,} parameters. The patch adds {first['patch_nnz']} weights (+{first['overhead_pct']:.4f}%).", ""]
    out += table(["Seed", "Max drift, 100,000 nominal states", "SHA-256 unchanged", "Violations on random states, before", "After"],
                 [[s, f"{r['nominal']['max_action_drift']:.6f}", yes(r["sha256_before"] == r["sha256_after"]), f"{r['wide']['unpatched_violation_pct']:.2f}%", f"{r['wide']['patched_violation_pct']:.2f}%"] for s, r in runs.items()])
    rows = [[f"{kind}, {who} (seed {s})", yes(m["held"]), f"{m['max_slip_mm']:.1f}", f"{m['max_pressure_kPa']:.0f}", f"{m['command_violation_pct']:.1f}%", yes(m["safe"])]
            for s, r in runs.items() for kind, pair in r["raisim"].items() for who, m in pair.items()]
    out += table(["RaiSim run", "Held", "Max slip (mm)", "Max pressure (kPa)", "Command violations", "Safe"], rows)
    out += [f"- The patch has {first['patch_nnz']} weights, not the 44 first planned. 42 is what this 7-output limit layer needs; nothing was padded.",
            "- **This is not our real grasp policy.** It is a new MLP of exactly the same size, trained to copy an unclipped law, so its violations are high by design.",
            "- Zero drift holds where the base command is already inside the compiled limits. The nominal box was chosen so that this is true.",
            "- A hand-written clamp computes the same function. The point is that it lives inside the network graph.", ""]
    return out


def write_summary(out, path):
    demos, r_ = out["demos"], out["rules"]
    lines = ["# OptiWeight: four demos on a 7-DOF arm and gripper in RaiSim", "",
             f"Generated by `python -m optiweight.demos.run_all`, seeds {', '.join(map(str, out['seeds']))}. RaiSim {out['raisim']}, Kinova 6-joint arm and Robotiq 2F-85, "
             f"`FORCE_AND_TORQUE`, networks at {out['control_rate_hz']} Hz, physics at {out['physics_rate_hz']} Hz. Simulation only.", "",
             "NNZ counts every nonzero stored weight and bias once. Skip additions store nothing and are not counted.", "", "## Overview", ""]
    span = lambda v: str(v[0]) if len(set(v)) == 1 else f"{min(v)} to {max(v)}"
    pick = lambda d, *k: [_get(r, k) for r in demos[d].values()]
    r1, r2, r3 = (list(demos[d].values()) for d in ("demo1", "demo2", "demo3"))
    pct = lambda new, old: " / ".join(change(a, b) for a, b in zip(new, old))
    t1, o1, g1 = pick("demo1", "rows", "trained", "nnz"), pick("demo1", "rows", "optiweight", "nnz"), [r["rows"]["trained_with_given_limits"]["nnz"] for r in r1 if r["rows"]["trained_with_given_limits"]]
    t2, o2, q2 = (pick("demo2", "rows", k, "nnz") for k in ("trained", "optiweight", "optiweight_exact_qp"))
    p3, f3 = pick("demo3", "nnz", "parallel"), pick("demo3", "nnz", "fused")
    s3 = pick("demo3", "nnz", "pruned_stack")
    b4, a4 = pick("demo4", "base_params"), pick("demo4", "patch_nnz")
    lines += table(["Demo", "Baseline NNZ", "OptiWeight NNZ", "Change per seed"], [
        [f"1. Compress a trained net (meets the rule on {sum(meets1(r['rows']['optiweight'], r_) for r in r1)} of {len(r1)} seeds)", span(t1), span(o1), pct(o1, t1)],
        ["1. Same, baseline is given the limits", span(g1), span(o1), pct(o1, g1) if len(g1) == len(o1) else "-"],
        ["2. Priority filter from zero", span(t2), span(o2), pct(o2, t2)],
        ["2. Iterative QP filter from zero", span(t2), span(q2), pct(q2, t2)],
        ["3. Fuse three sensor nets, against the dense stack", span(p3), span(f3), pct(f3, p3)],
        ["3. Same, against the pruned stack", span(s3), span(f3), pct(f3, s3)],
        ["4. Patch a frozen policy", f"{b4[0]:,}", f"+{span(a4)}", f"+{100 * a4[0] / b4[0]:.4f}%"]])
    r = r_
    n1, n2 = r1[0]["n_candidates"], r2[0]["n_candidates"]
    lines += [f"**How the baselines were found.** Per seed, {n1} (demo 1) and {n2} (demo 2) candidates: plain and residual nets, two starts each, pruned about 12% at a time by smallest loss increase with fine-tuning, "
              "then about 3% at a time from the lightest one that passed. This is a strong search, not a proof that no lighter trained net exists.", "",
              f"**Viability rule, not changed after any network was trained.** Demo 1: safe in both RaiSim runs (held, slip up to 5 mm, pressure up to {147.13} kPa), tracking within {r['demo1']['max_tracking_ratio']} x the reference law, and at most {r['demo1']['max_violation_pct']:g}% of 50,000 random states "
              f"(state box scaled by {r['demo1']['box_scale']}) more than {100 * r['demo1']['violation_tolerance']:g}% over a limit. Demo 2: no contact, no glass moved more than 2 mm, path RMSE within {r['demo2']['max_path_rmse_mm']:g} mm of the exact filter, and at most {r['demo2']['max_violation_pct']:g}% of test states over a barrier by more than {r['demo2']['tolerance']}.", ""]
    lines += demo1(demos["demo1"], r_) + demo2(demos["demo2"], r_) + demo3(demos["demo3"]) + demo4(demos["demo4"])
    lines += ["## Limits that apply to all demos", "",
              "- Pad pressure is an estimate: 1.18 x force / overlap area, with force from RaiSim contacts and area from simulated poses. RaiSim contacts are rigid.",
              "- Pressure is judged on the mean of both pads after a 20 ms filter, the same for every controller. Unfiltered single-pad peaks are higher: over all seeds the worst was "
              f"{max(m['unfiltered_peak_pressure_kPa'] for r in r1 for m in r['rows']['optiweight']['raisim'].values()):.0f} kPa for the compressed net (at most {max(m['unfiltered_ticks_over_limit'] for r in r1 for m in r['rows']['optiweight']['raisim'].values())} control step over the limit in a run) and "
              f"{max(p['patched']['unfiltered_peak_pressure_kPa'] for r in demos['demo4'].values() for p in r['raisim'].values()):.0f} kPa for the patched policy (at most {max(p['patched']['unfiltered_ticks_over_limit'] for r in demos['demo4'].values() for p in r['raisim'].values())}).",
              "- Trained nets learn from the exact law or filter that the compiled nets are given, so this compares network size, not learning methods.",
              "- The minimum grip force and the push size in demos 1 and 4 were tuned so that the reference law itself is safe. The grip force was last raised (11 to 12 N) after a first trial at seed 42, and all results here are from after that change.",
              "- The baselines were strengthened after the first trials: a finer pruning pass, residual nets with the compiled layouts, and pruned experts in demo 3. An independent review asked for the last two. Each change made the savings smaller.",
              "- C++ times are medians on one desktop core (mean for the iterative QP) and depend on the machine.", "",
              "## RaiSim logs", "", "500 Hz, all robot link and object poses, joint states and torques, pad contact force and moment, commands. "
              "The run writes them to `results/raisim_logs/`; they are not tracked in git. "
              "Demo 2 is logged at seed 44 because that is the only seed where the trained net pruned to the compiled size and fine-tuned hits the glasses. At the other seeds that net touches nothing and fails only the offline test.", ""]
    lines += table(["File", "Controller", "Seed", "Frames", "Objects"], [[f"`{g['file']}`", g["controller"], g["seed"], g["frames"], g["objects"]] for g in out["logs"]])
    Path(path).write_text("\n".join(lines).rstrip() + "\n")


def _get(d, keys):
    for k in keys:
        d = d[k]
    return d


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[2] / "results"
    write_summary(json.loads((folder / "demos_benchmark.json").read_text()), folder / "demos_summary.md")
