"""Command-line interface for `wsp_compile`: `python -m wsp_compile.cli <command>`.

Commands:
  - compile    : Compile a YAML/JSON spec (or built-in preset) and report NNZ/ROM stats
  - certify    : Compile + run automatic post-compilation verification pass
  - export-cpp : Compile + emit zero-dependency FP32 / INT8 W8-B16 C++17 CSR header (+ optional g++ parity)
  - demo       : End-to-end showcase across all 4 control benchmarks (T1 ~ T4)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

import torch

from .certify import certify_controller
from .compilers import compile_spec
from .export_cpp import export_cpp_header, verify_cpp_parity
from .spec import (
    SpecType,
    default_elliptic_qp_spec,
    default_hybrid_gate_spec,
    default_multi_cbf_spec,
    default_nullspace_patch_spec,
    load_spec,
)

_PRESETS = {
    "qp": default_elliptic_qp_spec,
    "elliptic_qp": default_elliptic_qp_spec,
    "cbf": default_multi_cbf_spec,
    "multi_cbf": default_multi_cbf_spec,
    "hybrid": default_hybrid_gate_spec,
    "hybrid_gate": default_hybrid_gate_spec,
    "nullspace": lambda: default_nullspace_patch_spec("gru"),
    "nullspace_gru": lambda: default_nullspace_patch_spec("gru"),
    "nullspace_mlp": lambda: default_nullspace_patch_spec("mlp"),
}


def _resolve_spec(spec_arg: str) -> SpecType:
    if spec_arg in _PRESETS:
        return _PRESETS[spec_arg]()
    p = Path(spec_arg)
    if p.exists():
        return load_spec(p)
    raise SystemExit(
        f"Spec '{spec_arg}' not found as file or preset. Presets: {', '.join(sorted(_PRESETS))}"
    )


def _int8_metrics(compiled, samples=40):
    report = certify_controller(compiled, n_samples=samples, precision="int8")
    return {"passed": report.passed, **{k: report.checks[k] for k in
            ("violation_count", "violation_samples", "violation_rate_pct", "optimality_gap", "gap_metric")}}


def _details(metrics):
    return (f"violations={metrics['violation_count']}/{metrics['violation_samples']} "
            f"{metrics['gap_metric']}={metrics['optimality_gap']:.9g}")


def _cmd_compile(args: argparse.Namespace) -> int:
    spec = _resolve_spec(args.spec)
    compiled = compile_spec(spec)
    if args.save_pt:
        out_pt = Path(args.save_pt)
        out_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "kind": compiled.kind,
                "name": compiled.name,
                "state_dict": compiled.module.state_dict(),
                "stats": compiled.stats.to_dict(),
            },
            out_pt,
        )
    payload = compiled.summary_dict()
    payload["int8"] = _int8_metrics(compiled)
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        st = compiled.stats
        print(
            f"[optiweight] {compiled.name} ({compiled.kind})\n"
            f"  NNZ / Total   : {st.nnz} / {st.total_params} "
            f"(density={st.density:.4f}, sparsity={st.sparsity_pct:.2f}%)\n"
            f"  max|w|        : {st.max_abs_weight:.4f}\n"
            f"  ROM FP32 CSR  : {st.rom_fp32_bytes} B ({st.rom_fp32_bytes / 1024:.2f} KB)\n"
            f"  ROM INT8 W8B16: {st.rom_int8_w8b16_bytes} B {_details(payload['int8'])}\n"
            f"  Compile time  : {st.compile_time_ms:.2f} ms (ZERO gradient descent)"
        )
    return 0


def _cmd_certify(args: argparse.Namespace) -> int:
    spec = _resolve_spec(args.spec)
    compiled = compile_spec(spec)
    report = certify_controller(compiled, n_samples=args.samples, precision=args.precision)
    if args.json:
        print(json.dumps({"compile": compiled.summary_dict(), "certify": report.to_dict(),
                          "int8": _int8_metrics(compiled, args.samples)}, indent=2))
    else:
        print(f"[optiweight] {args.precision} {report.summary} {_details(report.checks)}")
    return 0 if report.passed else 1


def _cmd_export_cpp(args: argparse.Namespace) -> int:
    spec = _resolve_spec(args.spec)
    compiled = compile_spec(spec)
    out_path = Path(args.out) if args.out else None

    metrics = _int8_metrics(compiled, args.samples) if args.precision == "int8" and not args.verify else None
    if metrics and not metrics["passed"]:
        print(json.dumps(metrics) if args.json else _details(metrics))
        return 1
    if args.verify:
        parity = verify_cpp_parity(
            compiled,
            precision=args.precision,
            n_samples=args.samples,
            header_out_path=out_path,
        )
        if parity.certification:
            metrics = parity.certification["checks"]
        if args.json:
            print(json.dumps(parity.to_dict(), indent=2))
        else:
            print(
                f"[optiweight] {compiled.name} [{args.precision.upper()}] "
                f"{'PASS' if parity.passed else 'FAIL'}\n"
                f"  C++ sizeof ROM : {parity.cpp_sizeof_rom_bytes} B (est {parity.estimated_rom_bytes} B)\n"
                f"  Max abs diff   : {parity.max_abs_diff:.2e} (vs FP32: {parity.max_abs_diff_vs_fp32:.2e})\n"
                f"  Latency (1-thr): mean={parity.mean_latency_us:.3f} us, p99={parity.p99_latency_us:.3f} us"
            )
        if metrics and not args.json:
            print(_details(metrics))
        return 0 if parity.passed else 1

    if metrics:
        print(_details(metrics), file=sys.stderr)
    header = export_cpp_header(compiled, out_path=out_path, precision=args.precision)
    if out_path is None:
        print(header)
    else:
        print(f"[optiweight] Wrote {out_path} ({len(header)} chars, precision={args.precision})")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    specs: List[SpecType] = [
        default_elliptic_qp_spec(),
        default_multi_cbf_spec(),
        default_hybrid_gate_spec(),
        default_nullspace_patch_spec("gru"),
        default_nullspace_patch_spec("mlp"),
    ]
    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    all_passed = True
    for sp in specs:
        comp = compile_spec(sp)
        cert = certify_controller(comp, n_samples=args.samples)
        fp32_path = (out_dir / f"{comp.name}_fp32.hpp") if out_dir else None
        int8_path = (out_dir / f"{comp.name}_int8.hpp") if out_dir else None
        p_fp32 = verify_cpp_parity(comp, precision="fp32", n_samples=32, bench_iters=500, header_out_path=fp32_path)
        p_int8 = verify_cpp_parity(comp, precision="int8", n_samples=32, bench_iters=500, header_out_path=int8_path)
        quant = p_int8.certification
        ok = cert.passed and quant["passed"] and p_fp32.passed and p_int8.passed
        all_passed = all_passed and ok
        rows.append({
            "name": comp.name,
            "kind": comp.kind,
            "nnz": comp.stats.nnz,
            "int8_nnz": comp.stats.int8_nnz,
            "total_params": comp.stats.total_params,
            "sparsity_pct": comp.stats.sparsity_pct,
            "fp32_rom_b": p_fp32.cpp_sizeof_rom_bytes,
            "int8": dict(quant["checks"], passed=quant["passed"]),
            "int8_rom_b": p_int8.cpp_sizeof_rom_bytes,
            "fp32_diff": p_fp32.max_abs_diff,
            "int8_diff": p_int8.max_abs_diff,
            "fp32_us": p_fp32.mean_latency_us,
            "int8_us": p_int8.mean_latency_us,
            "cert_passed": cert.passed,
            "cert_summary": cert.summary,
            "all_passed": ok,
        })

    if args.json:
        print(json.dumps({"all_passed": all_passed, "benchmarks": rows}, indent=2))
    else:
        print("=== OptiWeight End-to-End Demo (Zero-GD Analytical Compilation + Certification + C++17) ===")
        hdr = f"{'Controller':30s} | {'NNZ/Tot':12s} | {'FP32 B':7s} | {'INT8 B':7s} | {'FP32 diff':9s} | {'FP32 us':7s} | {'Cert':4s}"
        print(hdr)
        print("-" * len(hdr))
        for r in rows:
            print(
                f"{r['name']:30s} | {r['nnz']:4d}/{r['total_params']:<7d} | "
                f"{r['fp32_rom_b']:7d} | {r['int8_rom_b']:7d} | {r['fp32_diff']:9.2e} | "
                f"{r['fp32_us']:7.3f} | {'PASS' if r['all_passed'] else 'FAIL'}"
            )
            print(f"    -> {r['cert_summary']} INT8 {_details(r['int8'])}")
    return 0 if all_passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="optiweight",
        description="OptiWeight: Lightweight Weight-Space Programming Infrastructure for Control Specifications",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_comp = sub.add_parser("compile", help="Compile a declarative spec into a sparse PyTorch module.")
    p_comp.add_argument("--spec", required=True, help="Path to YAML/JSON spec or preset (qp, cbf, hybrid, nullspace).")
    p_comp.add_argument("--save-pt", default=None, help="Optional path to save compiled PyTorch checkpoint.")
    p_comp.add_argument("--json", action="store_true", help="Print JSON output.")
    p_comp.set_defaults(func=_cmd_compile)

    p_cert = sub.add_parser("certify", help="Compile and run automatic post-compilation verification.")
    p_cert.add_argument("--spec", required=True, help="Path to YAML/JSON spec or preset.")
    p_cert.add_argument("--precision", choices=["fp32", "int8"], default="fp32")
    p_cert.add_argument("--samples", type=int, default=40, help="Number of certification test states.")
    p_cert.add_argument("--json", action="store_true", help="Print JSON output.")
    p_cert.set_defaults(func=_cmd_certify)

    p_exp = sub.add_parser("export-cpp", help="Export zero-dependency C++17 CSR header (FP32 or INT8 W8-B16).")
    p_exp.add_argument("--spec", required=True, help="Path to YAML/JSON spec or preset.")
    p_exp.add_argument("--out", default=None, help="Output .hpp path (prints to stdout if omitted).")
    p_exp.add_argument("--precision", choices=["fp32", "int8"], default="fp32")
    p_exp.add_argument("--verify", action="store_true", help="Compile & run g++ parity + latency check.")
    p_exp.add_argument("--samples", type=int, default=64, help="Parity test vectors count.")
    p_exp.add_argument("--json", action="store_true", help="Print JSON output.")
    p_exp.set_defaults(func=_cmd_export_cpp)

    p_demo = sub.add_parser("demo", help="Run full demo across all 4 WSP control compilers.")
    p_demo.add_argument("--out-dir", default=None, help="Optional directory to save exported C++17 headers.")
    p_demo.add_argument("--samples", type=int, default=32, help="Certification sample count per benchmark.")
    p_demo.add_argument("--json", action="store_true", help="Print JSON output.")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
