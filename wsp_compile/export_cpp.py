"""Zero-dependency C++17 CSR header exporter (FP32 and INT8 W8-B16) + g++ parity verifier.

Supports ALL four `wsp_compile` controller families:
  1. `elliptic_qp`     -> `LoopedADMMNet`
  2. `multi_cbf`       -> `LoopedADMMNet`
  3. `hybrid_gate`     -> `HybridGateNet` (GRU + ReLU multiplexer)
  4. `nullspace_patch` -> `NullSpacePatchedGRU` or `NullSpacePatchedMLP`

Generated headers require ONLY the C++17 standard library, allocate 0 bytes on
the heap, are `noexcept`, and compile cleanly under `-Wall -Wextra -Werror`.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from .compilers import (
    CompiledController,
    HybridGateNet,
    LoopedADMMNet,
    NullSpacePatchedGRU,
    NullSpacePatchedMLP,
)
from .sparse import (
    SparseBiasVector,
    SparseCsrMatrix,
    quantize_module_int8_w8b16,
)
from .spec import EllipticQPSpec, HybridGateSpec, MultiCBFSpec, NullSpacePatchSpec


def _fmt_float(val: float) -> str:
    s = f"{float(val):.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _sanitize_ident(name: str) -> str:
    ident = re.sub(r"[^0-9a-zA-Z_]", "_", name)
    if not ident or ident[0].isdigit():
        ident = "wsp_" + ident
    return ident


def _cpp_idx_type(index_bytes: int) -> str:
    return "std::uint8_t" if index_bytes == 1 else "std::uint16_t"


def _emit_fp32_csr(cname: str, mat: SparseCsrMatrix) -> str:
    arr_nnz = max(mat.nnz, 1)
    rp_s = ", ".join(str(x) for x in mat.row_ptr)
    ci_s = ", ".join(str(x) for x in (mat.col_idx if mat.nnz > 0 else [0]))
    vl_s = ", ".join(_fmt_float(v) for v in (mat.values if mat.nnz > 0 else [0.0]))
    return (
        f"inline constexpr CsrMatrixF32<{mat.rows}, {arr_nnz}> {cname} = {{\n"
        f"    {{{rp_s}}},\n"
        f"    {{{ci_s}}},\n"
        f"    {{{vl_s}}},\n"
        f"}};\n"
    )


def _emit_fp32_bias(cname: str, bias: SparseBiasVector) -> str:
    vals = ", ".join(_fmt_float(v) for v in bias.values)
    return f"inline constexpr std::array<float, {bias.length}> {cname} = {{{vals}}};\n"


def _emit_int8_csr(cname: str, mat: SparseCsrMatrix) -> str:
    arr_nnz = max(mat.nnz, 1)
    arr_nsc = max(mat.scale_count, 1)
    idx_t = _cpp_idx_type(mat.index_bytes)
    rp_s = ", ".join(str(x) for x in mat.row_ptr)
    ci_s = ", ".join(str(x) for x in (mat.col_idx if mat.nnz > 0 else [0]))
    qv_s = ", ".join(str(x) for x in (mat.qvals if mat.nnz > 0 else [0]))
    sc_s = ", ".join(f"0x{x:04X}u" for x in (mat.row_scales_fp16 if mat.scale_count > 0 else [0]))
    return (
        f"inline constexpr Int8CsrMatrix<{idx_t}, {mat.rows}, {arr_nnz}, {arr_nsc}> {cname} = {{\n"
        f"    {{{rp_s}}},\n"
        f"    {{{ci_s}}},\n"
        f"    {{{qv_s}}},\n"
        f"    {{{sc_s}}},\n"
        f"}};\n"
    )


def _emit_int8_bias(cname: str, bias: SparseBiasVector) -> Tuple[str, bool]:
    idx_t = _cpp_idx_type(bias.index_bytes)
    if bias.nnz == 0:
        return f"inline constexpr SparseBiasFp16<{idx_t}, 0> {cname}{{}};\n", False
    idx_s = ", ".join(str(i) for i in bias.sparse_idx)
    val_s = ", ".join(f"0x{v:04X}u" for v in bias.sparse_fp16)
    code = (
        f"inline constexpr SparseBiasFp16<{idx_t}, {bias.nnz}> {cname} = {{\n"
        f"    {{{idx_s}}},\n"
        f"    {{{val_s}}},\n"
        f"}};\n"
    )
    return code, True


_COMMON_FP32_KERNEL = """
namespace detail {

template <std::size_t OutDim, std::size_t Nnz>
inline void csr_linear(
    const weights::CsrMatrixF32<OutDim, Nnz>& W,
    const float* bias,
    const float* x,
    float* y,
    bool add_residual = false,
    bool apply_relu = false) noexcept {
    for (std::size_t r = 0; r < OutDim; ++r) {
        @type@ acc = @initial@;
        const std::uint16_t start = W.row_ptr[r];
        const std::uint16_t end = W.row_ptr[r + 1];
        for (std::uint16_t j = start; j < end; ++j) {
            @accumulate@;
        }
@bias@        if (apply_relu && acc < 0.0f) acc = 0.0f;
        y[r] = add_residual ? (y[r] + acc) : acc;
    }
}

inline float fast_sigmoid(float x) noexcept {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

}  // namespace detail
"""

def _fp32_kernel(wide_accumulator):
    initial = "0.0" if wide_accumulator else "(bias != nullptr) ? bias[r] : 0.0f"
    update = ("acc = std::fma(double(W.values[j]), double(x[W.col_idx[j]]), acc)" if wide_accumulator
              else "acc += W.values[j] * x[W.col_idx[j]]")
    bias = "        if (bias) acc += bias[r];\n" if wide_accumulator else ""
    kernel = _COMMON_FP32_KERNEL.replace("@type@", "double" if wide_accumulator else "float")
    return kernel.replace("@initial@", initial).replace("@accumulate@", update).replace("@bias@", bias)


_COMMON_INT8_KERNEL = """
namespace detail {

inline float fp16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;
    std::uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            std::uint32_t m = mant;
            std::uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

template <typename IdxT, std::size_t OutDim, std::size_t NnzBias>
inline void fill_sparse_bias(
    const weights::SparseBiasFp16<IdxT, NnzBias>& b,
    std::array<float, OutDim>& out) noexcept {
    out.fill(0.0f);
    if constexpr (NnzBias > 0) {
        for (std::size_t i = 0; i < NnzBias; ++i) {
            out[b.idx[i]] = fp16_to_f32(b.vals_fp16[i]);
        }
    }
}

template <typename IdxW, std::size_t OutDim, std::size_t Nnz, std::size_t ActiveRows, typename IdxB, std::size_t NnzBias>
inline void csr_linear(
    const weights::Int8CsrMatrix<IdxW, OutDim, Nnz, ActiveRows>& W,
    const weights::SparseBiasFp16<IdxB, NnzBias>& bias,
    const float* x,
    float* y,
    bool add_residual = false,
    bool apply_relu = false) noexcept {
    std::array<float, OutDim> b_dense{};
    fill_sparse_bias<IdxB, OutDim, NnzBias>(bias, b_dense);
    std::size_t s_idx = 0;
    for (std::size_t r = 0; r < OutDim; ++r) {
        const std::size_t start = static_cast<std::size_t>(W.row_ptr[r]);
        const std::size_t end = static_cast<std::size_t>(W.row_ptr[r + 1]);
        float acc = b_dense[r];
        if constexpr (ActiveRows == Nnz) {
            for (std::size_t j = start; j < end; ++j) {
                const float coefficient = fp16_to_f32(W.row_scales_fp16[j]) * W.qvals[j];
                acc += coefficient * x[W.col_idx[j]];
            }
        } else if (end > start) {
            const float scale = fp16_to_f32(W.row_scales_fp16[s_idx++]);
            float dot = 0.0f;
            for (std::size_t j = start; j < end; ++j) {
                dot += static_cast<float>(W.qvals[j]) * x[W.col_idx[j]];
            }
            acc += scale * dot;
        }
        if (apply_relu && acc < 0.0f) acc = 0.0f;
        y[r] = add_residual ? (y[r] + acc) : acc;
    }
}

inline float fast_sigmoid(float x) noexcept {
    if (x >= 0.0f) {
        const float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

}  // namespace detail
"""


def _emit_weight_table_block(
    compiled: CompiledController,
    precision: str,
) -> Tuple[str, Dict[str, str], List[str]]:
    """Emit all CSR weights and biases and return (code, param_to_cpp_name, sizeof_symbols)."""
    p2c: Dict[str, str] = {}
    blocks: List[str] = []
    sizeof_syms: List[str] = []

    if precision == "fp32":
        blocks.append(
            "template <std::size_t OutDim, std::size_t Nnz>\n"
            "struct CsrMatrixF32 {\n"
            "    std::array<std::uint16_t, OutDim + 1> row_ptr;\n"
            "    std::array<std::uint16_t, Nnz> col_idx;\n"
            "    std::array<float, Nnz> values;\n"
            "};\n"
        )
        for pname, mat in compiled.csr_weights.items():
            cname = "kW_" + _sanitize_ident(pname)
            p2c[pname] = cname
            blocks.append(_emit_fp32_csr(cname, mat))
            sizeof_syms.append(cname)
        for pname, bias in compiled.csr_biases.items():
            cname = "kB_" + _sanitize_ident(pname)
            p2c[pname] = cname
            blocks.append(_emit_fp32_bias(cname, bias))
            sizeof_syms.append(cname)
    elif precision == "int8":
        blocks.append(
            "template <typename IdxT, std::size_t OutDim, std::size_t Nnz, std::size_t ActiveRows>\n"
            "struct Int8CsrMatrix {\n"
            "    std::array<IdxT, OutDim + 1> row_ptr;\n"
            "    std::array<IdxT, Nnz> col_idx;\n"
            "    std::array<std::int8_t, Nnz> qvals;\n"
            "    std::array<std::uint16_t, ActiveRows> row_scales_fp16;\n"
            "};\n\n"
            "template <typename IdxT, std::size_t NnzBias>\n"
            "struct SparseBiasFp16 {\n"
            "    std::array<IdxT, NnzBias> idx;\n"
            "    std::array<std::uint16_t, NnzBias> vals_fp16;\n"
            "};\n\n"
            "template <typename IdxT>\n"
            "struct SparseBiasFp16<IdxT, 0> {};\n\n"
            "inline constexpr SparseBiasFp16<std::uint8_t, 0> kNoBias{};\n"
        )
        for pname, mat in compiled.csr_weights.items():
            cname = "kW_" + _sanitize_ident(pname)
            p2c[pname] = cname
            blocks.append(_emit_int8_csr(cname, mat))
            sizeof_syms.append(cname)
        for pname, bias in compiled.csr_biases.items():
            cname = "kB_" + _sanitize_ident(pname)
            p2c[pname] = cname
            code, has_bytes = _emit_int8_bias(cname, bias)
            blocks.append(code)
            if has_bytes:
                sizeof_syms.append(cname)
    else:
        raise ValueError(f"Unsupported precision '{precision}'. Expected 'fp32' or 'int8'.")

    return "\n".join(blocks), p2c, sizeof_syms


def _call_linear(
    precision: str,
    w_sym: str,
    b_sym: Optional[str],
    x_expr: str,
    y_expr: str,
    add_res: bool = False,
    relu: bool = False,
) -> str:
    if precision == "fp32":
        b_arg = f"weights::{b_sym}.data()" if b_sym is not None else "nullptr"
    else:
        b_arg = f"weights::{b_sym}" if b_sym is not None else "weights::kNoBias"
    return (
        f"detail::csr_linear(weights::{w_sym}, {b_arg}, {x_expr}, {y_expr}, "
        f"{'true' if add_res else 'false'}, {'true' if relu else 'false'});"
    )


def _emit_admm_infer(net: LoopedADMMNet, p2c: Dict[str, str], precision: str) -> str:
    d = net.control_dim
    m = net.num_ineq
    n_c = net.n_c
    proj_dim = net.block.proj_dim
    s_dim = net.state_dim
    z_off = net.block.z_offset
    y_off = net.block.y_offset

    enc_block_code: List[str] = []
    for idx, blk in enumerate(net.enc_blocks):
        h_dim = blk.w1.out_features
        w1 = p2c[f"enc_blocks.{idx}.w1.weight"]
        b1 = p2c[f"enc_blocks.{idx}.w1.bias"]
        w2 = p2c[f"enc_blocks.{idx}.w2.weight"]
        enc_block_code.append(
            f"    {{\n"
            f"        std::array<float, {h_dim}> enc_h{{}};\n"
            f"        {_call_linear(precision, w1, b1, 's.data()', 'enc_h.data()', False, True)}\n"
            f"        {_call_linear(precision, w2, None, 'enc_h.data()', 's.data()', True, False)}\n"
            f"    }}"
        )
    enc_blocks_str = "\n".join(enc_block_code)
    closure = ""
    if net.x_limits is not None:
        x_steps = "\n".join(f"    x = std::{'min' if upper else 'max'}(x, lim[{i}]);"
                             for i, upper in enumerate(net.upper_x))
        closure = f"""
    std::array<float, {m+1}> args{{}};
    std::array<float, {m}> lim{{}};
    std::copy_n(s.data()+6, {m}, args.data());
    args.back() = s[3];
    {_call_linear(precision, p2c['x_limits.weight'], None, 'args.data()', 'lim.data()')}
    float x = s[kZOffset];
{x_steps}
    args.back() = s[kZOffset] = std::clamp(x, s[2], s[4]);
    {_call_linear(precision, p2c['y_limits.weight'], None, 'args.data()', 'lim.data()')}
    const auto bound = *std::min_element(lim.begin(), lim.end());
    s[kZOffset+1] = std::clamp(std::min(s[kZOffset+1], bound), s[3], s[5]);
"""

    return f"""
inline constexpr std::size_t kInDim = {net.in_dim};
inline constexpr std::size_t kOutDim = {d};
inline constexpr std::size_t kStateDim = {s_dim};
inline constexpr std::size_t kNumConstr = {n_c};
inline constexpr std::size_t kProjDim = {proj_dim};
inline constexpr std::size_t kZOffset = {z_off};
inline constexpr std::size_t kYOffset = {y_off};
inline constexpr int kDefaultLoops = {net.default_loops};
inline constexpr bool kIsStateful = false;

inline std::array<float, kOutDim> infer(
    const std::array<float, kInDim>& obs,
    int K = kDefaultLoops,
    bool elastic = {'true' if net.default_elastic else 'false'},
    float eps_halt = {_fmt_float(net.default_eps_halt)}) noexcept {{
    std::array<float, kStateDim> s{{}};
    {_call_linear(precision, p2c['enc_lin.weight'], p2c['enc_lin.bias'], 'obs.data()', 's.data()', False, False)}
{enc_blocks_str}

    std::array<float, kOutDim> u{{}};
    std::array<float, kNumConstr> w{{}};
    std::array<float, kNumConstr> w_s{{}};
    std::array<float, kProjDim> p{{}};
    std::array<float, kProjDim> p_s{{}};
    std::array<float, kNumConstr> y_next{{}};
    std::array<float, kNumConstr> z_next{{}};

    for (int k = 0; k < K; ++k) {{
        {_call_linear(precision, p2c['block.lin_u.weight'], None, 's.data()', 'u.data()', False, False)}
        {_call_linear(precision, p2c['block.lin_w_u.weight'], None, 'u.data()', 'w.data()', False, False)}
        {_call_linear(precision, p2c['block.lin_w_s.weight'], None, 's.data()', 'w_s.data()', False, False)}
        for (std::size_t i = 0; i < kNumConstr; ++i) w[i] += w_s[i];

        {_call_linear(precision, p2c['block.lin_proj_w.weight'], None, 'w.data()', 'p.data()', False, False)}
        {_call_linear(precision, p2c['block.lin_proj_s.weight'], None, 's.data()', 'p_s.data()', False, False)}
        for (std::size_t i = 0; i < kProjDim; ++i) {{
            const float v = p[i] + p_s[i];
            p[i] = v > 0.0f ? v : 0.0f;
        }}
        {_call_linear(precision, p2c['block.lin_y.weight'], None, 'p.data()', 'y_next.data()', False, False)}
        for (std::size_t i = 0; i < kNumConstr; ++i) z_next[i] = w[i] - y_next[i];

        float max_diff = 0.0f;
        for (std::size_t i = 0; i < kNumConstr; ++i) {{
            const float dz = std::fabs(z_next[i] - s[kZOffset + i]);
            const float dy = std::fabs(y_next[i] - s[kYOffset + i]);
            if (dz > max_diff) max_diff = dz;
            if (dy > max_diff) max_diff = dy;
            s[kZOffset + i] = z_next[i];
            s[kYOffset + i] = y_next[i];
        }}
        if (elastic && (k + 1) >= 2 && max_diff < eps_halt) {{
            break;
        }}
    }}

    {closure}
    std::array<float, kOutDim> out{{}};
    {_call_linear(precision, p2c['readout.weight'], None, 's.data()', 'out.data()', False, False)}
    return out;
}}
"""


def _emit_hybrid_infer(net: HybridGateNet, p2c: Dict[str, str], precision: str) -> str:
    nx = net.state_dim
    d = net.control_dim
    S = net.num_switches
    H_mux = net.mux_hidden
    clamp_code = ""
    if net.has_clamp and net.u_min_buf is not None and net.u_max_buf is not None:
        lo_s = ", ".join(_fmt_float(float(v)) for v in net.u_min_buf.tolist())
        hi_s = ", ".join(_fmt_float(float(v)) for v in net.u_max_buf.tolist())
        clamp_code = (
            f"    constexpr std::array<float, kOutDim> kUMin = {{{lo_s}}};\n"
            f"    constexpr std::array<float, kOutDim> kUMax = {{{hi_s}}};\n"
            f"    for (std::size_t i = 0; i < kOutDim; ++i) {{\n"
            f"        out[i] = std::clamp(out[i], kUMin[i], kUMax[i]);\n"
            f"    }}\n"
        )

    return f"""
inline constexpr std::size_t kInDim = {nx};
inline constexpr std::size_t kOutDim = {d};
inline constexpr std::size_t kHiddenDim = {S};
inline constexpr std::size_t kMuxHidden = {H_mux};
inline constexpr bool kIsStateful = true;

inline std::array<float, kOutDim> infer(
    const std::array<float, kInDim>& x,
    std::array<float, kHiddenDim>& h) noexcept {{
    std::array<float, 3 * kHiddenDim> gi{{}};
    std::array<float, 3 * kHiddenDim> gh{{}};
    {_call_linear(precision, p2c['gru.weight_ih_l0'], p2c['gru.bias_ih_l0'], 'x.data()', 'gi.data()', False, False)}
    {_call_linear(precision, p2c['gru.weight_hh_l0'], p2c['gru.bias_hh_l0'], 'h.data()', 'gh.data()', False, False)}

    std::array<float, kHiddenDim> h_next{{}};
    for (std::size_t i = 0; i < kHiddenDim; ++i) {{
        const float r = detail::fast_sigmoid(gi[i] + gh[i]);
        const float z = detail::fast_sigmoid(gi[kHiddenDim + i] + gh[kHiddenDim + i]);
        const float n = std::tanh(gi[2 * kHiddenDim + i] + r * gh[2 * kHiddenDim + i]);
        h_next[i] = (1.0f - z) * n + z * h[i];
    }}
    h = h_next;

    std::array<float, kInDim + kHiddenDim> xh{{}};
    for (std::size_t i = 0; i < kInDim; ++i) xh[i] = x[i];
    for (std::size_t i = 0; i < kHiddenDim; ++i) xh[kInDim + i] = h[i];

    std::array<float, kOutDim> out{{}};
    std::array<float, kMuxHidden> mux_h{{}};
    {_call_linear(precision, p2c['base_lin.weight'], p2c['base_lin.bias'], 'x.data()', 'out.data()', False, False)}
    {_call_linear(precision, p2c['mux_W1.weight'], p2c['mux_W1.bias'], 'xh.data()', 'mux_h.data()', False, True)}
    {_call_linear(precision, p2c['mux_W2.weight'], None, 'mux_h.data()', 'out.data()', True, False)}
{clamp_code}    return out;
}}
"""


def _emit_nullspace_gru_infer(net: NullSpacePatchedGRU, p2c: Dict[str, str], precision: str) -> str:
    tanh_line = "    for (std::size_t i = 0; i < kOutDim; ++i) out[i] = std::tanh(out[i]);\n" if net.use_tanh_output else ""
    return f"""
inline constexpr std::size_t kInDim = {net.in_dim};
inline constexpr std::size_t kOutDim = {net.out_dim};
inline constexpr std::size_t kHiddenDim = {net.hidden_dim};
inline constexpr std::size_t kHeadDim = {net.head_dim};
inline constexpr bool kIsStateful = true;

inline std::array<float, kOutDim> infer(
    const std::array<float, kInDim>& x,
    std::array<float, kHiddenDim>& h) noexcept {{
    std::array<float, 3 * kHiddenDim> gi{{}};
    std::array<float, 3 * kHiddenDim> gh{{}};
    {_call_linear(precision, p2c['gru.weight_ih_l0'], p2c['gru.bias_ih_l0'], 'x.data()', 'gi.data()', False, False)}
    {_call_linear(precision, p2c['gru.weight_hh_l0'], p2c['gru.bias_hh_l0'], 'h.data()', 'gh.data()', False, False)}

    std::array<float, kHiddenDim> h_next{{}};
    for (std::size_t i = 0; i < kHiddenDim; ++i) {{
        const float r = detail::fast_sigmoid(gi[i] + gh[i]);
        const float z = detail::fast_sigmoid(gi[kHiddenDim + i] + gh[kHiddenDim + i]);
        const float n = std::tanh(gi[2 * kHiddenDim + i] + r * gh[2 * kHiddenDim + i]);
        h_next[i] = (1.0f - z) * n + z * h[i];
    }}
    h = h_next;

    std::array<float, kHeadDim> m{{}};
    {_call_linear(precision, p2c['head.0.weight'], p2c['head.0.bias'], 'h.data()', 'm.data()', False, False)}
    for (std::size_t i = 0; i < kHeadDim; ++i) {{
        if (m[i] < 0.0f) m[i] *= 0.01f;
    }}
    std::array<float, kOutDim> out{{}};
    {_call_linear(precision, p2c['head.2.weight'], p2c['head.2.bias'], 'm.data()', 'out.data()', False, False)}
{tanh_line}    return out;
}}
"""


def _emit_nullspace_mlp_infer(net: NullSpacePatchedMLP, p2c: Dict[str, str], precision: str) -> str:
    return f"""
inline constexpr std::size_t kInDim = {net.in_dim};
inline constexpr std::size_t kOutDim = {net.out_dim};
inline constexpr std::size_t kHiddenDim = {net.hidden_dim};
inline constexpr bool kIsStateful = false;

inline std::array<float, kOutDim> infer(const std::array<float, kInDim>& x) noexcept {{
    std::array<float, kHiddenDim> h{{}};
    {_call_linear(precision, p2c['fc1.weight'], p2c['fc1.bias'], 'x.data()', 'h.data()', False, True)}
    std::array<float, kOutDim> out{{}};
    {_call_linear(precision, p2c['fc2.weight'], p2c['fc2.bias'], 'h.data()', 'out.data()', False, False)}
    return out;
}}
"""


def export_cpp_header(
    compiled: CompiledController,
    out_path: Optional[Union[str, Path]] = None,
    precision: str = "fp32",
    namespace: Optional[str] = None,
    *, wide_accumulator: bool = False,
) -> str:
    """Export any `CompiledController` into a zero-dependency C++17 CSR single header.

    Returns the generated C++17 source text (and writes it to `out_path` if given).
    """
    ns = _sanitize_ident(namespace or f"wsp_{compiled.name}_{precision}")
    weights_code, p2c, sizeof_syms = _emit_weight_table_block(compiled, precision)
    sizeof_expr = " + ".join(f"sizeof({s})" for s in sizeof_syms) if sizeof_syms else "0u"

    mod = compiled.module
    if isinstance(mod, LoopedADMMNet):
        infer_code = _emit_admm_infer(mod, p2c, precision)
    elif isinstance(mod, HybridGateNet):
        infer_code = _emit_hybrid_infer(mod, p2c, precision)
    elif isinstance(mod, NullSpacePatchedGRU):
        infer_code = _emit_nullspace_gru_infer(mod, p2c, precision)
    elif isinstance(mod, NullSpacePatchedMLP):
        infer_code = _emit_nullspace_mlp_infer(mod, p2c, precision)
    else:
        raise TypeError(f"Unsupported module type for C++17 export: {type(mod).__name__}")

    kernel = _fp32_kernel(wide_accumulator) if precision == "fp32" else _COMMON_INT8_KERNEL
    nnz = compiled.stats.nnz if precision == "fp32" else compiled.stats.int8_nnz

    header = f"""#pragma once
// ============================================================================
// AUTO-GENERATED by wsp_compile.export_cpp — DO NOT HAND-EDIT
//   Controller : {_sanitize_ident(compiled.name)} ({compiled.kind})
//   Precision  : {precision.upper()} {'(CSR)' if precision == 'fp32' else '(W8-B16 CSR)'}
//   Parameters : {nnz} NNZ / {compiled.stats.total_params} total ({100*(1-nnz/compiled.stats.total_params):.2f}% sparse)
//   Runtime    : Zero dependencies, zero heap allocations, noexcept (C++17)
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {ns} {{

inline constexpr std::size_t kTotalParams = {compiled.stats.total_params};
inline constexpr std::size_t kTotalNnz = {nnz};

namespace weights {{

{weights_code}
inline constexpr std::size_t kTotalRomBytes = {sizeof_expr};

}}  // namespace weights
{kernel}
{infer_code}
}}  // namespace {ns}
"""
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(header, encoding="utf-8")
    return header


# ---------------------------------------------------------------------------
# Quick g++ Compile-and-Run Numerical Parity & Latency Check
# ---------------------------------------------------------------------------
@dataclass
class CppParityReport:
    """Result of compiling and executing a generated C++17 header via `g++`."""

    name: str
    kind: str
    precision: str
    passed: bool
    n_samples: int
    max_abs_diff: float
    mean_abs_diff: float
    max_abs_diff_vs_fp32: float
    cpp_sizeof_rom_bytes: int
    estimated_rom_bytes: int
    mean_latency_us: float
    p99_latency_us: float
    certification: Optional[dict] = None
    header_path: Optional[str] = None
    compiler: str = "g++ -std=c++17 -O3 -Wall -Wextra -Werror"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "precision": self.precision,
            "passed": self.passed,
            "certification": self.certification,
            "n_samples": self.n_samples,
            "max_abs_diff": self.max_abs_diff,
            "mean_abs_diff": self.mean_abs_diff,
            "max_abs_diff_vs_fp32": self.max_abs_diff_vs_fp32,
            "cpp_sizeof_rom_bytes": self.cpp_sizeof_rom_bytes,
            "estimated_rom_bytes": self.estimated_rom_bytes,
            "mean_latency_us": round(self.mean_latency_us, 4),
            "p99_latency_us": round(self.p99_latency_us, 4),
            "header_path": self.header_path,
        }


def _sample_parity_inputs(compiled: CompiledController, n_samples: int, seed: int = 1234) -> np.ndarray:
    """Generate realistic domain inputs covering interior, boundary, and active-trigger regimes."""
    rng = np.random.default_rng(seed)
    spec = compiled.spec
    if isinstance(spec, EllipticQPSpec):
        d = spec.control_dim
        X = np.zeros((n_samples, spec.input_dim), dtype=np.float32)
        X[:, 0] = rng.uniform(spec.f_min, spec.f_max + 4.0, size=n_samples)
        for j in range(1, d):
            X[:, j] = rng.uniform(-spec.tangential_limit * 0.9, spec.tangential_limit * 0.9, size=n_samples)
        X[:, d] = rng.uniform(80.0, 240.0, size=n_samples)        # area_mm2
        X[:, d + 1] = rng.uniform(0.5, 0.98, size=n_samples)      # peak_ratio
        return X
    if isinstance(spec, MultiCBFSpec):
        X = np.zeros((n_samples, spec.input_dim), dtype=np.float32)
        if spec.state_dim > 0:
            X[:, : spec.state_dim] = rng.uniform(-1.2, 1.2, size=(n_samples, spec.state_dim))
        lo = np.asarray(spec.u_min, dtype=np.float32)
        hi = np.asarray(spec.u_max, dtype=np.float32)
        X[:, spec.state_dim :] = rng.uniform(lo * 1.5, hi * 1.5, size=(n_samples, spec.control_dim))
        return X
    if isinstance(spec, HybridGateSpec):
        # Smooth sweep exercising mode entries, hysteresis deadband, and exits!
        X = rng.uniform(-1.5, 1.5, size=(n_samples, spec.state_dim)).astype(np.float32)
        t = np.linspace(0.0, 2.0 * np.pi, n_samples)
        for i, sw in enumerate(spec.switches):
            w = np.asarray(sw.sensor_weights, dtype=np.float64)
            nz = np.where(np.abs(w) > 1e-8)[0]
            if len(nz) > 0:
                mid = 0.5 * (sw.theta_on + sw.theta_off)
                amp = 1.6 * (sw.theta_on - sw.theta_off)
                X[:, int(nz[0])] = (mid + amp * np.sin(t + 0.7 * i)) / w[int(nz[0])]
        return X
    if isinstance(spec, NullSpacePatchSpec):
        lo = np.asarray(spec.inactive_box_lo, dtype=np.float32)
        hi = np.asarray(spec.inactive_box_hi, dtype=np.float32)
        X = rng.uniform(lo, hi, size=(n_samples, spec.in_dim)).astype(np.float32)
        # Second half exercises active triggers for all rules
        for i in range(n_samples // 2, n_samples):
            rule = spec.rules[i % len(spec.rules)]
            a = np.asarray(rule.trigger_weights, dtype=np.float32)
            a_norm2 = float(np.dot(a, a))
            if a_norm2 > 1e-9:
                # Push a^T x + c well into active regime (+0.6)
                cur = float(np.dot(a, X[i]) + rule.trigger_bias)
                X[i] = X[i] + ((0.6 - cur) / a_norm2) * a
        return X
    raise TypeError(f"Unsupported spec type: {type(spec).__name__}")


def _eval_pytorch_reference(module: torch.nn.Module, X: np.ndarray) -> np.ndarray:
    """Evaluate PyTorch module over X (treating stateful GRU models sequentially)."""
    X_t = torch.from_numpy(X.astype(np.float32))
    outs: List[np.ndarray] = []
    with torch.inference_mode():
        if isinstance(module, (HybridGateNet, NullSpacePatchedGRU)):
            h = module.init_hidden(1, dtype=torch.float32)
            for i in range(X.shape[0]):
                y, h = module(X_t[i], h)
                outs.append(y.numpy())
        else:
            for i in range(X.shape[0]):
                y = module(X_t[i])
                outs.append(y.numpy())
    return np.stack(outs, axis=0).astype(np.float32)


def verify_cpp_parity(
    compiled: CompiledController,
    precision: str = "fp32",
    n_samples: int = 64,
    bench_iters: int = 1000,
    fp32_tol: float = 1e-5,
    int8_ref_tol: float = 1e-4,
    header_out_path: Optional[Union[str, Path]] = None,
    seed: int = 1234,
) -> CppParityReport:
    """Export C++17 CSR header, compile via g++ -O3 -Werror, verify numerical parity & benchmark latency."""
    ns = _sanitize_ident(f"wsp_{compiled.name}_{precision}")
    X = _sample_parity_inputs(compiled, n_samples=n_samples, seed=seed)

    ref_fp32 = _eval_pytorch_reference(compiled.module, X)
    if precision == "int8":
        qmod = quantize_module_int8_w8b16(compiled.module, compiled.csr_weights, compiled.csr_biases)
        ref_target = _eval_pytorch_reference(qmod, X)
    else:
        ref_target = ref_fp32

    header_text = export_cpp_header(compiled, out_path=header_out_path, precision=precision, namespace=ns)
    is_stateful = isinstance(compiled.module, (HybridGateNet, NullSpacePatchedGRU))

    with tempfile.TemporaryDirectory(prefix="wsp_cpp_verify_") as tmpdir:
        tmp = Path(tmpdir)
        hdr_file = tmp / "controller.hpp"
        hdr_file.write_text(header_text, encoding="utf-8")

        in_flat = ", ".join(_fmt_float(float(v)) for v in X.reshape(-1))
        stateful_init = f"std::array<float, {ns}::kHiddenDim> h{{}};" if is_stateful else ""
        call_expr = f"{ns}::infer(x, h)" if is_stateful else f"{ns}::infer(x)"
        bench_reset = "h.fill(0.0f);" if is_stateful else ""

        driver_cpp = f"""
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <vector>
#include "controller.hpp"

int main() {{
    constexpr int kN = {n_samples};
    constexpr int kIn = static_cast<int>({ns}::kInDim);
    constexpr int kOut = static_cast<int>({ns}::kOutDim);
    constexpr int kBench = {bench_iters};

    static const float kInputs[kN * kIn] = {{{in_flat}}};
    std::vector<float> outputs(static_cast<std::size_t>(kN * kOut), 0.0f);

    {stateful_init}
    for (int i = 0; i < kN; ++i) {{
        std::array<float, {ns}::kInDim> x{{}};
        for (int j = 0; j < kIn; ++j) x[static_cast<std::size_t>(j)] = kInputs[i * kIn + j];
        const auto y = {call_expr};
        for (int j = 0; j < kOut; ++j) outputs[static_cast<std::size_t>(i * kOut + j)] = y[static_cast<std::size_t>(j)];
    }}

    // Latency benchmark (single-tick mean & p99 in microseconds)
    std::vector<double> lat_us;
    lat_us.reserve(static_cast<std::size_t>(kBench));
    volatile float sink = 0.0f;
    {bench_reset}
    for (int it = 0; it < 50; ++it) {{
        std::array<float, {ns}::kInDim> x{{}};
        const int idx = it % kN;
        for (int j = 0; j < kIn; ++j) x[static_cast<std::size_t>(j)] = kInputs[idx * kIn + j];
        const auto y = {call_expr};
        sink = y[0];
    }}
    {bench_reset}
    for (int it = 0; it < kBench; ++it) {{
        std::array<float, {ns}::kInDim> x{{}};
        const int idx = it % kN;
        for (int j = 0; j < kIn; ++j) x[static_cast<std::size_t>(j)] = kInputs[idx * kIn + j];
        const auto t0 = std::chrono::steady_clock::now();
        const auto y = {call_expr};
        const auto t1 = std::chrono::steady_clock::now();
        sink = y[0];
        lat_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }}
    (void)sink;

    double sum_us = 0.0;
    for (double v : lat_us) sum_us += v;
    const double mean_us = sum_us / static_cast<double>(lat_us.size());
    std::sort(lat_us.begin(), lat_us.end());
    const double p99_us = lat_us[static_cast<std::size_t>(0.99 * static_cast<double>(lat_us.size() - 1))];

    std::printf("{{\\"rom_bytes\\": %zu, \\"mean_us\\": %.6f, \\"p99_us\\": %.6f, \\"outputs\\": [",
                {ns}::weights::kTotalRomBytes, mean_us, p99_us);
    for (std::size_t i = 0; i < outputs.size(); ++i) {{
        std::printf("%s%.9g", (i == 0 ? "" : ","), static_cast<double>(outputs[i]));
    }}
    std::printf("]}}\\n");
    return 0;
}}
"""
        src_file = tmp / "verify_driver.cpp"
        exe_file = tmp / "verify_driver"
        src_file.write_text(driver_cpp, encoding="utf-8")

        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(src_file),
            "-o",
            str(exe_file),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        proc = subprocess.run([str(exe_file)], check=True, capture_output=True, text=True)
        payload = json.loads(proc.stdout)

    cpp_out = np.asarray(payload["outputs"], dtype=np.float32).reshape(ref_target.shape)
    diff_target = np.abs(cpp_out.astype(np.float64) - ref_target.astype(np.float64))
    diff_fp32 = np.abs(cpp_out.astype(np.float64) - ref_fp32.astype(np.float64))
    max_diff = float(np.max(diff_target))
    mean_diff = float(np.mean(diff_target))
    max_diff_fp32 = float(np.max(diff_fp32))

    tol = fp32_tol if precision == "fp32" else int8_ref_tol
    est_rom = compiled.stats.rom_fp32_bytes if precision == "fp32" else compiled.stats.rom_int8_w8b16_bytes

    certification = None
    if precision == "int8":
        from .certify import certify_controller
        certification = certify_controller(compiled, precision="int8").to_dict()
    return CppParityReport(
        certification=certification,
        name=compiled.name,
        kind=compiled.kind,
        precision=precision,
        passed=bool(max_diff < tol and (certification is None or certification["passed"])),
        n_samples=n_samples,
        max_abs_diff=max_diff,
        mean_abs_diff=mean_diff,
        max_abs_diff_vs_fp32=max_diff_fp32,
        cpp_sizeof_rom_bytes=int(payload["rom_bytes"]),
        estimated_rom_bytes=int(est_rom),
        mean_latency_us=float(payload["mean_us"]),
        p99_latency_us=float(payload["p99_us"]),
        header_path=str(header_out_path) if header_out_path is not None else None,
    )
