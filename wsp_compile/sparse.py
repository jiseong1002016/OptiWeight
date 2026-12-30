"""Sparse CSR representation, INT8 W8-B16 quantization, and exact ROM accounting.

Shared by `compilers.py` and `export_cpp.py` so Python statistics, quantized
reference evaluation, and C++17 `sizeof(...)` ROM footprints match identically.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def f32_to_fp16_u16(val: float) -> int:
    """Convert scalar float to IEEE-754 binary16 bit pattern (uint16)."""
    return int(np.array(val, dtype=np.float16).view(np.uint16).item())


def fp16_u16_to_f32(bits: int) -> float:
    """Decode IEEE-754 binary16 bit pattern (uint16) to float32."""
    return float(np.array(bits, dtype=np.uint16).view(np.float16).astype(np.float32).item())


@dataclass
class SparseCsrMatrix:
    """Compressed Sparse Row (CSR) encoding of a 2D weight matrix + INT8 W8-B16 payload."""

    name: str
    rows: int
    cols: int
    row_ptr: List[int]
    col_idx: List[int]
    values: List[float]
    # INT8 W8-B16 per-row symmetric quantization aligned with IEEE binary16 scales
    qvals: List[int]
    row_scales_fp16: List[int]
    index_bytes: int  # 1 (uint8_t) when rows, cols, nnz < 256, else 2 (uint16_t)

    @property
    def nnz(self) -> int:
        return len(self.values)

    @property
    def total(self) -> int:
        return self.rows * self.cols

    @property
    def active_rows(self) -> int:
        return sum(a < b for a, b in zip(self.row_ptr, self.row_ptr[1:]))

    @property
    def scale_count(self) -> int:
        return len(self.row_scales_fp16)

    @property
    def max_abs(self) -> float:
        return max((abs(v) for v in self.values), default=0.0)

    @property
    def rom_fp32_bytes(self) -> int:
        arr_nnz = max(self.nnz, 1)
        return (self.rows + 1) * 2 + arr_nnz * 2 + arr_nnz * 4

    @property
    def rom_int8_w8b16_bytes(self) -> int:
        arr_nnz = max(self.nnz, 1)
        arr_nsc = max(self.scale_count, 1)
        return (self.rows + 1) * self.index_bytes + arr_nnz * self.index_bytes + arr_nnz + arr_nsc * 2

    def to_dense_fp32(self) -> np.ndarray:
        out = np.zeros((self.rows, self.cols), dtype=np.float32)
        for r in range(self.rows):
            for idx in range(self.row_ptr[r], self.row_ptr[r + 1]):
                out[r, self.col_idx[idx]] = self.values[idx]
        return out

    def to_dense_int8_dequant(self) -> np.ndarray:
        """Exact bit-identical dequantization matching the C++17 INT8 W8-B16 kernel."""
        out = np.zeros((self.rows, self.cols), dtype=np.float32)
        s_idx = 0
        for r in range(self.rows):
            start, end = self.row_ptr[r], self.row_ptr[r + 1]
            if end > start:
                for idx in range(start, end):
                    index = idx if self.scale_count == self.nnz else s_idx
                    scale = fp16_u16_to_f32(self.row_scales_fp16[index])
                    out[r, self.col_idx[idx]] = np.float32(scale * float(self.qvals[idx]))
                s_idx += 1
        return out


@dataclass
class SparseBiasVector:
    """Dense FP32 + sparse binary16 encoding of a 1D bias vector."""

    name: str
    length: int
    values: List[float]
    sparse_idx: List[int]
    sparse_fp16: List[int]
    index_bytes: int

    @property
    def nnz(self) -> int:
        return len(self.sparse_idx)

    @property
    def total(self) -> int:
        return self.length

    @property
    def max_abs(self) -> float:
        return max((abs(v) for v in self.values), default=0.0)

    @property
    def rom_fp32_bytes(self) -> int:
        return self.length * 4

    @property
    def rom_int8_w8b16_bytes(self) -> int:
        if self.nnz == 0:
            return 0
        return self.nnz * (self.index_bytes + 2)

    def to_dense_fp16_dequant(self) -> np.ndarray:
        out = np.zeros((self.length,), dtype=np.float32)
        for idx, bits in zip(self.sparse_idx, self.sparse_fp16):
            out[idx] = np.float32(fp16_u16_to_f32(bits))
        return out


def tensor_to_csr(name: str, weight: torch.Tensor, zero_tol: float = 0.0) -> SparseCsrMatrix:
    """Convert a 2D weight tensor to CSR + per-row symmetric INT8 W8-B16 representation."""
    w = weight.detach().cpu().to(torch.float32).numpy()
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix for '{name}', got shape {w.shape}")
    rows, cols = w.shape
    row_ptr = [0]
    col_idx: List[int] = []
    values: List[float] = []
    qvals: List[int] = []
    row_scales_fp16: List[int] = []

    individual = name in {"block.lin_u.weight", "block.lin_w_u.weight", "enc_lin.weight",
                          "x_limits.weight", "y_limits.weight", "mux_W1.weight", "base_lin.weight",
                          "head.2.weight", "fc2.weight"}
    candidates = np.arange(127, 0, -1, dtype=np.float64)
    for row in w:
        cols_nz = np.flatnonzero(np.abs(row) > zero_tol)
        vals = row[cols_nz].astype(np.float64)
        if vals.size:
            if individual or np.all(np.abs(vals) == abs(vals[0])):
                mag = np.abs(vals if individual else vals[:1])
                scales = (mag[:, None] / candidates).astype(np.float16)
                best = np.argmin(abs(scales*candidates - mag[:, None]), axis=1)
                scale = scales[np.arange(len(best)), best]
            elif np.isin(np.abs(vals), [0.5, 1.0]).all():
                scale = np.array([1/64], dtype=np.float16)
            else:
                scale = np.array([np.max(np.abs(vals)) / 127], dtype=np.float16)
            if np.any(scale <= 0) or not np.isfinite(scale).all():
                raise ValueError(f"{name} weight out of W8-B16 range")
            row_scales_fp16.extend(scale.view(np.uint16).tolist())
            qvals.extend(np.rint(vals/scale).clip(-127, 127).astype(int).tolist())
            values.extend(vals.tolist())
            col_idx.extend(cols_nz.tolist())
        row_ptr.append(len(values))
    nnz = len(values)
    index_bytes = 1 if (rows < 256 and cols < 256 and nnz < 256) else 2
    return SparseCsrMatrix(
        name=name,
        rows=rows,
        cols=cols,
        row_ptr=row_ptr,
        col_idx=col_idx,
        values=values,
        qvals=qvals,
        row_scales_fp16=row_scales_fp16,
        index_bytes=index_bytes,
    )


def tensor_to_sparse_bias(name: str, bias: torch.Tensor, zero_tol: float = 0.0) -> SparseBiasVector:
    """Convert a 1D bias tensor to FP32 + sparse IEEE binary16 representation."""
    b = bias.detach().cpu().to(torch.float32).numpy()
    if b.ndim != 1:
        raise ValueError(f"Expected 1D bias vector for '{name}', got shape {b.shape}")
    length = len(b)
    values = [float(v) for v in b]
    sparse_idx: List[int] = []
    sparse_fp16: List[int] = []
    for i, v in enumerate(values):
        if abs(v) > zero_tol:
            sparse_idx.append(i)
            sparse_fp16.append(f32_to_fp16_u16(v))
    index_bytes = 1 if length < 256 else 2
    return SparseBiasVector(
        name=name,
        length=length,
        values=values,
        sparse_idx=sparse_idx,
        sparse_fp16=sparse_fp16,
        index_bytes=index_bytes,
    )


@dataclass
class CompileStats:
    """Exact parameter, NNZ, density, and ROM footprint summary."""

    total_params: int
    nnz: int
    int8_nnz: int
    weight_nnz: int
    bias_nnz: int
    density: float
    sparsity_pct: float
    max_abs_weight: float
    rom_fp32_bytes: int
    rom_int8_w8b16_bytes: int
    compile_time_ms: float
    layer_breakdown: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_params": self.total_params,
            "nnz": self.nnz,
            "int8_nnz": self.int8_nnz,
            "weight_nnz": self.weight_nnz,
            "bias_nnz": self.bias_nnz,
            "density": round(self.density, 6),
            "sparsity_pct": round(self.sparsity_pct, 2),
            "max_abs_weight": round(self.max_abs_weight, 6),
            "rom_fp32_bytes": self.rom_fp32_bytes,
            "rom_int8_w8b16_bytes": self.rom_int8_w8b16_bytes,
            "compile_time_ms": round(self.compile_time_ms, 3),
            "layers": self.layer_breakdown,
        }


def extract_module_csr(
    module: nn.Module,
    compile_time_ms: float = 0.0,
    quant_bias: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, SparseCsrMatrix], Dict[str, SparseBiasVector], CompileStats]:
    """Extract CSR representation for every 2D weight and 1D bias parameter of an nn.Module."""
    csr_weights: Dict[str, SparseCsrMatrix] = {}
    csr_biases: Dict[str, SparseBiasVector] = {}
    layers: List[Dict[str, Any]] = []

    total_params = 0
    weight_nnz = 0
    bias_nnz = 0
    rom_fp32 = 0
    rom_int8 = 0
    max_abs = 0.0

    for pname, param in module.named_parameters():
        total_params += int(param.numel())
        if param.ndim == 2:
            m = tensor_to_csr(pname, param)
            csr_weights[pname] = m
            weight_nnz += m.nnz
            rom_fp32 += m.rom_fp32_bytes
            rom_int8 += m.rom_int8_w8b16_bytes
            max_abs = max(max_abs, m.max_abs)
            layers.append({
                "name": pname,
                "kind": "weight",
                "shape": [m.rows, m.cols],
                "total": m.total,
                "nnz": m.nnz,
                "density": round(m.nnz / max(1, m.total), 6),
                "rom_fp32_bytes": m.rom_fp32_bytes,
                "rom_int8_w8b16_bytes": m.rom_int8_w8b16_bytes,
            })
        elif param.ndim == 1:
            b = tensor_to_sparse_bias(pname, param)
            fp_nnz = b.nnz
            if pname == "enc_lin.bias" and quant_bias is not None:
                adjusted = tensor_to_sparse_bias(pname, torch.from_numpy(quant_bias))
                b.sparse_idx, b.sparse_fp16 = adjusted.sparse_idx, adjusted.sparse_fp16
            csr_biases[pname] = b
            bias_nnz += fp_nnz
            rom_fp32 += b.rom_fp32_bytes
            rom_int8 += b.rom_int8_w8b16_bytes
            max_abs = max(max_abs, b.max_abs)
            layers.append({
                "name": pname,
                "kind": "bias",
                "shape": [b.length],
                "total": b.total,
                "nnz": fp_nnz,
                "int8_nnz": b.nnz,
                "density": round(fp_nnz / max(1, b.total), 6),
                "rom_fp32_bytes": b.rom_fp32_bytes,
                "rom_int8_w8b16_bytes": b.rom_int8_w8b16_bytes,
            })
        else:
            raise ValueError(f"Unsupported parameter rank {param.ndim} for '{pname}'")

    total_nnz = weight_nnz + bias_nnz
    density = total_nnz / max(1, total_params)
    stats = CompileStats(
        total_params=total_params,
        nnz=total_nnz,
        int8_nnz=weight_nnz + sum(b.nnz for b in csr_biases.values()),
        weight_nnz=weight_nnz,
        bias_nnz=bias_nnz,
        density=density,
        sparsity_pct=100.0 * (1.0 - density),
        max_abs_weight=max_abs,
        rom_fp32_bytes=rom_fp32,
        rom_int8_w8b16_bytes=rom_int8,
        compile_time_ms=compile_time_ms,
        layer_breakdown=layers,
    )
    return csr_weights, csr_biases, stats


def quantize_module_int8_w8b16(
    module: nn.Module,
    csr_weights: Dict[str, SparseCsrMatrix],
    csr_biases: Dict[str, SparseBiasVector],
) -> nn.Module:
    """Return a deep copy of `module` with exact INT8 W8-B16 dequantized weights/biases."""
    import copy

    qmod = copy.deepcopy(module)
    with torch.no_grad():
        for pname, param in qmod.named_parameters():
            if pname in csr_weights:
                param.copy_(torch.from_numpy(csr_weights[pname].to_dense_int8_dequant()))
            elif pname in csr_biases:
                param.copy_(torch.from_numpy(csr_biases[pname].to_dense_fp16_dequant()))
    qmod.is_int8 = True
    qmod.eval()
    return qmod
