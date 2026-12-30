"""Export a feed-forward ReLU network as sparse C++17, check it against PyTorch and time one call."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from wsp_compile import ResidualReLUBlock

from .nets import Take

HEAD = r"""
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
struct Csr { int rows; const int* ptr; const int* col; const float* val; const float* bias; };
static inline void mul(const Csr& m, const float* x, float* y, bool relu) {
  for (int r = 0; r < m.rows; ++r) {
    float s = m.bias[r];
    for (int k = m.ptr[r]; k < m.ptr[r + 1]; ++k) s += m.val[k] * x[m.col[k]];
    y[r] = relu && s < 0.0f ? 0.0f : s;
  }
}
"""


def _csr(name, layer):
    w = layer.weight.detach().double().numpy()
    b = np.zeros(len(w)) if layer.bias is None else layer.bias.detach().double().numpy()
    ptr, col, val = [0], [], []
    for row in w:
        nz = np.flatnonzero(row)
        col += nz.tolist()
        val += row[nz].tolist()
        ptr.append(len(col))
    f = lambda v: ",".join(f"{float(q):.9e}f" for q in v) or "0.0f"
    g = lambda v: ",".join(map(str, v)) or "0"
    return (f"static const int {name}_p[]={{{g(ptr)}}},{name}_c[]={{{g(col)}}};static const float {name}_v[]={{{f(val)}}},{name}_b[]={{{f(b)}}};\n"
            f"static const Csr {name}{{{len(w)},{name}_p,{name}_c,{name}_v,{name}_b}};\n")


def emit(net: nn.Sequential, n_in: int) -> tuple:
    """C++ source of `infer(const float* x, float* y)` and the output size."""
    tables, body, layers, size = "", f"  float a[512], h[512]; std::copy(x, x + {n_in}, a);\n", list(net), n_in
    for i, m in enumerate(layers):
        if isinstance(m, nn.Linear):
            relu = i + 1 < len(layers) and isinstance(layers[i + 1], nn.ReLU)
            tables += _csr(f"L{i}", m)
            size = m.out_features
            body += f"  mul(L{i}, a, h, {str(relu).lower()}); std::copy(h, h + {size}, a);\n"
        elif isinstance(m, ResidualReLUBlock):
            tables += _csr(f"L{i}a", m.w1) + _csr(f"L{i}b", m.w2)
            body += f"  {{ float d[512]; mul(L{i}a, a, h, true); mul(L{i}b, h, d, false); for (int j = 0; j < {size}; ++j) a[j] += d[j]; }}\n"
        elif isinstance(m, Take):
            size = m.n
        elif not isinstance(m, nn.ReLU):
            raise TypeError(type(m).__name__)
    return tables + "static void infer(const float* x, float* y) {\n" + body + f"  std::copy(a, a + {size}, y);\n}}\n", size


def benchmark(net, x: np.ndarray, repeats: int = 20000) -> dict:
    """Median and p99 time per call (us, this machine) and the largest difference to float32 PyTorch."""
    import copy
    x = np.asarray(x, dtype=np.float32)
    source, n_out = emit(net, x.shape[1])
    main = f"""
int main() {{
  const int n = {len(x)}, d = {x.shape[1]}, o = {n_out}; std::vector<float> x(n * d), y(o); std::vector<double> us;
  if (std::fread(x.data(), 4, x.size(), stdin) != x.size()) return 1;
  for (int i = 0; i < n; ++i) {{ infer(&x[i * d], y.data()); for (float v : y) std::printf("%.9g ", v); }}
  volatile float sink = 0; const int inner = 20;
  for (int r = 0; r < {repeats}; ++r) {{
    auto t0 = std::chrono::steady_clock::now();
    for (int q = 0; q < inner; ++q) {{ infer(&x[((r * inner + q) % n) * d], y.data()); sink = sink + y[0]; }}
    us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / inner);
  }}
  std::sort(us.begin(), us.end()); std::printf("\\n%.6f %.6f\\n", us[us.size() / 2], us[us.size() * 99 / 100]);
}}"""
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "net.cpp"
        src.write_text(HEAD + source + main)
        subprocess.run(["g++", "-std=c++17", "-O3", "-march=native", "-o", str(src.with_suffix("")), str(src)], check=True)
        out = subprocess.run([str(src.with_suffix(""))], input=x.tobytes(), capture_output=True, check=True).stdout.decode().split("\n")
    with torch.inference_mode():
        ref = copy.deepcopy(net).float()(torch.as_tensor(x)).numpy()
    diff = np.abs(np.array(out[0].split(), dtype=float).reshape(ref.shape) - ref)
    med, p99 = map(float, out[1].split())
    return {"median_us": med, "p99_us": p99, "max_abs_difference_to_pytorch": float(diff.max())}
