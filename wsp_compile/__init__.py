"""OptiWeight: Analytical Weight-Space Compilation for Optimal Lightweight Neural Control.

Compiles declarative mathematical optimal-control specifications directly into
minimal-NNZ, exact-equivalent standard neural networks (PyTorch `nn.Module` +
sparse CSR + zero-dependency FP32 / INT8 W8-B16 C++17 headers) with ZERO
gradient descent, followed by automatic checks: output bounds over an input box,
and sampled tests of the coupled constraints.
"""
from .certify import (
    CertificationReport,
    certify_controller,
    ibp_admm_encode_and_box,
    ibp_convex_combo,
    ibp_gru_cell,
    ibp_linear,
    ibp_mul,
)
from .compilers import (
    CompiledController,
    HybridGateNet,
    LoopedADMMBlock,
    LoopedADMMNet,
    NullSpacePatchedGRU,
    NullSpacePatchedMLP,
    ResidualReLUBlock,
    compile_cbf,
    compile_hybrid,
    compile_nullspace,
    compile_qp,
    compile_spec,
)
from .export_cpp import (
    CppParityReport,
    export_cpp_header,
    verify_cpp_parity,
)
from .sparse import (
    CompileStats,
    SparseBiasVector,
    SparseCsrMatrix,
    extract_module_csr,
    quantize_module_int8_w8b16,
)
from .spec import (
    EllipticQPSpec,
    HybridGateSpec,
    HybridMode,
    HysteresisSwitch,
    MultiCBFSpec,
    NullSpacePatchRule,
    NullSpacePatchSpec,
    default_elliptic_qp_spec,
    default_hybrid_gate_spec,
    default_multi_cbf_spec,
    default_nullspace_patch_spec,
    load_spec,
    save_spec,
    spec_from_dict,
    spec_to_dict,
)

__all__ = [
    # Specs
    "EllipticQPSpec",
    "MultiCBFSpec",
    "HybridMode",
    "HysteresisSwitch",
    "HybridGateSpec",
    "NullSpacePatchRule",
    "NullSpacePatchSpec",
    "spec_to_dict",
    "spec_from_dict",
    "load_spec",
    "save_spec",
    "default_elliptic_qp_spec",
    "default_multi_cbf_spec",
    "default_hybrid_gate_spec",
    "default_nullspace_patch_spec",
    # Sparse & Quantization
    "SparseCsrMatrix",
    "SparseBiasVector",
    "CompileStats",
    "extract_module_csr",
    "quantize_module_int8_w8b16",
    # Compilers & Modules
    "CompiledController",
    "ResidualReLUBlock",
    "LoopedADMMBlock",
    "LoopedADMMNet",
    "HybridGateNet",
    "NullSpacePatchedGRU",
    "NullSpacePatchedMLP",
    "compile_qp",
    "compile_cbf",
    "compile_hybrid",
    "compile_nullspace",
    "compile_spec",
    # C++17 Export
    "CppParityReport",
    "export_cpp_header",
    "verify_cpp_parity",
    # Certification
    "CertificationReport",
    "certify_controller",
    "ibp_linear",
    "ibp_mul",
    "ibp_convex_combo",
    "ibp_gru_cell",
    "ibp_admm_encode_and_box",
]
