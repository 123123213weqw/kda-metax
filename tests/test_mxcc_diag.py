# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for `kda_metax.mxcc_diag` and `kda_metax.roofline`."""

from __future__ import annotations

from kda_metax.mxcc_diag import parse_resource_log
from kda_metax.roofline import analyze_roofline


def test_parse_mxcc_llvm_and_ptxas_resource_logs():
    sample = """
    Compiling entry function 'mx_gqa_k8v4_paged_qpack_kernel'
        Used 72 registers, 9728 bytes smem, 0 bytes spill stores, 0 bytes spill loads
    Function properties for bad_d256_kernel
        vgprs: 168
        sgprs: 64
        lds_bytes: 86016
        scratch_bytes: 256
    """
    reports = parse_resource_log(sample)
    assert len(reports) == 2

    good = reports[0]
    assert good.kernel_name == "mx_gqa_k8v4_paged_qpack_kernel"
    assert good.vgprs == 72
    assert good.lds_bytes == 9728
    assert good.max_ctas_by_lds == 6
    assert good.ok
    assert good.warnings == []

    bad = reports[1]
    assert bad.kernel_name == "bad_d256_kernel"
    assert not bad.ok
    assert any("LDS_OVERFLOW" in e for e in bad.errors)
    assert any("REGISTER_SPILL" in w for w in bad.warnings)
    assert any("HIGH_VGPR_PRESSURE" in w for w in bad.warnings)


def test_roofline_classifies_memory_compute_and_latency():
    # 1.3 TB/s dequant_kv run -> MEMORY_BOUND near ceiling
    r_mem = analyze_roofline(
        total_bytes=128 * 1024 * 1024,
        total_flops=32 * 1024 * 1024,
        time_us=100.0,
        dtype="bf16",
    )
    assert r_mem.regime == "MEMORY_BOUND"
    assert r_mem.achieved_gbs > 1200.0

    # High arithmetic intensity GEMM -> COMPUTE_BOUND
    r_cmp = analyze_roofline(
        total_bytes=4 * 1024 * 1024,
        total_flops=4 * 1024 * 1024 * 512,
        time_us=20.0,
        dtype="bf16",
    )
    assert r_cmp.regime == "COMPUTE_BOUND"

    # Tiny launch-bound kernel -> LATENCY_OR_OCCUPANCY_BOUND
    r_lat = analyze_roofline(
        total_bytes=64 * 1024,
        total_flops=64 * 1024,
        time_us=12.0,
        dtype="bf16",
    )
    assert r_lat.regime == "LATENCY_OR_OCCUPANCY_BOUND"
