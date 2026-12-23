# SPDX-License-Identifier: Apache-2.0
"""MetaX C550 Roofline bottleneck analyzer."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class C550Specs:
    """Reference MetaX C550 hardware parameters for Roofline guidance."""

    num_cus: int = 104
    wave_size: int = 64
    lds_bytes_per_cu: int = 65536
    hbm_peak_gbs: float = 1600.0
    hbm_practical_gbs: float = 1360.0  # Empirically achieved vectorized uint4 ceiling
    bf16_mma_tflops: float = 280.0
    int8_mma_tops: float = 560.0
    fp32_tflops: float = 45.0


@dataclass(frozen=True)
class RooflineReport:
    time_us: float
    total_bytes: int
    total_flops: int
    dtype: str
    achieved_gbs: float
    achieved_tflops: float
    arithmetic_intensity: float
    ridge_point: float
    bw_util_pct: float
    compute_util_pct: float
    regime: str  # "MEMORY_BOUND" | "COMPUTE_BOUND" | "LATENCY_OR_OCCUPANCY_BOUND"
    advice: str


def analyze_roofline(
    total_bytes: int,
    total_flops: int,
    time_us: float,
    *,
    dtype: str = "bf16",
    specs: C550Specs = C550Specs(),
) -> RooflineReport:
    """Classify a measured kernel run on MetaX C550's Roofline."""
    if time_us <= 0:
        raise ValueError(f"time_us must be > 0, got {time_us}")
    time_s = time_us * 1e-6

    achieved_gbs = (total_bytes / time_s) / 1e9
    achieved_tflops = (total_flops / time_s) / 1e12
    ai = (total_flops / total_bytes) if total_bytes > 0 else float("inf")

    dtype_l = dtype.lower()
    if dtype_l in ("int8", "i8"):
        peak_tflops = specs.int8_mma_tops
    elif dtype_l in ("fp32", "f32"):
        peak_tflops = specs.fp32_tflops
    else:
        peak_tflops = specs.bf16_mma_tflops

    ridge = (peak_tflops * 1e3) / specs.hbm_practical_gbs  # FLOP / byte
    bw_pct = 100.0 * achieved_gbs / specs.hbm_practical_gbs
    comp_pct = 100.0 * achieved_tflops / peak_tflops

    if time_us < 25.0 and bw_pct < 30.0 and comp_pct < 30.0:
        regime = "LATENCY_OR_OCCUPANCY_BOUND"
        advice = (
            "Kernel is launch-latency or CU-underutilization bound. Fuse adjacent ops "
            "(e.g., 3-in-1 megakernel), capture in CUDAGraph, or add Split-K to fill 104 CUs."
        )
    elif ai < ridge:
        regime = "MEMORY_BOUND"
        if bw_pct >= 75.0:
            advice = (
                f"Near C550 practical HBM ceiling ({bw_pct:.1f}% of {specs.hbm_practical_gbs:.0f} GB/s). "
                "Further wins require fewer HBM bytes (lower-bit KV/state, sliding-window trim, or QPack reuse)."
            )
        else:
            advice = (
                f"Memory-bound at only {bw_pct:.1f}% BW utilization. Use 16B `uint4` coalesced loads/stores, "
                "256-thread CTAs, NT-stores for streaming state writes, and ensure >= 208 CTAs (2 waves on 104 CUs)."
            )
    else:
        regime = "COMPUTE_BOUND"
        if comp_pct >= 65.0:
            advice = (
                f"Strong MMA utilization ({comp_pct:.1f}% of {peak_tflops:.0f} TFLOPS). "
                "Focus on software prefetching, LDS bank-conflict removal, and fast byte_perm unpack."
            )
        else:
            advice = (
                f"Compute-bound at {comp_pct:.1f}% utilization. Verify Wave64 16x16x16 MMA row fill "
                "(consider M=16 QPack for GQA), check `kda-metax diag` for VGPR spills, and keep LDS <= 20 KB."
            )

    return RooflineReport(
        time_us=time_us,
        total_bytes=total_bytes,
        total_flops=total_flops,
        dtype=dtype_l,
        achieved_gbs=achieved_gbs,
        achieved_tflops=achieved_tflops,
        arithmetic_intensity=ai,
        ridge_point=ridge,
        bw_util_pct=bw_pct,
        compute_util_pct=comp_pct,
        regime=regime,
        advice=advice,
    )
