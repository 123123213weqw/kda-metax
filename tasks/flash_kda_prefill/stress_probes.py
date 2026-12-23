# SPDX-License-Identifier: Apache-2.0
"""LOCKED untimed synthetic stress probes for `flash_kda_prefill`.

Inspired by NVlabs/kda (`docs/kernel-acceptance.md`):
  - Correlated repeated-key probe: amplifies cancellation inside 16x16 triangular solve
    to expose unstable inversions or bad WY factor accumulation.
  - Zero-decay probe (`g == 0.0`): catches missing decay=1 edge cases & state drift.
  - Extreme-decay probe (`g == -5.0`): catches exp(cumsum(g)) BF16 underflow/overflow.
  - All-zero value/query probe: catches NaN division-by-zero in L2 norm or scaling.
"""

from __future__ import annotations

from typing import Any


def build_stress_probes(
    device: Any,
    head_dim: int = 128,
    state_dtype: Any = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Return list of (probe_name, tensor_dict) untimed stress cases."""
    import torch  # type: ignore

    st_dt = state_dtype if state_dtype is not None else torch.bfloat16
    probes: list[tuple[str, dict[str, Any]]] = []

    # 1. Correlated repeated-key probe (amplifies 16x16 matrix inversion cancellation)
    torch.manual_seed(7001)
    B, T, H, D = 1, 65, 4, head_dim
    base_k = torch.nn.functional.normalize(
        torch.randn((B, 1, H, D), dtype=torch.float32, device=device), dim=-1
    )
    noise = torch.randn((B, T, H, D), dtype=torch.float32, device=device) * 0.05
    k_corr = torch.nn.functional.normalize(base_k + noise, dim=-1).to(torch.bfloat16)
    probes.append(
        (
            "correlated_repeated_keys",
            {
                "q": (torch.randn((B, T, H, D), dtype=torch.bfloat16, device=device) * 0.3),
                "k": k_corr,
                "v": (torch.randn((B, T, H, D), dtype=torch.bfloat16, device=device) * 0.3),
                "g": (-torch.rand((B, T, H, D), dtype=torch.bfloat16, device=device) * 0.2),
                "beta": torch.full((B, T, H), 0.9, dtype=torch.bfloat16, device=device),
                "h0": (torch.randn((B, H, D, D), dtype=st_dt, device=device) * 0.1),
            },
        )
    )

    # 2. Zero-decay probe (g == 0.0 across 49 steps)
    torch.manual_seed(7002)
    T2 = 49
    probes.append(
        (
            "zero_decay_g0",
            {
                "q": (torch.randn((B, T2, H, D), dtype=torch.bfloat16, device=device) * 0.2),
                "k": torch.nn.functional.normalize(
                    torch.randn((B, T2, H, D), dtype=torch.float32, device=device), dim=-1
                ).to(torch.bfloat16),
                "v": (torch.randn((B, T2, H, D), dtype=torch.bfloat16, device=device) * 0.2),
                "g": torch.zeros((B, T2, H, D), dtype=torch.bfloat16, device=device),
                "beta": torch.full((B, T2, H), 0.5, dtype=torch.bfloat16, device=device),
                "h0": (torch.randn((B, H, D, D), dtype=st_dt, device=device) * 0.1),
            },
        )
    )

    # 3. Extreme-decay boundary probe (g == -5.0 lower bound)
    torch.manual_seed(7003)
    T3 = 33
    probes.append(
        (
            "extreme_decay_neg5",
            {
                "q": (torch.randn((B, T3, H, D), dtype=torch.bfloat16, device=device) * 0.2),
                "k": torch.nn.functional.normalize(
                    torch.randn((B, T3, H, D), dtype=torch.float32, device=device), dim=-1
                ).to(torch.bfloat16),
                "v": (torch.randn((B, T3, H, D), dtype=torch.bfloat16, device=device) * 0.2),
                "g": torch.full((B, T3, H, D), -5.0, dtype=torch.bfloat16, device=device),
                "beta": torch.full((B, T3, H), 0.7, dtype=torch.bfloat16, device=device),
                "h0": (torch.randn((B, H, D, D), dtype=st_dt, device=device) * 0.1),
            },
        )
    )

    # 4. All-zero probe (must produce finite zeros, never NaN)
    T4 = 17
    probes.append(
        (
            "all_zeros_safe",
            {
                "q": torch.zeros((B, T4, H, D), dtype=torch.bfloat16, device=device),
                "k": torch.zeros((B, T4, H, D), dtype=torch.bfloat16, device=device),
                "v": torch.zeros((B, T4, H, D), dtype=torch.bfloat16, device=device),
                "g": torch.zeros((B, T4, H, D), dtype=torch.bfloat16, device=device),
                "beta": torch.zeros((B, T4, H), dtype=torch.bfloat16, device=device),
                "h0": torch.zeros((B, H, D, D), dtype=st_dt, device=device),
            },
        )
    )

    return probes
