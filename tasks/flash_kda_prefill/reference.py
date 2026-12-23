# SPDX-License-Identifier: Apache-2.0
"""LOCKED FP32 reference for `flash_kda_prefill`. Do NOT modify during optimization."""

from __future__ import annotations

import math
from typing import Any


def kda_prefill_ref_torch(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    *,
    scale: float | None = None,
    initial_state: Any | None = None,
) -> tuple[Any, Any]:
    """Exact FP32 sequential KDA reference for shapes [B, T, H, D] and beta [B, T, H].

    State layout: [B, H, D_v, D_k] (matches MetaX C550 fused KDA state convention).
    Returns: (out_bf16 [B, T, H, D], final_state_f32 [B, H, D, D]).
    """
    import torch  # type: ignore

    B, T, H, D = q.shape
    sc = (D ** -0.5) if scale is None else float(scale)
    qf = q.float() * sc
    kf = k.float()
    vf = v.float()
    dg = torch.exp(g.float())  # [B, T, H, D]
    bf = beta.float()          # [B, T, H]

    if initial_state is not None:
        h = initial_state.float().clone()
    else:
        h = torch.zeros((B, H, D, D), dtype=torch.float32, device=q.device)

    out = torch.empty((B, T, H, D), dtype=torch.float32, device=q.device)
    for t in range(T):
        # Decay columns along K dim
        h = h * dg[:, t, :, None, :]                                   # [B, H, Dv, Dk]
        hk = torch.einsum("bhvk,bhk->bhv", h, kf[:, t])                # [B, H, Dv]
        dv = (vf[:, t] - hk) * bf[:, t, :, None]                       # [B, H, Dv]
        h = h + torch.einsum("bhv,bhk->bhvk", dv, kf[:, t])            # [B, H, Dv, Dk]
        out[:, t] = torch.einsum("bhvk,bhk->bhv", h, qf[:, t])         # [B, H, Dv]

    return out.to(q.dtype), h


def kda_prefill_ref_py(
    q: list[list[float]],
    k: list[list[float]],
    v: list[list[float]],
    g: list[list[float]],
    beta: list[float],
    *,
    scale: float | None = None,
    initial_state: list[list[float]] | None = None,
) -> tuple[list[list[float]], list[list[float]]]:
    """Zero-dependency pure-Python FP32 reference for a single (B=1, H=1) sequence [T][D]."""
    T = len(q)
    D = len(q[0]) if T > 0 else 0
    sc = (D ** -0.5) if scale is None else float(scale)
    if initial_state is not None:
        h = [row[:] for row in initial_state]
    else:
        h = [[0.0] * D for _ in range(D)]

    out: list[list[float]] = []
    for t in range(T):
        dg = [math.exp(x) for x in g[t]]
        kt = k[t]
        vt = v[t]
        qt = [x * sc for x in q[t]]
        bt = beta[t]
        ot = [0.0] * D
        for r in range(D):
            row = h[r]
            hk = 0.0
            for c in range(D):
                val = row[c] * dg[c]
                row[c] = val
                hk += val * kt[c]
            dv = (vt[r] - hk) * bt
            hq = 0.0
            for c in range(D):
                val = row[c] + dv * kt[c]
                row[c] = val
                hq += val * qt[c]
            ot[r] = hq
        out.append(ot)
    return out, h
