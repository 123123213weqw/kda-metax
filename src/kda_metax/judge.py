# SPDX-License-Identifier: Apache-2.0
"""Tamper-evident numerical & CUDAGraph verifier (anti-reward-hacking judge)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence


@dataclass(frozen=True)
class EvalMetrics:
    passed: bool
    all_finite: bool
    max_abs_err: float
    mean_abs_err: float
    rel_l2_err: float
    cosine_sim: float
    reason: str = "OK"


def verify_arrays(
    got: Sequence[float] | Any,
    ref: Sequence[float] | Any,
    *,
    max_abs_tol: float = 2e-2,
    rel_l2_tol: float = 2e-2,
    min_cosine: float = 0.999,
) -> EvalMetrics:
    """Compare candidate output against locked FP32 reference (works with torch or plain lists)."""
    try:
        import torch  # type: ignore

        if isinstance(got, torch.Tensor) and isinstance(ref, torch.Tensor):
            g = got.detach().float().reshape(-1)
            r = ref.detach().float().reshape(-1)
            if g.shape != r.shape:
                return EvalMetrics(
                    False, False, float("inf"), float("inf"), float("inf"), 0.0,
                    reason=f"Shape mismatch: got={tuple(got.shape)} vs ref={tuple(ref.shape)}",
                )
            all_finite = bool(torch.isfinite(g).all().item() and torch.isfinite(r).all().item())
            if not all_finite:
                return EvalMetrics(
                    False, False, float("inf"), float("inf"), float("inf"), 0.0,
                    reason="Non-finite (NaN/Inf) values detected (NaN poison trap triggered or overflow).",
                )
            diff = (g - r).abs()
            max_abs = float(diff.max().item()) if g.numel() > 0 else 0.0
            mean_abs = float(diff.mean().item()) if g.numel() > 0 else 0.0
            r_norm = float(torch.linalg.vector_norm(r).item())
            d_norm = float(torch.linalg.vector_norm(g - r).item())
            rel_l2 = (d_norm / r_norm) if r_norm > 1e-12 else d_norm
            g_norm = float(torch.linalg.vector_norm(g).item())
            if r_norm <= 1e-12 and g_norm <= 1e-12:
                cos = 1.0
            elif r_norm <= 1e-12 or g_norm <= 1e-12:
                cos = 0.0
            else:
                cos = float(torch.dot(g, r).item() / (g_norm * r_norm))
            return _finalize_metrics(max_abs, mean_abs, rel_l2, cos, max_abs_tol, rel_l2_tol, min_cosine)
    except ImportError:
        pass

    g_list = [float(x) for x in got]
    r_list = [float(x) for x in ref]
    if len(g_list) != len(r_list):
        return EvalMetrics(
            False, False, float("inf"), float("inf"), float("inf"), 0.0,
            reason=f"Length mismatch: got={len(g_list)} vs ref={len(r_list)}",
        )
    if not all(math.isfinite(x) for x in g_list) or not all(math.isfinite(x) for x in r_list):
        return EvalMetrics(
            False, False, float("inf"), float("inf"), float("inf"), 0.0,
            reason="Non-finite (NaN/Inf) values detected.",
        )
    if not g_list:
        return EvalMetrics(True, True, 0.0, 0.0, 0.0, 1.0, reason="OK")

    diffs = [abs(a - b) for a, b in zip(g_list, r_list)]
    max_abs = max(diffs)
    mean_abs = sum(diffs) / len(diffs)
    d_sq = sum((a - b) ** 2 for a, b in zip(g_list, r_list))
    r_sq = sum(b * b for b in r_list)
    g_sq = sum(a * a for a in g_list)
    rel_l2 = math.sqrt(d_sq / r_sq) if r_sq > 1e-24 else math.sqrt(d_sq)
    if r_sq <= 1e-24 and g_sq <= 1e-24:
        cos = 1.0
    elif r_sq <= 1e-24 or g_sq <= 1e-24:
        cos = 0.0
    else:
        cos = sum(a * b for a, b in zip(g_list, r_list)) / math.sqrt(g_sq * r_sq)
    return _finalize_metrics(max_abs, mean_abs, rel_l2, cos, max_abs_tol, rel_l2_tol, min_cosine)


def _finalize_metrics(
    max_abs: float,
    mean_abs: float,
    rel_l2: float,
    cos: float,
    max_abs_tol: float,
    rel_l2_tol: float,
    min_cosine: float,
) -> EvalMetrics:
    failures: list[str] = []
    if max_abs > max_abs_tol:
        failures.append(f"max_abs_err={max_abs:.4g} > {max_abs_tol:.4g}")
    if rel_l2 > rel_l2_tol:
        failures.append(f"rel_l2_err={rel_l2:.4g} > {rel_l2_tol:.4g}")
    if cos < min_cosine:
        failures.append(f"cosine_sim={cos:.6f} < {min_cosine:.6f}")
    return EvalMetrics(
        passed=len(failures) == 0,
        all_finite=True,
        max_abs_err=max_abs,
        mean_abs_err=mean_abs,
        rel_l2_err=rel_l2,
        cosine_sim=cos,
        reason="OK" if not failures else "; ".join(failures),
    )


def verify_cudagraph_replay(
    run_fn: Callable[[], None],
    output_tensor: Any,
    expected_tensor: Any,
) -> bool:
    """Capture `run_fn` into a CUDAGraph, NaN-poison output, replay, and check bit-exact match."""
    import torch  # type: ignore

    run_fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_fn()
    output_tensor.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    return bool(torch.equal(output_tensor, expected_tensor))
