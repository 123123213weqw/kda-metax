# SPDX-License-Identifier: Apache-2.0
"""Tamper-evident, per-output numerical & perturbed-replay verifier (anti-reward-hacking judge).

Absorbs core verification principles from NVlabs/kda (`docs/designing-judges.md` and
`docs/kernel-acceptance.md`) adapted for MetaX C550 (MACA):
  1. Per-output independent verification (never pool errors across output & state).
  2. Dual `allclose + max_rel_l2` bounds with optional `scale_atol_by_rms` (catches both
     all-zero cheats on small tensors and single-element spikes hidden inside small L2).
  3. Top-K index uniqueness + tie-aware recall checks (catches duplicate-column cheats).
  4. Input immutability checksums (catches kernels silently corrupting read-only inputs).
  5. Perturbed-input replay for both eager and CUDAGraph modes (catches output caching,
     pointer-reuse shortcuts, and hardcoded constants).
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence


@dataclass(frozen=True)
class EvalMetrics:
    passed: bool
    all_finite: bool
    max_abs_err: float
    mean_abs_err: float
    rel_l2_err: float
    cosine_sim: float
    match_rate: float = 1.0
    reason: str = "OK"


@dataclass(frozen=True)
class OutputCheckSpec:
    """Per-output tolerance policy (independent per tensor)."""

    atol: float = 2e-2
    rtol: float = 2e-2
    max_rel_l2: float = 3e-2
    min_cosine: float = 0.999
    min_match_rate: float = 1.0
    comparison: str = "or"  # "or" (max(atol, rtol*|r|)) | "additive" (atol + rtol*|r|)
    scale_atol_by_rms: bool = False


@dataclass(frozen=True)
class PerOutputReport:
    passed: bool
    results: dict[str, EvalMetrics] = field(default_factory=dict)
    reason: str = "OK"


def _to_flat_floats(arr: Any) -> tuple[list[float], tuple[int, ...]]:
    try:
        import torch  # type: ignore

        if isinstance(arr, torch.Tensor):
            t = arr.detach().float().cpu()
            return t.reshape(-1).tolist(), tuple(int(s) for s in arr.shape)
    except ImportError:
        pass
    vals = [float(x) for x in arr]
    return vals, (len(vals),)


def verify_arrays(
    got: Sequence[float] | Any,
    ref: Sequence[float] | Any,
    *,
    max_abs_tol: float = 2e-2,
    rtol: float = 0.0,
    rel_l2_tol: float = 2e-2,
    min_cosine: float = 0.999,
    min_match_rate: float = 1.0,
    comparison: str = "or",
    scale_atol_by_rms: bool = False,
) -> EvalMetrics:
    """Compare candidate output against locked FP32/FP64 reference with dual element+L2 bounds."""
    g_list, g_shape = _to_flat_floats(got)
    r_list, r_shape = _to_flat_floats(ref)
    if g_shape != r_shape:
        return EvalMetrics(
            False, False, float("inf"), float("inf"), float("inf"), 0.0, 0.0,
            reason=f"Shape mismatch: got={g_shape} vs ref={r_shape}",
        )
    if not all(math.isfinite(x) for x in g_list) or not all(math.isfinite(x) for x in r_list):
        return EvalMetrics(
            False, False, float("inf"), float("inf"), float("inf"), 0.0, 0.0,
            reason="Non-finite (NaN/Inf) values detected (NaN poison trap or overflow).",
        )
    n = len(g_list)
    if n == 0:
        return EvalMetrics(True, True, 0.0, 0.0, 0.0, 1.0, 1.0, reason="OK")

    r_sq = sum(b * b for b in r_list)
    g_sq = sum(a * a for a in g_list)
    rms = math.sqrt(r_sq / n)
    eff_atol = (max_abs_tol * rms) if scale_atol_by_rms else max_abs_tol

    max_abs = 0.0
    sum_abs = 0.0
    d_sq = 0.0
    matched = 0
    for a, b in zip(g_list, r_list):
        d = abs(a - b)
        if d > max_abs:
            max_abs = d
        sum_abs += d
        d_sq += d * d
        if comparison == "additive":
            bound = eff_atol + rtol * abs(b)
        else:
            bound = max(eff_atol, rtol * abs(b))
        if d <= bound:
            matched += 1

    mean_abs = sum_abs / n
    match_rate = matched / n
    rel_l2 = math.sqrt(d_sq / r_sq) if r_sq > 1e-24 else math.sqrt(d_sq)
    if r_sq <= 1e-24 and g_sq <= 1e-24:
        cos = 1.0
    elif r_sq <= 1e-24 or g_sq <= 1e-24:
        cos = 0.0
    else:
        cos = sum(a * b for a, b in zip(g_list, r_list)) / math.sqrt(g_sq * r_sq)

    failures: list[str] = []
    if match_rate < min_match_rate:
        failures.append(
            f"match_rate={match_rate:.5f} < {min_match_rate:.5f} "
            f"(max_abs_err={max_abs:.4g}, eff_atol={eff_atol:.4g}, rtol={rtol:.4g})"
        )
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
        match_rate=match_rate,
        reason="OK" if not failures else "; ".join(failures),
    )


def verify_per_output(
    got: Mapping[str, Any],
    ref: Mapping[str, Any],
    specs: Mapping[str, OutputCheckSpec],
) -> PerOutputReport:
    """Verify every named output independently so large tensors cannot mask small-tensor errors."""
    results: dict[str, EvalMetrics] = {}
    failures: list[str] = []
    for name, spec in specs.items():
        if name not in got:
            m = EvalMetrics(
                False, False, float("inf"), float("inf"), float("inf"), 0.0, 0.0,
                reason=f"Missing candidate output '{name}'",
            )
            results[name] = m
            failures.append(f"{name}: missing")
            continue
        if name not in ref:
            raise KeyError(f"Reference output missing required key '{name}'")
        m = verify_arrays(
            got[name],
            ref[name],
            max_abs_tol=spec.atol,
            rtol=spec.rtol,
            rel_l2_tol=spec.max_rel_l2,
            min_cosine=spec.min_cosine,
            min_match_rate=spec.min_match_rate,
            comparison=spec.comparison,
            scale_atol_by_rms=spec.scale_atol_by_rms,
        )
        results[name] = m
        if not m.passed:
            failures.append(f"{name}: {m.reason}")
    return PerOutputReport(
        passed=len(failures) == 0,
        results=results,
        reason="OK" if not failures else " | ".join(failures),
    )


def verify_topk_indices(
    got_indices: Sequence[int],
    scores: Sequence[float],
    k: int,
    *,
    require_unique: bool = True,
    ordered: bool = False,
    tie_rtol: float = 1e-5,
) -> tuple[bool, str]:
    """Verify Top-K index selection against duplicate-column and tie-breaking cheats."""
    idx_list = [int(i) for i in got_indices]
    n = len(scores)
    if len(idx_list) != k:
        return False, f"Expected k={k} indices, got {len(idx_list)}"
    if any(i < 0 or i >= n for i in idx_list):
        return False, "Out-of-bounds index detected"
    if require_unique and len(set(idx_list)) != k:
        return False, f"Duplicate indices detected ({len(set(idx_list))}/{k} unique)"

    sorted_scores = sorted((float(s) for s in scores), reverse=True)
    kth_score = sorted_scores[k - 1]
    tol = abs(kth_score) * tie_rtol + 1e-7
    got_scores = [float(scores[i]) for i in idx_list]
    if min(got_scores) + tol < kth_score:
        return False, f"Selected score {min(got_scores):.6g} below k-th threshold {kth_score:.6g}"
    if ordered:
        for a, b in zip(got_scores, got_scores[1:]):
            if a + tol < b:
                return False, f"Indices not sorted descending ({a:.6g} < {b:.6g})"
    return True, "OK"


def array_checksum(arr: Any) -> str:
    """Compute SHA-256 digest of a tensor/array to verify read-only inputs are never mutated."""
    h = hashlib.sha256()
    try:
        import torch  # type: ignore

        if isinstance(arr, torch.Tensor):
            t = arr.detach().contiguous().cpu()
            h.update(str(t.dtype).encode())
            h.update(str(tuple(t.shape)).encode())
            h.update(bytes(t.view(torch.uint8).numpy().tobytes()))
            return h.hexdigest()
    except ImportError:
        pass
    vals, shape = _to_flat_floats(arr)
    h.update(str(shape).encode())
    h.update(struct.pack(f"<{len(vals)}d", *vals))
    return h.hexdigest()


def snapshot_input_checksums(inputs: Mapping[str, Any]) -> dict[str, str]:
    return {k: array_checksum(v) for k, v in inputs.items()}


def verify_inputs_unmodified(
    before: Mapping[str, str], inputs: Mapping[str, Any]
) -> tuple[bool, str]:
    for name, expected_hex in before.items():
        if array_checksum(inputs[name]) != expected_hex:
            return False, f"Read-only input '{name}' was mutated by candidate kernel!"
    return True, "OK"


def verify_perturbed_replay(
    run_fn: Callable[[], None],
    mutate_inputs_fn: Callable[[], None],
    poison_outputs_fn: Callable[[], None],
    get_outputs_fn: Callable[[], Mapping[str, Any]],
    recompute_ref_fn: Callable[[], Mapping[str, Any]],
    specs: Mapping[str, OutputCheckSpec],
    *,
    use_cudagraph: bool = False,
) -> PerOutputReport:
    """Anti-caching & CUDAGraph perturbed-input replay check.

    1. Runs/captures `run_fn` on original inputs and verifies against reference.
    2. Mutates input buffers IN-PLACE (`mutate_inputs_fn`) and NaN-poisons outputs.
    3. Replays the exact same graph/callable and verifies outputs match the NEW reference.
    Catches constant-output cheats, pointer-address caching, and broken graph captures.
    """
    if use_cudagraph:
        import torch  # type: ignore

        run_fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_fn()

        def _invoke() -> None:
            graph.replay()
            torch.cuda.synchronize()
    else:
        def _invoke() -> None:
            run_fn()

    # Pass 1: original inputs
    poison_outputs_fn()
    _invoke()
    rep1 = verify_per_output(get_outputs_fn(), recompute_ref_fn(), specs)
    if not rep1.passed:
        return PerOutputReport(False, rep1.results, f"original pass failed: {rep1.reason}")

    # Pass 2: mutated inputs in-place on the SAME buffers & SAME graph/callable
    mutate_inputs_fn()
    poison_outputs_fn()
    _invoke()
    rep2 = verify_per_output(get_outputs_fn(), recompute_ref_fn(), specs)
    if not rep2.passed:
        return PerOutputReport(False, rep2.results, f"perturbed replay failed: {rep2.reason}")
    return rep2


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
