# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests verifying `flash_kda_prefill` locked reference & anti-hack judge."""

from __future__ import annotations

import math

from kda_metax.judge import verify_arrays
from tasks.flash_kda_prefill.reference import kda_prefill_ref_py


def test_flash_kda_reference_exact_single_step_and_zero_decay():
    # Single step from zero state: H1 = beta * v * k^T, o1 = scale * H1 @ q = scale * beta * (k.q) * v
    q = [[1.0, 0.5, -0.5, 0.25]]
    k = [[0.5, 0.5, 0.5, 0.5]]
    v = [[2.0, -1.0, 0.5, 4.0]]
    g = [[0.0, 0.0, 0.0, 0.0]]
    beta = [0.5]
    scale = 0.5

    out, h = kda_prefill_ref_py(q, k, v, g, beta, scale=scale)
    kq = sum(a * b for a, b in zip(k[0], q[0]))
    expected = [scale * beta[0] * kq * vr for vr in v[0]]

    m = verify_arrays(out[0], expected, max_abs_tol=1e-6, rel_l2_tol=1e-6, min_cosine=0.999999)
    assert m.passed
    assert len(h) == 4 and len(h[0]) == 4


def test_judge_catches_nan_poison():
    m = verify_arrays([1.0, float("nan"), 0.5], [1.0, 0.2, 0.5])
    assert not m.passed
    assert not m.all_finite


def test_flash_kda_multi_step_decay_consistency():
    # Two-step sequence must equal running step 1 then feeding h1 into step 2!
    q = [[0.2, -0.1, 0.4, 0.3], [-0.3, 0.5, 0.1, -0.2]]
    k = [[0.5, 0.5, 0.5, 0.5], [0.5, -0.5, 0.5, -0.5]]
    v = [[1.0, 0.2, -0.3, 0.4], [-0.5, 0.8, 0.1, 0.2]]
    g = [[-0.2, -0.5, -0.1, -0.3], [-0.4, -0.2, -0.6, -0.1]]
    beta = [0.6, 0.4]

    out_full, h_full = kda_prefill_ref_py(q, k, v, g, beta)
    out1, h1 = kda_prefill_ref_py(q[:1], k[:1], v[:1], g[:1], beta[:1])
    out2, h2 = kda_prefill_ref_py(q[1:], k[1:], v[1:], g[1:], beta[1:], initial_state=h1)

    assert verify_arrays(out_full[0], out1[0], max_abs_tol=1e-6, rel_l2_tol=1e-6).passed
    assert verify_arrays(out_full[1], out2[0], max_abs_tol=1e-6, rel_l2_tol=1e-6).passed
    for r in range(4):
        assert verify_arrays(h_full[r], h2[r], max_abs_tol=1e-6, rel_l2_tol=1e-6).passed
        for val in h_full[r]:
            assert math.isfinite(val)
