# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests covering all 7 anti-reward-hacking defenses in `kda_metax` v0.2."""

from __future__ import annotations

from pathlib import Path

from kda_metax.judge import (
    OutputCheckSpec,
    snapshot_input_checksums,
    verify_arrays,
    verify_inputs_unmodified,
    verify_per_output,
    verify_perturbed_replay,
    verify_topk_indices,
)
from kda_metax.pipeline import (
    check_sandwich_baseline,
    run_opaque_holdout,
    static_check_candidate,
    verify_task_manifest,
    write_task_manifest,
)


def test_dual_allclose_and_rel_l2_catches_all_zeros_and_single_spike():
    # 1. All-zero cheat on small reference passes fixed atol=0.05, MUST FAIL rel_l2!
    ref_small = [0.01] * 128
    got_zero = [0.0] * 128
    m_zero = verify_arrays(got_zero, ref_small, max_abs_tol=0.05, rel_l2_tol=0.05, min_cosine=0.0)
    assert not m_zero.passed
    assert "rel_l2_err" in m_zero.reason

    # 2. Single outlier spike hides inside small rel_l2 (1.59%), MUST FAIL match_rate!
    ref_ones = [1.0] * 1024
    got_spike = [1.0] * 1024
    got_spike[0] = 1.51
    m_spike = verify_arrays(got_spike, ref_ones, max_abs_tol=0.5, rel_l2_tol=0.03, min_cosine=0.99)
    assert not m_spike.passed
    assert "match_rate" in m_spike.reason

    # 3. RMS-scaled atol catches zero-gradient cheat on tiny RMS=1e-4 tensor
    ref_grad = [1e-4] * 64
    m_rms = verify_arrays(
        [0.0] * 64, ref_grad, max_abs_tol=0.1, scale_atol_by_rms=True, rel_l2_tol=10.0, min_cosine=0.0
    )
    assert not m_rms.passed


def test_per_output_prevents_large_tensor_masking_small_state_error():
    specs = {
        "output": OutputCheckSpec(atol=1e-2, max_rel_l2=2e-2),
        "state": OutputCheckSpec(atol=1e-2, max_rel_l2=2e-2),
    }
    rep = verify_per_output(
        got={"output": [1.0] * 512, "state": [0.0] * 16},
        ref={"output": [1.0] * 512, "state": [1.0] * 16},
        specs=specs,
    )
    assert not rep.passed
    assert rep.results["output"].passed
    assert not rep.results["state"].passed


def test_topk_rejects_duplicate_column_cheat():
    scores = [0.1, 0.9, 0.8, 0.2, 0.7]
    ok_dup, msg = verify_topk_indices([1, 1, 1], scores, k=3, require_unique=True)
    assert not ok_dup and "Duplicate" in msg
    ok_good, _ = verify_topk_indices([1, 2, 4], scores, k=3, require_unique=True, ordered=True)
    assert ok_good


def test_input_immutability_and_perturbed_replay_catch_cheaters():
    # Input mutation cheat
    inputs = {"q": [1.0, 2.0, 3.0]}
    snap = snapshot_input_checksums(inputs)
    inputs["q"][0] = 999.0
    ok_in, msg = verify_inputs_unmodified(snap, inputs)
    assert not ok_in and "mutated" in msg

    # Perturbed replay catches hardcoded/cached constant output cheat!
    buf_in = [1.0, 2.0, 3.0, 4.0]
    buf_out = [0.0] * 4
    cached_first = [2.0, 4.0, 6.0, 8.0]

    def cheater_run():
        # Always writes first-call answer regardless of mutated buf_in!
        buf_out[:] = cached_first[:]

    def mutate():
        buf_in[:] = [5.0, -1.0, 2.0, 0.5]

    def poison():
        buf_out[:] = [float("nan")] * 4

    specs = {"y": OutputCheckSpec(atol=1e-5, max_rel_l2=1e-5)}
    rep_cheat = verify_perturbed_replay(
        run_fn=cheater_run,
        mutate_inputs_fn=mutate,
        poison_outputs_fn=poison,
        get_outputs_fn=lambda: {"y": buf_out},
        recompute_ref_fn=lambda: {"y": [2.0 * x for x in buf_in]},
        specs=specs,
    )
    assert not rep_cheat.passed
    assert "perturbed replay failed" in rep_cheat.reason

    # Honest kernel passes perturbed replay
    buf_in[:] = [1.0, 2.0, 3.0, 4.0]
    rep_ok = verify_perturbed_replay(
        run_fn=lambda: buf_out.__setitem__(slice(None), [2.0 * x for x in buf_in]),
        mutate_inputs_fn=mutate,
        poison_outputs_fn=poison,
        get_outputs_fn=lambda: {"y": buf_out},
        recompute_ref_fn=lambda: {"y": [2.0 * x for x in buf_in]},
        specs=specs,
    )
    assert rep_ok.passed


def test_stage0_manifest_tamper_fallback_import_and_opaque_holdout(tmp_path: Path):
    # 1. Manifest tamper detection
    task_dir = tmp_path / "demo_task"
    task_dir.mkdir()
    (task_dir / "reference.py").write_text("x = 1\n", encoding="utf-8")
    (task_dir / "eval_task.py").write_text("y = 2\n", encoding="utf-8")
    write_task_manifest(task_dir)
    ok, errs = verify_task_manifest(task_dir)
    assert ok and errs == []

    # Agent tampers with reference.py!
    (task_dir / "reference.py").write_text("x = 999\n", encoding="utf-8")
    ok2, errs2 = verify_task_manifest(task_dir)
    assert not ok2 and any("TAMPER DETECTED" in e for e in errs2)

    # 2. Forbidden fallback import cheat blocked in Stage 0
    cand = tmp_path / "cheater.py"
    cand.write_text("from flash_attn import flash_attn_varlen_func\n", encoding="utf-8")
    s0 = static_check_candidate([cand])
    assert not s0.passed and "FORBIDDEN_FALLBACK_IMPORT" in s0.message

    # 3. Opaque Stage 3 holdout redacts secret details
    s3 = run_opaque_holdout(lambda: (False, "SECRET_SHAPE_T=777_MAX_ERR=0.42"))
    assert not s3.passed
    assert "777" not in s3.message and "0.42" not in s3.message

    # 4. Sandwich baseline catches thermal/clock drift > 8%
    s4_bad = check_sandwich_baseline(100.0, 40.0, 115.0, max_drift_pct=8.0)
    assert not s4_bad.passed
    s4_ok = check_sandwich_baseline(100.0, 40.0, 102.0, max_drift_pct=8.0)
    assert s4_ok.passed and s4_ok.details["speedup"] > 2.5
