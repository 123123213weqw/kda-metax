# SPDX-License-Identifier: Apache-2.0
"""LOCKED 5-Stage Anti-Cheating Judge for `flash_kda_prefill`.

Enforces:
  - Tamper-evident `manifest.sha256` verification
  - Stage 0: Static syntax, forbidden fallback-import blocker, and `.cu` spin-wait lint
  - Stage 1: Smoke test
  - Stage 2: Public shapes + untimed synthetic stress probes (`stress_probes.py`)
             with independent per-output checks, NaN poisoning, and input immutability checksums
  - Stage 3: Opaque randomized holdout (OS-entropy seed, redacted diagnostics on failure)
  - Stage 4: Perturbed-input replay (eager + CUDAGraph) to defeat output caching / constant cheats
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import secrets
from pathlib import Path

from kda_metax.judge import (
    OutputCheckSpec,
    snapshot_input_checksums,
    verify_inputs_unmodified,
    verify_per_output,
    verify_perturbed_replay,
)
from kda_metax.pipeline import (
    run_opaque_holdout,
    static_check_candidate,
    verify_task_manifest,
)
from tasks.flash_kda_prefill.reference import kda_prefill_ref_torch
from tasks.flash_kda_prefill.stress_probes import build_stress_probes

TASK_DIR = Path(__file__).resolve().parent

SMOKE_SHAPE = (1, 16, 8)
PUBLIC_SHAPES: tuple[tuple[int, int, int], ...] = (
    (1, 1, 8),
    (1, 7, 8),
    (1, 17, 8),
    (2, 63, 8),
    (2, 64, 8),
    (1, 129, 8),
    (1, 513, 8),
)

# Per-output calibrated specs (separate output & recurrent_state checks!)
PUBLIC_SPECS = {
    "output": OutputCheckSpec(atol=2.5e-2, rtol=2.5e-2, max_rel_l2=3e-2, min_cosine=0.999),
    "final_state": OutputCheckSpec(atol=3.0e-2, rtol=3.0e-2, max_rel_l2=3e-2, min_cosine=0.999),
}
STRESS_SPECS = {
    "output": OutputCheckSpec(atol=5.0e-2, rtol=5.0e-2, max_rel_l2=1e-1, min_cosine=0.995),
    "final_state": OutputCheckSpec(atol=5.0e-2, rtol=5.0e-2, max_rel_l2=1e-1, min_cosine=0.995),
}


def _load_candidate(path: str):
    spec = importlib.util.spec_from_file_location("kda_candidate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load candidate module: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_case(B: int, T: int, H: int, D: int, st_dtype, device, seed: int):
    import torch  # type: ignore

    torch.manual_seed(seed)
    return {
        "q": torch.randn((B, T, H, D), dtype=torch.bfloat16, device=device) * 0.2,
        "k": torch.nn.functional.normalize(
            torch.randn((B, T, H, D), dtype=torch.float32, device=device), dim=-1
        ).to(torch.bfloat16),
        "v": torch.randn((B, T, H, D), dtype=torch.bfloat16, device=device) * 0.2,
        "g": -torch.rand((B, T, H, D), dtype=torch.bfloat16, device=device) * 2.5,
        "beta": torch.sigmoid(torch.randn((B, T, H), dtype=torch.bfloat16, device=device)),
        "h0": torch.randn((B, H, D, D), dtype=st_dtype, device=device) * 0.1,
    }


def _run_and_verify(fn, case: dict, scale: float, specs: dict[str, OutputCheckSpec]):
    import torch  # type: ignore

    q, k, v, g, beta, h0 = case["q"], case["k"], case["v"], case["g"], case["beta"], case["h0"]
    before_hashes = snapshot_input_checksums(case)
    ref_o, ref_h = kda_prefill_ref_torch(q, k, v, g, beta, scale=scale, initial_state=h0)

    out = torch.full_like(q, float("nan"))
    h_out = torch.full_like(h0, float("nan"))
    fn(q, k, v, g, beta, scale, h0, out, h_out)
    if q.is_cuda:
        torch.cuda.synchronize()

    ok_in, in_msg = verify_inputs_unmodified(before_hashes, case)
    if not ok_in:
        return False, in_msg
    rep = verify_per_output({"output": out, "final_state": h_out}, {"output": ref_o, "final_state": ref_h}, specs)
    return rep.passed, rep.reason


def main() -> int:
    import torch  # type: ignore

    parser = argparse.ArgumentParser()
    parser.add_argument("--module", required=True, help="Candidate Python module path")
    parser.add_argument("--kernel-cu", action="append", default=[], help="Optional .cu files to static-lint")
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--state-dtype", choices=["float32", "bfloat16"], default="bfloat16")
    parser.add_argument("--skip-manifest", action="store_true")
    args = parser.parse_args()

    # Stage 0A: Tamper-evident manifest check
    if not args.skip_manifest:
        ok_m, errs_m = verify_task_manifest(TASK_DIR)
        if not ok_m:
            print(f"[STAGE 0] MANIFEST TAMPER FAIL: {errs_m}")
            return 1

    # Stage 0B: Static syntax, fallback-import blocker, and C550 spin-wait lint
    s0 = static_check_candidate([args.module, *args.kernel_cu])
    print(f"[STAGE 0] {'PASS' if s0.passed else 'FAIL'}: {s0.message}")
    if not s0.passed:
        return 1

    mod = _load_candidate(args.module)
    fn = getattr(mod, "run_flash_kda_prefill")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D = args.head_dim
    st_dtype = torch.bfloat16 if args.state_dtype == "bfloat16" else torch.float32
    scale = D ** -0.5

    # Stage 1: Smoke test
    ok_smoke, msg_smoke = _run_and_verify(fn, _make_case(*SMOKE_SHAPE, D, st_dtype, device, 1000), scale, PUBLIC_SPECS)
    print(f"[STAGE 1 Smoke {SMOKE_SHAPE}] {'PASS' if ok_smoke else 'FAIL'} ({msg_smoke})")
    if not ok_smoke:
        return 1

    # Stage 2: Public shapes + untimed synthetic stress probes
    s2_ok = True
    for idx, shape in enumerate(PUBLIC_SHAPES):
        ok, msg = _run_and_verify(fn, _make_case(*shape, D, st_dtype, device, 2000 + idx), scale, PUBLIC_SPECS)
        print(f"[STAGE 2 Public {shape}] {'PASS' if ok else 'FAIL'} ({msg})")
        s2_ok = s2_ok and ok

    for name, probe_case in build_stress_probes(device, head_dim=D, state_dtype=st_dtype):
        ok, msg = _run_and_verify(fn, probe_case, scale, STRESS_SPECS)
        print(f"[STAGE 2 Stress {name}] {'PASS' if ok else 'FAIL'} ({msg})")
        s2_ok = s2_ok and ok
    if not s2_ok:
        return 1

    # Stage 3: Opaque randomized holdout (OS-entropy seed + random odd lengths)
    def _holdout() -> tuple[bool, str]:
        rng = random.Random(secrets.randbits(64))
        for _ in range(3):
            t_rand = rng.choice([19, 35, 71, 137, 257])
            seed = secrets.randbits(31)
            ok, msg = _run_and_verify(fn, _make_case(1, t_rand, 4, D, st_dtype, device, seed), scale, PUBLIC_SPECS)
            if not ok:
                return False, msg
        return True, "OK"

    s3 = run_opaque_holdout(_holdout)
    print(f"[STAGE 3] {s3.message}")
    if not s3.passed:
        return 1

    # Stage 4: Perturbed-input replay (defeats caching / pointer-reuse / hardcoded constants)
    case_rp = _make_case(1, 33, 4, D, st_dtype, device, secrets.randbits(31))
    out_rp = torch.empty_like(case_rp["q"])
    h_rp = torch.empty_like(case_rp["h0"])

    def _mutate():
        case_rp["q"].normal_(0.0, 0.25)
        case_rp["v"].normal_(0.0, 0.25)
        case_rp["h0"].normal_(0.0, 0.1)

    def _poison():
        out_rp.fill_(float("nan"))
        h_rp.fill_(float("nan"))

    def _ref():
        ro, rh = kda_prefill_ref_torch(
            case_rp["q"], case_rp["k"], case_rp["v"], case_rp["g"], case_rp["beta"],
            scale=scale, initial_state=case_rp["h0"],
        )
        return {"output": ro, "final_state": rh}

    rp_rep = verify_perturbed_replay(
        run_fn=lambda: fn(
            case_rp["q"], case_rp["k"], case_rp["v"], case_rp["g"], case_rp["beta"],
            scale, case_rp["h0"], out_rp, h_rp,
        ),
        mutate_inputs_fn=_mutate,
        poison_outputs_fn=_poison,
        get_outputs_fn=lambda: {"output": out_rp, "final_state": h_rp},
        recompute_ref_fn=_ref,
        specs=PUBLIC_SPECS,
        use_cudagraph=(device.type == "cuda"),
    )
    print(f"[STAGE 4 Perturbed Replay ({'CUDAGraph' if device.type == 'cuda' else 'Eager'})] {'PASS' if rp_rep.passed else 'FAIL'} ({rp_rep.reason})")
    return 0 if rp_rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
