# SPDX-License-Identifier: Apache-2.0
"""LOCKED anti-reward-hacking judge for `flash_kda_prefill`.

Usage:
    python tasks/flash_kda_prefill/eval_task.py --module path/to/candidate.py

The candidate module must expose:
    run_flash_kda_prefill(q, k, v, g, beta, scale, initial_state, out, final_state) -> None
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

from kda_metax.judge import verify_arrays, verify_cudagraph_replay
from tasks.flash_kda_prefill.reference import kda_prefill_ref_torch

CORNER_SHAPES: tuple[tuple[int, int, int], ...] = (
    (1, 1, 8),
    (1, 7, 8),
    (1, 16, 8),
    (1, 17, 8),
    (2, 63, 8),
    (2, 64, 8),
    (1, 129, 8),
    (1, 513, 8),
)


def _load_candidate(path: str):
    spec = importlib.util.spec_from_file_location("kda_candidate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load candidate module: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    import torch  # type: ignore

    parser = argparse.ArgumentParser()
    parser.add_argument("--module", required=True, help="Candidate Python module path")
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--state-dtype", choices=["float32", "bfloat16"], default="bfloat16")
    args = parser.parse_args()

    mod = _load_candidate(args.module)
    fn = getattr(mod, "run_flash_kda_prefill")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D = args.head_dim
    st_dtype = torch.bfloat16 if args.state_dtype == "bfloat16" else torch.float32
    scale = D ** -0.5

    all_ok = True
    for idx, (B, T, H) in enumerate(CORNER_SHAPES):
        torch.manual_seed(1000 + idx)
        q = torch.randn((B, T, H, D), dtype=torch.bfloat16, device=device) * 0.2
        k = torch.nn.functional.normalize(
            torch.randn((B, T, H, D), dtype=torch.float32, device=device), dim=-1
        ).to(torch.bfloat16)
        v = torch.randn((B, T, H, D), dtype=torch.bfloat16, device=device) * 0.2
        g = -torch.rand((B, T, H, D), dtype=torch.bfloat16, device=device) * 2.5
        beta = torch.sigmoid(torch.randn((B, T, H), dtype=torch.bfloat16, device=device))
        h0 = torch.randn((B, H, D, D), dtype=st_dtype, device=device) * 0.1

        ref_o, ref_h = kda_prefill_ref_torch(q, k, v, g, beta, scale=scale, initial_state=h0)
        # NaN-poison outputs to catch partial / uninitialized writes!
        out = torch.full_like(q, float("nan"))
        h_out = torch.full((B, H, D, D), float("nan"), dtype=st_dtype, device=device)

        fn(q, k, v, g, beta, scale, h0, out, h_out)
        if device.type == "cuda":
            torch.cuda.synchronize()

        mo = verify_arrays(out, ref_o, max_abs_tol=2.5e-2, rel_l2_tol=2e-2, min_cosine=0.999)
        mh = verify_arrays(h_out, ref_h, max_abs_tol=3.0e-2, rel_l2_tol=2e-2, min_cosine=0.999)
        ok = mo.passed and mh.passed
        all_ok = all_ok and ok
        print(
            f"[CASE B={B},T={T:3d},H={H}] {'PASS' if ok else 'FAIL'} | "
            f"out(cos={mo.cosine_sim:.6f}, max={mo.max_abs_err:.4g}) "
            f"h(cos={mh.cosine_sim:.6f}, max={mh.max_abs_err:.4g})"
        )

    if device.type == "cuda":
        B, T, H = 1, 64, 8
        torch.manual_seed(9999)
        q = torch.randn((B, T, H, D), dtype=torch.bfloat16, device=device) * 0.2
        k = torch.nn.functional.normalize(
            torch.randn((B, T, H, D), dtype=torch.float32, device=device), dim=-1
        ).to(torch.bfloat16)
        v = torch.randn((B, T, H, D), dtype=torch.bfloat16, device=device) * 0.2
        g = -torch.rand((B, T, H, D), dtype=torch.bfloat16, device=device) * 2.5
        beta = torch.sigmoid(torch.randn((B, T, H), dtype=torch.bfloat16, device=device))
        h0 = torch.randn((B, H, D, D), dtype=st_dtype, device=device) * 0.1
        out = torch.empty_like(q)
        h_out = torch.empty_like(h0)
        fn(q, k, v, g, beta, scale, h0, out, h_out)
        torch.cuda.synchronize()
        ref_cg = out.clone()
        cg_ok = verify_cudagraph_replay(
            lambda: fn(q, k, v, g, beta, scale, h0, out, h_out), out, ref_cg
        )
        print(f"[CUDAGraph Replay] {'PASS' if cg_ok else 'FAIL'}")
        all_ok = all_ok and cg_ok

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
