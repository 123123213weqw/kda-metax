# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoint for `kda-metax`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from kda_metax.gpu_guard import check_gpu_health, lint_kernel_file, scan_driver_logs
from kda_metax.mxcc_diag import parse_resource_log, run_mxcc_diag
from kda_metax.pipeline import (
    static_check_candidate,
    verify_task_manifest,
    write_task_manifest,
)
from kda_metax.roofline import analyze_roofline


def _cmd_check_gpu(_args: argparse.Namespace) -> int:
    rep = check_gpu_health()
    if rep.error:
        print(f"[GPU_GUARD] {rep.error}", file=sys.stderr)
        return 1
    status = "HEALTHY" if rep.ok else "UNHEALTHY"
    print(
        f"[GPU_GUARD] status={status} gpus={rep.available_gpus} "
        f"active_procs={rep.active_processes} unavailable={len(rep.unavailable_gpus)}"
    )
    for line in rep.unavailable_gpus:
        print(f"  ! {line}")
    return 0 if rep.ok else 2


def _cmd_lint(args: argparse.Namespace) -> int:
    has_error = False
    for f in args.files:
        issues = lint_kernel_file(f)
        if not issues:
            print(f"[LINT] {f}: CLEAN")
            continue
        for iss in issues:
            print(f"[LINT] {f}:{iss.line}: {iss.severity} [{iss.rule}] {iss.message}")
            if iss.severity == "ERROR":
                has_error = True
    return 1 if has_error else 0


def _cmd_diag(args: argparse.Namespace) -> int:
    if args.from_log:
        text = Path(args.from_log).read_text(encoding="utf-8")
        reports = parse_resource_log(text)
        rc = 0
    else:
        if not args.source:
            print("Provide a `.cu` source file or `--from-log <logfile>`.", file=sys.stderr)
            return 2
        rc, reports, raw = run_mxcc_diag(args.source, include_dirs=args.include)
        if rc != 0:
            print(raw, file=sys.stderr)

    if not reports:
        print("[DIAG] No kernel resource entries parsed.")
        return rc

    has_fatal = False
    for r in reports:
        print(
            f"[DIAG] kernel={r.kernel_name} vgprs={r.vgprs} sgprs={r.sgprs} "
            f"lds={r.lds_bytes}B max_ctas_by_lds={r.max_ctas_by_lds} "
            f"spills=({r.spill_stores}st/{r.spill_loads}ld) scratch={r.scratch_bytes}B"
        )
        for w in r.warnings:
            print(f"  WARNING: {w}")
        for e in r.errors:
            print(f"  ERROR:   {e}")
            has_fatal = True
    return 1 if (rc != 0 or has_fatal) else 0


def _cmd_roofline(args: argparse.Namespace) -> int:
    rep = analyze_roofline(
        total_bytes=args.bytes,
        total_flops=args.flops,
        time_us=args.time_us,
        dtype=args.dtype,
    )
    print(f"[ROOFLINE] regime={rep.regime} dtype={rep.dtype} time={rep.time_us:.2f} us")
    print(
        f"  achieved={rep.achieved_gbs:.1f} GB/s ({rep.bw_util_pct:.1f}% practical BW) | "
        f"{rep.achieved_tflops:.2f} TFLOPS ({rep.compute_util_pct:.1f}% MMA peak)"
    )
    print(
        f"  arithmetic_intensity={rep.arithmetic_intensity:.2f} FLOP/B "
        f"(C550 ridge={rep.ridge_point:.1f} FLOP/B)"
    )
    print(f"  advice: {rep.advice}")
    return 0


def _cmd_scan_logs(args: argparse.Namespace) -> int:
    text = Path(args.logfile).read_text(encoding="utf-8", errors="ignore")
    alerts = scan_driver_logs(text)
    if not alerts:
        print(f"[SCAN_LOGS] {args.logfile}: CLEAN")
        return 0
    for a in alerts:
        print(f"[SCAN_LOGS] {args.logfile}:{a.line}: [{a.pattern}] {a.text}")
    return 1


def _cmd_lock_task(args: argparse.Namespace) -> int:
    out = write_task_manifest(args.task_dir)
    print(f"[LOCK_TASK] Wrote tamper-evident manifest: {out}")
    return 0


def _cmd_verify_manifest(args: argparse.Namespace) -> int:
    ok, errs = verify_task_manifest(args.task_dir)
    if ok:
        print(f"[MANIFEST] {args.task_dir}: VERIFIED OK")
        return 0
    for e in errs:
        print(f"[MANIFEST] FAIL: {e}", file=sys.stderr)
    return 1


def _cmd_static_gate(args: argparse.Namespace) -> int:
    if args.task_dir:
        ok, errs = verify_task_manifest(args.task_dir)
        if not ok:
            for e in errs:
                print(f"[STAGE0] MANIFEST FAIL: {e}", file=sys.stderr)
            return 1
    res = static_check_candidate(
        args.files, forbid_fallback_imports=not args.allow_fallback_imports
    )
    print(f"[STAGE0] {'PASS' if res.passed else 'FAIL'}: {res.message}")
    return 0 if res.passed else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kda-metax",
        description="Kernel Design Agents CLI for MetaX C550 (MACA) GPUs",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_gpu = sub.add_parser("check-gpu", help="Check MetaX GPU health via mx-smi")
    p_gpu.set_defaults(func=_cmd_check_gpu)

    p_lint = sub.add_parser("lint", help="Static safety lint for MACA/CUDA .cu kernels")
    p_lint.add_argument("files", nargs="+", help="Kernel .cu/.cuh files to lint")
    p_lint.set_defaults(func=_cmd_lint)

    p_diag = sub.add_parser("diag", help="White-box mxcc resource & C550 occupancy diagnostic")
    p_diag.add_argument("source", nargs="?", help="Path to .cu kernel")
    p_diag.add_argument("-I", "--include", action="append", default=[], help="Include dir")
    p_diag.add_argument("--from-log", help="Parse an existing compiler resource log offline")
    p_diag.set_defaults(func=_cmd_diag)

    p_rf = sub.add_parser("roofline", help="Analyze kernel run against MetaX C550 Roofline")
    p_rf.add_argument("--bytes", type=int, required=True, help="Total HBM bytes moved")
    p_rf.add_argument("--flops", type=int, required=True, help="Total FLOPs executed")
    p_rf.add_argument("--time-us", type=float, required=True, help="Measured latency in us")
    p_rf.add_argument("--dtype", default="bf16", choices=["bf16", "int8", "fp32"])
    p_rf.set_defaults(func=_cmd_roofline)

    p_log = sub.add_parser("scan-logs", help="Scan logs for [MXKW][E] driver errors")
    p_log.add_argument("logfile", help="Path to server/kernel log file")
    p_log.set_defaults(func=_cmd_scan_logs)

    p_lock = sub.add_parser("lock-task", help="Generate manifest.sha256 for locked task files")
    p_lock.add_argument("task_dir", help="Path to tasks/<task_name>")
    p_lock.set_defaults(func=_cmd_lock_task)

    p_vm = sub.add_parser("verify-manifest", help="Verify tamper-evident manifest.sha256")
    p_vm.add_argument("task_dir", help="Path to tasks/<task_name>")
    p_vm.set_defaults(func=_cmd_verify_manifest)

    p_s0 = sub.add_parser("stage0", help="Run Stage 0 static anti-cheat gate on candidate files")
    p_s0.add_argument("files", nargs="+", help="Candidate .cu/.py files")
    p_s0.add_argument("--task-dir", help="Optional task dir whose manifest.sha256 is verified")
    p_s0.add_argument("--allow-fallback-imports", action="store_true")
    p_s0.set_defaults(func=_cmd_static_gate)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
