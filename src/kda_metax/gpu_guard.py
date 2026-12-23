# SPDX-License-Identifier: Apache-2.0
"""MetaX C550 GPU safety guard: static kernel linter, mx-smi health & driver log scanner."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class LintIssue:
    severity: str  # "ERROR" | "WARNING"
    rule: str
    line: int
    message: str


@dataclass(frozen=True)
class DriverAlert:
    line: int
    pattern: str
    text: str


@dataclass
class GpuHealthReport:
    ok: bool
    available_gpus: int = 0
    active_processes: int = 0
    unavailable_gpus: list[str] = field(default_factory=list)
    raw_output: str = ""
    error: str | None = None


_DRIVER_ERROR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("MXKW_QUEUE_TIMEOUT", re.compile(r"\[MXKW\]\[E\].*queue.*timeout", re.IGNORECASE)),
    ("MXKW_ERROR", re.compile(r"\[MXKW\]\[E\]")),
    ("MXC_QUEUE_ACQUIRE", re.compile(r"mxc_queue_acquire\s+failed", re.IGNORECASE)),
    ("GPU_NOT_AVAILABLE", re.compile(r"\bNot\s+Available\b")),
)

_WATCHDOG_HINT = re.compile(
    r"(clock64\s*\(|watchdog|max_iter|spin_limit|timeout|retry|tries|iters?\s*[<>=])",
    re.IGNORECASE,
)

_UNCONDITIONAL_WHILE = re.compile(r"\bwhile\s*\(\s*(true|1)\s*\)")
_POLLING_WHILE = re.compile(
    r"\bwhile\s*\([^)]*(atomic\w*|volatile|__ldg|load_acquire|flag|ready|done|lock|barrier)[^)]*\)\s*(\{\s*\}|;)",
    re.IGNORECASE,
)
_EMPTY_WHILE = re.compile(r"\bwhile\s*\([^)]+\)\s*(\{\s*\}|;)")


def lint_kernel_source(source: str, filename: str = "<memory>") -> list[LintIssue]:
    """Statically inspect MACA/CUDA kernel source for MetaX C550 safety hazards.

    Enforces:
      1. NO_UNBOUNDED_SPIN: Rejects empty/polling/infinite `while` loops inside
         device code unless a bounded iteration or `clock64()` watchdog is present.
      2. CLEAR_STALE_LAST_ERROR: Warns if `extern "C"` launcher functions invoke
         kernels (`<<<`) without calling `mcGetLastError()` / `kk_last_error()` first.
    """
    del filename
    issues: list[LintIssue] = []
    lines = source.splitlines()

    # Track whether we are inside a __global__ / __device__ function or extern "C" launcher
    in_device_fn = False
    device_brace_depth = 0

    for idx, raw_line in enumerate(lines, start=1):
        # Strip // line comments for structural checks
        code = raw_line.split("//", 1)[0]
        if re.search(r"\b(__global__|__device__)\b", code):
            in_device_fn = True
            device_brace_depth = 0

        if in_device_fn:
            window = "\n".join(lines[max(0, idx - 1) : min(len(lines), idx + 12)])
            if _UNCONDITIONAL_WHILE.search(code):
                if not _WATCHDOG_HINT.search(window):
                    issues.append(
                        LintIssue(
                            severity="ERROR",
                            rule="NO_UNBOUNDED_SPIN",
                            line=idx,
                            message=(
                                "Unbounded `while (true/1)` loop in device code without "
                                "an explicit iteration bound or `clock64()` watchdog."
                            ),
                        )
                    )
            elif _POLLING_WHILE.search(code) or _EMPTY_WHILE.search(code):
                if not _WATCHDOG_HINT.search(window):
                    issues.append(
                        LintIssue(
                            severity="ERROR",
                            rule="NO_UNBOUNDED_SPIN",
                            line=idx,
                            message=(
                                "Empty/polling `while (...)` spin-wait in device code without "
                                "a bounded counter or `clock64()` watchdog."
                            ),
                        )
                    )

            device_brace_depth += code.count("{") - code.count("}")
            if device_brace_depth <= 0 and "}" in code:
                in_device_fn = False

    # Check extern "C" launchers for stale runtime error clearing before `<<<`
    launcher_matches = list(
        re.finditer(r'extern\s+"C"\s+[^{;]*\([^)]*\)\s*\{', source)
    )
    extern_c_block = re.search(r'extern\s+"C"\s*\{', source)
    check_regions: list[tuple[int, str]] = []
    if launcher_matches:
        for m in launcher_matches:
            start_line = source[: m.start()].count("\n") + 1
            check_regions.append((start_line, source[m.start() : m.start() + 3000]))
    elif extern_c_block is not None:
        block_text = source[extern_c_block.start() :]
        for fn_m in re.finditer(r"\bint\s+launch_\w+\s*\([^)]*\)\s*\{", block_text):
            abs_pos = extern_c_block.start() + fn_m.start()
            start_line = source[:abs_pos].count("\n") + 1
            check_regions.append((start_line, source[abs_pos : abs_pos + 3000]))

    for start_line, snippet in check_regions:
        launch_pos = snippet.find("<<<")
        if launch_pos == -1:
            continue
        before_launch = snippet[:launch_pos]
        if not re.search(
            r"(mcGetLastError|cudaGetLastError|kk_last_error)\s*\(\s*\)", before_launch
        ):
            issues.append(
                LintIssue(
                    severity="WARNING",
                    rule="CLEAR_STALE_LAST_ERROR",
                    line=start_line,
                    message=(
                        "Kernel launcher invokes `<<<` without clearing stale runtime errors "
                        "via `(void)mcGetLastError();` first (prevents recovered OOM rc=2 poisoning)."
                    ),
                )
            )

    return issues


def lint_kernel_file(path: str | Path) -> list[LintIssue]:
    p = Path(path)
    return lint_kernel_source(p.read_text(encoding="utf-8"), filename=str(p))


def scan_driver_logs(log_text: str) -> list[DriverAlert]:
    """Scan runtime/server logs for fatal MetaX driver queue warnings or wedged GPUs."""
    alerts: list[DriverAlert] = []
    for idx, line in enumerate(log_text.splitlines(), start=1):
        for name, pat in _DRIVER_ERROR_PATTERNS:
            if pat.search(line):
                alerts.append(DriverAlert(line=idx, pattern=name, text=line.strip()))
                break
    return alerts


def parse_mx_smi_output(proc_out: str, usage_out: str = "") -> GpuHealthReport:
    """Parse `mx-smi --show-process` (and optional `--show-usage`) into a health report."""
    combined = f"{proc_out}\n{usage_out}"
    gpu_count_m = re.search(r"Attached\s+GPUs\s*:\s*(\d+)", proc_out)
    n_gpus = int(gpu_count_m.group(1)) if gpu_count_m else 0

    unavailable: list[str] = []
    for line in combined.splitlines():
        if "Not Available" in line:
            unavailable.append(line.strip())

    active_procs = 0
    if "no process found" not in proc_out.lower():
        for line in proc_out.splitlines():
            if re.match(r"^\|\s*\d+\s+\d+\s+", line):
                active_procs += 1

    ok = len(unavailable) == 0 and n_gpus > 0
    return GpuHealthReport(
        ok=ok,
        available_gpus=n_gpus,
        active_processes=active_procs,
        unavailable_gpus=unavailable,
        raw_output=combined.strip(),
    )


def check_gpu_health() -> GpuHealthReport:
    """Run live `mx-smi` health check on a MetaX host."""
    mx_smi = shutil.which("mx-smi")
    if mx_smi is None:
        return GpuHealthReport(
            ok=False,
            error="`mx-smi` not found in PATH (not running on a MetaX GPU host).",
        )
    try:
        proc = subprocess.run(
            [mx_smi, "--show-process"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        usage = subprocess.run(
            [mx_smi, "--show-usage"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except Exception as exc:  # pragma: no cover - host-specific
        return GpuHealthReport(ok=False, error=str(exc))

    if proc.returncode != 0:
        return GpuHealthReport(
            ok=False,
            raw_output=(proc.stdout + "\n" + proc.stderr).strip(),
            error=f"mx-smi exited with code {proc.returncode}",
        )
    return parse_mx_smi_output(proc.stdout, usage.stdout)
