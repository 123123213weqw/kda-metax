# SPDX-License-Identifier: Apache-2.0
"""White-box mxcc compiler resource parser and MetaX C550 occupancy diagnostics."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

C550_LDS_BYTES_PER_CU = 65536  # 64 KB LDS per C550 CU/AP
C550_WAVE_SIZE = 64
C550_VGPRS_PER_SIMD = 256  # Conservative per-wave VGPR budget model


@dataclass
class KernelResourceReport:
    kernel_name: str
    vgprs: int | None = None
    sgprs: int | None = None
    lds_bytes: int = 0
    spill_stores: int = 0
    spill_loads: int = 0
    scratch_bytes: int = 0
    max_ctas_by_lds: int | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def diagnose_kernel_resources(report: KernelResourceReport) -> KernelResourceReport:
    """Populate C550-specific occupancy estimates, warnings, and fatal errors."""
    report.warnings.clear()
    report.errors.clear()

    if report.lds_bytes > C550_LDS_BYTES_PER_CU:
        report.max_ctas_by_lds = 0
        report.errors.append(
            f"LDS_OVERFLOW: uses {report.lds_bytes} B > C550 64 KB ({C550_LDS_BYTES_PER_CU} B) limit. "
            "Use a `union` to overlap loop KV buffer and epilogue reduction LDS."
        )
    elif report.lds_bytes > 0:
        report.max_ctas_by_lds = C550_LDS_BYTES_PER_CU // report.lds_bytes
        if report.max_ctas_by_lds == 1:
            report.warnings.append(
                f"LOW_LDS_OCCUPANCY: {report.lds_bytes} B (>32 KB) restricts each CU to 1 resident CTA. "
                "Consider 2-pass epilogue or unioned LDS to reach <= 20 KB (>= 3 CTAs/CU)."
            )
    else:
        report.max_ctas_by_lds = 8

    if report.spill_stores > 0 or report.spill_loads > 0 or report.scratch_bytes > 0:
        report.warnings.append(
            f"REGISTER_SPILL: spill_stores={report.spill_stores}, spill_loads={report.spill_loads}, "
            f"scratch={report.scratch_bytes} B. Reduce live accumulators, stage Q in LDS, or split K-loop."
        )

    if report.vgprs is not None and report.vgprs > 128:
        report.warnings.append(
            f"HIGH_VGPR_PRESSURE: {report.vgprs} VGPRs/lane reduces active Wave64 residency; "
            "reuse prefetch registers and avoid duplicating K/V live ranges."
        )

    return report


_FUNC_HEADER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"Compiling entry function\s+'([^']+)'"),
    re.compile(r"Function properties for\s+([^\s:]+)"),
    re.compile(r"(?:kernel|code object)\s*[:=]\s*'?([A-Za-z0-9_:<>,\s]+?)'?(?:\s|$)"),
)

_RE_USED_REGS = re.compile(r"Used\s+(\d+)\s+registers", re.IGNORECASE)
_RE_VGPR = re.compile(r"\b(?:vgprs?|num_vgprs?)\s*[:=]\s*(\d+)", re.IGNORECASE)
_RE_SGPR = re.compile(r"\b(?:sgprs?|num_sgprs?)\s*[:=]\s*(\d+)", re.IGNORECASE)
_RE_SMEM = re.compile(r"(\d+)\s+bytes\s+smem", re.IGNORECASE)
_RE_LDS = re.compile(r"\b(?:lds|shared(?:_mem)?)(?:_bytes|_size)?\s*[:=]\s*(\d+)", re.IGNORECASE)
_RE_SPILL_ST = re.compile(r"(\d+)\s+bytes\s+spill\s+stores", re.IGNORECASE)
_RE_SPILL_LD = re.compile(r"(\d+)\s+bytes\s+spill\s+loads", re.IGNORECASE)
_RE_SCRATCH = re.compile(r"\b(?:scratch|stack\s*frame)(?:_bytes|_size)?\s*[:=]\s*(\d+)", re.IGNORECASE)
_RE_STACK_BYTES = re.compile(r"(\d+)\s+bytes\s+stack\s+frame", re.IGNORECASE)


def parse_resource_log(log_text: str) -> list[KernelResourceReport]:
    """Parse `mxcc` / LLVM / ptxas-style resource usage logs into structured C550 diagnostics."""
    reports: list[KernelResourceReport] = []
    current: KernelResourceReport | None = None

    def _ensure_current(default_name: str = "<unnamed_kernel>") -> KernelResourceReport:
        nonlocal current
        if current is None:
            current = KernelResourceReport(kernel_name=default_name)
            reports.append(current)
        return current

    for line in log_text.splitlines():
        matched_header = False
        for pat in _FUNC_HEADER_PATTERNS:
            m = pat.search(line)
            if m:
                current = KernelResourceReport(kernel_name=m.group(1).strip())
                reports.append(current)
                matched_header = True
                break
        if matched_header:
            continue

        if (m := _RE_USED_REGS.search(line)) is not None:
            _ensure_current().vgprs = int(m.group(1))
        if (m := _RE_VGPR.search(line)) is not None:
            _ensure_current().vgprs = int(m.group(1))
        if (m := _RE_SGPR.search(line)) is not None:
            _ensure_current().sgprs = int(m.group(1))
        if (m := _RE_SMEM.search(line)) is not None:
            _ensure_current().lds_bytes = max(_ensure_current().lds_bytes, int(m.group(1)))
        if (m := _RE_LDS.search(line)) is not None:
            _ensure_current().lds_bytes = max(_ensure_current().lds_bytes, int(m.group(1)))
        if (m := _RE_SPILL_ST.search(line)) is not None:
            _ensure_current().spill_stores = max(_ensure_current().spill_stores, int(m.group(1)))
        if (m := _RE_SPILL_LD.search(line)) is not None:
            _ensure_current().spill_loads = max(_ensure_current().spill_loads, int(m.group(1)))
        if (m := _RE_SCRATCH.search(line)) is not None:
            _ensure_current().scratch_bytes = max(_ensure_current().scratch_bytes, int(m.group(1)))
        if (m := _RE_STACK_BYTES.search(line)) is not None:
            _ensure_current().scratch_bytes = max(_ensure_current().scratch_bytes, int(m.group(1)))

    return [diagnose_kernel_resources(r) for r in reports]


def run_mxcc_diag(
    cu_path: str | Path,
    include_dirs: list[str | Path] | None = None,
    extra_flags: list[str] | None = None,
) -> tuple[int, list[KernelResourceReport], str]:
    """Compile a `.cu` kernel with `mxcc` resource reporting and return structured diagnostics."""
    mxcc = shutil.which("mxcc")
    if mxcc is None:
        return (
            127,
            [],
            "`mxcc` not found in PATH. Run on a MetaX MACA host or pass `--from-log <file>`.",
        )

    cu_path = Path(cu_path)
    with tempfile.TemporaryDirectory(prefix="kda_metax_diag_") as tmp:
        out_so = Path(tmp) / (cu_path.stem + ".so")
        cmd = [
            mxcc,
            "-O3",
            "-shared",
            "-fPIC",
            "-Rpass-analysis=kernel-resource-usage",
            str(cu_path),
            "-o",
            str(out_so),
        ]
        for inc in include_dirs or []:
            cmd.extend(["-I", str(inc)])
        if extra_flags:
            cmd.extend(extra_flags)

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        reports = parse_resource_log(combined)
        return proc.returncode, reports, combined
