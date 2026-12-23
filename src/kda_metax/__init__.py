# SPDX-License-Identifier: Apache-2.0
"""kda-metax: Kernel Design Agents workflow and diagnostics for MetaX C550 (MACA)."""

from kda_metax.gpu_guard import (
    DriverAlert,
    GpuHealthReport,
    LintIssue,
    check_gpu_health,
    lint_kernel_source,
    scan_driver_logs,
)
from kda_metax.judge import EvalMetrics, verify_arrays
from kda_metax.mxcc_diag import (
    KernelResourceReport,
    diagnose_kernel_resources,
    parse_resource_log,
)
from kda_metax.roofline import C550Specs, RooflineReport, analyze_roofline

__all__ = [
    "C550Specs",
    "DriverAlert",
    "EvalMetrics",
    "GpuHealthReport",
    "KernelResourceReport",
    "LintIssue",
    "RooflineReport",
    "analyze_roofline",
    "check_gpu_health",
    "diagnose_kernel_resources",
    "lint_kernel_source",
    "parse_resource_log",
    "scan_driver_logs",
    "verify_arrays",
]
