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
from kda_metax.judge import (
    EvalMetrics,
    OutputCheckSpec,
    PerOutputReport,
    array_checksum,
    snapshot_input_checksums,
    verify_arrays,
    verify_inputs_unmodified,
    verify_per_output,
    verify_perturbed_replay,
    verify_topk_indices,
)
from kda_metax.mxcc_diag import (
    KernelResourceReport,
    diagnose_kernel_resources,
    parse_resource_log,
)
from kda_metax.pipeline import (
    PipelineReport,
    StageResult,
    append_ledger,
    build_task_manifest,
    check_sandwich_baseline,
    run_opaque_holdout,
    static_check_candidate,
    verify_task_manifest,
    write_task_manifest,
)
from kda_metax.roofline import C550Specs, RooflineReport, analyze_roofline

__all__ = [
    "C550Specs",
    "DriverAlert",
    "EvalMetrics",
    "GpuHealthReport",
    "KernelResourceReport",
    "LintIssue",
    "OutputCheckSpec",
    "PerOutputReport",
    "PipelineReport",
    "RooflineReport",
    "StageResult",
    "analyze_roofline",
    "append_ledger",
    "array_checksum",
    "build_task_manifest",
    "check_gpu_health",
    "check_sandwich_baseline",
    "diagnose_kernel_resources",
    "lint_kernel_source",
    "parse_resource_log",
    "run_opaque_holdout",
    "scan_driver_logs",
    "snapshot_input_checksums",
    "static_check_candidate",
    "verify_arrays",
    "verify_inputs_unmodified",
    "verify_per_output",
    "verify_perturbed_replay",
    "verify_task_manifest",
    "verify_topk_indices",
    "write_task_manifest",
]
