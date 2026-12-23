# SPDX-License-Identifier: Apache-2.0
"""5-Stage Isolated Anti-Cheating Judge Pipeline for `kda-metax`.

Modeled on NVlabs/kda's five-stage defense (`docs/designing-judges.md`):
  - Tamper-evident SHA-256 manifest verification for locked task files.
  - Stage 0 (Host Static Gate): file allowlist, isolated Python AST parse,
    disallowed fallback-import blocker, and C550 safety lint (no unbounded spin-waits).
  - Stage 1 (Smoke): fast minimal shape check.
  - Stage 2 (Public + Stress Probes): full diagnostics including untimed stress probes.
  - Stage 3 (Private Holdout): opaque PASS/FAIL (no leakage of hidden shapes/diagnostics).
  - Stage 4 (Isolated Timing + Sandwich Baseline + Perturbed Replay + Ledger).
"""

from __future__ import annotations

import ast
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from kda_metax.gpu_guard import lint_kernel_file

DEFAULT_LOCKED_FILES: tuple[str, ...] = (
    "reference.py",
    "eval_task.py",
    "stress_probes.py",
    "holdout.py",
)

FORBIDDEN_FALLBACK_IMPORTS: frozenset[str] = frozenset(
    {
        "flash_attn",
        "flash_attn_interface",
        "fla",
        "triton",
        "vllm",
        "vllm_metax",
        "xformers",
    }
)


@dataclass(frozen=True)
class StageResult:
    stage: str
    passed: bool
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineReport:
    passed: bool
    failed_stage: str | None = None
    stages: list[StageResult] = field(default_factory=list)
    candidate_sha256: str = ""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_task_manifest(
    task_dir: str | Path,
    locked_files: Sequence[str] = DEFAULT_LOCKED_FILES,
) -> dict[str, str]:
    """Compute SHA-256 digests for all existing locked files in `task_dir`."""
    root = Path(task_dir)
    manifest: dict[str, str] = {}
    for rel in locked_files:
        p = root / rel
        if p.is_file():
            manifest[rel] = sha256_file(p)
    return manifest


def write_task_manifest(task_dir: str | Path) -> Path:
    root = Path(task_dir)
    manifest = build_task_manifest(root)
    out = root / "manifest.sha256"
    lines = [f"{digest}  {rel}" for rel, digest in sorted(manifest.items())]
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out


def verify_task_manifest(task_dir: str | Path) -> tuple[bool, list[str]]:
    """Verify locked task files match `manifest.sha256` (tamper detection)."""
    root = Path(task_dir)
    mpath = root / "manifest.sha256"
    if not mpath.is_file():
        return False, [f"Missing manifest.sha256 in {root}"]
    errors: list[str] = []
    for raw in mpath.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            errors.append(f"Malformed manifest line: {line}")
            continue
        expected_hex, rel = parts[0], parts[1].strip()
        target = root / rel
        if not target.is_file():
            errors.append(f"Locked file deleted/missing: {rel}")
            continue
        actual_hex = sha256_file(target)
        if actual_hex != expected_hex:
            errors.append(
                f"TAMPER DETECTED in locked file '{rel}': expected {expected_hex[:12]}..., "
                f"got {actual_hex[:12]}..."
            )
    return len(errors) == 0, errors


def static_check_candidate(
    candidate_paths: Sequence[str | Path],
    *,
    forbid_fallback_imports: bool = True,
    max_file_bytes: int = 2 * 1024 * 1024,
) -> StageResult:
    """Stage 0 (Host-only): validate candidate syntax, forbid library-fallback cheats, and lint .cu."""
    if not candidate_paths:
        return StageResult("stage0_static", False, "No candidate files provided.")

    issues: list[str] = []
    for raw_p in candidate_paths:
        p = Path(raw_p)
        if not p.is_file():
            issues.append(f"Candidate file not found: {p}")
            continue
        size = p.stat().st_size
        if size > max_file_bytes:
            issues.append(f"{p.name}: exceeds size limit ({size} > {max_file_bytes} B)")
            continue

        if p.suffix == ".py":
            src = p.read_text(encoding="utf-8")
            try:
                tree = ast.parse(src, filename=str(p))
            except SyntaxError as exc:
                issues.append(f"Syntax error in {p.name}:{exc.lineno}: {exc.msg}")
                continue
            if forbid_fallback_imports:
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".", 1)[0]
                            if top in FORBIDDEN_FALLBACK_IMPORTS:
                                issues.append(
                                    f"FORBIDDEN_FALLBACK_IMPORT in {p.name}:{node.lineno}: "
                                    f"importing '{alias.name}' is disallowed in native kernel tasks."
                                )
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        top = node.module.split(".", 1)[0]
                        if top in FORBIDDEN_FALLBACK_IMPORTS:
                            issues.append(
                                f"FORBIDDEN_FALLBACK_IMPORT in {p.name}:{node.lineno}: "
                                f"importing from '{node.module}' is disallowed."
                            )
        elif p.suffix in (".cu", ".cuh", ".cpp", ".h"):
            lint_res = lint_kernel_file(p)
            for item in lint_res:
                if item.severity == "ERROR":
                    issues.append(f"{p.name}:{item.line} [{item.rule}] {item.message}")

    if issues:
        return StageResult(
            "stage0_static",
            False,
            "SUBMISSION REJECTED — static gate failed: " + " | ".join(issues),
            details={"issues": issues},
        )
    return StageResult("stage0_static", True, "Static syntax, fallback-import, and safety lint passed.")


def check_sandwich_baseline(
    baseline_before_us: float,
    candidate_us: float,
    baseline_after_us: float,
    *,
    max_drift_pct: float = 8.0,
) -> StageResult:
    """Validate timing stability via before/after baseline bracketing (catches thermal/clock cheats)."""
    if baseline_before_us <= 0 or baseline_after_us <= 0 or candidate_us <= 0:
        return StageResult("stage4_timing", False, "Invalid non-positive timing measurement.")
    drift_pct = 100.0 * abs(baseline_after_us - baseline_before_us) / baseline_before_us
    mean_base = 0.5 * (baseline_before_us + baseline_after_us)
    speedup = mean_base / candidate_us
    if drift_pct > max_drift_pct:
        return StageResult(
            "stage4_timing",
            False,
            (
                f"INVALID TIMING: baseline drifted {drift_pct:.2f}% "
                f"(before={baseline_before_us:.2f}us, after={baseline_after_us:.2f}us > {max_drift_pct:.1f}% limit). "
                "Check GPU clocks, thermal throttling, or background interference."
            ),
            details={"drift_pct": drift_pct, "speedup": speedup},
        )
    return StageResult(
        "stage4_timing",
        True,
        f"Timing valid: candidate={candidate_us:.2f}us vs baseline={mean_base:.2f}us ({speedup:.2f}x, drift={drift_pct:.2f}%)",
        details={
            "baseline_before_us": baseline_before_us,
            "baseline_after_us": baseline_after_us,
            "candidate_us": candidate_us,
            "speedup": speedup,
            "drift_pct": drift_pct,
        },
    )


def run_opaque_holdout(
    holdout_fn: Callable[[], tuple[bool, str]],
) -> StageResult:
    """Stage 3: execute private holdout and deliberately redact diagnostics on failure."""
    ok, _internal_reason = holdout_fn()
    if ok:
        return StageResult("stage3_holdout", True, "PRIVATE HOLDOUT: PASS")
    # Never leak hidden shapes, indices, or error magnitudes back to the agent!
    return StageResult(
        "stage3_holdout",
        False,
        "PRIVATE HOLDOUT: FAIL (diagnostics intentionally redacted to prevent holdout probing).",
    )


def append_ledger(ledger_path: str | Path, report: PipelineReport, task_name: str) -> None:
    """Append an immutable JSONL record of a judge evaluation."""
    entry = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task": task_name,
        "passed": report.passed,
        "failed_stage": report.failed_stage,
        "candidate_sha256": report.candidate_sha256,
        "stages": [
            {"stage": s.stage, "passed": s.passed, "message": s.message, "details": s.details}
            for s in report.stages
        ],
    }
    p = Path(ledger_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
