# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for `kda_metax.gpu_guard` static linter and mx-smi/log parsers."""

from __future__ import annotations

from kda_metax.gpu_guard import (
    lint_kernel_source,
    parse_mx_smi_output,
    scan_driver_logs,
)


def test_lint_catches_unbounded_spin_and_missing_error_clear():
    bad_src = """
    __global__ void bad_barrier(volatile int* flag) {
      while (*flag == 0) {}
    }

    extern "C" int launch_bad(void* flag, mcStream_t s) {
      bad_barrier<<<1, 64, 0, s>>>(reinterpret_cast<volatile int*>(flag));
      return static_cast<int>(mcGetLastError());
    }
    """
    issues = lint_kernel_source(bad_src)
    rules = {i.rule for i in issues}
    assert "NO_UNBOUNDED_SPIN" in rules
    assert "CLEAR_STALE_LAST_ERROR" in rules


def test_lint_accepts_bounded_watchdog_and_error_clear():
    good_src = """
    __global__ void safe_barrier(volatile int* flag, int* err) {
      int64_t t0 = clock64();
      int iters = 0;
      while (*flag == 0) {
        if (++iters > 100000 || (clock64() - t0) > 500000000LL) {
          *err = 1;
          return;
        }
      }
    }

    extern "C" int launch_safe(void* flag, void* err, mcStream_t s) {
      (void)mcGetLastError();
      safe_barrier<<<1, 64, 0, s>>>(
          reinterpret_cast<volatile int*>(flag),
          reinterpret_cast<int*>(err));
      return static_cast<int>(mcGetLastError());
    }
    """
    issues = lint_kernel_source(good_src)
    assert issues == []


def test_scan_driver_logs_and_mx_smi_parser():
    log = """
    INFO starting worker
    [MXKW][E] ioctl create queue block timeout
    mxc_queue_acquire failed rc=-110
    """
    alerts = scan_driver_logs(log)
    assert len(alerts) == 2
    assert alerts[0].pattern == "MXKW_QUEUE_TIMEOUT"
    assert alerts[1].pattern == "MXC_QUEUE_ACQUIRE"

    healthy_smi = """
    Attached GPUs : 8
    |  no process found |
    """
    rep = parse_mx_smi_output(healthy_smi)
    assert rep.ok
    assert rep.available_gpus == 8
    assert rep.active_processes == 0

    wedged_smi = """
    Attached GPUs : 8
    GPU#3 MXC550 Not Available
    """
    rep2 = parse_mx_smi_output(wedged_smi)
    assert not rep2.ok
    assert len(rep2.unavailable_gpus) == 1
