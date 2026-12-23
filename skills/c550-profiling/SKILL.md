---
name: c550-profiling
description: White-box compiler resource diagnostics, C550 Roofline triage, and iterative Flame-Chase optimization workflow.
---

# MetaX C550 Profiling & Diagnosis Skill

## Step 1: White-Box Compiler Check (Before Benchmarking!)
Run `kda-metax lint` and `kda-metax diag` on every revision:
```bash
kda-metax lint kernel.cu
kda-metax diag kernel.cu -I atoms/
```
Fix in strict priority order:
1. **`NO_UNBOUNDED_SPIN` / `LDS_OVERFLOW` (>64 KB)**: Must be zero before launching on GPU.
2. **`REGISTER_SPILL` (`spill > 0` or `scratch > 0`)**: Spilling kills throughput immediately—stage `q_i8` in LDS (for `D=256`), reduce live accumulators, or reuse prefetch registers.
3. **`LOW_LDS_OCCUPANCY` (>32 KB)**: Use a `union` between main-loop KV buffer and epilogue reduction buffer, and reduce epilogue in 2-tile passes.

## Step 2: Roofline Bottleneck Classification
Compute exact HBM bytes and FLOPs and run:
```bash
kda-metax roofline --bytes <B> --flops <F> --time-us <T> --dtype bf16
```
- **`LATENCY_OR_OCCUPANCY_BOUND` (`<25 us`, low util)**: Fuse adjacent kernels into a megakernel, verify CUDAGraph capture, or split along K/V to reach ≥ 104–208 CTAs.
- **`MEMORY_BOUND` (`<75%` practical BW)**: Switch to 16B `uint4` loads/stores, 256-thread CTAs, NT-stores for non-reused outputs, or reduce bytes moved (lower-bit KV/state, sliding-window trim, `QPack`).
- **`COMPUTE_BOUND`**: Check MMA row fill (`M=16` utilization), replace multi-op unpacks with SWAR + `__builtin_mxc_byte_perm`, and fold scales into `P` instead of `V`.

## Step 3: Anti-Reward-Hacking Benchmark Protocol
- Warm up ≥ 10 iterations, time ≥ 50–100 iterations with GPU events (`torch.cuda.Event(enable_timing=True)`), report median latency.
- Always compare against a real baseline on the **same GPU** and verify **NaN-poisoned locked judge PASS** on the exact timed binary.
