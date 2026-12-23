---
name: c550-hardware
description: Hardware execution model, Wave64 MMA atoms, 64 KB LDS budgeting, 104-CU wave sizing, HBM vectorization, and safety guardrails for MetaX C550 (MACA) GPUs.
---

# MetaX C550 Hardware Skill

## Core Architecture Facts
- **Wavefront width**: **Wave64** (`warpSize == 64`, full mask `0xffffffffffffffffULL`). Never copy Warp32 shuffle masks verbatim from CUDA.
- **Compute units**: **104 CUs**. Target **≥ 208 CTAs** (2 full waves) for memory-bound kernels; avoid tail waves like 105–130 CTAs.
- **On-chip LDS**: **64 KB per CU**. Exceeding 64 KB fails launch; exceeding 32 KB caps residency to 1 CTA/CU. Target **≤ 20 KB** (`union` loop buffer + epilogue reduction buffer) for ≥ 3 CTAs/CU.
- **Matrix hardware**: Native **Wave64 `16×16×16` INT8 MMA** and **BF16 MMA** (`row = lane & 15`, `grp = lane >> 4`, 4 elements/lane). No native FP4 TensorCore — unpack INT4→INT8 via 4-op SWAR and INT8→BF16 via single-instruction `__builtin_mxc_byte_perm`.

## High-Yield Optimization Rules
1. **16-byte coalesced HBM access**: Scalar loads plateau around ~220–350 GB/s; `256`-thread CTAs using `uint4` (16B) loads/stores reach **1.1–1.36 TB/s**.
2. **Zero `__syncthreads()` in inner KV loops**: Assign 4 independent Wave64s to strided KV tiles with per-wave LDS; synchronize across waves only once in the epilogue.
3. **Fill `M=16` MMA rows**: For GQA `G ∈ {1, 2, 4, 8}` with `q_len >= 2`, pack `Q_PACK = 16 / G` consecutive causal queries into one `M=16` MMA tile (zero extra KV HBM traffic).
4. **HalfWave32 + NT-store for streaming states**: For `D=128` linear-attention states (`128×128`), map 32 lanes × 4 elements = 128 dims (zero-LDS reduction) and write state checkpoints with `__builtin_nontemporal_store` to avoid polluting L2.
5. **Clear stale runtime errors**: Always call `(void)mcGetLastError();` before kernel launch in `extern "C"` wrappers.
6. **Zero unbounded spin-waits**: Every device polling loop requires an explicit iteration cap or `clock64()` watchdog.

See [`reference/measured.md`](reference/measured.md) for empirically verified C550 ceilings.
