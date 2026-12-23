# MetaX C550 Self-Evolving Kernel Wiki

> Living engineering knowledge base. Only record **hardware-verified** patterns, measurements, and falsified hypotheses. Prune anything invalidated by newer measurements.

---

## Verified Wins on MetaX C550

### 1. Wave64 `union` LDS Reuse Prevents 64 KB Overflow
- **Problem**: Separate loop KV buffers + epilogue reduction arrays easily exceed 64 KB LDS for `D=256` (e.g., 84 KB overflow).
- **Fix**: Place loop buffer and epilogue reduction buffer in a C++ `union`, and run the epilogue wave merge in 2-tile passes (`o[4][16][32]` = 8 KB). Drops LDS to **9.5 KB (`D=128`)** and **18.5 KB (`D=256`)**, unlocking 3–6 CTAs/CU.

### 2. 16B `uint4` Vectorization Unlocks >1.3 TB/s HBM Bandwidth
- Scalar per-token gather/dequant kernels stall around `~350 GB/s`.
- Moving to 256-thread CTAs (`16` tokens/CTA for `D=128`, `8` for `D=256`), caching binary-search `block_table` lookups once per token in LDS, and writing `uint4` (16B) BF16 outputs pushes bandwidth to **`1,070–1,356 GB/s` (3.1×–3.9× speedup)**.

### 3. `M=16` Empty-Row `QPack` Beats Both Scalar Fused and BF16 FA2 on `q=2..16`
- For GQA `G ∈ {1, 2, 4, 8}`, packing `Q_PACK = 16 / G` consecutive causal queries into one `M=16` MMA tile shares 100% of KV HBM traffic across all packed queries.
- **Guardrail**: Strictly gate `QPack` to `q >= 2`; at `q == 1`, keep the specialized single-Q `mma128/256` kernel (QPack adds packing overhead at `q == 1` and regresses `0.60×–0.81×`).
- **CUDAGraph padding safety**: Never clamp `prefix_lens = seq_lens - q_len` to `0`; allow negative `prefix_lens` for dummy `seq_len == 0` padded requests and early-return zeros inside the kernel without touching `block_table`.

### 4. Exact `rintf` Rounding for Bit-Exact Vectorized Quantization
- Using custom `floorf(v + 0.5f)` / `ceilf(v - 0.5f)` diverges on `.5` tie cases vs `rintf()` (round-to-nearest-even). Standardize on `rintf()` in both scalar and vectorized write paths for **0-byte bit-exact** parity.

### 5. Single-Launch 3-in-1 KDA Megakernel Beats Split-V Across All `B=1..32` for BF16 State
- With `--mamba-ssm-cache-dtype bfloat16`, loading `h0` via coalesced `uint2` (8B) into FP32 registers, running all `T=1..8` MTP steps in FP32 registers, and writing checkpoints via BF16 NT-stores (`__builtin_nontemporal_store`) is both **1.05×–1.19× faster than FP32** and **6.5× lower 512-step drift** than per-step BF16 round-trips.
- Single-launch `mk3in1` beats 2-kernel `splitv` even at `B=1, T=4` (`34.7 us` vs `39.9 us`) and by **2.08×–2.74×** at `B=4..8`.

### 6. Stale Runtime Error Clearing Under 1M-Context Allocator Retries
- Under 1M-token prefills, PyTorch's caching allocator triggers recoverable `mcMalloc` OOM retries (`rc=2`) that leave a sticky error in `mcGetLastError()`.
- Every `extern "C"` kernel launcher MUST call `(void)mcGetLastError();` before kernel launch so the post-launch check reflects only that kernel.

---

## Falsified Hypotheses (Do Not Repeat)

- **Pure-NoPE BF16-Q MLA Prefill Micro-Kernel**: Tested fusing BF16-Q against INT4 MLA cache vs existing sparse decode kernel; yielded `0.93×–0.99×` (no speedup) and only `+0.000006` cosine gain. Keep existing sparse decode + single-segment Bitmap-MHA instead.
- **Unrestricted Multi-Segment Bitmap-MHA at 1M Context**: When sparse retrieval spans multiple segments (`n_uniq > seg_k`), union-bitmap prefill hits a `~6×` slowdown cliff. Strictly gate to `n_uniq <= seg_k`.
