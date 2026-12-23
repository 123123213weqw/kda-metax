# Empirically Measured MetaX C550 Baselines

Reference numbers observed across native `mxcc` kernels on MetaX C550 (104 CUs, Wave64, 64 KB LDS):

| Regime / Primitive | Observed C550 Performance | Key Enabler |
|---|---|---|
| Scalar per-token gather/dequant | ~220–349 GB/s | Poor coalescing & CTA overhead |
| Vectorized `uint4` (16B) 256-thread dequant | **1,070–1,356 GB/s** | 16B coalesced stores, LDS-cached block lookup, 8–16× fewer CTAs |
| Vectorized `uint4` (16B) online K8V4 write | **509–605 GB/s** | 4-lane warp amax (2 shuffles), `uint2` K + `uint32` V stores |
| 4-Wave64 Hybrid I8+BF16 MMA Decode (`D=128`) | **9.75 KB LDS**, 0 loop `__syncthreads()` | `union` K/V/epilogue LDS + register-reused next-tile prefetch |
| `M=16` Empty-Row `QPack` (`G=2/4/8, q=2..16`) | **1.5×–6.5×** vs scalar fused; beats BF16 FA2 on `q=5..16` | Shared KV tile loads across `16/G` queries + `byte_perm` V unpack |
| KDA 3-in-1 BF16 Megakernel (`H=8, D=128, MTP T=4`) | **35.0 us @ B=4**, **43.5 us @ B=8**, **143.8 us @ B=32** | Single launch, `uint2` BF16 state load/NT-store, FP32-register inner loop |
| Sliding-window `dequant_kv` trim (`W=4096 @ 512K`) | **11.6×–24.5×** faster, **126×** less temp HBM | `req_win_start` trims out-of-window blocks before dequant |
