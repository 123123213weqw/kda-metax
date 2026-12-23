# Task: `gdn_linear_attn` — MetaX C550 Gated DeltaNet Prefill & Decode

## Objective
Build native MetaX C550 (`mxcc` / `mcTileLang`) fused kernels for **Gated DeltaNet (GDN)** linear-attention layers (`D_k = D_v = 128`, scalar per-head decay $g_t \in \mathbb{R}$, learning rate $\beta_t \in (0,1)$), targeting modern 48-layer hybrid GDN+GQA models.

## Key C550 Opportunities
- **Decode (`T = 1..8`)**: Single-launch 3-in-1 megakernel (conv1d + L2Norm + GDN recurrence + RMSNormGated) using HalfWave32 (`32 × 4 = 128`), BF16/FP32 `h_state`, and `__builtin_nontemporal_store`.
- **Prefill (`chunk_gdn`)**: `CHUNK = 16` or `32` two-stage K1+K2 chunkwise recurrence mapped cleanly onto Wave64 `16×16×16` BF16 MMA.

## Acceptance Criteria
- Zero `kda-metax lint` errors, zero register spills, `LDS <= 32 KB`.
- `cosine_sim >= 0.999` vs FP32 reference across `T ∈ {1, 7, 16, 65, 513}`, NaN-poisoned outputs, and bit-exact CUDAGraph replay.
