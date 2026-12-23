# Task: `flash_kda_prefill` — MetaX C550 Native `CHUNK=16` Two-Stage KDA Prefill

## 1. Objective
Implement a native MetaX C550 (`mxcc` / `mcTileLang`) forward kernel for chunkwise **Kimi Delta Attention (`chunk_kda`)** at `K = V = 128`, replacing the multi-kernel Triton `CHUNK=64` prefill path used in hybrid KDA+MLA long-context models.

## 2. Mathematical Specification
Given inputs for sequence length $T$ (or varlen `cu_seqlens`), $H$ heads, head dim $D = 128$:
- Queries $q_t \in \mathbb{R}^{D}$, Keys $k_t \in \mathbb{R}^{D}$, Values $v_t \in \mathbb{R}^{D}$ (BF16)
- Per-dimension log-decay gate $g_t \in \mathbb{R}^{D}$ (BF16, bounded below by `lower_bound = -5.0`, already log-domain decay $\le 0$)
- Scalar learning rate $\beta_t \in (0, 1)$ (BF16)
- Optional initial state $S_0 \in \mathbb{R}^{D \times D}$ (FP32 or BF16), scale $s = D^{-1/2}$

Exact token-by-token recurrence in FP32 (for $t = 0, \dots, T-1$):
$$S_t = \mathrm{diag}(\exp(g_t))\, S_{t-1} + \beta_t\, k_t \left(v_t - S_{t-1}^\top (\exp(g_t) \odot k_t)\right)^\top$$
(equivalently with state shape `[V, K]`: $H_t = H_{t-1} \odot \exp(g_t) + \beta_t (v_t - (H_{t-1} \odot \exp(g_t)) k_t) k_t^\top$, and output $o_t = s \cdot H_t q_t$).

## 3. Recommended C550 Hardware Architecture (Inspired by FlashKDA)
- **`CHUNK = 16`** (1:1 aligned with MetaX C550 Wave64 `16×16×16` BF16 MMA!):
  - Keeps $\exp(\mathrm{cumsum}(g))$ safely within BF16 range under `lower_bound = -5`.
  - $16 \times 16$ unit-lower-triangular inversion via forward substitution / Neumann series fits entirely in registers/LDS.
- **Two-stage K1 + K2 split** (prevents 104-CU starvation when $B=1, H=8$):
  - **K1 (Token-Parallel, `Grid = (num_total_chunks, H)`)**: Gate cumsum (base-2 `exp2f`), intra-chunk $A$ & $M_{qk}$ construction, $16\times 16$ triangular solve → produces WY factors $w_c, u_c$. Saturates all 104 CUs at long context!
  - **K2 (Head-Parallel, `Grid = (N, H)`)**: Runs chunk-by-chunk state recurrence keeping $H \in \mathbb{R}^{128 \times 128}$ in **FP32 registers** across all chunks, uses Wave64 `16×16×16` BF16 MMA for chunk updates/outputs, and writes final state via coalesced `uint2` BF16 (or `float4` FP32) NT-store.

## 4. Acceptance Criteria (Locked Judge)
- **Safety**: `kda-metax lint` returns 0 errors; `kda-metax diag` shows `lds <= 64 KB` and `spills == 0`.
- **Corner cases**: `T ∈ {1, 7, 16, 17, 63, 64, 129, 513}`, varlen `cu_seqlens` mixing `T=1, 15, 16, 33`, non-zero `initial_state`, both `FP32` and `BF16` final state, and **NaN-poisoned output buffers**.
- **Accuracy** (vs FP32 `reference.py`): `cosine_sim >= 0.999`, `rel_l2_err <= 2e-2`, `max_abs_err <= 2.5e-2`.
- **Performance target**: **≥ 2.0×** faster than Triton `chunk_kda` on C550 at `H=8, D=128, T ∈ {4096, 32768, 131072}`.
