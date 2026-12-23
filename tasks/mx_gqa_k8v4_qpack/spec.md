# Task: `mx_gqa_k8v4_qpack` — Asymmetric K8V4 Paged GQA + `M=16` QPack (Reference Task)

## Summary
Reference benchmark task documenting the MetaX C550 **MX-GQA-K8V4** design:
- **Layout**: Single-slot 16B-aligned `[num_blocks, block_size, H_kv, slot_bytes]` (`208 B` @ `D=128`, `416 B` @ `D=256`, **2.46× HBM capacity** vs BF16).
- **Compute**: Hybrid Wave64 `16×16×16` INT8 MMA (`Q@K^T`) + BF16 MMA (`P@V` with SWAR INT4 unpack + `byte_perm` INT8→BF16 exact conversion + folded `v_scale`).
- **Multi-Q Packing (`QPack`)**: For `G ∈ {1, 2, 4, 8}` and uniform `q_len >= 2`, packs `Q_PACK = 16 / G` causal queries into `M=16` MMA rows with unioned `9.5 KB / 18.5 KB` LDS.
- **Sliding-Window Dequant Trim**: Optional `req_win_start` skips out-of-window blocks before `1.36 TB/s` vectorized `uint4` dequant.
