# Operator Wishlist (`tasks/`)

Each task directory contains a locked specification (`spec.md`), reference math (`reference.py`), and tamper-evident evaluation judge (`eval_task.py`). Agents must never modify locked task files during optimization.

| Task | Status | Target Architecture | Notes |
|---|---|---|---|
| [`flash_kda_prefill`](flash_kda_prefill/spec.md) | **Open (P0)** | MetaX C550 (`D=128`) | Native `CHUNK=16` two-stage K1+K2 `chunk_kda` replacing Triton prefill |
| [`gdn_linear_attn`](gdn_linear_attn/spec.md) | **Open (P1)** | MetaX C550 (`D=128`) | Gated DeltaNet prefill + decode fusion (for 48-layer hybrid models) |
| [`mx_gqa_k8v4_qpack`](mx_gqa_k8v4_qpack/spec.md) | **Reference** | MetaX C550 (`D=128/256`) | Asymmetric K8V4 paged KV + `M=16` multi-Q packing |
