# kda-metax: Kernel Design Agents for MetaX C550 (MACA) GPUs

**`kda-metax`** is an open-source, agent-centric workflow and white-box diagnostic harness for researching, implementing, verifying, and tuning high-performance GPU kernels on **MetaX C550 (MACA / Wave64)** hardware.

Inspired by the compiler-agent co-design methodology of [NVlabs/kda](https://github.com/NVlabs/kda) (Kernel Design Agents), `kda-metax` brings structured agentic kernel engineering to the MetaX MACA ecosystem (`mxcc`, `mcTileLang`, `mcTLASS`), serving as a clean **kernel incubator** whose verified outputs can be exported directly into serving engines (such as vLLM / `kernvane-kernels` / FLA).

---

## Why `kda-metax`?

General-purpose coding agents struggle with GPU kernels when compilers behave like black boxes ("compiles or not" + opaque wall-clock timing). On MetaX C550 GPUs, the gap is even sharper:

- **Native Wave64 + `16×16×16` MMA geometry**: Porting NVIDIA Warp32 assumptions breaks lane mappings, shuffle masks, and MMA row utilization.
- **64 KB LDS ceiling & 104-CU wave quantization**: Silent register spills, >64 KB LDS overflows, or bad Split-K grids kill occupancy without raising runtime errors.
- **Safety matters on real clusters**: Unbounded device spin-waits or stale runtime allocator errors (`mcGetLastError() == 2` under 1M context) can wedge GPUs or poison launches.

`kda-metax` turns kernel optimization on MetaX C550 into a **white-box, tamper-evident engineering loop**:

```mermaid
flowchart LR
    A["Task Spec + Locked Ref<br/>(tasks/*)"] --> B["Hardware Skills + Wiki<br/>(skills/ + wiki/)"]
    B --> C["Agent Draft & Kernel<br/>(mxcc / mcTileLang)"]
    C --> D["Static Safety & mxcc Diag<br/>(VGPR / SGPR / LDS / Spill / Spin Lint)"]
    D --> E["GPU Guard + Anti-Hack Judge<br/>(mx-smi + NaN Poison + Corner Cases + CUDAGraph)"]
    E --> F["C550 Roofline Report<br/>(104 CU / HBM BW / MMA FLOPs)"]
    F -->|Iterate / Flame-Chase| C
    F -->|Promote Winner| G["Export Clean PR + Update Wiki"]
```

---

## Repository Structure

```text
kda-metax/
├── AGENTS.md                  # Mandatory agent contract (safety, anti-reward-hacking, SOP)
├── src/kda_metax/
│   ├── cli.py                 # CLI: check-gpu | lint | diag | roofline | verify
│   ├── gpu_guard.py           # Static unbounded spin-wait linter + mx-smi / [MXKW][E] guard
│   ├── mxcc_diag.py           # White-box mxcc resource parser (VGPR, SGPR, LDS, spills, occupancy)
│   ├── roofline.py            # MetaX C550 Roofline calculator & bottleneck classifier
│   └── judge.py               # Tamper-evident verifier (NaN-poisoned outputs, randomized/edge shapes, CUDAGraph)
├── atoms/                     # Reusable Wave64 C550 C++ headers
│   ├── arch.cuh               # Wave64 shuffles, HalfWave32 reductions, bounded watchdog helpers
│   ├── mma_atom.cuh           # Wave64 16x16x16 INT8 & BF16 MMA primitives
│   └── kv_quant_atom.cuh      # Symmetric INT4/INT8 SWAR & byte_perm register primitives
├── skills/                    # Read-only hardware & profiling skills for coding agents
│   ├── c550-hardware/         # Wave64, 104 CU, 64 KB LDS, MMA, HBM coalescing, P2P rules
│   └── c550-profiling/        # mxcc resource diagnostics & Flame-Chase bottleneck playbook
├── workflows/                 # Ralph Loop, Flame Chase & Goal workflow definitions
├── wiki/                      # Self-evolving C550 Kernel Performance & Safety Wiki
├── tasks/                     # Standardized operator wishlist with locked references & judges
│   ├── flash_kda_prefill/     # Task #1: C550 native CHUNK=16 two-stage K1+K2 FlashKDA prefill
│   ├── gdn_linear_attn/       # Task #2: Gated DeltaNet (GDN) linear attention prefill & decode
│   └── mx_gqa_k8v4_qpack/     # Task #3: Asymmetric K8V4 GQA + M=16 multi-Q packing
└── tests/                     # Fast CPU unit tests for diagnostics, safety linter & task references
```

---

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
```

### CLI Examples

```bash
# 1. Static safety lint (catches unbounded GPU spin-waits & missing mcGetLastError() clears)
kda-metax lint path/to/my_kernel.cu

# 2. White-box mxcc compilation diagnostic (VGPR, SGPR, LDS bytes, register spills, C550 occupancy)
kda-metax diag path/to/my_kernel.cu -I atoms/

# 3. Parse a saved mxcc/nvcc resource log offline (works on CPU laptops)
kda-metax diag --from-log build_resources.log

# 4. C550 Roofline bottleneck analysis
kda-metax roofline --bytes 134217728 --flops 536870912 --time-us 110.5 --dtype bf16

# 5. Live GPU health check before launching multi-GPU / CUDAGraph runs
kda-metax check-gpu
```

---

## Operator Wishlist (`tasks/`)

| Task | Operator | Target Workload | Key C550 Opportunity |
|---|---|---|---|
| [`flash_kda_prefill`](tasks/flash_kda_prefill/spec.md) | Chunkwise Kimi Delta Attention (`chunk_kda`) | Hybrid 1M-context KDA+MLA models | `CHUNK=16` aligns 1:1 with Wave64 `16×16×16` BF16 MMA; K1/K2 split eliminates 104-CU starvation |
| [`gdn_linear_attn`](tasks/gdn_linear_attn/spec.md) | Gated DeltaNet (`GDN`) Prefill & Decode | 48-layer hybrid linear-attention models | HalfWave32 state recurrence + NT-store + chunkwise MMA prefill |
| [`mx_gqa_k8v4_qpack`](tasks/mx_gqa_k8v4_qpack/spec.md) | Asymmetric K8V4 Paged GQA + `QPack` | Long-context GQA (`D=128/256`) | 2.46× KV capacity, Hybrid INT8+BF16 MMA, M=16 empty-row multi-Q packing |

---

## Safety & Anti-Reward-Hacking Principles

See [`docs/anti-cheating-judge.md`](docs/anti-cheating-judge.md) for the full 5-stage defense architecture inspired by `NVlabs/kda`:

1. **Zero unbounded GPU spin-waits**: Every polling loop in device code must carry a bounded iteration or `clock64()` watchdog (`kda-metax lint` enforces this statically).
2. **Tamper-evident manifest & Stage 0 gate**: `kda-metax lock-task` / `verify-manifest` locks reference & judge files via SHA-256; `kda-metax stage0` blocks forbidden library-fallback imports (`flash_attn`, `fla`, `triton`, `vllm`) and static safety violations before touching a GPU.
3. **Per-output calibrated verification**: `output` and `final_state` are verified independently with dual `allclose + max_rel_l2` bounds, optional `scale_atol_by_rms`, NaN-poisoned output buffers, and read-only input SHA-256 checksums.
4. **Opaque holdout + Perturbed Replay + Sandwich Baseline**: Private holdouts return redacted PASS/FAIL only; Stage 4 verifies in-place mutated inputs on the same captured CUDAGraph/callable and checks before/after baseline drift.
5. **Stop on driver warnings**: Any `[MXKW][E]` queue warning or `Not Available` GPU state aborts execution immediately.

---

## License

Apache License 2.0. See [LICENSE](LICENSE).
