# AGENTS.md — Engineering Contract for `kda-metax`

This repository is designed for autonomous and human-in-the-loop **Kernel Design Agents** targeting **MetaX C550 (MACA / Wave64)** GPUs. Every agent operating in a task workspace MUST follow these rules without exception.

---

## 1. Non-Negotiable Hardware Safety Guardrails

1. **No unbounded GPU spin-waits**: Never write raw `while (...) {}` polling loops inside `__global__` or `__device__` kernels. Every spin loop MUST include a bounded iteration counter or `clock64()` watchdog that sets an error flag and exits cleanly. Run `kda-metax lint <file.cu>` before compiling.
2. **Pre-run & post-run GPU health check**: Run `kda-metax check-gpu` (or `mx-smi --show-process`) before launching GPU runs.
3. **Immediate stop on driver warnings**: If logs contain `[MXKW][E] ioctl create queue block timeout`, `mxc_queue_acquire failed`, or any GPU showing `Not Available` in `mx-smi`, stop immediately and report the state—never retry or stack processes.
4. **Clear stale runtime errors**: Every `extern "C"` kernel launcher MUST call `(void)mcGetLastError();` prior to kernel launch so recovered PyTorch caching-allocator OOM retries (`rc=2`) cannot poison subsequent launches.
5. **Coherent P2P allocations**: Cross-GPU MetaXLink P2P signal buffers MUST use `mcExtMallocWithFlags(..., mcDeviceMallocFinegrained)` rather than coarse-grained `cudaMalloc`.
6. **Staged bring-up**: Validate in order: (a) 1-GPU static lint + `mxcc` resource diag, (b) 1-GPU locked judge (randomized + corner cases + NaN-poisoned outputs), (c) CUDAGraph capture & bit-exact replay, (d) multi-GPU scale-out.

---

## 2. Anti-Reward-Hacking Rules

- **NEVER modify `tasks/<task>/reference.py`, `tasks/<task>/eval_task.py`, or `src/kda_metax/judge.py`** during an optimization run.
- **Always poison output tensors with `NaN`** prior to kernel execution to verify every active output element is written.
- **Always validate boundary shapes**: odd sequence lengths, non-multiples of `block_size`/`16`, `seq_len == 0` padded slots, scrambled `block_table` indices, and empty Split-K partitions.
- **Report accuracy honestly**: Record `max_abs_err`, `rel_l2_err`, and `cosine_similarity` alongside latency and Roofline utilization.

---

## 3. Standard Kernel Design Loop (SOP)

1. **Read context**: Read `skills/c550-hardware/SKILL.md`, `skills/c550-profiling/SKILL.md`, `wiki/c550_kernel_wiki.md`, and `tasks/<task>/spec.md`.
2. **Write `draft.md`**: Document the tiling, Wave64 lane mapping, LDS budget (`<= 64 KB`), and synchronization plan before coding.
3. **Static check**: Run `kda-metax lint` and `kda-metax diag` — eliminate register spills and LDS overflows (`> 32 KB` warns, `> 64 KB` fails) before microbenchmarking.
4. **Correctness first**: Pass 100% of the locked judge (including CUDAGraph capture & replay) before tuning speed.
5. **Roofline-guided iteration**: Use `kda-metax roofline` to classify memory-bound vs compute-bound regimes and target the actual bottleneck.
6. **Wiki hygiene**: Record verified C550 discoveries (with hardware evidence) in `wiki/c550_kernel_wiki.md` and prune invalidated hypotheses.
