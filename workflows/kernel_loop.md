# Standard C550 Kernel Design Loop (SOP)

1. **Read & Lock**: Read `AGENTS.md`, `skills/c550-hardware/SKILL.md`, `wiki/c550_kernel_wiki.md`, and `tasks/<task>/spec.md`. Never edit `reference.py` or `eval_task.py`.
2. **Design (`draft.md`)**: Write out grid dimensions (check 104-CU wave fill), Wave64 lane map, LDS byte budget (`<= 20 KB` target, `<= 64 KB` hard cap), and synchronization plan.
3. **Implement**: Build the `.cu` kernel using `atoms/` headers (or `mcTileLang` prototype), including `(void)mcGetLastError();` in every launcher.
4. **Static Gate**: Run `kda-metax lint` and `kda-metax diag`. Resolve all errors, spills, and LDS warnings before touching the GPU.
5. **GPU Guard + Locked Judge**: Run `kda-metax check-gpu`, then run `tasks/<task>/eval_task.py` (verifies NaN-poisoned outputs, randomized/corner shapes, precision tolerances, and CUDAGraph replay).
6. **Roofline Iteration**: Run `kda-metax roofline` on measured latencies. If a hypothesis fails (e.g., slower than baseline or high drift), log the falsification and revert cleanly.
7. **Update Wiki & Export**: Append verified C550 findings to `wiki/c550_kernel_wiki.md` and export the final clean kernel + unit test into the target serving engine.
