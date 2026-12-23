# Agent Workflows for `kda-metax`

`kda-metax` supports three structured agent iteration patterns modeled after [NVlabs/kda](https://github.com/NVlabs/kda):

| Workflow | Pattern | Best For |
|---|---|---|
| **Goal Loop** | Single agent iterates `draft → diag → verify → roofline` until acceptance criteria pass | Bringing up a brand-new C550 kernel from scratch |
| **Ralph Loop** | Fresh agent session each round reading workspace files + updated `wiki/c550_kernel_wiki.md` | Breaking out of local minima without context rot |
| **Flame Chase** | Alternating two agent roles (e.g., Architect vs Optimizer) on the same workspace + locked judge | Pushing an already-correct kernel toward C550 Roofline ceilings |

See [`kernel_loop.md`](kernel_loop.md) for the exact step-by-step operating procedure.
