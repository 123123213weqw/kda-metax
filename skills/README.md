# Hardware & Profiling Skills for MetaX C550

Each kernel optimization cell mounts these skills read-only:

| Skill | Purpose |
|---|---|
| [`c550-hardware`](c550-hardware/SKILL.md) | Wave64 execution, 104-CU grid sizing, 64 KB LDS budgeting, `16×16×16` INT8/BF16 MMA, 16B HBM coalescing, NT-stores, P2P safety |
| [`c550-profiling`](c550-profiling/SKILL.md) | `kda-metax diag` resource triage, C550 Roofline analysis, and Flame-Chase iteration playbook |

Keep each `SKILL.md` concise and actionable; place empirical measurements under `reference/`.
