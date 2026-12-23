# Anti-Cheating Judge Architecture (`kda-metax` v0.2)

Inspired by [NVlabs/kda](https://github.com/NVlabs/kda) (`docs/designing-judges.md` and `docs/kernel-acceptance.md`), `kda-metax` treats every candidate kernel as untrusted until it clears **five fail-fast stages**.

## Five-Stage Defense Pipeline

| Stage | What It Checks | Cheats Defeated |
|---|---|---|
| **0 · Static & Manifest Gate** | Verifies `manifest.sha256` on locked task files; AST-parses Python candidates; blocks forbidden fallback library imports (`flash_attn`, `fla`, `triton`, `vllm`); runs `kda-metax lint` on `.cu/.cuh` | Tampering with reference/judge; wrapping vendor libraries as "custom kernels"; unbounded device spin-waits |
| **1 · Smoke Test** | Minimal public workload | Fast rejection before burning GPU time |
| **2 · Public + Untimed Stress Probes** | All public shapes + synthetic probes (correlated repeated keys, `g=0`, `g=-5`, all-zeros), **NaN-poisoned outputs**, **independent `per_output` verification**, and **read-only input SHA-256 checksums** | Unstable matrix inversions, partial tail writes, masking small-tensor errors inside large tensors, in-place input corruption |
| **3 · Opaque Private Holdout** | Randomized OS-entropy seeds + random non-aligned lengths (`run_opaque_holdout`), **redacting detailed diagnostics on failure** | Memorizing fixed seeds/shapes or probing hidden test cases via error feedback |
| **4 · Isolated Timing + Perturbed Replay** | Before/after sandwich baseline drift check (`check_sandwich_baseline`); **in-place input mutation + NaN-poisoned replay** (`verify_perturbed_replay`) in both eager and CUDAGraph modes; immutable JSONL ledger | Output caching, pointer-reuse shortcuts, hardcoded CUDAGraph constants, thermal/clock drift |

## Calibrated Per-Output Verification Rules

- **Never pool errors across tensors**: `output` and `final_state` are checked independently via `verify_per_output`.
- **Always pair elementwise + relative L2 checks**:
  - On small reference values (`0.01`), returning all zeros passes `atol=0.05` but fails `rel_l2 = 1.0`.
  - On 1,024 elements, one huge outlier (`0.51`) has small `rel_l2` (`1.59%`) but fails elementwise `match_rate`.
  - For tiny gradients (e.g. RMS `1e-4`), enable `scale_atol_by_rms=True`.
- **Top-K uniqueness**: `verify_topk_indices(..., require_unique=True)` catches duplicate-column cheats.
