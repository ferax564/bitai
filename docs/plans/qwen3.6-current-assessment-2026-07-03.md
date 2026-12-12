# Qwen3.6 Current Assessment

Date: 2026-07-03

This is the current working assessment for the Unsloth MLX 4-bit
`Qwen3.6-35B-A3B` path.

Read `docs/plans/qwen3.6-project-status.md` first for the compact status,
document map, and verification commands. This file remains the human assessment
snapshot used by the golden-teacher handoff bundle.

## State

- Exact low-RSS sparse runtime works locally.
- The local Unsloth MLX q4 snapshot is now verified by status tooling: expected
  Qwen3.6/Qwen3.5-MoE architecture, 40 layers, hidden size 2048, 256 experts,
  8 routed experts per token, separate lm head, q4 affine quantization, 5
  safetensor shards, and 1,930 weight-map entries.
- Plain-RMSNorm local source-q4 execution is plausible, but still untrusted.
- Native q4 expert execution is integrated and fidelity-safe.
- Layer-level native MoE exists behind `--native-moe-layer`, but remains
  experimental and off by default because the longer 8-token comparison still
  favors the per-expert native q4 path.
- Exact hot-missing extension packs are runtime cache artifacts only, not
  compression. Current status now verifies that the named extension pack exists,
  its manifest points back to the exact extension-only plan, and its plan keeps
  `compression_approved=false`.
- Compression, pruning, low-rank replacement, block-sparse replacement, and
  missing-expert skipping remain closed until the trusted-teacher gate passes.

Current labels:

```text
LOCAL_SOURCE_OK_UNTRUSTED
SPARSE_OK_AGAINST_LOCAL_SOURCE
WAITING_FOR_GOLDEN_TEACHER
```

## Current Exact Runtime Evidence

- Full sparse fidelity artifact:
  `docs/plans/qwen3.6-rmsnorm-plain-k192-load-missing-fidelity.json`
- Status artifact:
  `docs/plans/qwen3.6-current-plain-status.json`
- Exact runtime invariant smoke:
  `docs/plans/qwen3.6-runtime-benchmark-smoke-current-invariant.json`
- Project status and document index:
  `docs/plans/qwen3.6-project-status.md`
- Seven-prompt 32-token benchmark:
  `docs/plans/qwen3.6-runtime-benchmark-7prompt-32tok-autoextension-lowbitlinear1428.json`
- Lowbit qlinear cache summary:
  `docs/plans/qwen3.6-auto-schedule-cache-policy-lowbit-linear-cache1536-summary.json`
- Exact hot-missing extension pack:
  `generated_packs/qwen3.6-runtime-hot-missing-extension256-routed`
- Exact hot-missing extension plan:
  `docs/plans/qwen3.6-runtime-hot-missing-extension256-plan.json`

The full local sparse-fidelity gate now passes all three raw prompts with
`exact_topk_invariant` enabled:

| Prompt | Selected/exact routed slots | Missing/skipped | Final hidden rel L2 |
|---|---:|---:|---:|
| `The capital of France is` | 1,600 / 1,600 | 0 / 0 | ~1.07e-6 |
| `The quick brown fox` | 1,280 / 1,280 | 0 / 0 | ~1.29e-6 |
| `2 + 2 = ` | 1,920 / 1,920 | 0 / 0 | ~1.28e-6 |

Peak RSS for that fidelity run was 1,669,316,608 bytes.

The current exact runtime invariant smoke executes 3,520 / 3,520 selected routed
expert slots, with zero missing and zero skipped slots, and peaks at
3,280,158,720 bytes RSS. This is exact local runtime evidence only; it does not
open the compression gate.

The exact extension pack currently contains 151 hot K192-missing source-fallback
expert slots across 40 layers. Its manifest reports 309,133,312 bytes of tensor
payload and is accepted only as exact runtime-cache data.

The lowbit qlinear cache summary is now first-class status evidence. It covers
four exact local-source cases, preserves token IDs and route IDs, keeps zero
linear-cache evictions, and peaks at 5,423,906,816 bytes RSS.

## Next Work

1. Import a trusted native MLX or official teacher archive.
2. Compare plain-RMSNorm local source against that teacher.
3. Re-run exact sparse fidelity under the winning norm mode.
4. Use the seven-prompt 32-token benchmark after runtime changes.
5. Continue kernel/data-path work only in exact mode.

## Compression Freeze

Still blocked until the teacher gate passes:

- new K224/K256-style static compression packs
- missing-expert skipping as an accepted mode
- low-rank replacement
- block-sparse replacement
- finite prompt-cache dropping
- pruning or merged-expert claims

Allowed while blocked:

- exact source fallback
- exact runtime cache scheduling
- exact extension packs
- native q4 kernel profiling
- route/matrix analysis labeled as future teacher-gated evidence
