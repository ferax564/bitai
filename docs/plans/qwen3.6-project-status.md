# Qwen3.6 Project Status

Date: 2026-07-20

This is the canonical read-first status for the Qwen3.6 sparse-compute branch.
It summarizes the generated status artifacts without replacing them.

## Current State

| Area | Status |
|---|---|
| Local checkpoint | Verified Unsloth MLX q4 snapshot |
| Source label | `LOCAL_SOURCE_OK_UNTRUSTED` |
| Sparse label | `SPARSE_OK_AGAINST_LOCAL_SOURCE` |
| Compression gate | `WAITING_FOR_GOLDEN_TEACHER` |
| Compression allowed | `false` |
| Static pack generation | frozen |
| Returned teacher archive | not found locally |
| Path B warm decode (M3 Pro 18 GB, exact top-8) | **~37.3 tok/s** process-median (target ≥30) |
| Historical pre–device-lookup warm decode | 22.51 token/s median (artifact) |

The local checkpoint is:

```text
/Users/<user>/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/snapshots/6700c3e5bdeb050a379c8d2a4133f43f3647f20f
```

The verifier confirms the expected Qwen3.6/Qwen3.5-MoE shape: 40 layers,
hidden size 2048, 256 experts, 8 routed experts per token, separate lm head,
4-bit affine quantization, 5 safetensor shards, 1,930 weight-map entries, and
21,634,738,912 bytes of indexed tensor payload.

## What Works Locally

- Exact sparse execution under the 8 GiB RAM target works against the local
  untrusted MLX q4 source.
- Exact top-8 routed experts are never dropped in accepted local runtime paths.
- Missing selected top-8 experts are loaded exactly from the source tensors or
  exact extension cache.
- The exact runtime invariant smoke executes 3,520 / 3,520 selected expert
  slots, with zero missing and zero skipped slots, at 3,280,158,720 bytes peak
  RSS.
- The seven-prompt 32-token runtime matrix is complete for 35 / 35 exact
  policy cells and stays under the 8 GiB guard.
- The lowbit linear cache path preserves token IDs and route IDs across four
  local-source cases, with zero evictions and 5,423,906,816 bytes peak RSS.
- The selective MLX runner keeps the quantized core resident and pages every
  selected source-q4 expert row. After prompt-specific cold fill, Path B freezes
  resident experts into a compact per-layer bank and maps router expert ids to
  bank slots **on the GPU** (no per-layer host `asarray`). Three fresh-process
  runs on M3 Pro 18 GB (`--profile perf`, generate 8, warm_samples=5,
  `--target-tps 30`) measured **~37.3 tok/s** process-median of median warm
  inter-output decode (min median ~37.0), exact France greedy tokens (8/8),
  exact top-8 with zero bank fallback, ~6.25 GiB peak Metal and ~8.7 GiB peak
  RSS. Protocol and scope: `docs/plans/qwen3.6-path-b-30tps.md`.
- Historical pre–device-lookup artifact: 22.51 token/s median warm decode and
  11.85 token/s warm request including prefill
  (`docs/plans/qwen3.6-m3pro-mlx-sparse-10tps.json`). Saved-prefix token parity
  is established; cross-runtime route parity, bit-exact logits, hidden states,
  and unknown-prompt throughput are not claimed. Prefill remains I/O-heavy;
  single process only on 18 GB.

## What Is Still Blocked

These are not accepted results until a trusted teacher is imported and the
source-vs-teacher gate passes:

- pruning
- low-rank expert replacement
- block-sparse expert replacement
- missing-expert skipping
- finite prompt-cache dropping
- new K224/K256-style static compression packs
- quality claims about the local source path

Route mass, q4 code statistics, and prompt-local circuit traces are useful
cache and probe signals. They are not compression approval.

## Next Unblock

Use the external-teacher handoff bundle on a machine that can run the official
runtime:

```text
docs/plans/qwen3.6-golden-teacher-handoff.tar.gz
```

The readiness checker validates the bundle as present, AppleDouble-free, with
33 required members and no missing required files. Exact bundle bytes and
SHA-256 are recorded in `docs/plans/qwen3.6-golden-teacher-readiness.json` and
`docs/plans/qwen3.6-next-unblock.md`, which are kept outside the tarball to
avoid self-referential hash churn. The returned archive should be named:

```text
qwen3.6-official-golden-return.tar.gz
```

Import it from the BitAi repo root:

```bash
python3 tools/qwen_import_golden_return.py \
  --archive qwen3.6-official-golden-return.tar.gz
```

## Document Map

Read in this order:

| Purpose | File |
|---|---|
| This read-first status | `docs/plans/qwen3.6-project-status.md` |
| Human current assessment | `docs/plans/qwen3.6-current-assessment-2026-07-03.md` |
| Immediate unblock and import instructions | `docs/plans/qwen3.6-next-unblock.md` |
| Freeze rules and allowed/disallowed work | `docs/plans/qwen3.6-freeze-gate-audit.md` |
| Long local runtime ledger | `docs/plans/qwen3.6-current-working-path.md` |
| Prompt, circuit, and matrix readout | `docs/plans/qwen3.6-thinking-map-current.md` |
| Prompt behavior summary | `docs/plans/qwen3.6-prompt-behavior-current.md` |
| Original adapted plan | `docs/plans/2026-06-30-qwen3-6-35b-a3b-moe-compression.md` |

Machine-readable gates:

| Purpose | File |
|---|---|
| Current generated status | `docs/plans/qwen3.6-current-plain-status.json` |
| Objective gap audit | `docs/plans/qwen3.6-goal-gap-audit.json` |
| Teacher handoff readiness | `docs/plans/qwen3.6-golden-teacher-readiness.json` |
| Exact runtime invariant smoke | `docs/plans/qwen3.6-runtime-benchmark-smoke-current-invariant.json` |
| Path B ≥30 tok/s warm exact decode | `docs/plans/qwen3.6-path-b-30tps.md` |
| Historical 10+ tok/s sparse MLX benchmark | `docs/plans/qwen3.6-m3pro-mlx-sparse-10tps.json` |
| M3 Pro result vs public SOTA | `docs/plans/qwen3.6-m3pro-sota-assessment-2026-07-17.md` |
| Seven-prompt runtime matrix | `docs/plans/qwen3.6-runtime-benchmark-7prompt-32tok-autoextension-lowbitlinear1428.json` |
| Standard policy matrix coverage | `docs/plans/qwen3.6-standard-runtime-matrix-coverage.json` |

Artifact organization rule:

- `qwen3.6-current-*`: current status, ledgers, and policy gates
- `qwen3.6-runtime-*`: exact runtime benchmark artifacts
- `qwen3.6-standard-*` and `qwen3.6-matrix-*`: policy matrix and selector checks
- `qwen3.6-golden-*`: prompt IDs, handoff, readiness, and teacher import path
- `qwen3.6-ablate-*`, `qwen3.6-*-ablation-*`, `qwen3.6-*-lowrank-*`: local
  diagnostics only unless a later gate explicitly approves them

## Verification Commands

Regenerate the current generated status:

```bash
python3 tools/qwen_current_status.py \
  --out /tmp/qwen-status-check.json
```

Regenerate the objective gap audit:

```bash
python3 tools/qwen_goal_gap_audit.py \
  --out /tmp/qwen-gap-check.json
```

Verify the external-teacher handoff bundle:

```bash
python3 tools/qwen_current_status.py \
  --golden-teacher-readiness docs/plans/qwen3.6-golden-teacher-readiness.json \
  --out /tmp/qwen-readiness-check.json
```

Compression should still fail closed until the teacher archive is imported:

```bash
python3 tools/qwen_current_status.py --enforce-compression-gate
```
