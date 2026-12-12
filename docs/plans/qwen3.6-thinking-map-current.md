# Qwen3.6 Current Thinking Map

Date: 2026-07-03

Scope: local Unsloth MLX 4-bit exact sparse runtime only. This is not official
teacher evidence and not compression approval.

## Evidence

- Runtime/readout: `docs/plans/qwen3.6-prompt-behavior-current.md`
- Circuit ledger: `docs/plans/qwen3.6-current-circuit-ledger.json`
- Last-token route overlap:
  `docs/plans/qwen3.6-runtime-benchmark-7prompt-last-token-route-overlap.json`
- Shared-ish matrix summary:
  `docs/plans/qwen3.6-last-token-sharedish-top5-matrix-summary.json`
- K192-missing matrix summary:
  `docs/plans/qwen3.6-last-token-missing-top5-matrix-summary.json`
- Gate/status: `docs/plans/qwen3.6-current-plain-status.json`

## What Fires

Each final generated token activates 320 routed expert slots:
40 layers times 8 routed experts.

Across the seven prompt families, the last-token union is 1,920 unique
layer/expert slots. No slot appears in all seven prompts. K192 covers 1,570
slots, while 350 slots still come from exact source or extension fallback.

The strongest shared-ish anchor is `16:130`, seen in 6 of 7 prompts. It is a
cache/protection anchor, not a pruning target.

The strongest K192-missing final-token slots are `16:231`, `21:9`, `14:104`,
`6:187`, and `29:232`. Slots `14:104` and `6:187` are future block-sparse probe
leads only after the teacher gate opens.

## What The Matrices Say

The reused and missing expert matrices look dense, not trivially compressible:

- q4 zero-code fraction: about 1.85% to 1.90%
- q4 code entropy: about 3.69 to 3.72 bits
- rank-128 energy: about 0.44 to 0.58
- rank-256 energy: about 0.72 to 0.81

This makes route mass useful for exact cache scheduling, but weak evidence for
low-rank replacement, block-sparse replacement, or pruning.

How to read those stats:

- low zero-code fraction means the q4 codes are broadly occupied; this is not a
  sparse matrix in the simple zero-skipping sense
- high q4 entropy means the packed weights still carry varied information; a
  smaller codebook or naive pruning would need fidelity proof
- weak rank-128/rank-256 energy means low-rank replacement is not an obvious
  safe default for these hot slots
- local low-RMS block hints on `14:104` and `6:187` are probe leads only; they
  are not zero masks and not accepted block-sparse replacements

## Prompt-Local Circuits

`raw_france_adjective_iconic_vs_rich`:
layer-22 expert `181` supports the `iconic` continuation. Layer-31 expert `8`
acts as a prompt-local counter-feature leaning toward `rich`; dropping it can
rescue the `iconic` margin after the upstream perturbation. Both stay protected
exactly when selected.

`tool_json_cache_hotspots`:
repeated tool-prompt slots are cache and prefetch signals. They are not pruning
signals because ablations still move logits enough to fail the current gate.

`late_lowweight_batch_pruning_probe`:
late low-weight expert skipping has prompt counterexamples. It remains rejected
as a general policy.

## Current Lesson

The local model behavior is sparse but not globally sparse in a compression-safe
way. Prompt routes are local, reused slots are cache hints, and matrix statistics
do not justify replacement yet.

## DS4 Mapping

The DS4-style part that currently works is the narrow, model-specific sparse
runner shape:

- exact q4 expert cache keyed by layer/expert
- K192 as a resident scaffold, not a closed route set
- on-demand source fallback for every selected top-8 expert
- prompt/profile-gated exact extension pack for recurring hot-missing slots
- small golden prompt fixtures and fail-closed gates before compression claims

The part that is still blocked is the actual compression step: pruning,
low-rank replacement, block-sparse replacement, or missing-expert skipping need
trusted teacher parity first.

## Teacher-Gated Compression Queue

Prepared but not approved:

- `39:110`: first low-rank ladder target from the local Paris circuit
- `26:61`: prompt-gated skip/post-use eviction candidate with small local score
  movement, still not a general pruning rule
- `14:104` and `6:187`: future per-projection block-sparse probe leads
- action-gate slots: exact cache/prefetch/protection hints only while the gate
  is closed

Current queue rule: a candidate can be studied locally, but it cannot become a
compression action until the trusted teacher, exact sparse fidelity, and
candidate fidelity gates all pass.

Allowed now: exact sparse execution, exact source fallback, exact extension
cache, native q4 profiling, and circuit tracing under 8 GiB.

Blocked until trusted teacher parity: pruning, low-rank replacement,
block-sparse replacement, missing-expert skipping, finite prompt-cache dropping,
and new static K-pack compression claims.
