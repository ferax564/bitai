# Qwen3.6 Prompt Behavior Readout

Date: 2026-07-03

Scope: local Unsloth MLX 4-bit source/sparse runtime only. This is not an
official-teacher result and not compression approval.

## Runtime Evidence

Source artifacts:

- benchmark:
  `docs/plans/qwen3.6-runtime-benchmark-7prompt-32tok-autoextension-lowbitlinear1428.json`
- last-token route overlap:
  `docs/plans/qwen3.6-runtime-benchmark-7prompt-last-token-route-overlap.json`
- current circuit ledger:
  `docs/plans/qwen3.6-current-circuit-ledger.json`
- shared-ish matrix summary:
  `docs/plans/qwen3.6-last-token-sharedish-top5-matrix-summary.json`
- K192-missing matrix summary:
  `docs/plans/qwen3.6-last-token-missing-top5-matrix-summary.json`

Seven prompt families ran through the exact local sparse path under the 8 GiB
guard. Peak RSS was about 3.08 GiB and total wall time was about 366.33 s for
199 generated tokens.

| Case | Generated tokens | Wall s | Peak RSS GiB | Output signal |
|---|---:|---:|---:|---|
| `raw_france` | 32 | 50.71 | 2.86 | `Paris, a city renowned...` |
| `raw_fox` | 32 | 47.54 | 2.87 | repeats fox/dog sentence |
| `raw_arithmetic` | 32 | 52.79 | 3.08 | preserves weak local `5` answer |
| `tool_json_no_thinking` | 32 | 67.28 | 3.08 | enters `<think>` text, not valid JSON |
| `chat_france_no_thinking` | 7 | 26.14 | 3.08 | reaches `Paris` then EOS |
| `coding_completion` | 32 | 70.28 | 3.08 | completes add/subtract/multiply/divide pattern |
| `unknown_prose` | 32 | 51.60 | 3.08 | continues story prose |

## Routing Shape

Each final generated token selects 320 routed expert slots
`40 layers * 8 routed experts`.

Across the seven last-token traces:

- union: 1,920 unique layer/expert slots
- shared by all seven prompts: 0 slots
- K192 resident coverage of union: 1,570 slots, about 81.8%
- K192-missing union: 350 slots, about 590.6 MiB q4
- full final-token union payload: about 3.16 GiB q4

The strongest shared-ish anchor is `16:130`: it appears in 6 of 7 prompt
families, is already resident in K192, and has summed final-token route weight
about 0.734. It is an exact cache/protection anchor, not a pruning target.

The highest summed K192-missing final-token slots are:

- `16:231`
- `21:9`
- `14:104`
- `6:187`
- `29:232`

`14:104` and `6:187` are the only current block-sparse probe leads, and only
after a trusted teacher opens the gate.

## Matrix Readout

The top shared-ish and K192-missing matrices are dense-looking:

- zero-code fraction is about 1.85% to 1.90%
- q4 code entropy is about 3.69 to 3.72 bits
- rank-128 energy is only about 0.44 to 0.58
- rank-256 energy is only about 0.72 to 0.81

That means route reuse is useful for exact cache planning, but weak as evidence
for low-rank replacement or block-sparse replacement.

## Circuit Notes

The current ledger has three prompt-local circuit rows:

- `raw_france_adjective_iconic_vs_rich`: layer-22 expert 181 supports the
  `iconic` continuation, while layer-31 expert 8 is a counter-feature; protect
  both exact when selected on that circuit.
- `tool_json_cache_hotspots`: repeated tool-JSON slots are cache/prefetch
  signals only; ablations move logits enough to block pruning.
- `late_lowweight_batch_pruning_probe`: late low-weight skipping has prompt
  counterexamples and remains rejected as a general policy.

Ledger rows: `raw_france_adjective_iconic_vs_rich`, `tool_json_cache_hotspots`, `late_lowweight_batch_pruning_probe`.

This is the current Anthropic-style lesson from the local evidence: behavior is
prompt-local, circuits can be traced through routed experts, but reusable route
mass is not a compression gate.

## Current Decision

Continue exact sparse MLX q4 execution and circuit tracing under 8 GiB. Do not approve pruning, low-rank replacement, or static packs until a trusted teacher and fidelity gate pass.
