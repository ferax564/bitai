# Qwen3.6 MLX Runtime Teacher Plan

Date: 2026-07-02

Use native MLX as the teacher candidate for the already-quantized
`unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit` checkpoint. This is separate from the
official BF16/FP8 golden-teacher path: it proves fidelity to the quantized MLX
runtime, not to the original model.

## Gate

Compression remains frozen until a trusted teacher exists.

Accepted teacher options:

1. official `Qwen/Qwen3.6-35B-A3B` golden dump, or
2. native MLX runtime dump from the local Unsloth MLX 4-bit checkpoint.

The MLX path opens only if:

```text
native MLX runtime runs under the RAM cap
native MLX first-token/top-k output is sane on the prompt set
local manual source matches native MLX
exact sparse matches local manual source
```

If native MLX cannot run under 8 GiB on this machine, keep it as an external
teacher option and continue only exact sparse/runtime mechanics locally.

## Immediate Work

1. Run `tools/qwen_mlx_runtime_smoke.py`.
2. If `mlx_lm` is missing, install it in a temporary non-project venv and retry.
3. Record RSS, wall time, generated text, and failure mode.
4. If the smoke succeeds under 8 GiB, add a native MLX top-k dump artifact for
   the 10 golden prompts.
5. Compare both local source norm modes against the MLX-native artifact.

## Current Smoke Result

Artifact:

```text
docs/plans/qwen3.6-mlx-runtime-smoke-tempvenv-1tok.json
```

Result:

```text
mlx_lm: 0.31.3 in /tmp/bitai-mlx-venv
prompt: The capital of France is
max tokens: 1
status: RSS_LIMIT
max RSS: 10,868,162,560 bytes
limit: 8,589,934,592 bytes
returncode: -9
```

Native MLX can import and start, but the local 1-token smoke exceeds the 8 GiB
cap before returning text. This means native MLX is not currently usable as a
local in-budget teacher runtime. It remains useful as an external teacher path
or as a future target if MLX loading can be made more selective.

## Selective Sparse MLX Runtime (2026-07-16)

The full stock wrapper result above remains a valid negative control, but the
new selective runner avoids materializing all 10,240 routed experts:

```bash
python3 -m pip install -r requirements-mlx.txt
hf download unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit
python3 tools/qwen_mlx_sparse_generate.py --expert-cache-mb 4000 --target-tps 10 \
  --warmup-runs 1 --max-metal-memory-gb 8 --max-rss-gb 8
```

`tools/qwen_mlx_sparse_generate.py` constructs the official MLX-LM Qwen core,
removes the routed-expert tensors before core evaluation, and loads only the
selected source q4 rows into an external LRU. All core computation and expert
`gather_qmm` calls stay on Metal, so there is no per-linear CPU/GPU bridge.

Artifact: `docs/plans/qwen3.6-m3pro-mlx-sparse-10tps.json`.

Three clean M3 Pro samples matched the same eight saved local-source token IDs,
had a stable within-MLX route hash, resolved and scheduled all 4,160 selected
slots through the source-q4 path, measured 22.51 token/s median warm same-route
inter-output throughput, and measured 11.85 token/s for the warm request
including re-prefill. Peak MLX Metal allocation stayed below 6.26 GiB. The
result is steady state after one prompt-specific cache fill; cold fill remains
10.85-13.37 seconds and unseen-route throughput is not claimed.

This is complete top-8 source-path and saved-prefix token evidence, not
bit-exact logit evidence, a trusted-teacher result, or compression approval.
`WAITING_FOR_GOLDEN_TEACHER` remains unchanged.

## Current Manual Source-Q4 Decode

Artifact:

```text
docs/plans/qwen3.6-prompted-q4-generate-raw-france-3tok.json
```

Result:

```text
prompt: The capital of France is
generated text:  Paris, a
final text: The capital of France is Paris, a
layers: 0..39
input mode: layers0_39_post_mixer
rmsnorm mode: plain
top-k routed experts: 8
max per-forward source q4 bytes loaded: 2,417,098,752
max RSS: 1,672,298,496 bytes
limit: 8,589,934,592 bytes
pass: true
```

This proves the lower-memory local mechanics path can route prompted tokens and
stream the selected exact q4 experts from the existing MLX checkpoint across the
full 40-layer text backbone, stream the q8 `lm_head` in chunks, and greedily
decode tokens without loading the full native MLX wrapper. This recomputes the
full prompt each step; it is a correctness/memory smoke, not the final cached
runtime. It is still not a trusted teacher because it has not been compared
against official/native wrapper logits.

Cached exact-sparse decode now matches the current recompute prefix and the
historical exact 8-token raw-France output:

```text
artifact: docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-directq4-q4cache0-current.json
comparison: docs/plans/qwen3.6-cached-current-france-8tok-compare.json
cache estimate: docs/plans/qwen3.6-cached-current-france-8tok-cache-estimate.json
output: The capital of France is Paris, a city renowned for its iconic
cached wall time: 55.830 s
max RSS: 1,795,096,576 bytes
```

This cached run uses the K192 resident scaffold plus exact missing top-8
fallback, with the q4 resident cache disabled. The 8-token cache-growth estimate
needs 241 new exact q4 expert slots beyond K192, or 426,442,752 bytes, and skips
0 missing slots. It is runtime mechanics evidence, not accepted compression.

The weaker embedding-proxy smoke is preserved at
`docs/plans/qwen3.6-prompted-q4-smoke-layer0-france.json`.
The single layer-0 post-mixer smoke is preserved at
`docs/plans/qwen3.6-prompted-q4-smoke-layer0-postmixer-france.json`.
The 4-layer smoke is preserved at
`docs/plans/qwen3.6-prompted-q4-smoke-layers0-3-postmixer-france.json`.
The 8-layer smoke is preserved at
`docs/plans/qwen3.6-prompted-q4-smoke-layers0-7-postmixer-france.json`.
The full hidden-only smoke is preserved at
`docs/plans/qwen3.6-prompted-q4-smoke-layers0-39-postmixer-france.json`.
The full logits smoke is preserved at
`docs/plans/qwen3.6-prompted-q4-smoke-layers0-39-logits-plain-france.json`.

## Current Source-Quality Control

Artifact:

```text
docs/plans/qwen3.6-arithmetic-source-failure-current-summary.json
```

The raw arithmetic prompt remains the clearest local source-quality control. In
the no-cache exact sparse path, `2 + 2 = ` ranks `5` first and `4` second, with
`5` ahead by about 0.264 logit. The 8-token exact-cache run preserves the same
wrong trajectory, generating `2 + 2 = 5 is a famous example of a mathematical`.
That is useful evidence that cache mechanics are preserving the local source,
but it is not evidence that the local source is the trusted teacher.

## Do Not Do Yet

- no new static K packs
- no missing expert dropping
- no low-rank replacement
- no block-sparse replacement
- no accepted compression claims

The current fastest local runtime is top-8-complete selective MLX execution
with source-row fallback and a persistent expert LRU. Here "complete" means no
router-selected source-q4 expert is dropped; it does not mean bit-exact logits.
The CPU source-fallback path remains the independent mechanics/control
implementation.
