# Qwen3.6 Layers 0-39 Full-Context Calibration

Date: 2026-07-01

Goal: run the full 40-layer K192 sparse path under the 8 GB RAM cap and test
whether full-depth logits become usable.

## Correctness-First Reset

The K192/static-pack path is frozen as an optimization direction until the
source teacher is trusted. Current status is:

```text
BROKEN_SOURCE:
  local source-top8 produces bad first-token distributions on simple prompts

SPARSE_OK_BUT_SOURCE_BAD:
  source-streamed prompt-exact cache preserves source-top8 on the no-thinking
  chat prompt, but that source result is itself bad
```

Current status snapshot:

```text
tool: tools/qwen_current_status.py
artifact: docs/plans/qwen3.6-current-source-status.json
source top token: .
source " Paris" rank: 115,551
route replay: pass, top-20 overlap 1.0, top-256 JS 0.0, final hidden relative L2 0.0
route exact match rate: 1.0
special/control tokens in top-k: 0 / 0
next gate: official golden teacher dump, sanity check, then source-to-golden comparison
```

The new acceptance order is:

```text
1. trusted teacher logits are sane
2. local source-top8 matches trusted teacher
3. source-streamed prompt-exact sparse path matches local source-top8
4. materialized / compressed candidate matches source under hard fidelity gates
```

Static K192/K224/K256 pack generation should not resume until steps 1 and 2
pass. Retained routed mass is only a diagnostic; it is not an acceptance gate.

Golden teacher assets added:

```text
prompt set: docs/plans/qwen3.6-golden-prompts.jsonl
prompt ids: docs/plans/qwen3.6-golden-prompt-ids/
wrapper inspect: tools/qwen_inspect_wrapper.py
teacher dump: tools/qwen_dump_golden_teacher.py
comparator: tools/qwen_compare_source_to_golden.py
cache parity: tools/qwen_cache_parity.py
```

The comparator expects a future official-runtime dump in a `golden/` directory:

```text
prompts.jsonl
input_ids.npy
attention_mask.npy
cache_position.npy
position_ids.npy
lengths.npy
final_logits_top1024.json
```

or:

```text
prompts.jsonl
final_logits_top1024.npy                # shape [cases, topk, 2] = token_id, score
```

or:

```text
prompts.jsonl
final_logits_top1024_token_ids.npy
final_logits_top1024_scores.npy
```

It compares source-top8 against the teacher with:

```text
top-token match
top-20 overlap
top-256 JS divergence
target-rank delta derived from the teacher top-k when the target appears there
last-token route overlap when teacher route traces are supplied
final hidden relative L2 when final_hidden_last.npy is supplied
per-layer last-token norm drift when per_layer_last_hidden_norms.npy is supplied
```

Prompt-ID dump generated with the official local `AutoTokenizer` path:

```text
tool: tools/qwen_dump_prompt_ids.py
out dir: docs/plans/qwen3.6-golden-prompt-ids/
case count: 10
max padded length: 29
padding side: left
pad token id: 248055
lengths: 5, 4, 5, 9, 12, 19, 17, 29, 23, 5
disk size: about 32 KB
```

Files:

```text
prompts.jsonl
input_ids.npy
attention_mask.npy
cache_position.npy
lengths.npy
prompt_tokens.json
manifest.json
```

This is the handoff package for a trusted official runtime: run those exact
token IDs, dump top-1024 logits, then use `qwen_compare_source_to_golden.py`
before any further compression work is accepted.

Wrapper metadata check:

```bash
python3 tools/qwen_inspect_wrapper.py \
  --local-dir "$SNAP" \
  --expect-architecture Qwen3_5MoeForConditionalGeneration \
  --expect-tie-word-embeddings false \
  --expect-root-lm-head true \
  --out docs/plans/qwen3.6-wrapper-inspection.json
```

Result:

```text
pass: true
architecture: Qwen3_5MoeForConditionalGeneration
tie_word_embeddings: false
lm_head tensors: language_model.lm_head.biases/scales/weight
embed tensors: language_model.model.embed_tokens.biases/scales/weight
layers: 40
experts: 256
routed experts per token: 8
hidden size: 2048
vocab size: 248320
```

Trusted-runtime dump command:

```bash
python3 tools/qwen_dump_golden_teacher.py \
  --model Qwen/Qwen3.6-35B-A3B \
  --prompt-ids-dir docs/plans/qwen3.6-golden-prompt-ids \
  --out-dir golden/qwen3.6-official \
  --topk 1024 \
  --dump-traces
```

Golden sanity check:

```bash
python3 tools/qwen_check_golden_sanity.py \
  --golden-dir golden/qwen3.6-official \
  --local-dir "$SNAP" \
  --min-topk 1024 \
  --out docs/plans/qwen3.6-golden-sanity.json \
  --enforce
```

This check verifies the dump manifest, prompt arrays, forwarded token IDs, case
counts, selected `auto_class`, minimum top-k row count, top-k row validity,
trace-array shapes when present, and each prompt's first expected target token
rank inside the teacher top-1024 logits. It must pass before the dump is used
as a trusted teacher.

Then compare the local source path:

```bash
python3 tools/qwen_compare_source_to_golden.py \
  --local-dir "$SNAP" \
  --golden-dir golden/qwen3.6-official \
  --out docs/plans/qwen3.6-source-vs-golden.json \
  --max-hidden-rel-l2 1e-3 \
  --max-layer-norm-relerr 1e-3 \
  --min-route-overlap 0.95 \
  --min-route-top1-match-rate 0.95 \
  --enforce
```

The teacher dump is intentionally wrapper-level: it uses the official
Transformers wrapper selected from config, feeds the exact unpadded token IDs
from the prompt package, and computes only the last-token logits with
`logits_to_keep=1`. For Qwen3.6's
`Qwen3_5MoeForConditionalGeneration` config, the dump tool defaults to
`AutoModelForImageTextToText`; `--auto-class causal` forces
`AutoModelForCausalLM` for comparison if a runtime requires that path.
The dump clears wrapper `rope_deltas` before each independent prompt.
With `--dump-traces`, it also writes:

```text
final_hidden_last.npy
per_layer_last_hidden_norms.npy
per_layer_router_top8.npy
per_layer_router_weights.npy
```

The dump tool also copies the prompt package's `input_ids.npy`,
`attention_mask.npy`, `cache_position.npy`, `position_ids.npy`, and
`lengths.npy` into the golden directory, and writes `forward_input_ids.json`
with the exact unpadded token IDs fed to the official wrapper. This makes the
golden artifact self-contained enough to audit tokenizer, padding, and
text-position conventions before comparing logits.

This dump should be produced on a known-good machine/runtime before treating
any local source-top8 or compressed sparse path as a teacher.

Cache-state validation should also run on the same trusted official runtime:

```bash
python3 tools/qwen_cache_parity.py \
  --model Qwen/Qwen3.6-35B-A3B \
  --prompt-ids-dir docs/plans/qwen3.6-golden-prompt-ids \
  --case-index 0 \
  --modes full,chunked,decode \
  --check hidden,last_logits,routes \
  --chunk-size 8 \
  --tolerance 1e-3 \
  --out docs/plans/qwen3.6-cache-parity-case0.json \
  --enforce
```

This is required because Qwen3.6 is a hybrid model. Full-attention layers carry
K/V cache state, while Gated DeltaNet layers carry recurrent/conv state through
the official `past_key_values` object. A prompt cache that restores only
transformer K/V state is not acceptable for this model family.

The parity tool now reports cache-state coverage for every mode:

```text
key_cache / value_cache present for full-attention layers
conv_states / recurrent_states present for Gated DeltaNet layers
sample tensor shapes for each state family
```

`--enforce` fails by default if either the K/V or hybrid recurrent state family
is missing. It clears wrapper `rope_deltas` before each mode. Use
`--no-require-hybrid-cache` only for non-Qwen smoke tests.

## Route Replay Prefill

Replay-ready route plan:

```bash
/usr/bin/time -l python3 tools/qwen_prompt_exact_plan.py \
  --local-dir "$SNAP" \
  --chat-user "What is the capital of France?" \
  --no-thinking \
  --last-tokens 64 \
  --layers 40 \
  --router-topk 8 \
  --include-routes \
  --out docs/plans/qwen3.6-chat-exact-route-replay-plan.json
```

Measured:

```text
wall time: about 139 s
max RSS: about 1.43 GB
artifact size: about 716 KB
layers: 40
tokens per layer: 19
top-k per route: 8
total prompt-local expert slots: 3,297
max slots/layer: 101
```

The plan now stores every prompt-token route:

```text
layers[L].routes[T].top_experts
layers[L].routes[T].weights
```

Sparse replay smoke test:

```bash
python3 tools/qwen_layer3_logits_probe.py \
  --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-chat-exact-routed \
  --last-tokens 64 \
  --layers 4 \
  --router-topk 8 \
  --logits-topk 5 \
  --route-replay docs/plans/qwen3.6-chat-exact-route-replay-plan.json \
  --score-text " Paris" \
  --out docs/plans/qwen3.6-chat-route-replay-smoke.json
```

Result:

```text
route replay active on layers 0-3: true
top token after 4 layers: zg
" Paris" rank after 4 layers: 45,886
```

`--route-replay` fails if any selected expert is absent from the materialized
pack. This is deliberate: exact replay must never silently drop a top-8 expert.
The route-replay smoke only verifies mechanics. It does not fix the current
`BROKEN_SOURCE` status or replace the trusted-teacher gate.

## Missing Expert Fallback

Exact sparse mode now has a no-drop path for selected routed experts:

```bash
python3 tools/qwen_layer3_logits_probe.py \
  --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-chat-exact-routed \
  --prompt "The capital of France is" \
  --last-tokens 8 \
  --layers 3 \
  --router-topk 8 \
  --logits-topk 5 \
  --load-missing-experts \
  --score-text " Paris" \
  --out docs/plans/qwen3.6-load-missing-smoke.json
```

Measured:

```text
wall time: about 4.1 s
max RSS: about 1.68 GB
layer 0 source fallbacks: 8, drops: 0
layer 1 source fallbacks: 18, drops: 0
layer 2 source fallbacks: 13, drops: 0
executed route mass: about 100% on all three layers
```

This is the minimal form of on-demand exact execution: selected experts that
are not resident in the materialized pack are streamed from the source
checkpoint. The fallback path now caches dequantized source expert matrices
within a single layer call, so repeated missing experts in the same layer do not
reload/dequantize the same matrices while memory remains bounded by one layer's
missing expert set.

Bounded fallback-cache smoke:

```text
saved: docs/plans/qwen3.6-load-missing-cache-smoke.json
wall time: about 2.4 s
max RSS: about 1.27 GB
layer 0 fallback uses / unique matrices: 8 / 8
layer 1 fallback uses / unique matrices: 18 / 16
layer 2 fallback uses / unique matrices: 13 / 13
drops: 0 on all three layers
executed route mass: about 100% on all three layers
```

Route-replay fallback-cache smoke against the K192 rolling pack:

```text
saved: docs/plans/qwen3.6-route-replay-k192-load-missing-cache-smoke.json
wall time: about 4.5 s
max RSS: about 1.80 GB
layer 0 fallback uses / unique / dequant cache / q4 payload: 27 / 19 / 228 MiB / 32.06 MiB
layer 1 fallback uses / unique / dequant cache / q4 payload: 24 / 15 / 180 MiB / 25.31 MiB
layer 2 fallback uses / unique / dequant cache / q4 payload: 22 / 16 / 192 MiB / 27.00 MiB
layer 3 fallback uses / unique / dequant cache / q4 payload: 12 / 10 / 120 MiB / 16.88 MiB
sum if layer caches were retained together: 720 MiB dequantized, 101.25 MiB q4 source
drops: 0 on all four layers
executed route mass: about 100% on all four layers
```

## Sparse Fidelity Gates

`qwen_sparse_fidelity_check.py` now uses the same top-logit fidelity style as
the golden comparator:

```text
top token match
target rank regression
target score drop
top-20 overlap
top-256 JS divergence
final hidden relative L2
last-token route overlap
```

Smoke command:

```bash
python3 tools/qwen_sparse_fidelity_check.py \
  --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-chat-exact-routed \
  --candidate sparse \
  --case "The capital of France is=> Paris" \
  --last-tokens 8 \
  --layers 3 \
  --router-topk 8 \
  --logits-topk 20 \
  --load-missing-experts \
  --out docs/plans/qwen3.6-sparse-fidelity-gates-smoke.json
```

Measured:

```text
wall time: about 8.0 s
max RSS: about 1.57 GB
top token match: true
top-20 overlap: 1.0
top-256 JS: about 3.1e-13
target rank regression: 0
score drop: about -2.4e-7
pass: true
```

This proves the new gate can accept an exact-fallback sparse path when it
matches source. It still only matches the current source path, so it does not
make the source trustworthy.

Route replay now uses the same sparse fidelity checker:

```bash
python3 tools/qwen_sparse_fidelity_check.py \
  --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-chat-exact-routed \
  --candidate route-replay \
  --route-replay docs/plans/qwen3.6-chat-exact-route-replay-plan.json \
  --route-replay-target " Paris" \
  --last-tokens 64 \
  --layers 4 \
  --router-topk 8 \
  --logits-topk 20 \
  --out docs/plans/qwen3.6-route-replay-fidelity-smoke.json
```

Measured:

```text
wall time: about 16.8 s
max RSS: about 1.67 GB
top token match: true
top-20 overlap: 1.0
top-256 JS: 0.0
target rank regression: 0
score drop: 0.0
source/sparse top token: zg
" Paris" rank: 45,886
pass: true
```

This confirms materialized route replay can preserve the local source path
under the stricter fidelity gates for a short prefix. It also confirms the
current status is still `SPARSE_OK_BUT_SOURCE_BAD`, not quality accepted.

Hidden-drift gate:

```bash
python3 tools/qwen_sparse_fidelity_check.py \
  --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-chat-exact-routed \
  --candidate route-replay \
  --route-replay docs/plans/qwen3.6-chat-exact-route-replay-plan.json \
  --route-replay-target " Paris" \
  --last-tokens 64 \
  --layers 4 \
  --router-topk 8 \
  --logits-topk 20 \
  --out docs/plans/qwen3.6-route-replay-hidden-fidelity-smoke.json
```

Measured:

```text
wall time: about 18.8 s
max RSS: about 1.67 GB
final hidden relative L2: 0.0
source hidden norm: 146.7859
sparse hidden norm: 146.7859
top-20 overlap: 1.0
top-256 JS: 0.0
pass: true
```

Route-overlap gate:

```bash
python3 tools/qwen_sparse_fidelity_check.py \
  --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-chat-exact-routed \
  --candidate route-replay \
  --route-replay docs/plans/qwen3.6-chat-exact-route-replay-plan.json \
  --route-replay-target " Paris" \
  --last-tokens 64 \
  --layers 4 \
  --router-topk 8 \
  --logits-topk 20 \
  --out docs/plans/qwen3.6-route-replay-route-fidelity-smoke.json
```

Measured:

```text
wall time: about 15.7 s
max RSS: about 1.67 GB
route mean overlap: 1.0
route min overlap: 1.0
route top-1 match rate: 1.0
route exact match rate: 1.0
route layers checked: 4
final hidden relative L2: 0.0
top-20 overlap: 1.0
top-256 JS: 0.0
pass: true
```

Full-depth route replay:

```bash
python3 tools/qwen_sparse_fidelity_check.py \
  --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-chat-exact-routed \
  --candidate route-replay \
  --route-replay docs/plans/qwen3.6-chat-exact-route-replay-plan.json \
  --route-replay-target " Paris" \
  --last-tokens 64 \
  --layers 40 \
  --router-topk 8 \
  --logits-topk 20 \
  --out docs/plans/qwen3.6-route-replay-full-fidelity.json
```

Measured:

```text
wall time: about 161.9 s
max RSS: about 1.68 GB
layers checked: 40
top token match: true
source/replay top token: .
" Paris" rank: 115,551
target rank regression: 0
score drop: 0.0
top-20 overlap: 1.0
top-256 JS: 0.0
final hidden relative L2: 0.0
source hidden norm: 162.1181
replay hidden norm: 162.1181
route mean overlap: 1.0
route min overlap: 1.0
route top-1 match rate: 1.0
route exact match rate: 1.0
pass: true
```

This is the strongest sparse-mechanics result so far. The materialized exact
prompt pack with route replay preserves the local source path across all 40
layers under the current gates and stays far below 8 GB RAM. It does not prove
model quality because the preserved source distribution is still wrong for the
France prompt.

## Tokenizer Parity

Command:

```bash
python3 tools/qwen_tokenizer_parity.py \
  --prompt-ids-dir docs/plans/qwen3.6-golden-prompt-ids \
  --out docs/plans/qwen3.6-tokenizer-parity.json
```

Result:

```text
pass: true
cases: 10
official lengths: 5, 4, 5, 9, 12, 19, 17, 29, 23, 5
raw Tokenizer.encode default matches official IDs: true
raw Tokenizer.encode(add_special_tokens=false) matches official IDs: true
```

This rules out tokenizer ID drift between the official prompt-ID package and
the raw tokenizer path used by the local probes.

## Output Token Policy

Command:

```bash
python3 tools/qwen_layer3_logits_probe.py \
  --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-chat-exact-routed \
  --last-tokens 64 \
  --layers 40 \
  --router-topk 8 \
  --logits-topk 64 \
  --route-replay docs/plans/qwen3.6-chat-exact-route-replay-plan.json \
  --score-text " Paris" \
  --out docs/plans/qwen3.6-route-replay-full-top64.json

python3 tools/qwen_output_token_policy.py \
  --local-dir "$SNAP" \
  --logits-json docs/plans/qwen3.6-route-replay-full-top64.json \
  --out docs/plans/qwen3.6-output-token-policy.json
```

Measured:

```text
wall time for logits dump: about 38.9 s
max RSS: about 1.69 GB
top token: .
top token is special/control: false
special tokens in top-64: 0
control tokens in top-64: 0
" Paris" rank: 115,551
```

This rules out special-token output masking as the current source failure. The
bad local distribution is made of ordinary text tokens, not unmasked control
tokens.

## Source Extension

Command:

```bash
python3 tools/qwen_true_prefix_route_plan.py --local-dir "$SNAP" \
  --last-tokens 4 --layers 40 --keep 192 --topk 8 \
  --out docs/plans/qwen3.6-k192-true-prefix-layers0-39-plan.json
```

Measured:

```text
wall time: about 128.4 s
max RSS: about 1.08 GB
```

Composite plan:

```text
docs/plans/qwen3.6-k192-sparse-prefix-fullctx-plus-layers36-39-plan.json
```

Rolling pack:

```text
generated_packs/qwen3.6-k192-rolling-routed
tensor payload: 13,631,488,000 bytes
disk size: about 13 GB
max RSS during extraction: about 1.34 GB
```

Held-out layer-39 retained mass before recalibration:

| Prompt | Top-1 kept | Retained mass |
|---|---:|---:|
| Refactor | 90.00% | 86.56% |
| Suffix-attention | 95.00% | 91.64% |

## Full-Context Recalibration

Command:

```bash
python3 tools/qwen_sparse_prefix_route_plan.py --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-k192-rolling-routed \
  --prompts docs/plans/qwen3.6-calibration-prompts-v2.txt \
  --last-tokens 64 --layers 40 --keep 192 --topk 8 \
  --baseline-plan docs/plans/qwen3.6-k192-sparse-prefix-fullctx-plus-layers36-39-plan.json \
  --out docs/plans/qwen3.6-k192-sparse-prefix-layers0-39-fullctx-plan.json
```

Measured:

```text
wall time: about 398.9 s
max RSS: about 1.14 GB
old pack calibration retained mass: 98.30%
new plan calibration retained mass: 99.72%
new plan top-1 keep rate: 100.00%
```

The calibrated extraction overwrote the rolling pack path.

Held-out final-block retained mass after recalibration:

| Prompt | Layer 36 | Layer 37 | Layer 38 | Layer 39 |
|---|---:|---:|---:|---:|
| Refactor | 98.41% | 100.00% | 98.79% | 98.44% |
| Suffix-attention | 97.61% | 98.11% | 98.68% | 99.41% |

Trace RSS stayed at about 1.08-1.10 GB. Streamed logits stayed at about 1.67 GB
max RSS.

## Logits

Refactor prompt top logits after recalibration:

```text
In, ., newline-newline, :, Let, ..., Note, In, newline, ao
```

Suffix-attention prompt top logits after recalibration:

```text
<|im_end|>, newline-newline, (, space, comma, have, and, quote, **, or
```

These are token-like, but not good enough to call generation working.

## Greedy Probe

`tools/qwen_layer3_logits_probe.py` now has a minimal `--generate N` mode. It
recomputes the sparse prefix once per token.

Command:

```bash
python3 tools/qwen_layer3_logits_probe.py --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-k192-rolling-routed \
  --prompt 'The capital of France is' \
  --last-tokens 64 --layers 40 --generate 2 \
  --out /tmp/qwen_k192_l0_39_generate_france.json
```

Measured:

```text
wall time: about 40.2 s
max RSS: about 1.73 GB
output: The capital of France is点尔顿
```

## Fidelity Fix

The runner had a concrete linear-attention bug:

```text
wrong:   (1 + linear_attn.norm.weight) * rms(core) * silu(z)
correct: linear_attn.norm.weight * rms(core) * silu(z)
```

`linear_attn.norm` is `Qwen3_5MoeRMSNormGated`, not the normal Qwen RMSNorm.
Layer-0 `linear_attn.norm.weight` has mean about 0.884, so the previous path
was materially over-scaling the linear-attention core.

After the fix, the old full-context route plan retained only 94.23% mean routed
mass under the corrected runner. A corrected full-context plan was generated:

```text
docs/plans/qwen3.6-k192-sparse-prefix-layers0-39-normfix-plan.json
```

Corrected calibration result:

```text
new plan calibration retained mass: 99.20%
new plan top-1 keep rate: 100.00%
```

The rolling pack was overwritten with the corrected plan:

```text
generated_packs/qwen3.6-k192-rolling-routed
```

Rechecking `The capital of France is` after the fix:

```text
layer-39 retained mass: 98.10%
top token: -te
```

The local gated-delta recurrence was compared against Transformers'
`torch_recurrent_gated_delta_rule`; max absolute delta was 0.0 on the random
self-check.

## Source Top-8 Probe

`tools/qwen_layer3_logits_probe.py` now has `--source-top8`, which streams the
model's configured 8 active routed experts/token directly from the source
safetensors and bypasses the K192 pack.

Command:

```bash
python3 tools/qwen_layer3_logits_probe.py --local-dir "$SNAP" \
  --prompt 'The capital of France is' \
  --last-tokens 64 --layers 40 --router-topk 8 \
  --logits-topk 10 --chunk-rows 8192 --source-top8 \
  --out /tmp/qwen_source_top8_france_logits.json
```

Measured:

```text
wall time: about 28.4 s
max RSS: about 1.57 GB
peak memory footprint: about 0.96 GB
top token: ien
```

The local config reports 256 experts and 8 experts/token, so this is the full
routed MoE selection rather than a smaller active-expert approximation. Since
source top-8 still does not produce `Paris`, the immediate blocker is runner
fidelity, not K192 retained routed mass.

The tokenizer's exact text-only chat template is:

```text
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
<think>
```

Running that exact prompt through source top-8 still produced bad logits:

```text
wall time: about 109.1 s
max RSS: about 1.55 GB
top token: åŁįçļĦ
```

## Reference Checks

Local one-layer checks against the installed Transformers `qwen3_5_moe`
implementation passed:

```text
final Qwen3_5MoeRMSNorm max_abs: 0.0
layer-39 MoE max_abs: about 5.8e-7
layer-39 full decoder max_abs: about 2.5e-5
layer-0 full decoder max_abs: about 1.3e-5
```

The installed Transformers Metal affine dequantizer uses the same low-bit
packing order and `scale * q + bias` formula as the local runner.

## Full-Run Reference Trace

`tools/qwen_reference_layer_trace.py` streams one installed Transformers
`qwen3_5_moe` decoder layer at a time, compares it with the local source-top8
runner, then releases the layer. This avoids loading the full model.

Short 4-layer check:

```text
max layer delta: about 3.8e-6
max RSS: about 4.65 GB
```

Full 40-layer check on `The capital of France is`:

```text
wall time: about 471.2 s
max RSS: about 4.47 GB
worst layer: 39
worst layer max_abs: about 0.265
worst layer mean_abs: about 0.019
final norm max_abs: about 1.72
final norm mean_abs: about 0.384
local top token: ien
reference top token: ien
```

The full-run reference path shares the bad top token. That makes K192 pruning,
source-top8 expert selection, and local layer sequencing unlikely as the
immediate cause.

Output-head check:

```text
checkpoint head tensors: language_model.lm_head only
text_config.mtp_num_hidden_layers: 1
separate MTP/head tensors in index: none
```

Runtime check:

```text
torch MPS: available
kernels package: missing
mlx / mlx_lm: missing
```

## Expected-Token Rank

`tools/qwen_layer3_logits_probe.py` now records decoded top-logit text and has
`--score-text TEXT` for exact next-token score/rank checks.

Raw completion prompt:

```text
prompt: The capital of France is
top decoded token: ien
top score: about 16.93
target:  Paris
target token: ĠParis
target rank: 22,836
target score: about 2.55
max RSS: about 1.56 GB
```

Tokenizer chat prompt ending in `<think>\n`:

```text
top decoded token: 型的
First rank: 21,918
The rank: 20,191
Okay rank: 131,383
max RSS: about 1.56 GB
```

Raw `tokenizers.Tokenizer` IDs match `AutoTokenizer` for `<|im_start|>`,
`<|im_end|>`, `<think>`, `</think>`, and the exact chat prompt used above.
The chat probe is therefore not failing because special tokens were split or
encoded differently.

Runtime metadata audit of the Unsloth snapshot:

```text
architecture: Qwen3_5MoeForConditionalGeneration
model_type: qwen3_5_moe
text layers: 40
layer types: 30 linear_attention, 10 full_attention
hidden size: 2048
vocab size: 248,320
experts: 256
experts/token: 8
MoE intermediate size: 512
language tensors: 1,597
vision tensors: 333
candidate output tensors:
  language_model.lm_head.weight
  language_model.lm_head.scales
  language_model.lm_head.biases
MTP/output/score tensors: none found
generation_config.json: absent
```

So the text-only source runner is not obviously missing another output head or
generation-time logits postprocessor from the local snapshot. The quantization
`biases` tensors on `lm_head` are affine dequantization metadata, not a learned
logit bias.

The desired raw completion token is not close to winning; it is tens of
thousands of ranks below the top.

Tiny source-top8 eval:

```text
prompt: The quick brown fox
target:  jumps
target rank: 3,827
top decoded token:  types

prompt: 2 + 2 = <space>
target: 4
target rank: 14
top decoded token: space

prompt: def add(a, b):\n    return
target:  a
target rank: 186
top decoded token: __
```

All three probes stayed below about 1.56 GB max RSS. Multi-token
`--score-text` rows are independent next-token ranks, not chained
autoregressive ranks.

## Head Diagnostic

`tools/qwen_layer3_logits_probe.py` now has `--compare-embed-head`, which uses
`language_model.model.embed_tokens` as a diagnostic tied output head while
leaving the real `language_model.lm_head` unchanged.

```text
prompt: The capital of France is
target:  Paris
lm_head rank: 22,836
embedding-head rank: 102,561

prompt: 2 + 2 = <space>
target: 4
lm_head rank: 14
embedding-head rank: 248,304
```

Both runs stayed below about 1.58 GB max RSS. The real `lm_head` is materially
better than the input embedding matrix, so tying/substituting the embedding
head is not the fix.

`tools/qwen_layer3_logits_probe.py` also has `--compare-normalized-head`, which
normalizes each `lm_head` row before scoring.

```text
prompt: The capital of France is
target:  Paris
raw lm_head rank: 22,836
normalized lm_head rank: 20,419

prompt: 2 + 2 = <space>
target: 4
raw lm_head rank: 14
normalized lm_head rank: 17
```

Both normalized-head probes stayed below about 1.54 GB max RSS. Simple
row-norm calibration does not repair generation.

## Official MLX Runtime Check

A temporary non-project venv at `/tmp/bitai-mlx-venv` was created for this
check, then removed. It used `mlx-lm 0.31.3` and `mlx 0.31.2`.

```text
CLI + activation quantization: unsupported for this quantization mode, failed at about 0.46 GB RSS
CLI without activation quantization: OS killed after about 49.2 s, process RSS about 1.08 GB
lazy API load/generate: watchdog killed at about 8.77 GB RSS before first token
```

Full official MLX forward is therefore not usable inside the 8 GB budget on
this machine. The failure mode appears to include Metal/unified memory pressure
that is not captured by normal process RSS.

## Route Concentration

`tools/qwen_true_prefix_route_plan.py` now reports route concentration metrics
from data it already collects while streaming source experts.

Command:

```bash
python3 tools/qwen_true_prefix_route_plan.py --local-dir "$SNAP" \
  --prompt 'The capital of France is' \
  --last-tokens 16 --layers 40 --keep 64 --topk 8 \
  --out docs/plans/qwen3.6-france-route-profile.json
```

Measured:

```text
wall time: about 24.1 s
max RSS: about 1.00 GB
```

For this prompt, the average layer routes through about 32.7 active experts,
but the effective mass is only about 15.6 experts. Hottest-expert mass coverage:

```text
K8:  about 60.4%
K16: about 81.0%
K32: about 99.3%
```

Late layers are less compressible by static K16 selection. Layers 32 and 38
retain only about 59.9% and 61.7% of routed mass in their hottest 16 experts.

## Calibration Route Profile

The same source-streamed profile over the 10-prompt calibration set is much
less concentrated than the single France prompt.

Command:

```bash
python3 tools/qwen_true_prefix_route_plan.py --local-dir "$SNAP" \
  --prompts docs/plans/qwen3.6-calibration-prompts-v2.txt \
  --last-tokens 6 --layers 40 --keep 64 --topk 8 \
  --out docs/plans/qwen3.6-calibration-route-profile.json
```

Measured:

```text
rerun wall time with prompt-cache metrics: about 512.8 s
max RSS: about 1.03 GB
routed tokens: 60
```

Across the prompt set, the average layer touches about 155.3 of 256 experts.
The effective mass is about 42.6 experts, so routing is sparse per token but
broad across prompts.

Static hottest-expert coverage:

```text
K8:  about 34.4%
K16: about 47.1%
K32: about 62.9%
K64: about 81.1%
```

The K64 routed expert payload estimate is about 4.53 GB, but it still misses
about 18.9% routed mass on this prompt set. Weak K64 layers are layer 3 at
about 71.6% retained mass, layer 34 at about 72.4%, and layer 33 at about
73.1%.

Prompt-specific expert caching changes the picture:

```text
per-prompt K8:  about 51.6% average routed mass
per-prompt K16: about 72.1%
per-prompt K32: about 95.3%
worst prompt/layer at per-prompt K32: about 80.6%
per-prompt K64: 100.0%
```

The K64 number is a probe artifact: with six suffix tokens and top-8 routing,
each prompt/layer exposes at most 48 routed experts. The useful signal is K32:
prompt-specific K32 is about 32.4 percentage points better than static K32.

This makes fixed global K32/K64 pruning the wrong next bet. Prompt-specific or
adaptive expert caching is the smaller next compression path.

## Prompt-Cache Logits

`tools/qwen_layer3_logits_probe.py` now has `--source-prompt-cache-k N`. It
selects the prompt-local hottest routed experts per layer, computes only those
source experts, and drops the rest. It does not create a pack.

France prompt result:

```text
K32:
  avg retained routed mass: about 99.09%
  weakest layer mass: about 90.53%
  top token: " entries"
  " Paris" rank: 140,498

K36:
  avg retained routed mass: about 99.97%
  weakest layer mass: about 98.80%
  top token: newline-newline
  " Paris" rank: 22,992

K64:
  avg retained routed mass: 100.00%
  top token: "ien"
  " Paris" rank: 22,836
```

All three probes stayed around 1.56 GiB max RSS. K64 matches source-top8
because this short prompt uses at most 38 distinct routed experts in any layer.
K36 keeps almost all routed mass but still changes the top token, so retained
mass alone is not a sufficient fidelity metric. Adaptive caching needs to
preserve route identity, not only aggregate mass.

`--source-prompt-cache-layers` isolates where K32 pruning hurts:

```text
layer 37 only:
  top token: "ien"
  " Paris" rank: 22,836

layers 31,35,37,39:
  top token: "ien"
  " Paris" rank: 6,218

layers 0-7:
  top token: "/"
  " Paris" rank: 63,587

layers 8-23:
  top token: "ien"
  " Paris" rank: 22,591

layers 24-39:
  top token: " of"
  " Paris" rank: 19,403
```

For this prompt, K32 cache damage is mostly cumulative. The early block is the
most destructive, the middle block is tolerant, and selected weak late layers
can even improve the expected-token rank while preserving the bad source-top8
top token.

Middle-block K32 is not safe across prompts. Testing K32 only on layers 8-23
with source-top8 elsewhere:

```text
The capital of France is:
  baseline " Paris" rank: 22,836
  middle-K32 " Paris" rank: 22,591

2 + 2 = :
  baseline "4" rank: 14
  middle-K32 "4" rank: 316
  cached-layer retained mass: about 98.08%

def add(a, b):\n    return:
  baseline " a" rank: 2,715
  middle-K32 " a" rank: 362
  cached-layer retained mass: about 87.26%
```

The same schedule can preserve, hurt, or improve target rank depending on the
prompt. This is another failed static compression rule: downstream rank checks
must gate pruning decisions.

## Logit Lens

`tools/qwen_layer3_logits_probe.py` now has `--trace-logit-lens-layers`. It
captures selected source-top8 hidden states, applies the final RMSNorm, and
streams `lm_head` scores for those checkpoints.

Command:

```bash
python3 tools/qwen_layer3_logits_probe.py --local-dir "$SNAP" \
  --prompt 'The capital of France is' \
  --last-tokens 64 --layers 40 --source-top8 \
  --trace-logit-lens-layers 0,7,23,39 \
  --logits-topk 5 --score-text ' Paris'
```

Measured:

```text
wall time: about 38.4 s
max RSS: about 1.57 GiB
```

Layer checkpoints:

```text
layer 0:
  top token: "avia"
  " Paris" rank: 3,379
  " Paris" score: about 6.33

layer 7:
  top token: "reland"
  " Paris" rank: 116,682
  " Paris" score: about 0.71

layer 23:
  top token: " occurrence"
  " Paris" rank: 172,423
  " Paris" score: about -1.18

layer 39:
  top token: "ien"
  " Paris" rank: 22,836
  " Paris" score: about 2.55
```

Early-layer trace:

```text
layer 0: rank 3,379, score 6.33
layer 1: rank 34,183, score 2.97
layer 2: rank 14,083, score 3.84
layer 3: rank 33,215, score 3.12
layer 4: rank 26,171, score 3.58
layer 5: rank 86,193, score 0.56
layer 6: rank 67,792, score 0.21
layer 7: rank 116,682, score 0.71
```

The expected-token signal is visible after layer 0, collapses through the early
stack, especially around layer 5, and only partially recovers by the final
layer. This gives a concrete circuit-tracing target before more compression:
early-layer routed/attention effects are where the source path loses the
France association.

Arithmetic control prompt, `2 + 2 = ` scoring `4`:

```text
layer 0: rank 62, score 7.81
layer 7: rank 112,398, score -0.22
layer 23: rank 62,346, score 1.88
layer 39: rank 14, score 13.82
```

The target collapses early here too, but recovers late. A late trace showed
`4` still bad at layers 24/28/32/36, then near-winning at layer 39.

Layer-39 staged comparison:

```text
math post-mixer:
  "4" rank: 90
  score: about 10.86

math post-MoE:
  "4" rank: 14
  score: about 13.82

France post-mixer:
  " Paris" rank: 22,894
  score: about 2.68

France post-MoE:
  " Paris" rank: 22,836
  score: about 2.55
```

So early target collapse is not unique to the France prompt. The difference is
that arithmetic has a late layer-39 MoE recovery path; France does not.

Layer-39 contribution traces show the difference:

```text
math shared expert:
  "4" rank: 44
  score: about 12.00

math expert 238, weight 0.514:
  direct "4" score: about -1.12
  cumulative "4" rank: 66
  cumulative score: about 10.41

math expert 149, weight 0.114:
  direct "4" score: about +2.22
  direct top boosted tokens: "2", "7", "3"
  cumulative "4" rank: 19
  cumulative score: about 13.19

math full layer-39 MoE:
  "4" rank: 14
  score: about 13.82

France shared expert:
  " Paris" rank: 32,590
  score: about 2.15

France first routed experts:
  expert 224 direct " Paris" score: about +0.024
  expert 146 direct " Paris" score: about -0.016
  expert 253 direct " Paris" score: about -0.040

France full layer-39 MoE:
  " Paris" rank: 22,836
  score: about 2.55
```

Arithmetic has a concrete final-layer recovery expert path, especially expert
149. France has no comparable late target booster.

`--trace-logit-lens-stages` narrows layer 5 to its routed MoE:

```text
layer 4 post-mixer:
  " Paris" rank: 28,195
  " Paris" score: about 2.97

layer 4 post-MoE:
  " Paris" rank: 26,171
  " Paris" score: about 3.58

layer 5 post-mixer:
  " Paris" rank: 31,947
  " Paris" score: about 2.39

layer 5 post-MoE:
  " Paris" rank: 86,193
  " Paris" score: about 0.56
```

Layer 4's final-token route is dominated by expert 54 at weight about 0.92 and
slightly improves the `Paris` score. Layer 5's final-token route is spread over
experts 115/52/120/125/35/196/202/114 with weights about
0.464/0.141/0.093/0.064/0.064/0.061/0.059/0.054, and its routed MoE causes the
sharp early collapse. For this prompt, layer 5's MoE is the first concrete
circuit target.

`--trace-moe-contrib-layer 5` adds routed experts cumulatively:

```text
post-mixer:
  " Paris" rank: 31,947
  score: about 2.39

shared-only:
  " Paris" rank: 31,232
  score: about 2.49

after expert 115, weight 0.464:
  " Paris" rank: 68,131
  score: about 1.08

after expert 52, weight 0.140:
  " Paris" rank: 73,919
  score: about 0.89

after expert 120, weight 0.093:
  " Paris" rank: 83,982
  score: about 0.61

full layer-5 MoE:
  " Paris" rank: 86,193
  score: about 0.56

all layer-5 routed experts except expert 115:
  " Paris" rank: 43,735
  score: about 1.93
```

Expert 115 is the largest negative contributor to the France association at
layer 5. Experts 52 and 120 add smaller extra damage. Removing expert 115 does
not restore the post-mixer state, but it recovers most of the lost `Paris`
score.

Direct unembedding of expert 115 does not explain the whole effect:

```text
expert 115 direct " Paris" score: about -0.075
hidden norm before expert 115: about 9.155
hidden norm after expert 115: about 9.452
```

Its direct top boosted fragments are `rie`, `ervers`, and `rary`; direct
suppressed tokens include `血丝`, ` Kut`, and ` \"`. The large cumulative
`Paris` drop is therefore mostly a hidden-state geometry/final-RMSNorm
interaction, not a simple direct anti-Paris unembedding vector.

Full downstream ablation reverses the local story. With
`--source-drop-last-token-expert 5:115`, the runner removes expert 115 only for
the final token at layer 5, then runs the remaining layers normally:

```text
baseline source-top8 final:
  top token: "ien"
  " Paris" rank: 22,836
  " Paris" score: about 2.55

drop layer 5 expert 115 for final token:
  top token: "elter"
  " Paris" rank: 120,862
  " Paris" score: about -0.77
```

So expert 115 is locally harmful to the layer-5 logit lens but causally useful
for the final residual trajectory. Compression decisions need downstream
logit/rank checks; layer-local lens scores alone are not enough.

## Router Normalization Check

The checkpoint text config reports `model_type: qwen3_5_moe_text`,
`num_experts: 256`, and `num_experts_per_tok: 8`. It has no explicit
`norm_topk_prob` field, but the installed Transformers
`Qwen3_5MoeTopKRouter` always softmaxes over all experts, selects top-8, then
renormalizes those selected probabilities by their top-k sum.

The local source and sparse probes already match that rule:

```text
weights = top.values / top.values.sum(dim=-1, keepdim=True)
```

The adjacent architecture check also matches the checkpoint: 40 text layers,
with 30 `linear_attention` layers and 10 `full_attention` layers. The local
runner branches on that same `layer_types` schedule. This rules out router
top-k normalization as the source of the bad final logits; no code patch was
needed for this check.

## Dequantization and Norm Checks

The MLX affine format was checked against a temporary `mlx==0.31.2` install.
The sampled rows came from actual checkpoint tensors:

```text
language_model.model.embed_tokens, row 785, 8-bit
language_model.lm_head, row 785, 8-bit
language_model.model.layers.0.linear_attn.in_proj_qkv, row 0, 8-bit
language_model.model.layers.0.mlp.switch_mlp.gate_proj, expert 0 row 0, 4-bit
```

`mx.dequantize` matched the local low-bit unpacking and affine
`code * scale + bias` formula. The worst sampled difference was about
`1.22e-4`, consistent with BF16 scale/bias rounding. This rules out an MLX
packing-order or affine-formula bug in the local helper.

The installed Transformers implementation also confirms the norm convention
used by the local runner: standard `Qwen3_5MoeRMSNorm` multiplies by
`(1.0 + weight)`, while the gated linear-attention RMSNorm multiplies by plain
`weight` before applying `silu(gate)`.

## Chat Template Check

The raw completion prompt was not the only prompt format tested. A full
40-layer source-top8 run used the tokenizer's no-thinking chat template:

```text
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
<think>

</think>

```

Measured:

```text
context tokens: 19
wall time: about 146.7 s
max RSS: about 1.49 GiB
```

Immediate next-token result:

```text
top token: "."
Paris rank: 122,994
" Paris" rank: 115,551
"The" rank: 326
```

So the failure is not explained by using a raw prompt instead of the chat
template. The streamed source path remains bad even under the model's own
no-thinking assistant prefix.

## Current Local Artifact State

The intermediate generated packs were removed after their results were
recorded. Only the current full-depth rolling pack remains locally:

```text
generated_packs/qwen3.6-k192-rolling-routed
size: about 13 GiB
```

Older pack paths in previous notes are historical. They can be regenerated
from their recorded JSON plans, but they are not needed for the current
source-top8 probes or the full-depth K192 sparse runner.

## K192 Sparse Runner Sanity Check

The retained rolling pack was rechecked against the same sanity prompts used
for source-top8. It stays under the RAM cap but does not preserve source
logits well enough:

```text
prompt: The capital of France is
source-top8 top token: ien
source-top8 " Paris" rank: 22,836
K192 top token: -te
K192 " Paris" rank: 49,235
K192 layer-39 retained mass: about 98.10%

prompt: The quick brown fox
source-top8 top token:  types
source-top8 " jumps" rank: 3,827
K192 top token: _ue
K192 " jumps" rank: 65,205
K192 layer-39 retained mass: about 97.62%

prompt: 2 + 2 =
source-top8 top token: space
source-top8 "4" rank: 14
K192 top token: 1
K192 "4" rank: 5
K192 layer-39 retained mass: about 100.00%
```

The compressed path is therefore only a sparse-compute experiment, not an
accepted compression. The next compression gate needs to compare downstream
logit/rank fidelity against source-top8, not just retained router mass.

`tools/qwen_sparse_fidelity_check.py` is the current gate. It runs each case
through source-top8 and the sparse pack, then compares top token, target rank
regression, and target score drop.

Command:

```bash
python3 tools/qwen_sparse_fidelity_check.py --local-dir "$SNAP" \
  --max-rank-regression 1000 --max-score-drop 1.0 \
  --out docs/plans/qwen3.6-k192-rolling-fidelity-check.json
```

Measured:

```text
wall time: about 156.9 s
max RSS: about 1.64 GiB
overall pass: false
```

Saved result:

```text
docs/plans/qwen3.6-k192-rolling-fidelity-check.json
```

All three built-in cases fail because the sparse top token changes. France and
fox also have large target-rank regressions. Math improves the target rank
from 14 to 5, but still fails compression fidelity because the top token
changes from space to `1`.

## Prompt-Local Adaptive Cache

The fidelity gate also supports a prompt-local adaptive candidate:

```bash
python3 tools/qwen_sparse_fidelity_check.py --local-dir "$SNAP" \
  --candidate prompt-cache --prompt-cache-k 64 \
  --max-rank-regression 0 --max-score-drop 0.01 \
  --out docs/plans/qwen3.6-prompt-cache-k64-fidelity-check.json
```

Results:

```text
K32 prompt-cache:
  saved: docs/plans/qwen3.6-prompt-cache-k32-fidelity-check.json
  overall pass: false
  France: fail, target rank 22,836 -> 140,498
  fox: pass, target rank 3,827 -> 3,827
  arithmetic: fail, target rank 14 -> 208,216

K64 prompt-cache:
  saved: docs/plans/qwen3.6-prompt-cache-k64-fidelity-check.json
  wall time: about 197.8 s
  max RSS: about 1.61 GiB
  overall pass: true
  all three built-in cases exactly matched source-top8 top token, target rank, and target score
```

This is the first passing adaptive sparse-compute fidelity path for the short
sanity prompts. It is not a quality win by itself: K64 preserves source-top8
logits, and source-top8 still gives bad next tokens on the factual and fox
prompts. It also relies on these prompts being short enough that the union of
active top-8 experts per layer fits inside K64. Longer prompts need their own
gate result.

## Prompt-Local K64 Greedy Generation

The same adaptive path was tested for three greedy tokens on arithmetic:

```text
prompt: 2 + 2 =
source-top8 tokens: space, s, :
prompt-cache K64 tokens: space, s, :
source-top8 final text: 2 + 2 =  s:
prompt-cache K64 final text: 2 + 2 =  s:
max RSS: about 1.69 GiB
```

This proves the K64 prompt-local sparse path can preserve source greedy
generation on this short prompt. It does not prove useful model behavior:
source-top8 itself generates the bad continuation.

## Source Prompt Variants

Simple prompt changes did not fix source-top8 quality:

```text
saved summary: docs/plans/qwen3.6-source-prompt-variants.json
max RSS: about 1.57 GiB

2 + 2 =
  top token: space
  "4" rank: 14

2 + 2 =
  without trailing space
  top token: a
  "4" rank: 33

2+2=
  top token: uer
  "4" rank: 1,192

Question: What is 2 + 2?
Answer:
  top token: space
  "4" rank: 1,882

The capital of France is
  top token: ien
  " Paris" rank: 22,836

Q: What is the capital of France?
A:
  top token: " ("
  " Paris" rank: 12,506
```

The Q/A format improves the France target rank but still leaves the correct
token far from the top. Arithmetic is best with the original trailing-space
prompt, but greedy still starts with another space. The source quality issue is
therefore not explained by simple spacing or Q/A prompt formatting.

A second small template sweep also failed to produce a correct source-top8 next
token:

```text
saved: docs/plans/qwen3.6-template-sweep-v2.json
max RSS: about 2.00 GiB

auto no-thinking chat:
  top token: "."
  "." rank: 2
  "The" rank: 326
  " Paris" rank: 115,551

manual assistant chat without thinking tags:
  top token: 聊
  "The" rank: 169
  "Paris" rank: 37,089
  " Paris" rank: 87,060

answer-only instruction:
  top token: ser
  " Paris" rank: 89,781

raw question plus completion:
  top token: " Jesus"
  " Paris" rank: 4,971
```

The raw question-plus-completion format improves ` Paris` the most, but still
misses by thousands of ranks. So the bad source behavior is not just the
official no-thinking template.

For the best template in that sweep, normalizing each `lm_head` row did not
fix the wrong top token:

```text
saved: docs/plans/qwen3.6-best-template-normalized-head.json
max RSS: about 1.68 GiB

prompt: Question: What is the capital of France?
        The capital of France is

raw lm_head:
  top token: " Jesus"
  " Paris" rank/score: 4,971 / 3.99
  "." rank/score: 184 / 8.22

row-normalized lm_head:
  top token: " Jesus"
  " Paris" rank/score: 4,077 / 5.19
  "." rank/score: 381 / 8.77
```

So the bad ` Jesus` completion is not mainly a high-norm output-row artifact.
The hidden direction is genuinely closer to that wrong token than to ` Paris`.

A block-boundary lens on the same best template shows where that wrong token
appears:

```text
saved: docs/plans/qwen3.6-best-template-block-logit-lens.json
max RSS: about 1.68 GiB
```

| Layer | Top token | ` Jesus` rank | ` Paris` rank |
|---:|---|---:|---:|
| 3 | `重的` | 60,689 | 124,506 |
| 7 | `ardy` | 184,911 | 92,143 |
| 11 | `q` | 204,074 | 30,373 |
| 15 | `.IO` | 72,267 | 66,531 |
| 19 | `mq` | 124,000 | 31,859 |
| 23 | `ép` | 94,332 | 67,522 |
| 27 | `ityEngine` | 224,630 | 171,292 |
| 31 | `地发现` | 66,003 | 132,949 |
| 35 | ` Blast` | 394 | 124,111 |
| 39 | ` Jesus` | 1 | 4,971 |

` Paris` is weak but most visible around layers 11 and 19. The wrong ` Jesus`
completion becomes linearly readable only late, jumping to rank 394 at layer 35
and rank 1 at layer 39.

## Chat Prompt Cache Size

The no-thinking chat template has 19 context tokens, so K64 is no longer enough
to preserve source-top8:

```text
prompt: tokenizer no-thinking chat template for "What is the capital of France?"
context tokens: 19

K64:
  saved: docs/plans/qwen3.6-chat-prompt-cache-k64-fidelity.json
  source top token: "."
  K64 top token: led
  last-layer retained mass: about 90.61%
  "." rank: 2 -> 725

K128:
  saved: docs/plans/qwen3.6-chat-prompt-cache-k128-fidelity.json
  source top token: "."
  K128 top token: "."
  last-layer retained mass: effectively 100%
  tracked rank deltas: 0
  tracked score deltas: 0
  max RSS: about 1.56 GiB
```

So adaptive K must scale with prompt route diversity. K64 is a passing cache
size for the short sanity prompts, while K128 is the first passing size for
this 19-token chat prompt.

`tools/qwen_prompt_route_requirements.py` reports the prompt-local route
requirements. For the same no-thinking chat prompt:

```text
saved: docs/plans/qwen3.6-chat-route-requirements.json
context tokens: 19
max unique routed experts/layer: 101 at layer 4
mean unique routed experts/layer: about 82.4
exact prompt-cache routed experts across all layers: 3,297
exact prompt-cache payload estimate: about 5.43 GiB
fixed K64 payload estimate: about 4.22 GiB
fixed K101 payload estimate: about 6.66 GiB
fixed K128 payload estimate: about 8.44 GiB
```

This is the clearest compression result so far: fixed K64 is too small, fixed
K128 preserves fidelity but exceeds the 8 GiB pack budget, while exact
per-layer adaptive caching fits under 8 GiB for this chat prompt and preserves
source-top8.

The exact prompt-cache path now has a direct verifier:

```text
saved: docs/plans/qwen3.6-chat-prompt-exact-fidelity.json
candidate: prompt-exact
pass: true
source top token: "."
candidate top token: "."
target "." rank: 2 -> 2
rank regression: 0
score drop: 0.0
total kept routed experts: 3,297
max kept experts/layer: 101
mean kept experts/layer: 82.425
max RSS: about 2.06 GiB
```

This is the current accepted sparse-compute gate: it preserves the source-top8
next-token result while using only the prompt-local routed expert union, not a
fixed K128 allocation for every layer.

## Materialized Prompt Pack

The exact prompt-local route set was also extracted into a reusable routed
pack to test whether the source-streamed cache result survives materialization:

```text
exact route plan: docs/plans/qwen3.6-chat-exact-route-plan.json
exact routed experts: 3,297
max routed experts/layer: 101
estimated routed payload: about 5.43 GiB
materialized pack: generated_packs/qwen3.6-chat-exact-routed
extracted tensor payload: 5,875,892,224 bytes
extract max RSS: about 1.03 GiB
```

That exact pack did not preserve source logits:

```text
saved: docs/plans/qwen3.6-chat-exact-pack-fidelity.json
source top token: "."
exact-pack top token: |
last-layer retained mass: about 96.59%
```

Three measured repair passes added routes observed from the materialized sparse
trajectory:

```text
repair1 plan: docs/plans/qwen3.6-chat-repaired-route-plan.json
  added experts: 53
  total routed experts: 3,350
  estimated routed payload: about 5.52 GiB

repair2 plan: docs/plans/qwen3.6-chat-repaired2-route-plan.json
  added experts: 22
  total routed experts: 3,372
  estimated routed payload: about 5.56 GiB

repair3 plan: docs/plans/qwen3.6-chat-repaired3-route-plan.json
  added experts: 3
  total routed experts: 3,375
  estimated routed payload: about 5.56 GiB
  materialized pack: generated_packs/qwen3.6-chat-repaired3-routed
  extracted tensor payload: 6,013,911,040 bytes
```

The third repaired pack still failed the chat-prompt fidelity check:

```text
saved: docs/plans/qwen3.6-chat-repaired3-pack-fidelity.json
top token: |
"." rank: 136
"." score: about 9.47
last-layer retained mass: effectively 100%
fidelity probe max RSS: about 1.93 GiB
```

The failure is not an extraction or row-ordering bug. A same-input source-vs-pack
check found max relative L2 error of about `5.7e-8` across layer outputs:

```text
saved: docs/plans/qwen3.6-chat-repaired3-pack-vs-source-same-input.json
max all-token relative L2: about 5.7e-8
max last-token relative L2: about 5.3e-8
max RSS: about 1.46 GiB
```

The actual failure mode is trajectory instability. When the repaired3 sparse
pack feeds its own hidden state forward, tiny numerical differences compound in
later layers:

```text
saved: docs/plans/qwen3.6-chat-repaired3-layer-drift.json
layer 31 last-token relative L2: about 0.469
layer 35 last-token relative L2: about 0.794
layer 39 last-token relative L2: about 1.373
layer 39 source/sparse route overlap: 2 / 8 experts
layer 39 sparse retained mass: effectively 100%
```

So the source-streamed prompt cache is the accepted sparse-compute path for
this prompt. A materialized reusable pack is not yet accepted, even under the
8 GiB payload target, because fp32-level differences are enough to push late
layers onto a different hidden/routing trajectory.

## Chat Layer-39 Circuit Probe

The current accepted sparse gate preserves a bad source behavior for the
no-thinking chat prompt, so the next useful question is what the final MoE block
is doing. A layer-39 contribution trace was run on the same prompt:

```text
saved: docs/plans/qwen3.6-chat-layer39-circuit.json
prompt: tokenizer no-thinking chat template for "What is the capital of France?"
context tokens: 19
final top token: "."
"." rank: 2
" Paris" rank: 115,551
max RSS: about 2.00 GiB
```

Layer-39 last-token routing:

```text
experts: 209, 19, 142, 98, 221, 238, 83, 231
weights: 0.1878, 0.1358, 0.1221, 0.1155, 0.1147, 0.1141, 0.1080, 0.1019
```

Logit-lens stages for the final token:

```text
post mixer:
  top token: uce
  "." rank/score: 7 / 11.72
  " Paris" rank/score: 104,315 / 0.38

after shared expert:
  top token: "."
  "." rank/score: 2 / 17.67
  " Paris" rank/score: 134,887 / -1.86

after routed expert 209:
  top token: "."
  "." rank/score: 1 / 17.96
  " Paris" rank/score: 116,688 / -1.46

after all routed experts:
  top token: "."
  "." rank/score: 1 / 17.53
  " Paris" rank/score: 115,550 / -1.24
```

Direct unembedding of the shared contribution vector:

```text
shared contribution norm: about 19.26
direct top token: "."
direct "." rank/score: 1 / 2.25
direct " Paris" rank/score: 75,817 / -0.49
direct "The" rank/score: 937 / 0.65
most suppressed top token: " ingy" at about -3.49
```

The final-layer story is simple: the shared expert turns the hidden state into
a punctuation-completion state, and the routed experts mostly keep that state
alive. The routed experts' direct unembedding tops are fragments such as
`ient`, `un`, `tn`, and `)..`; none acts like a Paris-answer feature.

A causal ablation confirms the shared-expert role:

```text
saved: docs/plans/qwen3.6-chat-layer39-shared-ablation.json
ablation: subtract layer-39 shared-expert contribution for the final token only
shared contribution norm: about 19.26
max RSS: about 2.00 GiB

baseline:
  top token: "."
  "." rank/score: 2 / 17.53
  " Paris" rank/score: 115,551 / -1.24

drop layer-39 shared:
  top token: uff
  "." rank/score: 15 / 11.55
  " Paris" rank/score: 85,850 / 0.93
```

Dropping the shared expert removes the final `.` top token and improves
` Paris`, but the answer token is still far from usable. So layer 39's shared
expert is causal for punctuation; it is not merely hiding a ready Paris answer.

## Chat Block Logit Lens

A block-boundary logit lens was also run on the same no-thinking chat prompt,
tracing layers 3, 7, ..., 39:

```text
saved: docs/plans/qwen3.6-chat-block-logit-lens.json
max RSS: about 2.07 GiB
final top token: "."
```

The target answer token never becomes a strong block-boundary candidate:

| Layer | Top token | `.` rank | ` Paris` rank | `The` rank |
|---:|---|---:|---:|---:|
| 3 | `zg` | 70,242 | 45,886 | 79,432 |
| 7 | `只要是` | 202,149 | 156,122 | 202,388 |
| 11 | `无影` | 20,692 | 175,099 | 10,773 |
| 15 | `arak` | 3,722 | 145,614 | 126,764 |
| 19 | `以太` | 229,561 | 84,884 | 141,781 |
| 23 | `Spl` | 35,769 | 170,054 | 56,513 |
| 27 | `阅读量` | 204,333 | 204,084 | 31,109 |
| 31 | `زون` | 226,660 | 239,751 | 95,014 |
| 35 | `ELE` | 93,497 | 190,291 | 160,023 |
| 39 | `.` | 2 | 115,551 | 326 |

This narrows the failure: the model does not form a clean ` Paris` completion
and then overwrite it at the end. At this lens resolution, the answer feature
is never linearly readable from the sampled residual states; the final layer
mainly injects punctuation.

## Conclusion

The sparse runner now executes all 40 layers under the 8 GB RAM cap. Route
mass is high after full-context recalibration, but static packs still fail
downstream logit fidelity. The norm fix removed one real fidelity bug, and
source top-8 shows K192 retention is not the immediate culprit. One-layer and
streamed full-run Transformers-layer checks show the source-dequant path itself
produces the same bad raw-prompt top token. Official MLX generation also does
not fit the 8 GB budget, and the calibration profile shows fixed K32/K64
pruning is too lossy.

The current useful path is prompt-specific/adaptive sparse compute with a
strict top-token/rank fidelity gate. For the 19-token no-thinking chat prompt,
source-streamed K128/exact prompt-cache preserves source-top8 under the RAM
cap. The materialized exact/repaired packs stay under the payload target and
their tensors match source on same-input checks, but the autoregressive hidden
trajectory is not stable enough yet to claim a reusable compressed pack.

For interpretability, the same chat prompt now has a layer-39 circuit trace.
It shows the final shared expert, not a routed Paris expert, is the main local
move toward the `.` completion. The block-boundary lens also shows ` Paris`
never becomes a strong linear candidate before the final punctuation move.
Dropping the final shared expert removes the punctuation top token but still
does not recover the answer.
