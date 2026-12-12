# Qwen3.6-35B-A3B MoE Compression Plan

Goal: build a compression and sparse-compute path that can do useful local work
under an 8 GB RAM cap. Do not try to load the full BF16 checkpoint locally.

Target model: `Qwen/Qwen3.6-35B-A3B`.
Starting pack: `unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit`.

Official config facts from `config.json`:

| Field | Value |
|---|---:|
| Total checkpoint payload | ~67.0 GiB BF16 |
| Text-only payload | ~65.6 GiB BF16 |
| Text routed experts | 60.0 GiB BF16 |
| Unsloth MLX 4-bit payload | ~20.15 GiB |
| Unsloth MLX routed experts | 16.875 GiB actual |
| Text layers | 40 |
| Hidden size | 2048 |
| Routed experts/layer | 256 |
| Routed experts/token/layer | 8 |
| Routed expert intermediate | 512 |
| Shared expert intermediate | 512 |
| Vocab size | 248,320 |
| Attention pattern | 3 linear-attention layers, then 1 full-attention layer, repeated |
| Router weighting | softmax over 256 experts, select top-8, renormalize selected top-8 probabilities |
| MLX affine dequant | low-to-high bit unpacking, then `code * scale + bias` |
| Standard RMSNorm | multiply by `(1 + weight)` |
| Gated RMSNorm | multiply by `weight`, then `silu(gate)` |

One routed expert has two stored tensors:

```text
gate_up: [1024, 2048] = fused gate + up
down:    [2048, 512]

params/expert = 3 * 2048 * 512
              = 3,145,728 params
BF16 bytes    = 6.00 MiB
```

## What This PC Can Do Now

Use `tools/qwen_moe_probe.py`. It can fetch only config, index, and safetensors
headers using HTTP range reads, or inspect the downloaded local snapshot.

```bash
python3 tools/qwen_moe_probe.py
```

That gives:

```text
bytes by tensor class
routed expert bytes/layer
bytes/expert by bit width
bytes touched/token for configured top-k
K-per-layer pack budgets
```

This is real accounting and safe under 8 GB RAM.

Local Unsloth snapshot command:

```bash
SNAP="$HOME/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/snapshots/6700c3e5bdeb050a379c8d2a4133f43f3647f20f"
python3 tools/qwen_moe_probe.py --local-dir "$SNAP" --model unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit
```

Layer-level inspection:

```bash
python3 tools/qwen_mlx_layer_inspect.py --local-dir "$SNAP" --layer 0 --expert 0 --expert 1
```

This loads only the layer router and selected expert slices. A layer-0 run over
two experts peaked at about 246 MB RSS.

Router-norm seed plan:

```bash
python3 tools/qwen_mlx_seed_plan.py --local-dir "$SNAP" --keep 32 \
  --out docs/plans/qwen3.6-k32-router-norm-seed-plan.json
```

This loads the 40 router matrices and peaked at about 228 MB RSS. The output is
a scaffold for pack-building, not a measured pruning result.

K32 routed-pack extraction:

```bash
python3 tools/qwen_mlx_extract_routed_pack.py \
  --local-dir "$SNAP" \
  --plan docs/plans/qwen3.6-k32-router-norm-seed-plan.json \
  --out generated_packs/qwen3.6-k32-router-norm-routed \
  --overwrite
```

This writes one custom safetensors shard per layer, each containing the full
router and only the 32 kept routed experts for `gate_proj`, `up_proj`, and
`down_proj`. It is not directly MLX-loadable; it is the routed-expert payload
for a DS4-style sparse runner.

Embedding-proxy prompt routing:

```bash
python3 tools/qwen_prompt_router_probe.py --local-dir "$SNAP" \
  --prompt "Write a Python function to parse JSON safely and return useful errors." \
  --last-tokens 16 --topk 8
```

This dequantizes only the prompted token embedding rows, applies layer-0
RMSNorm, and routes them through the real layer-0 router. It does not run
attention or prior layers, so it is not real MoE firing. Use it as a cheap
sanity check for tokenizer/dequant/router math and K-plan coverage.

Sparse MLP proxy:

```bash
python3 tools/qwen_sparse_mlp_probe.py --local-dir "$SNAP" \
  --prompt "Write a Python function to parse JSON safely and return useful errors." \
  --last-tokens 4 --router-topk 8 --max-experts 2
```

This computes `down_proj(silu(gate_proj(x)) * up_proj(x))` using real packed
q4 routed expert tensors from the generated K32 pack. The input is still a
normalized embedding proxy, not a true layer hidden state.

Prompt-proxy K32 plan:

```bash
python3 tools/qwen_prompt_route_plan.py --local-dir "$SNAP" \
  --keep 32 --last-tokens 24 --topk 8 \
  --baseline-plan docs/plans/qwen3.6-k32-router-norm-seed-plan.json \
  --out docs/plans/qwen3.6-k32-prompt-proxy-plan.json

python3 tools/qwen_mlx_extract_routed_pack.py \
  --local-dir "$SNAP" \
  --plan docs/plans/qwen3.6-k32-prompt-proxy-plan.json \
  --out generated_packs/qwen3.6-k32-prompt-proxy-routed \
  --overwrite
```

This is the current best local routed pack. It uses calibration prompt proxy
routes across all 40 layers instead of static router row norms.

True layer-0 route trace:

```bash
python3 tools/qwen_layer0_trace.py --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-k32-prompt-proxy-routed \
  --prompt "Write a Python function to parse JSON safely." \
  --last-tokens 6 --topk 8
```

This runs the actual layer-0 Gated DeltaNet token mixer before routing. It is a
true layer-0 hidden-state router trace, but still stops before full model
generation.

## What This PC Cannot Honestly Measure Yet

It cannot know which expert IDs fire on real prompts without hidden states from
a real forward pass. Router weights alone are not enough; MoE firing depends on
the post-attention, normalized hidden vector at each layer.

So the local workflow is:

```text
1. Use this machine for exact checkpoint accounting and pack budgets.
2. Build low-bit and block-sparse kernel microbenchmarks in Rust.
3. Analyze router traces if they are captured elsewhere or from a small local pack.
4. Only then build expert-prune plans.
```

Do not report random-hidden router samples as real model behavior.

## Compression Order

Compress routed experts first. Leave routers, norms, embeddings, attention/SSM,
and output head alone until routed experts are understood.

Why: routed experts dominate the text checkpoint, and each token activates:

```text
40 layers * 8 routed experts = 320 routed expert calls/token
```

At BF16 this is far too much memory traffic. At q2 it is still large but starts
to be testable.

Approx routed expert bytes touched/token:

| Expert format | Bytes/token |
|---|---:|
| Unsloth MLX actual | ~0.527 GiB |
| BF16 | ~1.875 GiB |
| q8 | ~0.938 GiB |
| q4 | ~0.469 GiB |
| q2 | ~0.234 GiB |
| q1.58 | ~0.185 GiB |

Qwen3.6 is much more realistic than DeepSeek-V4-Flash for this project because
each expert is only ~6 MiB BF16, not ~48 MiB BF16. The Unsloth MLX pack stores
routed experts as packed `U32` q4 weights plus BF16 scales and biases:

```text
routed weight payload: 15.000 GiB
routed scales payload:  0.938 GiB
routed biases payload:  0.938 GiB
```

Do not confuse q4 code histograms with real sparsity. In affine MLX
quantization, a frequent nibble value is a quantized bucket; it is not
automatically a zero weight.

## First Pack Targets

Uniform keep-per-layer budgets for routed experts only:

| Pack | Experts/layer | q2 routed pack | q4 routed pack |
|---|---:|---:|---:|
| K8 | 8 | ~0.23 GiB | ~0.47 GiB |
| K16 | 16 | ~0.47 GiB | ~0.94 GiB |
| K32 | 32 | ~0.94 GiB | ~1.88 GiB |
| K64 | 64 | ~1.88 GiB | ~3.75 GiB |
| K128 | 128 | ~3.75 GiB | ~7.50 GiB |
| K256 | 256 | ~7.50 GiB | ~15.00 GiB |

For 8 GB RAM, start with:

```text
text-only K16/K32 Unsloth-MLX routed expert subset
then q2 conversion for K32/K64 if quality survives
8-bit non-expert core, then compress output head
short context
explicit expert cache
no vision tensors
no MTP tensors until base text path works
```

The downloaded Unsloth pack is still not an 8 GB resident model:

```text
full actual routed experts: 16.875 GiB
non-routed text payload:     3.274 GiB
```

K32 actual routed experts are about 2.109 GiB. That leaves room for the
non-routed core, short KV/scratch, and analysis buffers under an 8 GB cap.

## Firing / Sparsity Measurements Needed

Trace records should be tiny:

```text
token_pos u32
token_id u32
layer u16
top_experts [u16; 8]
router_weights_q15 [u16; 8]
router_entropy_q15 u16
hidden_norm_q15 u16
expert_out_norm_q15 [u16; 8]
```

From traces, compute:

```text
expert frequency by layer
router mass by expert
top-1/top-2/top-4 cumulative mass
router entropy by layer and token class
expert output norm
REAP-style score = frequency * router_mass * output_norm
```

Use the results to decide:

```text
hot experts: dense q2/q4
warm experts: block-sparse q2
cold experts: low-rank q4 rank 64/128
rare experts: remap/remove
```

## Adaptive Sparse Firing

Qwen3.6 fires 8 routed experts/layer by default. CPU path should test adaptive
top-k after a teacher trace exists:

```text
if top1_mass >= 0.80: use top-1
elif top2_mass >= 0.92: use top-2
elif top4_mass >= 0.98: use top-4
else: use top-8 fallback
```

Report:

```text
avg experts/layer/token
% top1, % top2, % top4, % fallback
KL vs teacher logits
top-1 token agreement
top-10 overlap
bytes touched/token
```

## DS4 And Circuit-Tracing Lessons

Use DS4's engineering shape, not its exact file format:

```text
narrow model-specific runner
explicit expert-aware cache
small golden prompt/test-vector fixtures
activation/imatrix-style importance data
no generic mmap page-fault cache as the main design
```

Use Anthropic's circuit-tracing work as the measurement style:

```text
prompt-specific traces
feature/module attribution graph
perturbation tests after a hypothesis
```

For this project, the first practical attribution graph is coarse:

```text
tokens -> layers -> router top-k -> expert IDs -> expert output norms -> logits
```

Do not claim to understand "how it thinks" from weight inspection alone.

## Rust Work, In Order

1. Add low-bit matrix microbenchmarks, independent of transformers.
2. Implement dense q2/q4 matvec without dequantizing the whole matrix.
3. Implement block-sparse q2 matvec with 16x64 and 32x64 blocks.
4. Add a trace reader and expert scorer.
5. Generate K32/K64/K128 prune plans from trace scores.

Skip custom pack format until a q2 dense kernel and trace scorer exist.

Immediate local evidence gathered:

```text
Unsloth MLX snapshot downloaded locally.
Layer 0 router shape: [256, 2048], about 1 MiB BF16.
Layer 0 selected expert projection slices: 0.5 MiB packed U32 each.
Layer 0 router row norm range: 0.809742..1.50757.
Layer 0 nearest router-row cosine seen: about 0.884 for experts 212 and 218.
Layer 0 expert 0 q4 code entropy:
  gate_proj 2.5971 bits
  up_proj   2.6104 bits
  down_proj 3.0488 bits
K32 router-norm seed plan routed payload estimate: 2.264924160 GB.
K32 routed pack generated:
  generated_packs/qwen3.6-k32-router-norm-routed
  disk size: about 2.1 GiB
  extractor peak RSS: about 406 MB
  per-layer tensor count: 10
  layer 0 routed expert tensors shape: [32, ...]
Embedding-proxy prompt probe:
  peak RSS: about 443 MB
  coding prompt top-1 keep rate: 38.46%
  agent/tool prompt top-1 keep rate: 12.50%
  general MoE prompt top-1 keep rate: 18.75%
  conclusion: router-row norm alone is too weak for pruning
Sparse MLP proxy:
  peak RSS: about 497 MB
  coding prompt token "Ġerrors": expert 76 output norm 1.258
  agent prompt token "Ġthe": no K32 expert in router top-8
  conclusion: K32 seed needs trace-derived replacement
Prompt-proxy K32 plan:
  corrected proxy top-1 keep rate: 74.06% vs 31.99% router-norm baseline
  corrected proxy top-8 mass retained: 61.03% vs 26.66% router-norm baseline
  generated pack: generated_packs/qwen3.6-k32-prompt-proxy-routed
  pack size: about 2.1 GiB
  extractor peak RSS: about 407 MB
True layer-0 route trace:
  peak RSS: about 1.05 GB
  coding prompt true layer-0 top-1 keep rate: 66.67%
  agent/tool prompt true layer-0 top-1 keep rate: 16.67%
  general prompt true layer-0 top-1 keep rate: 33.33%
  conclusion: next pack should use true hidden-state traces, at least for layer 0
Sparse prefix trace over layers 0..2:
  peak RSS: about 1.09 GB
  coding prompt retained top-8 routed mass:
    layer 0: 45.34%
    layer 1: 40.08%
    layer 2: 16.25%
  coding prompt top-1 keep rate:
    layer 0: 50.00%
    layer 1: 75.00%
    layer 2: 25.00%
  conclusion: embedding/prompt-proxy K32 is a runner scaffold, not a quality prune plan
True-prefix route planner:
  tool: tools/qwen_true_prefix_route_plan.py
  layers: 0..2 only, stops before first full-attention layer
  plan generation peak RSS: about 1.09 GB
  K32 true-prefix retained top-8 mass: 80.07% mean
  K64 true-prefix retained top-8 mass: 95.11% mean
  generated plans:
    docs/plans/qwen3.6-k32-true-prefix-plan.json
    docs/plans/qwen3.6-k64-true-prefix-plan.json
  generated pack:
    generated_packs/qwen3.6-k64-true-prefix-routed
    tensor payload: about 343 MB for layers 0..2
  sparse runner recheck with K64 true-prefix pack:
    peak RSS: about 1.09 GB
    coding prompt retained mass:
      layer 0: 83.46%
      layer 1: 70.66%
      layer 2: 36.55%
    conclusion: better, but layer-2 drift needs adaptive fallback or sparse-aware plan generation
Sparse-aware prefix replanning:
  tool: tools/qwen_sparse_prefix_route_plan.py
  source states: sparse runner hidden states, not teacher full-source hidden states
  generated plans:
    docs/plans/qwen3.6-k96-sparse-prefix-plan.json
    docs/plans/qwen3.6-k128-sparse-prefix-plan.json
  generated packs:
    generated_packs/qwen3.6-k96-sparse-prefix-routed
    generated_packs/qwen3.6-k128-sparse-prefix-routed
  K128 tensor payload for layers 0..2: about 683 MB
  K128 sparse trace peak RSS: about 1.07 GB
  coding prompt retained mass:
    layer 0: 86.87%
    layer 1: 89.43%
    layer 2: 80.18%
  unseen technical prompt retained mass:
    layer 0: 98.03%
    layer 1: 92.89%
    layer 2: 90.36%
  conclusion: K128 sparse-aware is the current best prefix pack; next blocker is layer-3 full attention/logits
Layer-3 full attention:
  implemented Qwen3.5 MoE full-attention mixer:
    q_proj query/gate chunk
    q/k head RMSNorm with (1 + weight)
    partial RoPE, rotary dim 64
    causal suffix attention
    sigmoid attention gate before o_proj
  generated 4-layer composite K128 pack:
    generated_packs/qwen3.6-k128-sparse-prefix-plus-layer3-routed
    tensor payload: about 910 MB
    coding prompt layer-3 retained mass: 80.19%
    unseen technical prompt layer-3 retained mass: 68.36%
  generated 4-layer sparse-aware K160 pack:
    generated_packs/qwen3.6-k160-sparse-prefix-plus-layer3-routed
    tensor payload: about 1.14 GB
    timed 4-layer trace peak RSS: about 1.09 GB
    coding prompt layer-3 retained mass: 89.44%
    unseen technical prompt layer-3 retained mass: 78.16%
  caveat: full attention currently attends only over the sampled suffix, not a KV cache for the omitted prompt prefix
  conclusion: layer 3 is executable under 8 GB; next blocker is final norm/lm_head logits or a real KV cache
Layer-3 logits probe:
  tool: tools/qwen_layer3_logits_probe.py
  method:
    run sparse layers 0..3
    apply language_model.model.norm
    stream quantized language_model.lm_head in 8192-row vocab chunks
  lm_head logical shape: [248320, 2048]
  coding prompt:
    peak RSS: about 1.66 GB
    top token after 4 layers: "up"
    layer-3 retained mass: 89.44%
  unseen technical prompt:
    peak RSS: about 1.66 GB
    top token after 4 layers: newline
    layer-3 retained mass: 78.16%
  conclusion: output projection works under 8 GB, but 4-layer logits are not semantically useful yet
Layers 0..7 sparse execution:
  generated K160 source plan:
    docs/plans/qwen3.6-k160-true-prefix-layers0-7-plan.json
    planner peak RSS: about 1.09 GB
  generated composite K160 pack:
    generated_packs/qwen3.6-k160-sparse-prefix-plus-layers4-7-routed
    tensor payload: about 2.27 GB
    coding layer-7 retained mass: 78.97%
    unseen layer-7 retained mass: 63.16%
  generated K192 sparse-aware pack:
    generated_packs/qwen3.6-k192-sparse-prefix-layers0-7-routed
    tensor payload: about 2.73 GB
    coding layer-7 retained mass: 93.78%
    unseen layer-7 retained mass: 65.99%
  streamed 8-layer logits:
    coding peak RSS: about 1.59 GB, top token: "icont"
    unseen peak RSS: about 1.68 GB, top token: "signals"
  conclusion: two 4-layer blocks now run under 8 GB; logits are still not generation-quality
Calibration v2 for layers 0..7:
  prompt file: docs/plans/qwen3.6-calibration-prompts-v2.txt
  calibration size: 10 prompts, 6 suffix tokens each
  generated plan: docs/plans/qwen3.6-k192-sparse-prefix-layers0-7-v2-plan.json
  generated pack: generated_packs/qwen3.6-k192-sparse-prefix-layers0-7-v2-routed
  pack tensor payload: about 2.73 GB
  planner peak RSS: about 1.08 GB
  extraction peak RSS: about 1.34 GB
  held-out refactor prompt layer-7 retained mass: 99.04%
  held-out suffix-attention prompt layer-7 retained mass: 86.63%
  held-out logits peak RSS: about 1.66 GB
  conclusion: broader calibration improves routing, but 8-layer logits remain nonsensical
Layers 0..11 sparse execution:
  generated source plan: docs/plans/qwen3.6-k192-true-prefix-layers0-11-plan.json
  generated composite plan: docs/plans/qwen3.6-k192-sparse-prefix-plus-layers8-11-plan.json
  generated pack: generated_packs/qwen3.6-k192-sparse-prefix-plus-layers8-11-routed
  pack tensor payload: about 4.09 GB
  source planner peak RSS: about 1.09 GB
  extraction peak RSS: about 1.34 GB
  refactor trace peak RSS: about 1.07 GB
  suffix-attention trace peak RSS: about 1.09 GB
  refactor layer-11 retained mass: 96.24%
  suffix-attention layer-11 retained mass: 74.76%
  streamed logits peak RSS: about 1.66-1.68 GB
  conclusion: three 4-layer blocks run under 8 GB; logits remain nonsensical
Full-context layers 0..11 calibration:
  generated plan: docs/plans/qwen3.6-k192-sparse-prefix-layers0-11-fullctx-plan.json
  generated pack: generated_packs/qwen3.6-k192-sparse-prefix-layers0-11-fullctx-routed
  pack tensor payload: about 4.09 GB
  planner peak RSS: about 1.09 GB
  extraction peak RSS: about 1.34 GB
  calibration tokens: 180
  old pack retained mass on full-context calibration: 87.56%
  new plan retained mass on full-context calibration: 99.28%
  held-out refactor layer-11 retained mass: 96.32%
  held-out suffix-attention layer-11 retained mass: 95.27%
  streamed logits peak RSS: about 1.67-1.68 GB
  conclusion: full-context calibration fixes routing for these prompts, but logits remain nonsensical after 12 layers
Layers 0..15 sparse execution:
  generated source plan: docs/plans/qwen3.6-k192-true-prefix-layers0-15-plan.json
  generated composite plan: docs/plans/qwen3.6-k192-sparse-prefix-plus-layers12-15-plan.json
  generated pack: generated_packs/qwen3.6-k192-sparse-prefix-plus-layers12-15-routed
  pack tensor payload: about 5.45 GB
  source planner peak RSS: about 1.09 GB
  extraction peak RSS: about 1.34 GB
  refactor trace peak RSS: about 1.08 GB
  suffix-attention trace peak RSS: about 1.08 GB
  refactor layer-15 retained mass: 96.19%
  suffix-attention layer-15 retained mass: 90.83%
  streamed logits peak RSS: about 1.62-1.68 GB
  conclusion: four 4-layer blocks run under 8 GB; logits remain nonsensical
Full-context layers 0..15 calibration:
  generated plan: docs/plans/qwen3.6-k192-sparse-prefix-layers0-15-fullctx-plan.json
  generated pack: generated_packs/qwen3.6-k192-sparse-prefix-layers0-15-fullctx-routed
  pack tensor payload: about 5.45 GB
  planner peak RSS: about 1.10 GB
  extraction peak RSS: about 1.34 GB
  old pack retained mass on full-context calibration: 95.49%
  new plan retained mass on full-context calibration: 99.48%
  held-out refactor layer-15 retained mass: 98.76%
  held-out suffix-attention layer-15 retained mass: 97.27%
  streamed logits peak RSS: about 1.66-1.67 GB
  conclusion: routing is strong through 16 layers, but logits remain nonsensical
Layers 0..19 sparse execution:
  generated source plan: docs/plans/qwen3.6-k192-true-prefix-layers0-19-plan.json
  generated composite plan: docs/plans/qwen3.6-k192-sparse-prefix-plus-layers16-19-plan.json
  generated pack: generated_packs/qwen3.6-k192-sparse-prefix-plus-layers16-19-routed
  pack tensor payload: about 6.82 GB
  source planner peak RSS: about 1.08 GB
  extraction peak RSS: about 1.34 GB
  refactor trace peak RSS: about 1.08 GB
  suffix-attention trace peak RSS: about 1.08 GB
  refactor layer-19 retained mass: 92.23%
  suffix-attention layer-19 retained mass: 95.64%
  streamed logits peak RSS: about 1.67-1.68 GB
  conclusion: five 4-layer blocks run under 8 GB; logits remain nonsensical
Layers 0..23 sparse execution:
  generated source plan: docs/plans/qwen3.6-k192-true-prefix-layers0-23-plan.json
  generated composite plan: docs/plans/qwen3.6-k192-sparse-prefix-plus-layers20-23-plan.json
  generated pack: generated_packs/qwen3.6-k192-sparse-prefix-plus-layers20-23-routed
  pack tensor payload: about 8.18 GB
  pack disk size: about 7.6 GB
  source planner peak RSS: about 1.07 GB
  extraction peak RSS: about 1.34 GB
  refactor trace peak RSS: about 1.08 GB
  suffix-attention trace peak RSS: about 1.08 GB
  refactor layer-23 retained mass: 85.13%
  suffix-attention layer-23 retained mass: 84.04%
  streamed logits peak RSS: about 1.67-1.68 GB
  conclusion: six 4-layer blocks run under 8 GB, but K192 routing thins after layer 20 and logits remain nonsensical
Full-context layers 0..23 calibration:
  generated plan: docs/plans/qwen3.6-k192-sparse-prefix-layers0-23-fullctx-plan.json
  generated pack: generated_packs/qwen3.6-k192-sparse-prefix-layers0-23-fullctx-routed
  pack tensor payload: about 8.18 GB
  pack disk size: about 7.6 GB
  planner peak RSS: about 1.10 GB
  extraction peak RSS: about 1.34 GB
  old pack retained mass on full-context calibration: 95.69%
  new plan retained mass on full-context calibration: 99.64%
  held-out refactor layer-23 retained mass: 99.10%
  held-out suffix-attention layer-23 retained mass: 97.58%
  streamed logits peak RSS: about 1.67 GB
  conclusion: full-context recalibration fixes route mass through 24 layers, but logits remain nonsensical
Layers 0..27 sparse execution and full-context recalibration:
  generated source plan: docs/plans/qwen3.6-k192-true-prefix-layers0-27-plan.json
  generated composite plan: docs/plans/qwen3.6-k192-sparse-prefix-fullctx-plus-layers24-27-plan.json
  generated source-extended pack: generated_packs/qwen3.6-k192-sparse-prefix-fullctx-plus-layers24-27-routed
  source-extended pack tensor payload: about 9.54 GB
  source planner peak RSS: about 1.08 GB
  source-extended extraction peak RSS: about 1.34 GB
  source-extended refactor layer-27 retained mass: 91.59%
  source-extended suffix-attention layer-27 retained mass: 90.49%
  generated full-context plan: docs/plans/qwen3.6-k192-sparse-prefix-layers0-27-fullctx-plan.json
  generated full-context pack: generated_packs/qwen3.6-k192-sparse-prefix-layers0-27-fullctx-routed
  full-context planner peak RSS: about 1.11 GB
  full-context extraction peak RSS: about 1.34 GB
  old pack retained mass on full-context calibration: 97.64%
  new plan retained mass on full-context calibration: 99.61%
  held-out refactor layer-27 retained mass: 96.44%
  held-out suffix-attention layer-27 retained mass: 96.26%
  streamed logits peak RSS: about 1.67-1.69 GB
  conclusion: 28 layers run under 8 GB and recalibration fixes routing, but logits remain nonsensical
  disk note: generated packs total about 72 GB
Layers 0..31 sparse execution and full-context recalibration:
  generated source plan: docs/plans/qwen3.6-k192-true-prefix-layers0-31-plan.json
  generated composite plan: docs/plans/qwen3.6-k192-sparse-prefix-fullctx-plus-layers28-31-plan.json
  generated source-extended pack: generated_packs/qwen3.6-k192-sparse-prefix-fullctx-plus-layers28-31-routed
  source-extended pack tensor payload: about 10.91 GB
  source planner peak RSS: about 1.08 GB
  source-extended extraction peak RSS: about 1.34 GB
  source-extended refactor layer-31 retained mass: 87.12%
  source-extended suffix-attention layer-31 retained mass: 91.04%
  generated full-context plan: docs/plans/qwen3.6-k192-sparse-prefix-layers0-31-fullctx-plan.json
  overwrote source-extended pack with full-context calibrated routes to save disk
  full-context planner peak RSS: about 1.13 GB
  full-context extraction peak RSS: about 1.34 GB
  old pack retained mass on full-context calibration: 97.87%
  new plan retained mass on full-context calibration: 99.70%
  held-out refactor layer-31 retained mass: 97.72%
  held-out suffix-attention layer-31 retained mass: 97.01%
  streamed logits peak RSS: about 1.67-1.69 GB
  conclusion: 32 layers run under 8 GB and recalibration fixes routing, but logits remain nonsensical
  disk note: generated packs total about 82 GB, with about 23 GiB free
Layers 0..35 sparse execution and full-context recalibration:
  generated source plan: docs/plans/qwen3.6-k192-true-prefix-layers0-35-plan.json
  generated composite plan: docs/plans/qwen3.6-k192-sparse-prefix-fullctx-plus-layers32-35-plan.json
  generated rolling pack: generated_packs/qwen3.6-k192-rolling-routed
  rolling pack tensor payload: about 12.27 GB
  source planner peak RSS: about 1.10 GB
  source-extended extraction peak RSS: about 1.34 GB
  source-extended refactor layer-35 retained mass: 90.82%
  source-extended suffix-attention layer-35 retained mass: 94.20%
  generated full-context plan: docs/plans/qwen3.6-k192-sparse-prefix-layers0-35-fullctx-plan.json
  overwrote rolling pack with full-context calibrated routes
  full-context planner peak RSS: about 1.13 GB
  full-context extraction peak RSS: about 1.34 GB
  old pack retained mass on full-context calibration: 97.72%
  new plan retained mass on full-context calibration: 99.69%
  held-out refactor layer-35 retained mass: 98.66%
  held-out suffix-attention layer-35 retained mass: 98.42%
  streamed logits peak RSS: about 1.67 GB
  conclusion: 36 layers run under 8 GB and recalibration fixes routing, but logits remain nonsensical
  disk note: generated packs total about 94 GB, with about 12 GiB free
Layers 0..39 sparse execution and full-context recalibration:
  generated source plan: docs/plans/qwen3.6-k192-true-prefix-layers0-39-plan.json
  generated composite plan: docs/plans/qwen3.6-k192-sparse-prefix-fullctx-plus-layers36-39-plan.json
  generated rolling pack: generated_packs/qwen3.6-k192-rolling-routed
  rolling pack tensor payload: about 13.63 GB
  source planner peak RSS: about 1.08 GB
  source-extended extraction peak RSS: about 1.34 GB
  source-extended refactor layer-39 retained mass: 86.56%
  source-extended suffix-attention layer-39 retained mass: 91.64%
  generated full-context plan: docs/plans/qwen3.6-k192-sparse-prefix-layers0-39-fullctx-plan.json
  overwrote rolling pack with full-context calibrated routes
  full-context planner peak RSS: about 1.14 GB
  full-context extraction peak RSS: about 1.34 GB
  old pack retained mass on full-context calibration: 98.30%
  new plan retained mass on full-context calibration: 99.72%
  held-out refactor layer-39 retained mass: 98.44%
  held-out suffix-attention layer-39 retained mass: 99.41%
  streamed logits peak RSS: about 1.67 GB
  greedy probe peak RSS: about 1.73 GB
  greedy prompt "The capital of France is" produced "The capital of France is点尔顿"
  conclusion: all 40 layers run under 8 GB and route mass is high, but generation still fails
  disk note: generated packs total about 95 GB, with about 11 GiB free
Runner fidelity fix:
  fixed linear_attn.norm handling:
    correct: linear_attn.norm.weight * rms(core) * silu(z)
    old bug: (1 + linear_attn.norm.weight) * rms(core) * silu(z)
  layer-0 linear_attn.norm.weight mean: about 0.884
  generated corrected plan: docs/plans/qwen3.6-k192-sparse-prefix-layers0-39-normfix-plan.json
  old full-context plan retained mass under corrected runner: 94.23%
  corrected plan retained mass under corrected runner: 99.20%
  rolling pack overwritten with corrected plan: generated_packs/qwen3.6-k192-rolling-routed
  rechecked "The capital of France is":
    layer-39 retained mass: 98.10%
    top token: -te
  gated-delta recurrence check vs Transformers fallback:
    max absolute delta: 0.0
  conclusion: one real fidelity bug fixed, but generation still fails
Source top-8 logits probe:
  added --source-top8 to tools/qwen_layer3_logits_probe.py
  source-top8 streams the configured 8 active routed experts/token directly from source safetensors
  config check: 40 layers, 256 experts, 8 experts/token, 30 linear-attention layers, 10 full-attention layers
  prompt: The capital of France is
  wall time: about 28.4 s
  max RSS: about 1.57 GB
  peak memory footprint: about 0.96 GB
  top token: ien
  tokenizer exact chat prompt ending in <think>:
    wall time: about 109.1 s
    max RSS: about 1.55 GB
    top token: åŁįçļĦ
  local reference checks against installed Transformers qwen3_5_moe:
    final RMSNorm max_abs: 0.0
    layer-39 MoE max_abs: about 5.8e-7
    layer-39 full decoder max_abs: about 2.5e-5
    layer-0 full decoder max_abs: about 1.3e-5
  dequant check: local unpack order and affine formula match Transformers Metal dequantization
  added streamed reference trace: tools/qwen_reference_layer_trace.py
  4-layer reference trace:
    max layer delta: about 3.8e-6
    max RSS: about 4.65 GB
  40-layer reference trace:
    wall time: about 471.2 s
    max RSS: about 4.47 GB
    worst layer: 39
    worst layer max_abs: about 0.265
    final norm max_abs: about 1.72
    local top token: ien
    reference top token: ien
  head check:
    checkpoint has language_model.lm_head only
    config has mtp_num_hidden_layers=1, but no separate MTP/head tensors are present
  runtime check:
    MPS available
    kernels, mlx, and mlx_lm missing
  added decoded-token and --score-text support to tools/qwen_layer3_logits_probe.py
  expected-token rank checks:
    raw prompt "The capital of France is":
      top decoded token: ien
      target " Paris" rank: 22,836
      target " Paris" score: about 2.55
      top score: about 16.93
      max RSS: about 1.56 GB
    tokenizer chat prompt ending in <think>:
      top decoded token: 型的
      " First" rank: 21,918
      " The" rank: 20,191
      " Okay" rank: 131,383
      max RSS: about 1.56 GB
  tiny source-top8 next-token eval:
    "The quick brown fox" -> " jumps":
      target rank: 3,827
      top decoded token: " types"
    "2 + 2 = " -> "4":
      target rank: 14
      top decoded token: space
    "def add(a, b):\n    return" -> " a":
      target rank: 186
      top decoded token: "__"
    max RSS: below about 1.56 GB per run
    note: multi-token --score-text rows are independent next-token ranks, not chained autoregressive ranks
  head diagnostic:
    added --compare-embed-head to tools/qwen_layer3_logits_probe.py
    "The capital of France is" -> " Paris":
      lm_head rank: 22,836
      embedding-head rank: 102,561
    "2 + 2 = " -> "4":
      lm_head rank: 14
      embedding-head rank: 248,304
    max RSS: below about 1.58 GB per run
    conclusion: dedicated lm_head is much better than the input embedding matrix; tying/substituting embed_tokens is not the fix
  normalized-head diagnostic:
    checked chat template and position flow:
      chat_template emits <|im_start|>assistant\n<think>\n for normal generation
      text-only wrapper falls back to standard sequential cache_position ids
      raw tokenizers.Tokenizer IDs match AutoTokenizer for <|im_start|>, <|im_end|>, <think>, </think>, and the exact chat probe prompt
    added --compare-normalized-head to tools/qwen_layer3_logits_probe.py
    "The capital of France is" -> " Paris":
      raw rank: 22,836
      normalized-head rank: 20,419
    "2 + 2 = " -> "4":
      raw rank: 14
      normalized-head rank: 17
    max RSS: below about 1.54 GB per run
    conclusion: simple row-norm lm_head calibration does not repair generation
  official MLX runtime feasibility:
    temporary venv: /tmp/bitai-mlx-venv, removed after test
    installed: mlx-lm 0.31.3, mlx 0.31.2, mlx-metal 0.31.2
    activation quantization: unsupported for this quantization mode, failed at about 0.46 GB RSS
    CLI without activation quantization: OS killed after about 49.2 s, process RSS about 1.08 GB
    lazy load/generate: watchdog killed at about 8.77 GB RSS before first token
    conclusion: full official MLX forward is not usable inside the 8 GB budget on this machine
  France prompt source route concentration:
    added route_profile metrics to tools/qwen_true_prefix_route_plan.py
    generated docs/plans/qwen3.6-france-route-profile.json
    wall time: about 24.1 s
    max RSS: about 1.00 GB
    average active experts/layer: about 32.7
    average effective mass experts/layer: about 15.6
    routed mass in hottest experts:
      K8: about 60.4%
      K16: about 81.0%
      K32: about 99.3%
    weakest K16 layers: layer 32 about 59.9%, layer 38 about 61.7%
  calibration-set source route concentration:
    generated docs/plans/qwen3.6-calibration-route-profile.json
    prompts: 10
    routed tokens: 60
    rerun wall time with prompt-cache metrics: about 512.8 s
    max RSS: about 1.03 GB
    average active experts/layer: about 155.3 of 256
    average effective mass experts/layer: about 42.6
    static hottest-expert mass coverage:
      K8: about 34.4%
      K16: about 47.1%
      K32: about 62.9%
      K64: about 81.1%
    K64 routed payload estimate: about 4.53 GB
    weakest K64 layers: layer 3 about 71.6%, layer 34 about 72.4%, layer 33 about 73.1%
    prompt-specific expert cache coverage:
      K8: about 51.6%
      K16: about 72.1%
      K32: about 95.3%
      worst prompt/layer at K32: about 80.6%
      K64: 100.0%, because 6 tokens x top-8 routing exposes at most 48 experts per prompt/layer
    conclusion: per-token routing is sparse but prompt-set usage is broad; fixed global K32/K64 pruning is too lossy, while prompt-specific/adaptive expert caching is a viable next compression path
  prompt-cache logits probe:
    added --source-prompt-cache-k to tools/qwen_layer3_logits_probe.py
    added --source-prompt-cache-layers to isolate selected cached layers
    prompt: "The capital of France is"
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
    max RSS: about 1.56 GiB per run
    conclusion: retained route mass alone is not a sufficient fidelity metric; adaptive caching must preserve route identity enough to keep logits stable
  selected-layer K32 prompt-cache sensitivity:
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
    conclusion: K32 cache damage is cumulative; early layers are most harmful for this prompt, middle layers tolerate K32 well
  middle-block K32 schedule test:
    schedule: K32 prompt-cache on layers 8-23, source-top8 elsewhere
    France:
      baseline " Paris" rank: 22,836
      middle-K32 " Paris" rank: 22,591
    arithmetic:
      baseline "4" rank: 14
      middle-K32 "4" rank: 316
      cached-layer retained mass: about 98.08%
    code:
      prompt: "def add(a, b):\n    return"
      baseline " a" rank: 2,715
      middle-K32 " a" rank: 362
      cached-layer retained mass: about 87.26%
    conclusion: middle-block K32 is not a generally safe compression schedule; downstream target-rank checks must gate pruning
  source-top8 logit lens:
    added --trace-logit-lens-layers to tools/qwen_layer3_logits_probe.py
    added --trace-logit-lens-stages for post-mixer checkpoints
    prompt: "The capital of France is"
    coarse trace:
      max RSS: about 1.57 GiB
      layer 0: top token "avia", " Paris" rank 3,379, score about 6.33
      layer 7: top token "reland", " Paris" rank 116,682, score about 0.71
      layer 23: top token " occurrence", " Paris" rank 172,423, score about -1.18
      layer 39: top token "ien", " Paris" rank 22,836, score about 2.55
    early trace:
      max RSS: about 1.56 GiB
      " Paris" rank/score by layer:
        0: 3,379 / 6.33
        1: 34,183 / 2.97
        2: 14,083 / 3.84
        3: 33,215 / 3.12
        4: 26,171 / 3.58
        5: 86,193 / 0.56
        6: 67,792 / 0.21
        7: 116,682 / 0.71
    conclusion: expected-token signal is visible after layer 0, collapses through early layers, especially around layer 5, then partially recovers but remains far from winning
  arithmetic control logit lens:
    prompt: "2 + 2 = "
    target: "4"
    max RSS: about 1.57 GiB
    coarse rank/score:
      layer 0: 62 / 7.81
      layer 7: 112,398 / -0.22
      layer 23: 62,346 / 1.88
      layer 39: 14 / 13.82
    late trace: target still bad at layers 24/28/32/36, then recovers at layer 39
    layer 39 staged trace:
      math post-mixer: "4" rank 90, score about 10.86
      math post-MoE: "4" rank 14, score about 13.82
      France post-mixer: " Paris" rank 22,894, score about 2.68
      France post-MoE: " Paris" rank 22,836, score about 2.55
    conclusion: early target collapse is not unique to France; arithmetic has a late layer-39 MoE recovery path that France lacks
  layer-39 MoE contribution comparison:
    arithmetic:
      shared expert: "4" rank 44, score about 12.00
      expert 238, weight about 0.514: direct "4" score about -1.12, cumulative rank 66
      expert 149, weight about 0.114: direct "4" score about +2.22, cumulative rank 19
      expert 149 direct boosted tokens: "2", "7", "3"
      full layer-39 MoE: "4" rank 14, score about 13.82
    France:
      shared expert: " Paris" rank 32,590, score about 2.15
      expert 224 direct " Paris" score about +0.024
      expert 146 direct " Paris" score about -0.016
      expert 253 direct " Paris" score about -0.040
      full layer-39 MoE: " Paris" rank 22,836, score about 2.55
    conclusion: arithmetic has a concrete late target-booster expert path, especially expert 149; France lacks a comparable final-layer booster
  layer 4/5 staged logit lens:
    max RSS: about 1.56 GiB
    layer 4 post-mixer: " Paris" rank 28,195, score about 2.97
    layer 4 post-MoE: " Paris" rank 26,171, score about 3.58
    layer 5 post-mixer: " Paris" rank 31,947, score about 2.39
    layer 5 post-MoE: " Paris" rank 86,193, score about 0.56
    layer 4 final-token route: expert 54 weight about 0.92
    layer 5 final-token route: experts 115/52/120/125/35/196/202/114 at weights about 0.464/0.141/0.093/0.064/0.064/0.061/0.059/0.054
    conclusion: layer 5's routed MoE, not its mixer, causes the sharp early collapse for this prompt
  layer-5 MoE contribution trace:
    added --trace-moe-contrib-layer to tools/qwen_layer3_logits_probe.py
    added hidden norms and direct contribution unembedding rows
    max RSS: about 1.58 GiB
    post-mixer " Paris": rank 31,947, score about 2.39
    shared-only " Paris": rank 31,232, score about 2.49
    after expert 115, weight about 0.464: rank 68,131, score about 1.08
    after expert 52, weight about 0.140: rank 73,919, score about 0.89
    after expert 120, weight about 0.093: rank 83,982, score about 0.61
    full layer-5 MoE: rank 86,193, score about 0.56
    all layer-5 routed experts except expert 115: rank 43,735, score about 1.93
    expert 115 direct " Paris" score: about -0.075
    hidden norm before/after expert 115: about 9.155 -> 9.452
    expert 115 direct boosted fragments: "rie", "ervers", "rary"
    expert 115 direct suppressed tokens: "血丝", " Kut", " \\\""
    conclusion: expert 115 is the largest negative contributor to the France association at layer 5, with smaller additional damage from experts 52 and 120; the effect is mostly hidden-state geometry/final-norm interaction, not a simple direct anti-Paris unembedding vector
  final-token causal ablation:
    added --source-drop-last-token-expert L:E to tools/qwen_layer3_logits_probe.py
    ablation: layer 5 expert 115, final token only
    max RSS: about 1.57 GiB
    baseline final: top token "ien", " Paris" rank 22,836, score about 2.55
    ablated final: top token "elter", " Paris" rank 120,862, score about -0.77
    conclusion: removing expert 115 helps the layer-local lens but hurts the final trajectory; downstream logit/rank checks are required before pruning
  conclusion: K192 retained route mass is not the immediate blocker; the source-dequant Transformers-layer path also predicts ien, official MLX generation does not fit the 8 GB budget, and fixed K32/K64 pruning is too lossy across prompts, so next use smaller source-streamed analyses plus prompt-specific/adaptive expert caching with logit-rank fidelity checks instead of adding more static sparse packs
```

## Local Command

```bash
python3 tools/qwen_moe_probe.py --model Qwen/Qwen3.6-35B-A3B
```

The probe is the gate before any compression work. If the accounting changes,
update this plan before writing kernels.
