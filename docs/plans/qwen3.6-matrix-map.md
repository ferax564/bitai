# Qwen3.6 Matrix Map

Date: 2026-07-01

This is the local tensor map for `unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit`.

Payload inventory: `docs/plans/qwen3.6-tensor-inventory.md`.

## Quantized Tensor Format

Most large matrices are stored as:

- `.weight`: packed `uint32` quantized codes
- `.scales`: `bfloat16` per quantization group
- `.biases`: `bfloat16` per quantization group

The local runner dequantizes with:

```text
real_value = code * scale + bias
```

Codes are unpacked from each `uint32` starting at the least-significant bits. Group size is 64.

For 4-bit weights:

- 16 codes per `uint32`
- 4 packed words per 64-value group

For 8-bit weights:

- 4 codes per `uint32`
- 16 packed words per 64-value group

## Token And Output Matrices

`language_model.model.embed_tokens.*`

- local packed shape: `(248320, 512)` `uint32`
- quantization: 8-bit, group size 64
- dequantized meaning: token id -> 2048-dimensional hidden vector

`language_model.lm_head.*`

- local packed shape: `(248320, 512)` `uint32`
- quantization: 8-bit, group size 64
- dequantized meaning: 2048-dimensional final hidden vector -> 248,320 vocab logits
- this is a separate root head; do not tie it to embeddings

## Router

`language_model.model.layers.N.mlp.gate.weight`

- shape: `(256, 2048)` `bfloat16`
- meaning: maps normalized token hidden state to 256 router logits
- runtime: softmax over 256 experts, take top 8, renormalize selected weights

This router is not the expert `gate_proj`; it chooses routed experts.

## Routed Experts

Per layer:

```text
language_model.model.layers.N.mlp.switch_mlp.gate_proj.*
language_model.model.layers.N.mlp.switch_mlp.up_proj.*
language_model.model.layers.N.mlp.switch_mlp.down_proj.*
```

Local packed shapes:

- `gate_proj.weight`: `(256, 512, 256)` `uint32`
- `up_proj.weight`: `(256, 512, 256)` `uint32`
- `down_proj.weight`: `(256, 2048, 64)` `uint32`
- quantization: 4-bit, group size 64

Dequantized per-expert shapes:

- `gate_proj`: `(512, 2048)`
- `up_proj`: `(512, 2048)`
- `down_proj`: `(2048, 512)`

One routed expert computes:

```text
down_proj(silu(gate_proj(x)) * up_proj(x))
```

One exact q4 routed expert slot costs:

```text
3 * (weight + scales + biases)
= 3 * (524,288 + 32,768 + 32,768)
= 1,769,472 bytes
```

This is the unit used by prompt-local expert caches and on-demand exact fallback.

## Shared Expert

Per layer:

```text
language_model.model.layers.N.mlp.shared_expert.gate_proj.*
language_model.model.layers.N.mlp.shared_expert.up_proj.*
language_model.model.layers.N.mlp.shared_expert.down_proj.*
language_model.model.layers.N.mlp.shared_expert_gate.weight
```

Local packed shape example:

- `shared_expert.gate_proj.weight`: `(512, 512)` `uint32`
- quantization: 8-bit, group size 64
- dequantized shape: `(512, 2048)`
- `shared_expert_gate.weight`: `(1, 2048)` `bfloat16`

Shared expert path:

```text
shared_gate = sigmoid(x @ shared_expert_gate.T)
shared = down_proj(silu(gate_proj(x)) * up_proj(x))
output += shared_gate * shared
```

The config has `num_shared_experts: null`, but the tensor index proves one shared expert path exists per layer. Treat shared experts as protected until the trusted-teacher gate passes.

## Sparse Execution Meaning

Exact sparse execution for one token/layer is:

```text
x_norm = post_attention_rmsnorm(x)
router_logits = x_norm @ router.T
top8 = softmax(router_logits).topk(8)
routed = sum(weight_i * expert_i(x_norm) for expert_i in top8)
shared = sigmoid(x_norm @ shared_gate.T) * shared_expert(x_norm)
x_next = mixer_output + routed + shared
```

Accepted exact mode must never drop selected top-8 experts. If a selected expert is not resident, it must be loaded from source q4 tensors.

## Compression Rules From This Map

- Static retained route mass is not a fidelity gate.
- Exact fallback unit is a `(layer, expert)` routed slot of 1,769,472 bytes.
- Shared experts are not part of routed K and must stay exact.
- The root `lm_head` is a separate q8 output matrix and must stay separate from embeddings.
- Prompt-local exact caches should store only actually used `(layer, expert)` routed slots.
- Approximate modes can only start from cold routed experts after teacher/source/sparse fidelity passes.
- `docs/plans/qwen3.6-hot-missing-expert-q4-matrix-stats.json` shows sampled routed experts are dense q4 payloads, not exact block-sparse matrices; block-sparse kernels must be treated as approximate/fidelity-gated work.
- `docs/plans/qwen3.6-hot-missing-expert-lowrank-energy.json` shows rank-128 captures only about 46-54% mean Frobenius energy on sampled hot/shared and hot-missing experts; low-rank fallback is for cold/off-cache experiments only, not hot-route replacement.
