# Qwen3.6 Layer-3 Full-Attention Prefix

Date: 2026-06-30

Layer 3 is the first `full_attention` layer:

```text
layer_types[0:4] = linear_attention, linear_attention, linear_attention, full_attention
```

Implemented in:

```text
tools/qwen_sparse_prefix_trace.py
```

The full-attention mixer now handles Qwen3.5 MoE attention:

```text
input RMSNorm with (1 + weight)
q_proj -> query + attention gate
k_proj / v_proj
per-head q_norm / k_norm with (1 + weight)
partial RoPE, rotary dim 64 from head_dim 256 * partial_rotary_factor 0.25
causal attention over the sampled suffix
sigmoid attention gate before o_proj
residual
```

Important caveat:

```text
RoPE positions use the original prompt token positions, but attention only sees
the sampled suffix tokens. There is no KV cache for earlier prompt tokens yet.
```

## Source Layer-3 Plan

Command:

```bash
python3 tools/qwen_true_prefix_route_plan.py --local-dir "$SNAP" \
  --last-tokens 4 --layers 4 --keep 128 --topk 8 \
  --baseline-plan docs/plans/qwen3.6-k128-sparse-prefix-plan.json \
  --out docs/plans/qwen3.6-k128-true-prefix-layers0-3-plan.json
```

Measured:

```text
wall time: about 18.0 s
max RSS: about 1.07 GB
estimated routed bytes for layers 0-3: 905,969,664
```

Layer-3 source route top experts over the default calibration set:

```text
expert 163, mass 2.9301, freq 11
expert 148, mass 0.8300, freq 3
expert 129, mass 0.7965, freq 3
```

## Composite K128 Pack

The best layer 0-2 plan is still the sparse-aware K128 prefix plan. The layer-3
source route plan was combined with it:

```text
docs/plans/qwen3.6-k128-sparse-prefix-plus-layer3-plan.json
```

Extracted pack:

```bash
python3 tools/qwen_mlx_extract_routed_pack.py --local-dir "$SNAP" \
  --plan docs/plans/qwen3.6-k128-sparse-prefix-plus-layer3-plan.json \
  --out generated_packs/qwen3.6-k128-sparse-prefix-plus-layer3-routed \
  --overwrite
```

Measured:

```text
tensor payload: 910,163,968 bytes
max RSS during extraction: about 967 MB
```

4-layer sparse trace, coding prompt:

| Layer | Top-1 kept | Retained mass | Zero-kept routes |
|---:|---:|---:|---:|
| 0 | 75.00% | 86.87% | 0 / 4 |
| 1 | 100.00% | 89.43% | 0 / 4 |
| 2 | 50.00% | 80.18% | 0 / 4 |
| 3 | 100.00% | 80.19% | 0 / 4 |

4-layer sparse trace, unseen technical prompt:

| Layer | Top-1 kept | Retained mass | Zero-kept routes |
|---:|---:|---:|---:|
| 0 | 100.00% | 98.03% | 0 / 4 |
| 1 | 100.00% | 92.89% | 0 / 4 |
| 2 | 100.00% | 90.36% | 0 / 4 |
| 3 | 50.00% | 68.36% | 0 / 4 |

## K160 Sparse-Aware Replan

Because unseen layer 3 was weak, a sparse-aware K160 pass was generated:

```bash
python3 tools/qwen_sparse_prefix_route_plan.py --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-k128-sparse-prefix-plus-layer3-routed \
  --last-tokens 4 --layers 4 --keep 160 --topk 8 \
  --baseline-plan docs/plans/qwen3.6-k128-sparse-prefix-plus-layer3-plan.json \
  --out docs/plans/qwen3.6-k160-sparse-prefix-plus-layer3-plan.json
```

Measured:

```text
planner wall time: about 8.2 s
planner max RSS: about 1.07 GB
estimated routed bytes for layers 0-3: 1,132,462,080
```

Extracted pack:

```text
generated_packs/qwen3.6-k160-sparse-prefix-plus-layer3-routed
tensor payload: 1,136,656,384 bytes
max RSS during extraction: about 1.15 GB
```

Timed unseen prompt trace:

```text
wall time: about 2.0 s
max RSS: about 1.09 GB
```

K160 sparse trace, coding prompt:

| Layer | Top-1 kept | Retained mass | Zero-kept routes |
|---:|---:|---:|---:|
| 0 | 75.00% | 86.87% | 0 / 4 |
| 1 | 100.00% | 90.60% | 0 / 4 |
| 2 | 50.00% | 81.74% | 0 / 4 |
| 3 | 100.00% | 89.44% | 0 / 4 |

K160 sparse trace, unseen technical prompt:

| Layer | Top-1 kept | Retained mass | Zero-kept routes |
|---:|---:|---:|---:|
| 0 | 100.00% | 98.13% | 0 / 4 |
| 1 | 100.00% | 95.01% | 0 / 4 |
| 2 | 100.00% | 92.43% | 0 / 4 |
| 3 | 50.00% | 78.16% | 0 / 4 |

## Conclusion

Layer 3 is no longer the immediate implementation blocker. The sparse runner
can execute through the first full-attention layer and its MoE under the 8 GB
RAM cap.

Still not done:

```text
no KV cache for the omitted prompt prefix
no layers 4-39
no final norm / lm_head logits
no generation
```

Next minimal step: add logits for the last available hidden state after layer 3,
using the quantized `lm_head`, to get a real token-ranking signal before adding
more layers.
