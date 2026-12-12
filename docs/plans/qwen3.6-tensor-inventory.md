# Qwen3.6 Tensor Inventory

Date: 2026-07-01

Payload bytes are tensor payload bytes from safetensor metadata, not filesystem size.

Total tensors: 1930
Total payload: 21,634,738,912 bytes (20.149 GiB)
Language model payload: 20,741,596,416 bytes (19.317 GiB)
Vision tower payload: 893,142,496 bytes (0.832 GiB)

## Categories

| Category | Tensors | Bytes | GiB |
|---|---:|---:|---:|
| `routed_experts_q4` | 360 | 18,119,393,280 | 16.875 |
| `gated_deltanet_mixer_q8_bf16` | 570 | 1,075,703,040 | 1.002 |
| `vision_tower` | 333 | 893,142,496 | 0.832 |
| `lm_head_q8` | 3 | 540,344,320 | 0.503 |
| `token_embedding_q8` | 3 | 540,344,320 | 0.503 |
| `full_attention_mixer_q8_bf16` | 140 | 289,679,360 | 0.270 |
| `shared_experts_q8` | 400 | 133,857,280 | 0.125 |
| `moe_router_bf16` | 40 | 41,943,040 | 0.039 |
| `layer_norms` | 80 | 327,680 | 0.000 |
| `final_norm` | 1 | 4,096 | 0.000 |

## Cache-Relevant Units

- One exact q4 routed expert slot: 1,769,472 bytes (0.001648 GiB)
- Top-8 routed payload for one layer/token: 14,155,776 bytes (0.013 GiB)
- Top-8 routed payload across 40 layers for one token path: 566,231,040 bytes (0.527 GiB)
- Layer-0 shared expert path payload: 3,346,432 bytes (0.003 GiB)

## Implications

- Routed experts dominate local payload and are the only plausible large compression target.
- Exact sparse fallback should budget in 1,769,472-byte `(layer, expert)` units.
- The q8 token embedding and q8 `lm_head` are each about 0.50 GiB payload including scales/biases.
- The vision tower is present but outside the text-only sparse path.
- Shared expert tensors are small compared with routed experts and should stay exact.

Full JSON: `docs/plans/qwen3.6-tensor-inventory.json`
