# Qwen3.6 Layer-0 Embedding-Proxy Routing Probe

Date: 2026-06-30

This is a cheap prompt-conditioned probe over the downloaded
`unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit` pack.

It uses:

```text
tokenizer.json
quantized embed_tokens rows
layer 0 post_attention_layernorm.weight
layer 0 mlp.gate.weight router
K32 router-norm seed plan
```

It does not run attention or previous layers. These are not real MoE firing
traces; they are an embedding-proxy check that validates tokenizer ->
quantized-embedding -> RMSNorm -> router math under the 8 GB RAM cap.

## Command Shape

```bash
SNAP="$HOME/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/snapshots/6700c3e5bdeb050a379c8d2a4133f43f3647f20f"
python3 tools/qwen_prompt_router_probe.py --local-dir "$SNAP" \
  --prompt "Write a Python function to parse JSON safely and return useful errors." \
  --last-tokens 16 --topk 8
```

Peak RSS for the first smoke run was about 443 MB.

## Results

| Prompt Type | Tokens | Top-1 In K32 | Avg Top-8 Mass In K32 |
|---|---:|---:|---:|
| Coding | 13 | 38.46% | 23.32% |
| Agent/tool wording | 16 | 12.50% | 17.63% |
| General MoE explanation | 16 | 18.75% | 16.09% |

Last-token `.` routed to the same top experts in all three probes:

```text
[123, 196, 229, 249, 7, ...]
```

Expert 123 is in the layer-0 K32 seed plan, so the final punctuation top-1 was
kept in all three runs.

## Interpretation

The router-norm K32 seed is too weak to trust as a pruning policy. It keeps a
minority of embedding-proxy top-1 routes for these prompts, and the average
top-8 mass retained is low.

Next pruning signal should be prompt traces:

```text
token -> layer -> true hidden state -> router top-k -> expert IDs
```

Then score experts by frequency, router mass, and output norm rather than by
router row norm alone.
