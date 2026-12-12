# Qwen3.6 K32 Sparse MLP Proxy

Date: 2026-06-30

This probe runs real quantized routed expert matrices from
`generated_packs/qwen3.6-k32-router-norm-routed`.

It uses normalized token embeddings as the input vector:

```text
tokenizer -> quantized embedding row -> RMSNorm -> router -> K32 packed experts
```

It computes:

```text
down_proj(silu(gate_proj(x)) * up_proj(x))
```

for routed experts that are present in the K32 pack. This is not full model
inference because the input is not a true post-attention hidden state.

## Command Shape

```bash
SNAP="$HOME/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/snapshots/6700c3e5bdeb050a379c8d2a4133f43f3647f20f"
python3 tools/qwen_sparse_mlp_probe.py --local-dir "$SNAP" \
  --prompt "Write a Python function to parse JSON safely and return useful errors." \
  --last-tokens 4 --router-topk 8 --max-experts 2
```

Smoke-run peak RSS was about 497 MB.

## Coding Prompt

Prompt suffix tokens:

| Token | Kept Experts In Router Top-8 | Computed Expert Outputs `(expert, output_norm, router_prob)` |
|---|---|---|
| `Ġreturn` | `[106, 66, 151]` | `(106, 0.452, 0.125)`, `(66, 0.887, 0.095)` |
| `Ġuseful` | `[250]` | `(250, 0.620, 0.140)` |
| `Ġerrors` | `[76, 124]` | `(76, 1.258, 0.254)`, `(124, 0.572, 0.120)` |
| `.` | `[123]` | `(123, 0.122, 0.434)` |

## Agent Prompt

| Token | Kept Experts In Router Top-8 | Computed Expert Outputs `(expert, output_norm, router_prob)` |
|---|---|---|
| `Ġthe` | `[]` | none |
| `Ġnext` | `[136]` | `(136, 0.906, 0.103)` |
| `Ġaction` | `[76, 250]` | `(76, 0.882, 0.120)`, `(250, 0.519, 0.109)` |
| `.` | `[123]` | `(123, 0.122, 0.434)` |

## General MoE Prompt

| Token | Kept Experts In Router Top-8 | Computed Expert Outputs `(expert, output_norm, router_prob)` |
|---|---|---|
| `Ġreducing` | `[151]` | `(151, 0.415, 0.143)` |
| `Ġtotal` | `[250, 136]` | `(250, 0.416, 0.115)`, `(136, 0.522, 0.079)` |
| `Ġparameters` | `[151]` | `(151, 0.534, 0.169)` |
| `.` | `[123]` | `(123, 0.122, 0.434)` |

## Interpretation

This is the first local computation that multiplies through real routed expert
weights from the compressed K32 pack.

It also confirms the K32 router-norm seed is incomplete: the agent prompt token
`Ġthe` had no kept expert among the router top-8. A useful pack builder needs
true prompt traces and should keep experts by observed routing/activation
saliency, not router row norm.
