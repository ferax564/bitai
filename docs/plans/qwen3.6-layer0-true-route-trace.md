# Qwen3.6 Layer-0 True Route Trace

Date: 2026-06-30

This trace runs the actual layer-0 token mixer before routing:

```text
tokenizer
-> quantized embedding rows
-> input RMSNorm
-> layer-0 Gated DeltaNet linear attention
-> residual add
-> post-attention RMSNorm
-> layer-0 MoE router
```

It does not run the MoE expert outputs into the next layer, later layers, final
norm, or logits. This is the first local trace in this project that routes a
true post-attention hidden state instead of an embedding proxy.

Tool:

```bash
python3 tools/qwen_layer0_trace.py --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-k32-prompt-proxy-routed \
  --prompt "Write a Python function to parse JSON safely." \
  --last-tokens 6 --topk 8
```

Smoke-run peak RSS was about 1.05 GB.

## K32 Prompt-Proxy Pack Coverage

| Prompt Type | Tokens | Top-1 In K32 | Avg Top-8 Mass In K32 |
|---|---:|---:|---:|
| Coding | 6 | 66.67% | 48.06% |
| Agent/tool wording | 6 | 16.67% | 25.10% |
| General MoE explanation | 6 | 33.33% | 30.84% |

## Coding Prompt Details

Prompt:

```text
Write a Python function to parse JSON safely.
```

| Token | True Layer-0 Top Experts | K32 Kept Experts In Top-8 | Top-1 Kept |
|---|---|---|---|
| `Ġfunction` | `[200, 112, 238, 95, 173]` | `[70, 236]` | no |
| `Ġto` | `[233, 117, 226, 187, 232]` | `[233, 117]` | yes |
| `Ġparse` | `[144, 92, 210, 234, 186]` | `[144, 111]` | yes |
| `ĠJSON` | `[191, 254, 222, 211, 203]` | `[70]` | no |
| `Ġsafely` | `[29, 86, 232, 218, 41]` | `[29]` | yes |
| `.` | `[123, 229, 196, 104, 249]` | `[123]` | yes |

## Interpretation

The prompt-proxy K32 pack is better than static router-row norm, but true
layer-0 hidden-state routing still diverges sharply from embedding-proxy
routing.

For the next pack, at least layer 0 should be rebuilt from true layer-0 traces,
not proxy routes. Later layers require carrying hidden states through sparse MoE
outputs and the next token mixers.
