# Qwen3.6 Sparse Prefix Trace

Date: 2026-06-30

Model snapshot:

```text
unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit
snapshot 6700c3e5bdeb050a379c8d2a4133f43f3647f20f
```

Pack:

```text
generated_packs/qwen3.6-k32-prompt-proxy-routed
```

Tool:

```bash
python3 tools/qwen_sparse_prefix_trace.py --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-k32-prompt-proxy-routed \
  --prompt "Write a Python function to parse JSON safely." \
  --last-tokens 4 --layers 3 --topk 8
```

Measured resource use:

```text
wall time: about 1.6 s
max RSS: about 1.09 GB
peak memory footprint: about 0.89 GB
```

The run stays well below the 8 GB RAM cap.

## What It Runs

For layers 0, 1, and 2:

```text
token embeddings
input RMSNorm
Gated DeltaNet linear-attention mixer
residual
post-attention RMSNorm
router softmax over all 256 routed experts
top-8 expert selection and top-8 weight renormalization
shared expert
K32 routed experts if present in the local pack
residual
```

Layer 3 is the first full-attention layer in this pattern, so this tool stops
before layer 3. Missing routed experts are dropped instead of substituted.
No logits are produced.

## Coverage Result

Prompt:

```text
Write a Python function to parse JSON safely.
```

Last 4 tokens, top-8 routed experts per layer:

| Layer | Top-1 kept | Avg kept top-8 mass | Zero-kept routes | Hidden norm mean |
|---:|---:|---:|---:|---:|
| 0 | 50.00% | 45.34% | 1 / 4 | 2.9492 |
| 1 | 75.00% | 40.08% | 1 / 4 | 3.9613 |
| 2 | 25.00% | 16.25% | 3 / 4 | 5.0371 |

Layer 2 is the important failure: most of the sampled true-ish prefix routes
fall outside the prompt-proxy K32 pack after two sparse MoE residual steps.

## Route Examples

Layer 0:

```text
token 0 top1=112 kept=false kept_mass=22.22% kept=[144]
token 1 top1=191 kept=false kept_mass=0.00% kept=[]
token 2 top1=29  kept=true  kept_mass=87.56% kept=[29, 233]
token 3 top1=123 kept=true  kept_mass=71.60% kept=[123]
```

Layer 1:

```text
token 0 top1=149 kept=false kept_mass=0.00% kept=[]
token 1 top1=193 kept=true  kept_mass=32.62% kept=[193]
token 2 top1=193 kept=true  kept_mass=80.58% kept=[193, 43, 30]
token 3 top1=193 kept=true  kept_mass=47.13% kept=[193, 27]
```

Layer 2:

```text
token 0 top1=153 kept=false kept_mass=0.00% kept=[]
token 1 top1=167 kept=false kept_mass=0.00% kept=[]
token 2 top1=119 kept=false kept_mass=0.00% kept=[]
token 3 top1=210 kept=true  kept_mass=65.00% kept=[210, 109, 162, 163]
```

## Conclusion

The K32 prompt-proxy pack is useful for building and validating a sparse runner,
but it is not yet a quality compression plan. It misses too much routed mass
once real token mixing and sparse residual updates are part of the prefix.

Next pack generation should seed experts from true hidden-state traces rather
than embedding-proxy router calls. The minimum next step is a true prefix trace
planner for layers 0-2 that computes the actual top-8 routed experts from the
full Unsloth source checkpoint and records a K32/K64 plan by layer.
