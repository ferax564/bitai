# Qwen3.6 Layers 0-11 Sparse Logits

Date: 2026-07-01

Goal: extend the sparse runner from two blocks to three blocks:

```text
0  linear_attention
1  linear_attention
2  linear_attention
3  full_attention
4  linear_attention
5  linear_attention
6  linear_attention
7  full_attention
8  linear_attention
9  linear_attention
10 linear_attention
11 full_attention
```

## Source Plan

Command:

```bash
python3 tools/qwen_true_prefix_route_plan.py --local-dir "$SNAP" \
  --last-tokens 4 --layers 12 --keep 192 --topk 8 \
  --out docs/plans/qwen3.6-k192-true-prefix-layers0-11-plan.json
```

Measured:

```text
wall time: about 74.9 s
max RSS: about 1.09 GB
estimated routed bytes for layers 0-11: 4,076,863,488
```

The 12-layer source plan covers its own calibration routes. The actual pack
uses the stronger v2 sparse-aware layers 0-7 plan and only takes layers 8-11
from this source plan:

```text
docs/plans/qwen3.6-k192-sparse-prefix-plus-layers8-11-plan.json
```

Extracted pack:

```text
generated_packs/qwen3.6-k192-sparse-prefix-plus-layers8-11-routed
tensor payload: 4,089,446,400 bytes
max RSS during extraction: about 1.34 GB
```

## Held-Out Traces

Refactor prompt:

```text
Refactor a Python module to avoid loading a full tensor into memory while preserving exact top-k results.
```

Measured:

```text
wall time: about 7.5 s
max RSS: about 1.07 GB
```

| Layer | Top-1 kept | Retained mass |
|---:|---:|---:|
| 0 | 100.00% | 97.00% |
| 1 | 100.00% | 95.19% |
| 2 | 100.00% | 95.46% |
| 3 | 83.33% | 89.41% |
| 4 | 100.00% | 96.53% |
| 5 | 100.00% | 95.36% |
| 6 | 100.00% | 91.24% |
| 7 | 100.00% | 99.04% |
| 8 | 83.33% | 92.59% |
| 9 | 100.00% | 94.24% |
| 10 | 100.00% | 95.41% |
| 11 | 100.00% | 96.24% |

Suffix-attention prompt:

```text
Explain why a suffix-only attention probe can produce misleading token logits even when routing mass looks high.
```

Measured:

```text
wall time: about 6.7 s
max RSS: about 1.09 GB
```

| Layer | Top-1 kept | Retained mass |
|---:|---:|---:|
| 0 | 100.00% | 100.00% |
| 1 | 100.00% | 97.56% |
| 2 | 100.00% | 87.90% |
| 3 | 50.00% | 80.61% |
| 4 | 66.67% | 74.89% |
| 5 | 100.00% | 96.17% |
| 6 | 83.33% | 85.69% |
| 7 | 100.00% | 86.63% |
| 8 | 66.67% | 71.99% |
| 9 | 83.33% | 84.52% |
| 10 | 100.00% | 92.48% |
| 11 | 50.00% | 74.76% |

The refactor route stays strong through layer 11. The suffix-attention route
shows the expected weakness in layers 8 and 11 because those layers are
source-planned, not sparse-calibrated.

## Logits

Refactor prompt:

```text
wall time: about 7.4 s
max RSS: about 1.66 GB
layer-11 retained mass: 96.24%
top token after 12 layers: ãĥĬãĥł
```

Top logits:

```text
ãĥĬãĥł, RAR, ounty, emm, ridge, utor, é«ĺæĬĢæľ¯, vic, ounded, ust
```

Suffix-attention prompt:

```text
wall time: about 6.3 s
max RSS: about 1.68 GB
layer-11 retained mass: 74.76%
top token after 12 layers: ropped
```

Top logits:

```text
ropped, quartered, illion, Ø§Ø¡, ereg, eczy, Ð´Ð°Ð², ortes, ĠEich, ĠitemName
```

## Conclusion

The sparse runner now executes three 4-layer blocks and streams logits under
the 8 GB RAM cap. The logits are still not generation-quality.

The next small move is not sampling. Either:

```text
calibrate layers 8-11 from sparse states, or
add a real prefix KV/cache so full-attention layers are not suffix-only
```

Known limits:

```text
suffix-only attention
12 of 40 layers
no generation loop
```
