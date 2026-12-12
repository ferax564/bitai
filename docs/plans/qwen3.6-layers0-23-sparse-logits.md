# Qwen3.6 Layers 0-23 Sparse Logits

Date: 2026-07-01

Goal: extend the sparse runner to six 4-layer blocks while keeping memory
below 8 GB:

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
12 linear_attention
13 linear_attention
14 linear_attention
15 full_attention
16 linear_attention
17 linear_attention
18 linear_attention
19 full_attention
20 linear_attention
21 linear_attention
22 linear_attention
23 full_attention
```

## Source Plan

Command:

```bash
python3 tools/qwen_true_prefix_route_plan.py --local-dir "$SNAP" \
  --last-tokens 4 --layers 24 --keep 192 --topk 8 \
  --out docs/plans/qwen3.6-k192-true-prefix-layers0-23-plan.json
```

Measured:

```text
wall time: about 115.7 s
max RSS: about 1.07 GB
estimated routed bytes for layers 0-23: 8,153,726,976
```

Composite plan:

```text
docs/plans/qwen3.6-k192-sparse-prefix-plus-layers20-23-plan.json
```

This keeps the existing layers 0-19 composite plan and uses source routes only
for layers 20-23.

Extracted pack:

```text
generated_packs/qwen3.6-k192-sparse-prefix-plus-layers20-23-routed
tensor payload: 8,178,892,800 bytes
disk size: about 7.6 GB
max RSS during extraction: about 1.34 GB
```

## Held-Out Full-Context Traces

Refactor prompt:

```text
wall time: about 23.4 s
max RSS: about 1.08 GB
```

| Layer | Top-1 kept | Retained mass |
|---:|---:|---:|
| 0 | 100.00% | 99.90% |
| 1 | 100.00% | 96.33% |
| 2 | 100.00% | 98.40% |
| 3 | 100.00% | 94.46% |
| 4 | 95.00% | 92.44% |
| 5 | 100.00% | 95.05% |
| 6 | 95.00% | 92.20% |
| 7 | 85.00% | 93.77% |
| 8 | 95.00% | 97.28% |
| 9 | 100.00% | 99.49% |
| 10 | 85.00% | 90.66% |
| 11 | 90.00% | 94.35% |
| 12 | 100.00% | 99.49% |
| 13 | 100.00% | 99.51% |
| 14 | 100.00% | 97.33% |
| 15 | 100.00% | 98.76% |
| 16 | 100.00% | 93.29% |
| 17 | 95.00% | 91.02% |
| 18 | 95.00% | 90.34% |
| 19 | 95.00% | 92.23% |
| 20 | 100.00% | 92.85% |
| 21 | 85.00% | 88.56% |
| 22 | 85.00% | 83.17% |
| 23 | 80.00% | 85.13% |

Suffix-attention prompt:

```text
wall time: about 22.7 s
max RSS: about 1.08 GB
```

| Layer | Top-1 kept | Retained mass |
|---:|---:|---:|
| 0 | 100.00% | 99.82% |
| 1 | 100.00% | 98.60% |
| 2 | 100.00% | 97.91% |
| 3 | 90.00% | 94.03% |
| 4 | 95.00% | 97.29% |
| 5 | 100.00% | 99.10% |
| 6 | 100.00% | 98.35% |
| 7 | 95.00% | 93.84% |
| 8 | 100.00% | 95.90% |
| 9 | 100.00% | 99.59% |
| 10 | 95.00% | 95.90% |
| 11 | 100.00% | 95.99% |
| 12 | 95.00% | 96.00% |
| 13 | 100.00% | 98.91% |
| 14 | 95.00% | 97.42% |
| 15 | 100.00% | 97.27% |
| 16 | 100.00% | 88.27% |
| 17 | 95.00% | 91.01% |
| 18 | 85.00% | 89.94% |
| 19 | 100.00% | 95.64% |
| 20 | 95.00% | 92.83% |
| 21 | 100.00% | 93.66% |
| 22 | 80.00% | 84.62% |
| 23 | 80.00% | 84.04% |

No zero-kept routes were observed.

## Logits

Refactor prompt:

```text
wall time: about 24.5 s
max RSS: about 1.67 GB
layer-23 retained mass: 85.13%
top token after 24 layers: aters
```

Top logits:

```text
aters, ed, foremost, ï¸ı, abz, ÃŃfica, igt, andles, atine, s
```

Suffix-attention prompt:

```text
wall time: about 24.0 s
max RSS: about 1.68 GB
layer-23 retained mass: 84.04%
top token after 24 layers: Ø§Ø¡
```

Top logits:

```text
Ø§Ø¡, ĵĺ, tre, rift, sher, aters, Research, âĢĭâĢĭ, obot, PREV
```

## Conclusion

The runner executes 24 of 40 layers and streams logits under the 8 GB RAM cap.
The pack itself is now about 7.6 GB on disk. K192 source-planned routing starts
to thin out around layers 22-23, and logits remain nonsensical. The next useful
step is sparse-aware or full-context recalibration for layers 16-23, not blindly
adding more layers.
