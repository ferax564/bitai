# Qwen3.6 Layers 0-15 Sparse Logits

Date: 2026-07-01

Goal: extend the sparse runner from three blocks to four blocks:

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
```

## Source Plan

Command:

```bash
python3 tools/qwen_true_prefix_route_plan.py --local-dir "$SNAP" \
  --last-tokens 4 --layers 16 --keep 192 --topk 8 \
  --out docs/plans/qwen3.6-k192-true-prefix-layers0-15-plan.json
```

Measured:

```text
wall time: about 95.4 s
max RSS: about 1.09 GB
estimated routed bytes for layers 0-15: 5,435,817,984
```

Composite plan:

```text
docs/plans/qwen3.6-k192-sparse-prefix-plus-layers12-15-plan.json
```

This keeps the full-context sparse-aware layers 0-11 plan and uses source
routes only for layers 12-15.

Extracted pack:

```text
generated_packs/qwen3.6-k192-sparse-prefix-plus-layers12-15-routed
tensor payload: 5,452,595,200 bytes
max RSS during extraction: about 1.34 GB
```

## Held-Out Full-Context Traces

Refactor prompt:

```text
wall time: about 17.0 s
max RSS: about 1.08 GB
```

| Layer | Top-1 kept | Retained mass |
|---:|---:|---:|
| 0 | 100.00% | 99.90% |
| 1 | 100.00% | 94.40% |
| 2 | 100.00% | 97.12% |
| 3 | 100.00% | 96.19% |
| 4 | 100.00% | 94.82% |
| 5 | 100.00% | 98.06% |
| 6 | 90.00% | 93.73% |
| 7 | 95.00% | 96.63% |
| 8 | 100.00% | 98.26% |
| 9 | 95.00% | 95.80% |
| 10 | 95.00% | 94.32% |
| 11 | 100.00% | 96.32% |
| 12 | 95.00% | 88.36% |
| 13 | 100.00% | 91.99% |
| 14 | 85.00% | 88.39% |
| 15 | 95.00% | 96.19% |

Suffix-attention prompt:

```text
wall time: about 16.0 s
max RSS: about 1.08 GB
```

| Layer | Top-1 kept | Retained mass |
|---:|---:|---:|
| 0 | 100.00% | 99.82% |
| 1 | 100.00% | 98.86% |
| 2 | 95.00% | 95.55% |
| 3 | 95.00% | 95.51% |
| 4 | 95.00% | 96.05% |
| 5 | 100.00% | 96.40% |
| 6 | 100.00% | 98.10% |
| 7 | 100.00% | 94.93% |
| 8 | 100.00% | 96.17% |
| 9 | 95.00% | 94.10% |
| 10 | 100.00% | 95.10% |
| 11 | 90.00% | 95.27% |
| 12 | 100.00% | 88.88% |
| 13 | 85.00% | 86.48% |
| 14 | 95.00% | 93.71% |
| 15 | 100.00% | 90.83% |

No zero-kept routes were observed.

## Logits

Refactor prompt:

```text
wall time: about 18.0 s
max RSS: about 1.62 GB
layer-15 retained mass: 96.19%
top token after 16 layers: mdb
```

Top logits:

```text
mdb, edora, ytu, aban, antly, aman, oses, amage, Ġinspired, ter
```

Suffix-attention prompt:

```text
wall time: about 17.0 s
max RSS: about 1.68 GB
layer-15 retained mass: 90.83%
top token after 16 layers: xiv
```

Top logits:

```text
xiv, adge, AMPL, aving, LES, xm, Ġpuntu, xAB, md, /proto
```

## Conclusion

The runner executes 16 of 40 layers and streams logits under the 8 GB RAM cap.
The extra block still does not produce usable next-token rankings. The next
useful step is either:

```text
full-context sparse calibration for layers 12-15, or
continue to layers 16-19 if disk budget allows
```

Sampling is still premature.
