# Qwen3.6 Layers 0-31 Full-Context Calibration

Date: 2026-07-01

Goal: extend the calibrated 28-layer K192 sparse path to 32 layers while
staying under the 8 GB RAM cap. To avoid doubling disk use, the source-extended
pack path was overwritten with calibrated routes after measurement.

## Source Extension

Command:

```bash
python3 tools/qwen_true_prefix_route_plan.py --local-dir "$SNAP" \
  --last-tokens 4 --layers 32 --keep 192 --topk 8 \
  --out docs/plans/qwen3.6-k192-true-prefix-layers0-31-plan.json
```

Measured:

```text
wall time: about 123.3 s
max RSS: about 1.08 GB
```

Composite plan:

```text
docs/plans/qwen3.6-k192-sparse-prefix-fullctx-plus-layers28-31-plan.json
```

Extracted pack:

```text
generated_packs/qwen3.6-k192-sparse-prefix-fullctx-plus-layers28-31-routed
tensor payload: 10,905,190,400 bytes
disk size: about 10 GB
max RSS during extraction: about 1.34 GB
```

Held-out layer-31 retained mass before recalibration:

| Prompt | Top-1 kept | Retained mass |
|---|---:|---:|
| Refactor | 95.00% | 87.12% |
| Suffix-attention | 95.00% | 91.04% |

## Full-Context Recalibration

Command:

```bash
python3 tools/qwen_sparse_prefix_route_plan.py --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-k192-sparse-prefix-fullctx-plus-layers28-31-routed \
  --prompts docs/plans/qwen3.6-calibration-prompts-v2.txt \
  --last-tokens 64 --layers 32 --keep 192 --topk 8 \
  --baseline-plan docs/plans/qwen3.6-k192-sparse-prefix-fullctx-plus-layers28-31-plan.json \
  --out docs/plans/qwen3.6-k192-sparse-prefix-layers0-31-fullctx-plan.json
```

Measured:

```text
wall time: about 301.3 s
max RSS: about 1.13 GB
old pack calibration retained mass: 97.87%
new plan calibration retained mass: 99.70%
new plan top-1 keep rate: 100.00%
```

The calibrated extraction overwrote the source-extended pack path:

```text
generated_packs/qwen3.6-k192-sparse-prefix-fullctx-plus-layers28-31-routed
max RSS during extraction: about 1.34 GB
```

## Held-Out Full-Context Traces

Refactor prompt:

```text
wall time: about 46.4 s
max RSS: about 1.10 GB
```

| Layer | Top-1 kept | Retained mass |
|---:|---:|---:|
| 0 | 100.00% | 99.90% |
| 1 | 100.00% | 96.33% |
| 2 | 100.00% | 98.40% |
| 3 | 100.00% | 94.49% |
| 4 | 95.00% | 92.89% |
| 5 | 100.00% | 95.53% |
| 6 | 90.00% | 92.28% |
| 7 | 85.00% | 93.76% |
| 8 | 95.00% | 97.60% |
| 9 | 100.00% | 97.46% |
| 10 | 90.00% | 90.36% |
| 11 | 90.00% | 96.62% |
| 12 | 95.00% | 96.33% |
| 13 | 100.00% | 97.29% |
| 14 | 95.00% | 96.16% |
| 15 | 100.00% | 96.08% |
| 16 | 95.00% | 93.72% |
| 17 | 95.00% | 94.96% |
| 18 | 95.00% | 93.87% |
| 19 | 95.00% | 91.70% |
| 20 | 95.00% | 96.69% |
| 21 | 90.00% | 92.61% |
| 22 | 95.00% | 94.95% |
| 23 | 95.00% | 97.46% |
| 24 | 100.00% | 95.80% |
| 25 | 95.00% | 95.50% |
| 26 | 100.00% | 97.39% |
| 27 | 95.00% | 95.27% |
| 28 | 100.00% | 98.23% |
| 29 | 100.00% | 97.18% |
| 30 | 100.00% | 94.68% |
| 31 | 100.00% | 97.72% |

Suffix-attention prompt:

```text
wall time: about 31.7 s
max RSS: about 1.08 GB
```

| Layer | Top-1 kept | Retained mass |
|---:|---:|---:|
| 0 | 100.00% | 99.82% |
| 1 | 100.00% | 98.60% |
| 2 | 100.00% | 97.91% |
| 3 | 90.00% | 94.03% |
| 4 | 95.00% | 97.00% |
| 5 | 100.00% | 98.72% |
| 6 | 100.00% | 97.54% |
| 7 | 95.00% | 96.60% |
| 8 | 100.00% | 98.20% |
| 9 | 100.00% | 98.67% |
| 10 | 100.00% | 95.68% |
| 11 | 100.00% | 96.62% |
| 12 | 95.00% | 95.86% |
| 13 | 100.00% | 98.59% |
| 14 | 95.00% | 96.92% |
| 15 | 95.00% | 94.65% |
| 16 | 100.00% | 97.83% |
| 17 | 100.00% | 97.21% |
| 18 | 95.00% | 97.84% |
| 19 | 100.00% | 97.30% |
| 20 | 100.00% | 99.12% |
| 21 | 95.00% | 95.26% |
| 22 | 100.00% | 95.71% |
| 23 | 100.00% | 99.29% |
| 24 | 85.00% | 89.22% |
| 25 | 95.00% | 96.96% |
| 26 | 100.00% | 97.35% |
| 27 | 100.00% | 98.28% |
| 28 | 100.00% | 99.12% |
| 29 | 100.00% | 95.90% |
| 30 | 100.00% | 98.03% |
| 31 | 100.00% | 97.01% |

No zero-kept routes were observed.

## Logits

Refactor prompt:

```text
wall time: about 33.7 s
max RSS: about 1.69 GB
layer-31 retained mass: 97.72%
top token after 32 layers: dom
```

Suffix-attention prompt:

```text
wall time: about 33.5 s
max RSS: about 1.67 GB
layer-31 retained mass: 97.01%
top token after 32 layers: slack
```

## Conclusion

The runner executes 32 of 40 layers under the 8 GB RAM cap. Full-context
recalibration again fixes route mass, but logits remain nonsensical. Disk is
now the practical constraint: generated packs occupy about 82 GB and only about
23 GiB is free.
