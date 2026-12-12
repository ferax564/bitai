# Qwen3.6 Layers 0-27 Full-Context Calibration

Date: 2026-07-01

Goal: extend the calibrated 24-layer K192 sparse path to 28 layers and
recalibrate after source-planned layers 24-27 lost route mass.

## Source Extension

Command:

```bash
python3 tools/qwen_true_prefix_route_plan.py --local-dir "$SNAP" \
  --last-tokens 4 --layers 28 --keep 192 --topk 8 \
  --out docs/plans/qwen3.6-k192-true-prefix-layers0-27-plan.json
```

Measured:

```text
wall time: about 103.2 s
max RSS: about 1.08 GB
```

Composite plan:

```text
docs/plans/qwen3.6-k192-sparse-prefix-fullctx-plus-layers24-27-plan.json
```

Extracted source-extended pack:

```text
generated_packs/qwen3.6-k192-sparse-prefix-fullctx-plus-layers24-27-routed
tensor payload: 9,542,041,600 bytes
disk size: about 8.9 GB
max RSS during extraction: about 1.34 GB
```

Held-out layer-27 retained mass before recalibration:

| Prompt | Top-1 kept | Retained mass |
|---|---:|---:|
| Refactor | 95.00% | 91.59% |
| Suffix-attention | 95.00% | 90.49% |

## Full-Context Recalibration

Command:

```bash
python3 tools/qwen_sparse_prefix_route_plan.py --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-k192-sparse-prefix-fullctx-plus-layers24-27-routed \
  --prompts docs/plans/qwen3.6-calibration-prompts-v2.txt \
  --last-tokens 64 --layers 28 --keep 192 --topk 8 \
  --baseline-plan docs/plans/qwen3.6-k192-sparse-prefix-fullctx-plus-layers24-27-plan.json \
  --out docs/plans/qwen3.6-k192-sparse-prefix-layers0-27-fullctx-plan.json
```

Measured:

```text
wall time: about 243.9 s
max RSS: about 1.11 GB
old pack calibration retained mass: 97.64%
new plan calibration retained mass: 99.61%
new plan top-1 keep rate: 100.00%
```

Extracted calibrated pack:

```text
generated_packs/qwen3.6-k192-sparse-prefix-layers0-27-fullctx-routed
tensor payload: 9,542,041,600 bytes
disk size: about 8.9 GB
max RSS during extraction: about 1.34 GB
```

## Held-Out Full-Context Traces

Refactor prompt:

```text
wall time: about 30.2 s
max RSS: about 1.08 GB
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
| 9 | 100.00% | 98.46% |
| 10 | 90.00% | 90.33% |
| 11 | 90.00% | 96.45% |
| 12 | 100.00% | 98.40% |
| 13 | 100.00% | 98.35% |
| 14 | 95.00% | 97.55% |
| 15 | 100.00% | 97.81% |
| 16 | 95.00% | 94.72% |
| 17 | 95.00% | 94.14% |
| 18 | 95.00% | 93.92% |
| 19 | 95.00% | 92.97% |
| 20 | 100.00% | 97.29% |
| 21 | 90.00% | 94.60% |
| 22 | 95.00% | 96.32% |
| 23 | 100.00% | 96.39% |
| 24 | 100.00% | 95.74% |
| 25 | 90.00% | 93.65% |
| 26 | 100.00% | 96.68% |
| 27 | 95.00% | 96.44% |

Suffix-attention prompt:

```text
wall time: about 29.3 s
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
| 11 | 100.00% | 97.71% |
| 12 | 95.00% | 96.75% |
| 13 | 100.00% | 99.37% |
| 14 | 95.00% | 96.94% |
| 15 | 100.00% | 95.32% |
| 16 | 100.00% | 97.79% |
| 17 | 100.00% | 96.48% |
| 18 | 100.00% | 98.35% |
| 19 | 100.00% | 97.10% |
| 20 | 100.00% | 98.72% |
| 21 | 100.00% | 99.44% |
| 22 | 100.00% | 94.53% |
| 23 | 100.00% | 97.34% |
| 24 | 90.00% | 95.25% |
| 25 | 95.00% | 94.19% |
| 26 | 100.00% | 98.49% |
| 27 | 100.00% | 96.26% |

No zero-kept routes were observed.

## Logits

Refactor prompt:

```text
wall time: about 28.0 s
max RSS: about 1.67 GB
layer-27 retained mass: 96.44%
top token after 28 layers: ä¸Ģæł·
```

Suffix-attention prompt:

```text
wall time: about 29.3 s
max RSS: about 1.69 GB
layer-27 retained mass: 96.26%
top token after 28 layers: tha
```

## Conclusion

The runner executes 28 of 40 layers under the 8 GB RAM cap. Full-context
recalibration fixed the source-only route drop, but logits remain nonsensical.
Generated packs now occupy about 72 GB, so the next layer extension should
clean obsolete packs first or reuse a single output path.
