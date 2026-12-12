# Qwen3.6 Layers 0-23 Full-Context Calibration

Date: 2026-07-01

Goal: recalibrate the 24-layer K192 sparse pack on full-context calibration
prompts instead of extending deeper after layer-23 route mass dropped into the
mid-80% range.

## Plan

Command:

```bash
python3 tools/qwen_sparse_prefix_route_plan.py --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-k192-sparse-prefix-plus-layers20-23-routed \
  --prompts docs/plans/qwen3.6-calibration-prompts-v2.txt \
  --last-tokens 64 --layers 24 --keep 192 --topk 8 \
  --baseline-plan docs/plans/qwen3.6-k192-sparse-prefix-plus-layers20-23-plan.json \
  --out docs/plans/qwen3.6-k192-sparse-prefix-layers0-23-fullctx-plan.json
```

Measured:

```text
wall time: about 207.9 s
max RSS: about 1.10 GB
old pack calibration retained mass: 95.69%
new plan calibration retained mass: 99.64%
new plan top-1 keep rate: 100.00%
```

Extracted pack:

```text
generated_packs/qwen3.6-k192-sparse-prefix-layers0-23-fullctx-routed
tensor payload: 8,178,892,800 bytes
disk size: about 7.6 GB
max RSS during extraction: about 1.34 GB
```

## Held-Out Full-Context Traces

Refactor prompt:

```text
wall time: about 24.3 s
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
| 7 | 85.00% | 93.52% |
| 8 | 95.00% | 96.93% |
| 9 | 100.00% | 98.47% |
| 10 | 85.00% | 90.49% |
| 11 | 90.00% | 95.34% |
| 12 | 95.00% | 95.72% |
| 13 | 100.00% | 97.29% |
| 14 | 100.00% | 98.46% |
| 15 | 100.00% | 97.54% |
| 16 | 90.00% | 91.64% |
| 17 | 95.00% | 93.56% |
| 18 | 95.00% | 94.84% |
| 19 | 95.00% | 96.25% |
| 20 | 100.00% | 95.63% |
| 21 | 95.00% | 95.56% |
| 22 | 100.00% | 94.26% |
| 23 | 100.00% | 99.10% |

Suffix-attention prompt:

```text
wall time: about 23.2 s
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
| 7 | 90.00% | 95.36% |
| 8 | 100.00% | 96.82% |
| 9 | 100.00% | 98.67% |
| 10 | 95.00% | 95.90% |
| 11 | 100.00% | 97.92% |
| 12 | 90.00% | 95.91% |
| 13 | 100.00% | 98.00% |
| 14 | 100.00% | 98.61% |
| 15 | 100.00% | 96.34% |
| 16 | 100.00% | 98.22% |
| 17 | 100.00% | 97.46% |
| 18 | 95.00% | 97.00% |
| 19 | 100.00% | 99.40% |
| 20 | 90.00% | 94.12% |
| 21 | 100.00% | 99.22% |
| 22 | 95.00% | 93.14% |
| 23 | 100.00% | 97.58% |

No zero-kept routes were observed.

## Logits

Refactor prompt:

```text
wall time: about 23.1 s
max RSS: about 1.67 GB
layer-23 retained mass: 99.10%
top token after 24 layers: èĢĮä»£ä¹ĭ
```

Suffix-attention prompt:

```text
wall time: about 24.1 s
max RSS: about 1.67 GB
layer-23 retained mass: 97.58%
top token after 24 layers: ĠĊĊ
```

## Conclusion

Full-context sparse-aware recalibration fixed the layer-23 route mass regression
without increasing runtime RSS. Logits are still not semantically useful after
24 of 40 layers, so generation is still premature.
