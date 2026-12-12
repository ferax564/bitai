# Qwen3.6 Sparse-Aware Prefix Plan

Date: 2026-06-30

Tool:

```bash
python3 tools/qwen_sparse_prefix_route_plan.py --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-k64-true-prefix-routed \
  --last-tokens 4 --layers 3 --keep 96 --topk 8 \
  --baseline-plan docs/plans/qwen3.6-k64-true-prefix-plan.json \
  --out docs/plans/qwen3.6-k96-sparse-prefix-plan.json

python3 tools/qwen_sparse_prefix_route_plan.py --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-k96-sparse-prefix-routed \
  --last-tokens 4 --layers 3 --keep 128 --topk 8 \
  --baseline-plan docs/plans/qwen3.6-k96-sparse-prefix-plan.json \
  --out docs/plans/qwen3.6-k128-sparse-prefix-plan.json
```

This planner routes prompts through the sparse runner itself, then scores the
experts selected by those sparse hidden states. It is still prefix-only:
layers 0-2 are linear attention, and layer 3 is the first full-attention layer.

## K96 From K64

Plan:

```text
docs/plans/qwen3.6-k96-sparse-prefix-plan.json
```

Measured planner run:

```text
wall time: about 5.4 s
max RSS: about 1.09 GB
estimated routed bytes for layers 0-2: 509,607,936
```

Sparse calibration coverage:

| Layer | New plan retained mass | Source K64 retained mass |
|---:|---:|---:|
| 0 | 100.00% | 99.02% |
| 1 | 99.83% | 94.61% |
| 2 | 100.00% | 91.94% |
| Mean | 99.94% | 95.19% |

Extracted pack:

```text
generated_packs/qwen3.6-k96-sparse-prefix-routed
tensor payload: 512,753,664 bytes
max RSS during extraction: about 779 MB
```

Held coding prompt sparse trace:

| Layer | K64 mass | K96 mass |
|---:|---:|---:|
| 0 | 83.46% | 86.87% |
| 1 | 70.66% | 82.34% |
| 2 | 36.55% | 53.08% |

## K128 From K96

Plan:

```text
docs/plans/qwen3.6-k128-sparse-prefix-plan.json
```

Measured planner run:

```text
wall time: about 6.3 s
max RSS: about 1.07 GB
estimated routed bytes for layers 0-2: 679,477,248
```

Sparse calibration coverage:

| Layer | New plan retained mass | Source K96 retained mass |
|---:|---:|---:|
| 0 | 100.00% | 100.00% |
| 1 | 100.00% | 99.59% |
| 2 | 100.00% | 99.27% |
| Mean | 100.00% | 99.63% |

Extracted pack:

```text
generated_packs/qwen3.6-k128-sparse-prefix-routed
tensor payload: 682,622,976 bytes
max RSS during extraction: about 965 MB
```

Held coding prompt sparse trace:

| Layer | K64 mass | K96 mass | K128 mass |
|---:|---:|---:|---:|
| 0 | 83.46% | 86.87% | 86.87% |
| 1 | 70.66% | 82.34% | 89.43% |
| 2 | 36.55% | 53.08% | 80.18% |

Unseen technical prompt:

```text
Design a small CLI that prints memory usage for each loaded tensor and exits cleanly.
```

K128 sparse trace:

| Layer | Top-1 kept | Retained mass | Zero-kept routes |
|---:|---:|---:|---:|
| 0 | 100.00% | 98.03% | 0 / 4 |
| 1 | 100.00% | 92.89% | 0 / 4 |
| 2 | 100.00% | 90.36% | 0 / 4 |

## Conclusion

Sparse-aware replanning fixes the main layer-2 collapse seen with the K64
true-prefix pack. K128 is the first prefix pack that looks stable enough to
use as the base for the next experiment.

Still not done:

```text
no full-attention layer
no logits
no generation
no end-to-end quality check
```

Next minimal step: add a fallback path at layer 3, or stop at layer 3 and emit
the exact hidden-state fixture needed to implement full attention without
loading the whole model.
