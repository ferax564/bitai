# Qwen3.6 Layers 0-11 Full-Context Calibration

Date: 2026-07-01

The previous 12-layer run used source-planned layers 8-11 and suffix-heavy
calibration. This test uses the existing runner with `--last-tokens 64`, which
includes the whole short prompt for the held-out prompts used here.

## Baseline Full-Context Check

Before recalibration, the 12-layer pack:

```text
generated_packs/qwen3.6-k192-sparse-prefix-plus-layers8-11-routed
```

was run full-context on two held-out prompts.

Refactor prompt:

```text
layer-11 retained mass: 82.41%
max RSS for logits: about 1.67 GB
top token: è¶ħ
```

Suffix-attention prompt:

```text
layer-11 retained mass: 79.38%
max RSS for logits: about 1.68 GB
top token: OX
```

Full context changed hidden norms and routes, but the logits were still poor.

## Full-Context Sparse Replan

Command:

```bash
python3 tools/qwen_sparse_prefix_route_plan.py --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-k192-sparse-prefix-plus-layers8-11-routed \
  --prompts docs/plans/qwen3.6-calibration-prompts-v2.txt \
  --last-tokens 64 --layers 12 --keep 192 --topk 8 \
  --baseline-plan docs/plans/qwen3.6-k192-sparse-prefix-plus-layers8-11-plan.json \
  --out docs/plans/qwen3.6-k192-sparse-prefix-layers0-11-fullctx-plan.json
```

Measured:

```text
wall time: about 84.0 s
max RSS: about 1.09 GB
calibration prompts: 10
calibration tokens: 180
estimated routed bytes: 4,076,863,488
```

The old 12-layer pack retained 87.56% mean routed mass on these full-context
calibration routes. The new plan retained 99.28% mean routed mass.

Extracted pack:

```text
generated_packs/qwen3.6-k192-sparse-prefix-layers0-11-fullctx-routed
tensor payload: 4,089,446,400 bytes
max RSS during extraction: about 1.34 GB
```

## Held-Out Full-Context Traces

Refactor prompt:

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

Suffix-attention prompt:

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

No zero-kept routes were observed.

## Full-Context Logits

Refactor prompt:

```text
wall time: about 14.6 s
max RSS: about 1.68 GB
layer-11 retained mass: 96.32%
top token: è¶ħçº§
```

Suffix-attention prompt:

```text
wall time: about 14.9 s
max RSS: about 1.67 GB
layer-11 retained mass: 95.27%
top token: ATI
```

## Conclusion

Full-context sparse calibration fixes the route-retention problem for these
held-out prompts, while staying well under the 8 GB RAM cap. It does not fix
token quality. The logits remain nonsensical after 12 of 40 layers.

Next minimal step: extend the same full-context workflow to layers 12-15, or
stop expanding layers and implement a small generation harness only after logits
look remotely sane.
