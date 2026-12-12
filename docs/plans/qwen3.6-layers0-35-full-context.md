# Qwen3.6 Layers 0-35 Full-Context Calibration

Date: 2026-07-01

Goal: extend the calibrated 32-layer K192 sparse path to 36 layers while
reusing one rolling pack directory to avoid another permanent multi-GiB
artifact.

## Source Extension

Command:

```bash
python3 tools/qwen_true_prefix_route_plan.py --local-dir "$SNAP" \
  --last-tokens 4 --layers 36 --keep 192 --topk 8 \
  --out docs/plans/qwen3.6-k192-true-prefix-layers0-35-plan.json
```

Measured:

```text
wall time: about 118.1 s
max RSS: about 1.10 GB
```

Composite plan:

```text
docs/plans/qwen3.6-k192-sparse-prefix-fullctx-plus-layers32-35-plan.json
```

Rolling pack:

```text
generated_packs/qwen3.6-k192-rolling-routed
tensor payload: 12,268,339,200 bytes
disk size: about 11 GB
max RSS during extraction: about 1.34 GB
```

Held-out retained mass before recalibration:

| Prompt | Layer 32 | Layer 33 | Layer 34 | Layer 35 |
|---|---:|---:|---:|---:|
| Refactor | 86.30% | 93.35% | 88.82% | 90.82% |
| Suffix-attention | 86.14% | 87.53% | 85.13% | 94.20% |

## Full-Context Recalibration

Command:

```bash
python3 tools/qwen_sparse_prefix_route_plan.py --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-k192-rolling-routed \
  --prompts docs/plans/qwen3.6-calibration-prompts-v2.txt \
  --last-tokens 64 --layers 36 --keep 192 --topk 8 \
  --baseline-plan docs/plans/qwen3.6-k192-sparse-prefix-fullctx-plus-layers32-35-plan.json \
  --out docs/plans/qwen3.6-k192-sparse-prefix-layers0-35-fullctx-plan.json
```

Measured:

```text
wall time: about 356.3 s
max RSS: about 1.13 GB
old pack calibration retained mass: 97.72%
new plan calibration retained mass: 99.69%
new plan top-1 keep rate: 100.00%
```

The calibrated extraction overwrote the rolling pack path.

Held-out retained mass after recalibration:

| Prompt | Layer 32 | Layer 33 | Layer 34 | Layer 35 |
|---|---:|---:|---:|---:|
| Refactor | 96.92% | 96.95% | 98.65% | 98.66% |
| Suffix-attention | 96.47% | 97.96% | 96.94% | 98.42% |

Trace RSS stayed at about 1.08-1.10 GB. Streamed logits stayed at about 1.67 GB
max RSS.

## Logits

Refactor prompt top token after 36 layers:

```text
erspective
```

Suffix-attention prompt top token after 36 layers:

```text
åĨįçĤ¹åĩ»
```

## Conclusion

The runner executes 36 of 40 layers under the 8 GB RAM cap. Full-context
recalibration fixes route mass again, but logits remain nonsensical. Disk is
now nearly exhausted for this workflow: generated packs occupy about 94 GB and
only about 12 GiB is free.
