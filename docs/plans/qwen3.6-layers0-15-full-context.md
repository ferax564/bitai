# Qwen3.6 Layers 0-15 Full-Context Calibration

Date: 2026-07-01

The previous 16-layer pack used source routes for layers 12-15. This pass
replans all layers 0-15 from full-context sparse-runner states.

## Full-Context Sparse Replan

Command:

```bash
python3 tools/qwen_sparse_prefix_route_plan.py --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-k192-sparse-prefix-plus-layers12-15-routed \
  --prompts docs/plans/qwen3.6-calibration-prompts-v2.txt \
  --last-tokens 64 --layers 16 --keep 192 --topk 8 \
  --baseline-plan docs/plans/qwen3.6-k192-sparse-prefix-plus-layers12-15-plan.json \
  --out docs/plans/qwen3.6-k192-sparse-prefix-layers0-15-fullctx-plan.json
```

Measured:

```text
wall time: about 134.5 s
max RSS: about 1.10 GB
calibration prompts: 10
calibration tokens: 180
estimated routed bytes: 5,435,817,984
```

The previous 16-layer pack retained 95.49% mean routed mass on full-context
calibration routes. The full-context plan retained 99.48% mean routed mass.

Extracted pack:

```text
generated_packs/qwen3.6-k192-sparse-prefix-layers0-15-fullctx-routed
tensor payload: 5,452,595,200 bytes
max RSS during extraction: about 1.34 GB
```

## Held-Out Full-Context Traces

Only selected layers are shown here because layers 12-15 are the changed block.

Refactor prompt:

| Layer | Top-1 kept | Retained mass |
|---:|---:|---:|
| 0 | 100.00% | 99.90% |
| 3 | 100.00% | 94.46% |
| 7 | 85.00% | 93.77% |
| 11 | 90.00% | 94.35% |
| 12 | 100.00% | 99.49% |
| 13 | 100.00% | 99.51% |
| 14 | 100.00% | 97.33% |
| 15 | 100.00% | 98.76% |

Suffix-attention prompt:

| Layer | Top-1 kept | Retained mass |
|---:|---:|---:|
| 0 | 100.00% | 99.82% |
| 3 | 90.00% | 94.03% |
| 7 | 95.00% | 93.84% |
| 11 | 100.00% | 95.99% |
| 12 | 95.00% | 96.00% |
| 13 | 100.00% | 98.91% |
| 14 | 95.00% | 97.42% |
| 15 | 100.00% | 97.27% |

No zero-kept routes were observed.

## Logits

Refactor prompt:

```text
wall time: about 17.4 s
max RSS: about 1.66 GB
layer-15 retained mass: 98.76%
top token after 16 layers: uring
```

Suffix-attention prompt:

```text
wall time: about 17.4 s
max RSS: about 1.67 GB
layer-15 retained mass: 97.27%
top token after 16 layers: outers
```

## Conclusion

Full-context calibration fixed the weak routing in layers 12-15 while keeping
runtime memory well below 8 GB. It still did not make logits useful.

Next minimal step: continue to layers 16-19 only if disk budget allows, or add
an explicit comparison against the full Unsloth model on one short prompt if a
reference run is available elsewhere.
