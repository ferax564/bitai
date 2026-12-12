# Qwen3.6 True Prefix Route Plan

Date: 2026-06-30

Tool:

```bash
python3 tools/qwen_true_prefix_route_plan.py --local-dir "$SNAP" \
  --last-tokens 4 --layers 3 --keep 32 --topk 8 \
  --baseline-plan docs/plans/qwen3.6-k32-prompt-proxy-plan.json \
  --out docs/plans/qwen3.6-k32-true-prefix-plan.json

python3 tools/qwen_true_prefix_route_plan.py --local-dir "$SNAP" \
  --last-tokens 4 --layers 3 --keep 64 --topk 8 \
  --baseline-plan docs/plans/qwen3.6-k32-prompt-proxy-plan.json \
  --out docs/plans/qwen3.6-k64-true-prefix-plan.json
```

The planner runs the full Unsloth MLX q4 source pack for the implemented
linear-attention prefix:

```text
layers 0, 1, 2
token embedding
Gated DeltaNet linear mixer
router softmax over all 256 experts
top-8 routed expert outputs from the source checkpoint
shared expert
residual update
```

It stops before layer 3 because layer 3 is full attention.

Measured resource use:

```text
K32 plan wall time: about 10.8 s
K32 plan max RSS: about 1.09 GB
K64 plan wall time: about 10.3 s
K64 plan max RSS: about 1.09 GB
```

Both runs stay under the 8 GB RAM cap.

## Calibration Set

Default 5 prompts, last 4 tokens each:

```text
token_count: 20
router_topk: 8
layers_run: 3
```

## K32 Result

Plan:

```text
docs/plans/qwen3.6-k32-true-prefix-plan.json
```

Estimated routed payload for layers 0-2:

```text
169,869,312 bytes
```

Coverage on the same true-prefix calibration routes:

| Layer | Top-1 kept | Avg retained top-8 mass |
|---:|---:|---:|
| 0 | 100.00% | 90.43% |
| 1 | 100.00% | 77.71% |
| 2 | 100.00% | 72.06% |
| Mean | 100.00% | 80.07% |

The older prompt-proxy K32 plan retains only 10.64% mean top-8 mass on these
true-prefix routes.

## K64 Result

Plan:

```text
docs/plans/qwen3.6-k64-true-prefix-plan.json
```

Estimated routed payload for layers 0-2:

```text
339,738,624 bytes
```

Coverage on the same true-prefix calibration routes:

| Layer | Top-1 kept | Avg retained top-8 mass |
|---:|---:|---:|
| 0 | 100.00% | 99.02% |
| 1 | 100.00% | 94.36% |
| 2 | 100.00% | 91.94% |
| Mean | 100.00% | 95.11% |

## Extracted K64 Prefix Pack

Command:

```bash
python3 tools/qwen_mlx_extract_routed_pack.py --local-dir "$SNAP" \
  --plan docs/plans/qwen3.6-k64-true-prefix-plan.json \
  --out generated_packs/qwen3.6-k64-true-prefix-routed \
  --overwrite
```

Measured extraction:

```text
tensor payload: 342,884,352 bytes
wall time: about 1.0 s
max RSS: about 592 MB
```

The pack contains only layers 0-2 and is ignored by git under
`generated_packs/`.

## Sparse Runner Recheck

Command:

```bash
python3 tools/qwen_sparse_prefix_trace.py --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-k64-true-prefix-routed \
  --prompt "Write a Python function to parse JSON safely." \
  --last-tokens 4 --layers 3 --topk 8
```

Measured run:

```text
wall time: about 1.9 s
max RSS: about 1.09 GB
```

Coverage inside the sparse-prefix approximation:

| Layer | Top-1 kept | Avg retained top-8 mass | Zero-kept routes |
|---:|---:|---:|---:|
| 0 | 75.00% | 83.46% | 0 / 4 |
| 1 | 75.00% | 70.66% | 0 / 4 |
| 2 | 25.00% | 36.55% | 0 / 4 |

Compared with the older K32 prompt-proxy pack, this removes zero-kept routes
and improves retained mass, but layer 2 still drifts hard.

## Conclusion

K64 true-prefix routing is the first local pack that is useful enough for
prefix sparse-compute experiments. It is still not enough for generation:
layer 2 route drift shows that either the route plan must be generated from
the same sparse approximation, or the runner needs an adaptive fallback when
retained router mass drops.
