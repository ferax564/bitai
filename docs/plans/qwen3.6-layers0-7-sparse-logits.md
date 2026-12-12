# Qwen3.6 Layers 0-7 Sparse Logits

Date: 2026-06-30

Goal: extend the sparse runner past the first full-attention layer through the
second 4-layer block:

```text
0 linear_attention
1 linear_attention
2 linear_attention
3 full_attention
4 linear_attention
5 linear_attention
6 linear_attention
7 full_attention
```

## Source Plan

Command:

```bash
python3 tools/qwen_true_prefix_route_plan.py --local-dir "$SNAP" \
  --last-tokens 4 --layers 8 --keep 160 --topk 8 \
  --out docs/plans/qwen3.6-k160-true-prefix-layers0-7-plan.json
```

Measured:

```text
wall time: about 41.8 s
max RSS: about 1.09 GB
estimated routed bytes for layers 0-7: 2,264,924,160
```

This source plan covers its own calibration routes, but source hidden states
are not sparse-runner hidden states. The useful pack uses sparse-aware layers
0-3 from the previous K160 plan and source-planned layers 4-7:

```text
docs/plans/qwen3.6-k160-sparse-prefix-plus-layers4-7-plan.json
```

Extracted pack:

```text
generated_packs/qwen3.6-k160-sparse-prefix-plus-layers4-7-routed
tensor payload: 2,273,312,768 bytes
max RSS during extraction: about 1.15 GB
```

## K160 Trace

Coding prompt:

| Layer | Top-1 kept | Retained mass |
|---:|---:|---:|
| 0 | 75.00% | 86.87% |
| 1 | 100.00% | 90.60% |
| 2 | 50.00% | 81.74% |
| 3 | 100.00% | 89.44% |
| 4 | 50.00% | 87.88% |
| 5 | 100.00% | 93.21% |
| 6 | 75.00% | 88.83% |
| 7 | 100.00% | 78.97% |

Measured coding trace:

```text
wall time: about 4.3 s
max RSS: about 1.09 GB
zero-kept routes: 0
```

Unseen technical prompt:

| Layer | Top-1 kept | Retained mass |
|---:|---:|---:|
| 0 | 100.00% | 98.13% |
| 1 | 100.00% | 95.01% |
| 2 | 100.00% | 92.43% |
| 3 | 50.00% | 78.16% |
| 4 | 100.00% | 80.84% |
| 5 | 75.00% | 82.32% |
| 6 | 100.00% | 81.90% |
| 7 | 50.00% | 63.16% |

Measured unseen trace:

```text
wall time: about 4.0 s
max RSS: about 1.07 GB
zero-kept routes: 0
```

## K192 Sparse-Aware Replan

K160 already fully covered the default sparse calibration routes, but K192 was
tested as a cheap size increase:

```bash
python3 tools/qwen_sparse_prefix_route_plan.py --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-k160-sparse-prefix-plus-layers4-7-routed \
  --last-tokens 4 --layers 8 --keep 192 --topk 8 \
  --baseline-plan docs/plans/qwen3.6-k160-sparse-prefix-plus-layers4-7-plan.json \
  --out docs/plans/qwen3.6-k192-sparse-prefix-layers0-7-plan.json
```

Measured:

```text
planner wall time: about 17.5 s
planner max RSS: about 1.09 GB
estimated routed bytes for layers 0-7: 2,717,908,992
```

Extracted pack:

```text
generated_packs/qwen3.6-k192-sparse-prefix-layers0-7-routed
tensor payload: 2,726,297,600 bytes
max RSS during extraction: about 1.34 GB
```

K192 coding prompt trace:

| Layer | Top-1 kept | Retained mass |
|---:|---:|---:|
| 0 | 100.00% | 98.53% |
| 1 | 100.00% | 90.47% |
| 2 | 100.00% | 97.58% |
| 3 | 100.00% | 86.26% |
| 4 | 75.00% | 92.54% |
| 5 | 100.00% | 97.11% |
| 6 | 100.00% | 98.61% |
| 7 | 100.00% | 93.78% |

K192 unseen technical prompt trace:

| Layer | Top-1 kept | Retained mass |
|---:|---:|---:|
| 0 | 100.00% | 98.91% |
| 1 | 100.00% | 96.69% |
| 2 | 100.00% | 94.56% |
| 3 | 50.00% | 81.78% |
| 4 | 100.00% | 82.08% |
| 5 | 75.00% | 82.41% |
| 6 | 100.00% | 86.69% |
| 7 | 50.00% | 65.99% |

K192 improves the coding prompt strongly. It barely moves the unseen layer-7
case, so the bottleneck is calibration coverage, not just `K`.

## K192 Logits

Coding prompt:

```text
context suffix: Ġparse ĠJSON Ġsafely .
wall time: about 5.9 s
max RSS: about 1.59 GB
layer-7 retained routed mass: 93.78%
top token after 8 layers: icont
```

Top logits:

```text
icont, uit, uir, ä¾Ľ, yton, Ġ|âĢ¢, ely, vl, upu, åĲ«
```

Unseen technical prompt:

```text
context suffix: Ġand Ġexits Ġcleanly .
wall time: about 4.4 s
max RSS: about 1.68 GB
layer-7 retained routed mass: 65.99%
top token after 8 layers: signals
```

Top logits:

```text
signals, isar, ydd, dana, Signals, .signal, asco, .Signal, signal, etenz
```

## Conclusion

The sparse runner now executes two full 4-layer blocks and streams logits under
the 8 GB RAM cap. The logits are still not generation-quality. The next useful
step is not sampling; it is either broader calibration prompts for the sparse
plans or extending to layers 8-11 with the same measurement loop.

Known limits:

```text
suffix-only attention, no KV cache for omitted prompt prefix
8 of 40 layers only
no generation loop
```
