# Qwen3.6 Layers 0-7 Calibration V2

Date: 2026-07-01

The previous 8-layer K192 pack overfit a tiny calibration set:

```text
5 prompts
4 suffix tokens each
20 routed tokens total
```

V2 uses:

```text
docs/plans/qwen3.6-calibration-prompts-v2.txt
10 prompts
6 suffix tokens each
60 routed tokens total
```

## Sparse Replan

Command:

```bash
python3 tools/qwen_sparse_prefix_route_plan.py --local-dir "$SNAP" \
  --pack generated_packs/qwen3.6-k192-sparse-prefix-layers0-7-routed \
  --prompts docs/plans/qwen3.6-calibration-prompts-v2.txt \
  --last-tokens 6 --layers 8 --keep 192 --topk 8 \
  --baseline-plan docs/plans/qwen3.6-k192-sparse-prefix-layers0-7-plan.json \
  --out docs/plans/qwen3.6-k192-sparse-prefix-layers0-7-v2-plan.json
```

Measured:

```text
wall time: about 39.2 s
max RSS: about 1.08 GB
estimated routed bytes: 2,717,908,992
```

The old K192 pack retained only 87.46% mean routed mass on the broader v2
calibration routes. The new v2 plan covers those calibration routes by
construction.

Extracted pack:

```text
generated_packs/qwen3.6-k192-sparse-prefix-layers0-7-v2-routed
tensor payload: 2,726,297,600 bytes
max RSS during extraction: about 1.34 GB
```

## Held-Out Route Checks

Held-out refactor prompt:

```text
Refactor a Python module to avoid loading a full tensor into memory while preserving exact top-k results.
```

| Layer | Top-1 kept | Retained mass |
|---:|---:|---:|
| 0 | 100.00% | 97.00% |
| 1 | 100.00% | 95.19% |
| 2 | 100.00% | 95.46% |
| 3 | 83.33% | 89.41% |
| 4 | 100.00% | 96.53% |
| 5 | 100.00% | 95.36% |
| 6 | 100.00% | 91.24% |
| 7 | 100.00% | 99.04% |

Held-out suffix-attention prompt:

```text
Explain why a suffix-only attention probe can produce misleading token logits even when routing mass looks high.
```

| Layer | Top-1 kept | Retained mass |
|---:|---:|---:|
| 0 | 100.00% | 100.00% |
| 1 | 100.00% | 97.56% |
| 2 | 100.00% | 87.90% |
| 3 | 50.00% | 80.61% |
| 4 | 66.67% | 74.89% |
| 5 | 100.00% | 96.17% |
| 6 | 83.33% | 85.69% |
| 7 | 100.00% | 86.63% |

No zero-kept routes were observed in either held-out trace.

## Held-Out Logits

Refactor prompt:

```text
wall time: about 5.8 s
max RSS: about 1.66 GB
layer-7 retained mass: 99.04%
top token: arka
```

Top logits:

```text
arka, over, uoj, ç¥ŀå±±, urb, Solo, ams, âĢ, ĠSolo, adge
```

Suffix-attention prompt:

```text
wall time: about 4.8 s
max RSS: about 1.66 GB
layer-7 retained mass: 86.63%
top token: up
```

Top logits:

```text
up, ro, åĽ¾å½¢, uffles, agraph, cera, Ġgraded, åĢ, upro, Ø±Ø§Ø¦
```

## Conclusion

Broader calibration improved route coverage without increasing pack size. The
8-layer logits are still nonsense, so sampling is still the wrong next step.

Next minimal step: continue the block pattern to layers 8-11, or add a KV cache
for omitted prefix tokens. The current suffix-only attention setup is still a
known source of misleading logits.
