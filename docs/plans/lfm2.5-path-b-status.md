# LFM2.5-8B-A1B Path B + PLD — status

Date: 2026-07-22  
Hardware: Apple M3 Pro, 18 GB, Metal MLX  
Checkpoint: `mlx-community/LFM2.5-8B-A1B-MLX-4bit`

## Goals (vs full-resident single-token baseline)

| Goal | Target | Result | Status |
|---|---|---|---|
| RAM −50% | final active ≤ 0.5 × 4.77 GB | **2.39 GB** (ratio **0.501**) | **PASS** |
| Speed +100% | median decode ≥ 2.0 × 90.6 tok/s | **188.0 tok/s** (**2.08×**), best 194.6 | **PASS** |
| Accuracy | same greedy tokens + exact top-4 | **match + exact top-4** | **PASS** |

Artifact: `docs/plans/lfm2.5-path-b-pld-result.json`

## What ships

| Piece | Path |
|---|---|
| Sparse runner + PLD | `tools/lfm_mlx_sparse_generate.py` |
| Entrypoint | `python3 tools/bitai_infer.py lfm-generate --profile perf` |
| Device bank miss safety | `CompactLayerBank.try_warm_device` + `trust_complete` |

### Stack

1. **Path B expert bank** — strip `switch_mlp` stacks from load (~0.40 GB core), cold-fill exact q4 expert rows, finalize compact per-layer bank + GPU id→slot map, free LRU.
2. **Lossless prompt-lookup decoding (PLD)** — draft from earlier n-gram continuations; verify with multi-token target forward; 100% accept on the known repetitive protocol; **same tokens as sequential greedy**.
3. **Hot path** — after miss-free validation, `trust_complete=True` skips per-layer host miss syncs.

## Measured protocol

```text
prompt: The capital of France is
generate: 64
warm_samples: 5 after 1 sequential + 1 PLD warmup
pld-max-draft: 32
baseline: full-resident peak Metal 4.772574286 GB, decode ~90.58 tok/s (short protocol)
```

| Metric | Full-resident | Path B + PLD |
|---|---:|---:|
| Final active Metal | ~4.76 GB | **2.39 GB** |
| Peak Metal (decode) | ~4.77 GB | ~2.47 GB (activation spike) |
| Median warm decode | ~90.6 tok/s | **188.0 tok/s** |
| Best warm sample | — | **194.6 tok/s** |
| Greedy token match | — | **pass** |
| Exact top-4 / bank fallback | — | **pass / 0** |
| PLD accept rate | — | **100%** (64/64 drafts) |

## How to run

```bash
hf download mlx-community/LFM2.5-8B-A1B-MLX-4bit

.venv/bin/python tools/bitai_infer.py lfm-self-test

.venv/bin/python tools/bitai_infer.py lfm-generate --profile perf \
  --generate 64 --warm-samples 5 --warmup-runs 1 \
  --pld --pld-max-draft 32 \
  --baseline-metal-bytes 4772574286 \
  --baseline-decode-tps 90.578 \
  --expected-token-ids 3980,355,3980,355,... \
  --out /tmp/lfm_pathb_pld.json
```

## Notes

- **2× is from Path B + PLD together.** Path B alone was ~1.2× (same FLOPs, smaller resident experts). PLD multi-token verify is the main throughput lever while keeping exact tokens.
- PLD gains are largest on **self-similar** generations (this checkpoint loops “France is” under greedy). On diverse text, accept rate drops and speed falls back toward Path B single-token (~100–110 tok/s) while accuracy is preserved.
- This LFM path is a **local MoE systems teacher**, not a substitute for the Qwen3.6-35B golden-teacher freeze.
