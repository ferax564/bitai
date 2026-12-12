# Path B: Exact Qwen3.6-35B-A3B on M3 Pro 18 GB toward 30 tok/s

Date: 2026-07-20  
Hardware: Apple M3 Pro, 18 GB, 14 GPU cores  
Constraint: **maintain model quality** — exact top-8 routed experts, no dropped experts, same greedy token IDs as the local source-q4 path.

## Goal

Sustainable **~30 tok/s** warm decode for this 35B-total / ~3B-active MoE on **this Mac**, without approximating the model.

## What is implemented now (2026-07-20)

| Piece | Status |
|---|---|
| ExpertLRU cold fill of exact source-q4 rows | Done |
| Parallel **NumPy** safetensor I/O (MLX upload on main thread only) | Done |
| **CompactLayerBank**: post-warmup finalize of resident experts → one stacked bank per layer + int32 lookup[256] | Done |
| Warm MoE: vectorized id→slot map, **no unique restack**, 0 fallback when bank complete | Done |
| Free LRU after finalize (avoid 2× expert Metal residency) | Done |
| Multi warm-sample median metrics (`--warm-samples`, perf default 5) | Done |
| Fidelity: exact tokens + route hash + exact top-8 on known France prompt | Verified |

### Measured (3 fresh processes, `--profile perf`, device-side bank lookup, 8 gen tokens)

| Metric | Value |
|---|---:|
| Median warm decode (process medians) | **~37.3 tok/s** |
| Median of per-process **best** sample | **~37.5 tok/s** |
| Min process median | **~37.0 tok/s** |
| ≥30 tok/s gate | **3/3 pass** |
| Token IDs / exact top-8 / route stable | **pass** |
| Peak Metal | **~6.25 GiB** |
| Peak RSS | **~8.7 GiB** |
| Bank hits / device_map / fallback | **2000 / 2000 / 0** |
| route_sync_s (warm) | **0.0** |

Breakthrough: keep expert-id → bank-slot map on GPU (`lookup_mx[indices]`), eliminating per-layer host `asarray` stalls. Quality held (exact France tokens).

## Why 30 is still hard (and what must change next)

```text
Per decode token (order of magnitude on warm bank path):
  40 layers × (index sync + lookup + 3× gather_qmm + silu)
  Python still owns the MoE glue.
```

To get from ~15–20 → **30** while staying exact:

### Phase B1 — Device-side routing (required)

- Eliminate host materialization of expert ids every layer, **or** batch/amortize it.
- Options: custom Metal kernel that takes router logits → top-8 → gather into a fixed resident bank layout; or MLX ops that never leave the GPU for the id map when bank is finalized.
- Keep exact top-8 semantics.

### Phase B2 — Contiguous on-disk expert layout

- One mmap-friendly file per layer: `[expert][up/gate/down q4+scales+biases]`.
- Cold fill becomes sequential DMA-ish reads, not random `get_slice` across 5 shards.
- Async readahead of next layer’s missing experts while current layer QMM runs (CPU I/O ∥ GPU).

### Phase B3 — Leave Python for the decode loop

- Rust or C++ (or Swift) host that:
  - owns the compact banks,
  - calls Metal `gather_qmm` / custom fused MoE,
  - only uses Python for tokenizer/CLI if needed.
- Expected gain: cut dispatch + GC + interpreter tax that still shows up as variance.

### Phase B4 — Hot-set residency policy

- Persist multi-prompt expert heat across requests (pin top mass slots).
- Prefetch on chat turn boundaries.
- Still exact when selected; never drop top-8.

### Phase B5 — Only after teacher gate (quality)

- Compare exact paging vs teacher-approved compressed full-resident ~12–16 GB.
- **Do not** open compression without golden teacher (project freeze gate).

## What will *not* hit 30 on 18 GB

| Approach | Why not |
|---|---|
| BF16 activations “for speed” | Breaks greedy tokens (measured) |
| Dropping experts / approx top-k | Violates quality constraint |
| Fat all-256 bank with live concat | Measured regression + memory |
| ANE-only full MoE | No production path for dynamic 256-expert MoE at this size |
| Stock MLX-LM full model load | OOM / paging hell on 18 GB for this checkpoint |

## How to run Path B today

```bash
python3 -m pip install -r requirements-mlx.txt   # Metal MLX
hf download unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit

python3 tools/qwen_mlx_sparse_generate.py \
  --device gpu --profile perf \
  --generate 8 --sustain-min-tokens 8 --target-tps 10 \
  --out /tmp/pathb.json
```

Expect: exact France tokens, bank_hits ≫ 0, fallback 0 after warmup, median warm decode mid-teens, best sample high teens / ~20.

## Success criteria for “30 tok/s Path B”

1. Same greedy token IDs as exact source path on the standard prompt set (and later teacher).
2. Exact top-8 invariant always.
3. **Median** warm inter-output decode ≥ **30** tok/s on this M3 Pro 18 GB, 3 fresh processes, documented protocol.
4. Peak process RSS stay operationally safe on 18 GB (single process).

**Status (2026-07-20): criteria 1–4 met for the documented warm same-route protocol**
(~37.3 tok/s process-median). Remaining B2–B4 work targets prefill, cold/unseen
prompts, and native decode — not the ≥30 warm-decode gate already cleared.
