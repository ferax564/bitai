# Qwen3.6 Runtime Cache Feasibility

Date: 2026-07-01

Current local mechanics path:

- Unsloth MLX 4-bit checkpoint
- `--rmsnorm-mode plain`
- K192 routed pack plus exact source fallback
- approximate skip policy, where historically measured: `--missing-min-weight 0.03 --missing-min-layer 26`

Approximate skip policy is not accepted compression while the official-teacher
gate is closed. Future `tools/qwen_decode_cache_estimate.py
--missing-min-weight` runs require the gate or `--allow-untrusted-compression`.

## Do Not Cache Dequantized Experts Blindly

The recompute generator currently dequantizes missing fallback experts inside each layer call, then releases that layer-local cache. That is slow, but its resident footprint is bounded by the largest single-layer fallback cache.

Measured per generated step:

| Trace | Max summed dequant touched | Max per-layer dequant cache | Max exact q4 fallback payload |
|---|---:|---:|---:|
| raw France, 8 tokens, layer-26 policy | 3.67 GiB | 168.0 MiB | 528.2 MiB |
| chat France, 3 tokens, layer-26 policy | 4.20 GiB | 240.0 MiB | 604.1 MiB |

The summed dequant number is not the current resident peak because layers run sequentially. A persistent dequantized expert cache would turn that transient work into resident memory and can quickly eat the 8 GB budget.

## Cache Target

Cache exact q4 expert slots, not fully dequantized matrices.

From `docs/plans/qwen3.6-rmsnorm-plain-decode-cache-estimate-france-8tok.json`:

- raw France after 8 generated tokens: 241 K192-missing layer/experts
- exact q4 payload: 426,442,752 bytes, about 406.7 MiB
- highest count pressure: layer 28
- highest missing-weight pressure: layer 35

From `docs/plans/qwen3.6-rmsnorm-plain-decode-cache-estimate.json`:

- raw France after 3 generated tokens: 128 K192-missing slots, about 216.0 MiB q4
- chat France after 3 generated tokens: 143 K192-missing slots, about 241.3 MiB q4

## Runtime Direction

Next useful runtime cache should:

- keep K192 pack resident/on disk as today
- keep exact q4 fallback expert slots in an LRU cache
- dequantize only the layer currently executing
- release dequantized matrices after the layer
- later replace dense dequant matvec with direct q4/q2 kernels

The current layer-26 approximate skip policy is fidelity-safe on raw/chat smoke tests, but it does not reduce the measured last-token decode cache on existing route traces.

## Q4 Slot Cache Smoke

Implemented a bounded per-process q4 fallback slot cache behind `--q4-cache-mb`.

Smoke command shape:

```bash
python3 tools/qwen_layer3_logits_probe.py \
  --generate 3 \
  --load-missing-experts \
  --missing-min-weight 0.03 \
  --missing-min-layer 26 \
  --q4-cache-mb 512 \
  --rmsnorm-mode plain
```

Artifact:

- `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-3tok-minlayer26-q4cache512.json`

Result:

- generated tokens still matched exact fallback: ` Paris`, `,`, ` a`
- q4 cache budget: 536,870,912 bytes
- resident q4 cache: 375,128,064 bytes
- cache entries: 212 layer/experts
- hits / misses / evictions: 351 / 212 / 0
- max RSS: 2,253,783,040 bytes
- runtime: 59.09 s

Compared with the uncached 3-token layer-26 run, this is only a small runtime improvement because dequantization and matvec still dominate. It does prove the right cache shape: persist q4 slots, not dequantized matrices.

## 8-Token Q4 Cache Smoke

Artifact:

- `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-8tok-minlayer26-q4cache512.json`

Result:

- generated tokens still matched exact fallback: ` Paris`, `,`, ` a`, ` city`, ` renowned`, ` for`, ` its`, ` iconic`
- q4 cache budget: 536,870,912 bytes
- resident q4 cache: 536,150,016 bytes
- cache entries: 303 layer/experts
- hits / misses / evictions: 1,377 / 558 / 255
- max RSS: 2,462,531,584 bytes
- runtime: 180.76 s

Compared with uncached layer-26 8-token generation, runtime improved from 193.15 s to 180.76 s. The cache helps, but the main remaining cost is still dequantized matvec work.

## 1 GiB Q4 Cache Smoke

Artifact:

- `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-8tok-minlayer26-q4cache1024.json`

Result:

- generated tokens still matched exact fallback
- q4 cache budget: 1,073,741,824 bytes
- resident q4 cache: 553,844,736 bytes
- cache entries: 313 layer/experts
- hits / misses / evictions: 1,622 / 313 / 0
- max RSS: 2,478,424,064 bytes
- runtime: 178.83 s

For this trace, 512 MiB already held almost all useful q4 slots but evicted 255 entries; 1 GiB removes evictions and improves runtime only slightly, from 180.76 s to 178.83 s.

## Direct Torch Q4 Matvec Probe

Added a direct q4 matvec prototype that computes grouped affine dot products without materializing a full dequantized matrix.

Artifact:

- `docs/plans/qwen3.6-q4-matvec-probe-layer30-expert160.json`

Layer/expert:

- layer 30, expert 160
- exact q4 payload: 1,769,472 bytes
- dense dequantized matrices: 12,582,912 bytes

Timing over 5 iterations:

| Path | Seconds | Note |
|---|---:|---|
| dense matvec with already-dequantized matrices | 0.000288 | BLAS path |
| dequantize each time, then dense matvec | 0.009529 | current fallback shape |
| direct Torch q4 matvec | 0.008207 | avoids full dequant matrix |

Accuracy:

- max abs diff: 7.45e-8
- relative L2: 5.05e-7

The direct Torch q4 path is correct and about 1.16x faster than dequantizing every call for this single expert, but it is still far slower than dense BLAS once weights are dequantized. This is a prototype signal, not a production speed path. Real speed still needs a native fused low-bit matvec kernel.

## Direct Q4 Runtime Smoke

The direct q4 path is available behind `--direct-q4-experts`.

Artifacts:

- `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-1tok-minlayer26-directq4.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-1tok-minlayer26-q4cache512.json`

Result:

| Path | Token | Score | Max RSS | Runtime |
|---|---|---:|---:|---:|
| q4 cache + dequant/BLAS fallback | ` Paris` | 17.766727 | 2,170,568,704 bytes | 20.49 s |
| q4 cache + direct q4 fallback | ` Paris` | 17.766727 | 2,040,414,208 bytes | 20.09 s |

The direct q4 runtime path preserved the exact first token and score. It reduced this smoke's max RSS by avoiding dequantized fallback matrices, but speed was effectively tied. Keep it optional until a native fused q4/q2 kernel exists.

## Direct Q4 Fidelity Gate

Artifact:

- `docs/plans/qwen3.6-rmsnorm-plain-k192-directq4-fidelity-france.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-directq4-fidelity-raw3.json`

Command policy:

- `--direct-q4-experts`
- `--missing-min-weight 0.03`
- `--missing-min-layer 26`
- `--rmsnorm-mode plain`

Result:

- pass: yes
- source top: ` Paris`, rank 1
- direct-q4 sparse top: ` Paris`, rank 1
- top-20 overlap: 1.0
- top-256 JS: 7.15e-8
- final hidden rel L2: 4.10e-4
- max RSS: 1,682,898,944 bytes

This puts direct q4 under the same first-token fidelity gate as the other sparse candidates for raw France.

Raw-3 result:

| Prompt | Pass | Top-20 overlap | Top-256 JS | Final hidden rel L2 |
|---|---:|---:|---:|---:|
| `The capital of France is` | yes | 1.0 | 7.15e-8 | 4.10e-4 |
| `The quick brown fox` | yes | 1.0 | 1.46e-8 | 4.25e-4 |
| `2 + 2 = ` | yes | 1.0 | 2.52e-8 | 7.05e-4 |

The raw-3 direct q4 gate matches the dequant/BLAS layer-26 policy within the existing drift envelope.

Current scope note:

- `--direct-q4-experts` now covers both resident packed experts and source fallback experts.
- New packed+fallback direct q4 smoke artifacts:
  - `docs/plans/qwen3.6-route-replay-packed-directq4-hfoffset-smoke.json`
  - `docs/plans/qwen3.6-sparse-packed-directq4-france-4layer-smoke.json`
- Full packed+fallback direct q4 artifact:
  - `docs/plans/qwen3.6-rmsnorm-plain-k192-packed-directq4-fidelity-raw3.json`
- Cached packed+fallback direct q4 artifact:
  - `docs/plans/qwen3.6-rmsnorm-plain-k192-packed-directq4-cache-fidelity-raw3.json`

Both 4-layer packed+fallback smokes pass with top-20 overlap 1.0, route exact match 1.0, and final hidden rel L2 below 2e-6.

The full 40-layer packed+fallback raw-3 gate also passes:

| Prompt | Pass | Top-20 overlap | Top-256 JS | Final hidden rel L2 |
|---|---:|---:|---:|---:|
| `The capital of France is` | yes | 1.0 | 7.13e-8 | 4.10e-4 |
| `The quick brown fox` | yes | 1.0 | 1.46e-8 | 4.25e-4 |
| `2 + 2 = ` | yes | 1.0 | 2.53e-8 | 7.05e-4 |

Runtime was 159.27 s with 1,706,803,200 bytes max RSS.

The cached packed-q4 rerun also passes. It caches resident packed q4 tensors only within each layer, then releases them:

| Prompt | Packed q4 cache entries | Packed q4 cache hits | Max layer q4 cache bytes |
|---|---:|---:|---:|
| `The capital of France is` | 943 | 383 | 60,162,048 |
| `The quick brown fox` | 891 | 296 | 49,545,216 |
| `2 + 2 = ` | 987 | 712 | 58,392,576 |

Runtime was 161.26 s with 1,793,490,944 bytes max RSS. The total packed-q4 cache byte fields in the JSON are summed across layers; the resident bound is the max-layer number above.

## Batched Torch Q4 Probe

Artifacts:

- `docs/plans/qwen3.6-q4-matvec-probe-layer30-expert160-batch1.json`
- `docs/plans/qwen3.6-q4-matvec-probe-layer30-expert160-batch4.json`

Result:

| Batch | Dense seconds | Dequant-each seconds | Direct q4 seconds | Rel L2 |
|---:|---:|---:|---:|---:|
| 1 | 0.000284 | 0.008755 | 0.008531 | 5.05e-7 |
| 4 | 0.002256 | 0.012481 | 0.014823 | 1.43e-6 |

Batched q4 is correct, but the pure Torch implementation is not worth wiring into grouped expert execution. Batch 4 is slower than dequantizing and using dense matmul. Keep grouped execution blocked on a native fused low-bit kernel.

## Route Replay Direct Q4 Smoke

Artifact:

- `docs/plans/qwen3.6-route-replay-directq4-hfoffset-smoke.json`

Result:

- pass: yes
- layers: 4
- top-20 overlap: 1.0
- top-256 JS: 2.43e-12
- final hidden rel L2: 1.59e-6
- route exact match: 1.0
- fallback uses: 85
- unique fallback layer/experts: 60
- fallback q4 bytes: 106,168,320
- max RSS: 1,703,428,096 bytes

This exercises route replay with `--direct-q4-experts`. The useful value is memory shape, not speed: replay fallback no longer has to materialize dense expert matrices for missing routed experts.

## Decode Route Profile

Artifact:

- `docs/plans/qwen3.6-decode-route-profile-france8-chat3.json`

This reads existing generation route traces without running the model.

| Trace | Generated tokens | Mean unique experts/layer | Mean effective mass experts/layer | Mean route entropy |
|---|---:|---:|---:|---:|
| raw France | 8 | 31.60 | 16.40 | 1.9906 |
| no-thinking chat | 3 | 18.45 | 13.04 | 1.9784 |

Observed route-mass coverage:

| Trace | Mean K for 90% mass | Mean K for 95% mass | Mean K for 99% mass |
|---|---:|---:|---:|
| raw France | 22.20 | 26.50 | 30.57 |
| no-thinking chat | 14.72 | 16.62 | 18.43 |

The profile now includes `keep_top_mass_90/95/99` expert ID lists per layer, plus `top_missing_by_mass` for K192 cache misses.

Examples:

| Trace | Layer | Top missing experts by mass |
|---|---:|---|
| raw France | 35 | 152, 255, 184 |
| raw France | 28 | 30, 132, 121 |
| no-thinking chat | 21 | 139, 62, 154 |
| no-thinking chat | 18 | 235, 1, 182 |

It also includes `top_missing_slots_by_mass` per trace and `global_top_missing_slots_by_mass` across traces. The top global K192-missing slots are:

| Rank | Layer | Expert | Mass | Traces |
|---:|---:|---:|---:|---:|
| 1 | 14 | 104 | 2.797 | 2 |
| 2 | 30 | 235 | 2.280 | 2 |
| 3 | 35 | 152 | 2.020 | 2 |
| 4 | 28 | 30 | 1.924 | 1 |
| 5 | 15 | 237 | 1.837 | 2 |
| 6 | 15 | 27 | 1.728 | 2 |
| 7 | 20 | 183 | 1.655 | 2 |
| 8 | 18 | 235 | 1.628 | 2 |

The top-16 global missing slots cost about 28.3 MB of q4 payload, using the measured 1,769,472 bytes per slot. That is cheap enough for prefetching inside the existing exact q4 cache budget.

The RSS-guarded tool JSON trace now has a single-trace source-fallback budget
ladder in `docs/plans/qwen3.6-tool-json-decode-route-hotspots-rssguard.json`.
For its 329 K192-missing generated-token slots, 256 MiB covers 151 slots, about
83.3% of missing route mass, 77.2% of missing route uses, and 96.1% of missing
top-1 route uses. A 512 MiB source tier covers 303 slots and about 98.6% of
missing mass. This is exact-cache sizing only, not pruning evidence.

The cross-trace K192 coverage artifact now has the same source-tier ladder for
shared misses and full union misses. Its `global_top_missing_slots_by_mass`
prefetch list contains all 472 union misses, ordered as the 110 shared misses
first and then remaining union misses. For slots shared by the tool JSON and
chat traces, 128 MiB covers 75 of 110 K192-missing slots and about 90.8% of
shared missing route mass; 256 MiB covers all shared misses. For the full union,
512 MiB covers 303 of 472 missing slots and about 92.0% of missing mass; 640
MiB covers 379 slots and about 96.4% of missing mass.

The runtime probes accept the same ladder directly with
`--q4-prefetch-budget-mb`; `--q4-prefetch-topn` remains an optional cap when a
fixed row count is needed. Against this profile, the budget selector picks 75
rows at 128 MiB, 151 rows at 256 MiB, 303 rows at 512 MiB, and 379 rows at 640
MiB.

Budget-prefetch smoke:

- artifact: `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-1tok-q4cache512-prefetch-budget128-rssguard.json`
- 12-token artifact: `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-q4cache512-prefetch-budget128-rssguard.json`
- q4 cache budget: 512 MiB
- profile budget: 128 MiB
- requested profile slots: 75
- inserted after prefill/cache pressure: 28
- final q4 cache entries / resident bytes: 303 / 536,150,016
- generated first token: `{`
- 12 generated tokens: `{\n  "location": "Paris",\n  "`
- 12-token cache hits / misses / evictions: 1,474 / 726 / 423
- peak RSS: 1,961,508,864 bytes, about 1.83 GiB
- 12-token peak RSS: 1,981,497,344 bytes, about 1.85 GiB
- max RSS guard: 8 GiB, passed

This verifies the budget-based prefetch wiring and preserves the known 12-token
tool trajectory. It is not an accepted policy: plain tight-LRU prefetch can
still hurt locality on longer traces.

Budget-prefetch comparison:

- artifact: `docs/plans/qwen3.6-sparse-cached-tool-json-12tok-budget-prefetch-compare.json`
- tool: `tools/qwen_cached_generate_compare.py --enforce-token-match`
- plain 512 MiB: 1,390 hits / 735 misses / 432 evictions
- budget128 prefetch with 512 MiB: 1,474 hits / 726 misses / 423 evictions
- delta versus plain 512 MiB: +84 hits / -9 misses / -9 evictions
- old eager shared110 with 512 MiB: 3 hits / 15,787 misses / 15,484 evictions

The budget selector avoids the old eager-prefetch failure mode. The gain over
plain 512 MiB is small on this trace, so this is still a wiring and locality
signal rather than a default cache policy.

Top K192-missing mass layers:

| Trace | Layers |
|---|---|
| raw France | 35, 18, 28, 14, 6 |
| no-thinking chat | 21, 10, 18, 27, 15 |

This supports prompt-local exact caching over static K pruning. Decode routes are much narrower than calibration-set route usage, but pressure moves by prompt, so fixed global compression remains fragile.

## Profile-Guided Q4 Prefetch Smoke

Artifact:

- `docs/plans/qwen3.6-rmsnorm-plain-packed-directq4-prefetch16-france.json`

Command policy:

- `--direct-q4-experts`
- `--q4-cache-mb 64`
- `--q4-prefetch-profile docs/plans/qwen3.6-decode-route-profile-france8-chat3.json`
- `--q4-prefetch-topn 16`
- `--missing-min-weight 0.03`
- `--missing-min-layer 26`
- `--rmsnorm-mode plain`

Result:

- pass: yes
- prefetched slots: 16 / 16
- prefetched resident q4 bytes: 28,311,552
- top-20 overlap: 1.0
- top-256 JS: 7.13e-8
- final hidden rel L2: 4.10e-4
- final q4 cache: 37 entries, 65,470,464 resident bytes
- source-q4 cache hits / misses / evictions: 3 / 182 / 145

This proves profile-driven q4 warmup is wired into the exact sparse path. It is not yet a speed result: the 64 MB source-q4 cache churned heavily after prefetch, so practical reuse still needs either a larger budget, prompt-local route-plan prefetch, or a better layer-aware eviction policy.

## Prompt Route-Plan Q4 Prefetch Smoke

Artifacts:

- `docs/plans/qwen3.6-chat-exact-route-replay-plan-plain.json`
- `docs/plans/qwen3.6-route-plan-prefetch640-route-replay-plain-full-fidelity.json`
- `docs/plans/qwen3.6-route-plan-prefetch704-route-replay-hfoffset-4layer-smoke.json`
- `docs/plans/qwen3.6-route-plan-prefetch704-route-replay-4layer-smoke.json`

Command policy for the local plain full mechanics gate:

- `--candidate route-replay`
- `--route-replay docs/plans/qwen3.6-chat-exact-route-replay-plan-plain.json`
- `--q4-cache-mb 640`
- `--q4-prefetch-route-plan docs/plans/qwen3.6-chat-exact-route-replay-plan-plain.json`
- `--direct-q4-experts`
- `--load-missing-experts`
- `--rmsnorm-mode plain`

Plain full-gate result:

- prompt-local route-plan slots: 2,320
- max prompt-local slots in one layer: 96
- K192-missing route-plan slots: 336
- inserted q4 slots: 336
- resident q4 bytes: 594,542,592
- q4 cache evictions: 0
- q4 cache hits / misses / evictions: 336 / 336 / 0
- fidelity pass: yes
- source and replay top token: `The`
- top-20 overlap: 1.0
- top-256 JS: 1.08e-15
- final hidden rel L2: 1.25e-6
- max RSS from `/usr/bin/time -l`: 2,298,953,728 bytes

This is now the prompt-local exact route-replay prefetch result for the current
`plain` local mechanics path. It keeps exact top-8 routed experts: K192 resident
experts come from the pack, and K192 misses are served from the prefetched q4
source cache.

Global active-expert q4 cache check:

- artifact: `docs/plans/qwen3.6-route-plan-global-q4-cache-full-fidelity.json`
- mode: `--direct-q4-experts --q4-cache-packed-experts --q4-cache-mb 4096`
- active prompt-local exact q4 slots: 2,320
- packed resident slots cached globally: 1,984
- source fallback slots cached globally: 336
- final q4 cache entries: 2,320
- final resident q4 bytes: 4,105,175,040
- q4 cache hits / misses / evictions: 3,656 / 2,320 / 0
- top-20 overlap: 1.0
- top-256 JS: 1.08e-15
- final hidden rel L2: 1.25e-6
- exact route match rate: 1.0
- peak RSS: 5,412,044,800 bytes, about 5.04 GiB

This is the current strongest 8 GB memory-shape result: the exact active expert set for the no-thinking chat prompt fits in one global q4 cache with no dropped top-8 experts and no cache eviction. It is still a full-prefix recompute probe, not a recurrent decode runtime.

## Mixer Cache Parity

Artifact:

- `docs/plans/qwen3.6-mixer-cache-parity-all-layers.json`

`tools/qwen_mixer_cache_parity.py` compares each local mixer run on a full token block against token-by-token cached execution:

- Gated DeltaNet layers cache the causal conv input tail and recurrent delta state
- full-attention layers cache K/V state
- checked layers: all 40
- Gated DeltaNet layers: 30
- full-attention layers: 10
- tolerance: 1e-5
- worst relative L2: about 2.26e-6
- worst max absolute delta: about 7.87e-6

This validates the local mixer state math needed for decode. It does not yet prove full sparse decode parity because MoE routing, expert cache lookup, final norm, and lm_head still need to be wired through the token-by-token path.

## Source Decode Cache Parity

Artifacts:

- `docs/plans/qwen3.6-source-decode-cache-parity-4layer.json`
- `docs/plans/qwen3.6-source-decode-cache-parity-40layer.json`
- `docs/plans/qwen3.6-source-decode-cache-parity-40layer-rssguard.json`

`tools/qwen_decode_cache_parity.py` compares the existing full-prefix local source execution against token-by-token cached execution through:

- Gated DeltaNet conv/recurrent state
- full-attention K/V state
- online MoE routing
- exact source top-8 routed experts plus shared expert

40-layer result on the raw France prompt, 8-token window, `plain` RMSNorm:

- final hidden relative L2: about 4.41e-6
- final hidden max absolute delta: about 5.53e-5
- route exact match rate: 1.0
- route checks: 200
- peak RSS: 1,184,186,368 bytes, about 1.10 GiB

RSS-guarded rerun:

- final hidden relative L2: 4.408521817822475e-6
- final hidden max absolute delta: 5.53131103515625e-5
- route exact match rate: 1.0
- route min overlap: 1.0
- peak RSS: 1,184,858,112 bytes, about 1.10 GiB
- max RSS guard: 8 GiB, passed

This proves the local source token-by-token path is mechanically equivalent to the local full-prefix source path. It still does not prove sparse decode runtime: the next step is swapping exact source MoE calls for packed/fallback q4 expert calls under the same cached mixer states.

## Sparse Decode Cache Parity

Artifacts:

- `docs/plans/qwen3.6-sparse-decode-cache-parity-4layer.json`
- `docs/plans/qwen3.6-sparse-decode-cache-parity-40layer.json`
- `docs/plans/qwen3.6-sparse-decode-cache-parity-40layer-q4cache0-rssguard.json`

`tools/qwen_sparse_decode_cache_parity.py` compares full-prefix sparse execution against token-by-token cached sparse execution through:

- cached Gated DeltaNet / full-attention mixer state
- online sparse MoE routing
- K192 resident packed q4 experts
- exact source q4 fallback for missing top-8 experts
- shared experts

40-layer result on the raw France prompt, 8-token window, `plain` RMSNorm:

- mode: `--load-missing-experts --direct-q4-experts --q4-cache-packed-experts --q4-cache-mb 1024`
- final hidden relative L2: about 4.25e-6
- final hidden max absolute delta: about 5.05e-5
- route exact match rate: 1.0
- route checks: 200
- q4 cache entries: 606
- resident q4 bytes: 1,072,300,032
- q4 cache hits / misses / evictions: 969 / 2,128 / 1,522
- peak RSS: 2,232,041,472 bytes, about 2.08 GiB

This proves token-by-token sparse mechanics match full-prefix sparse mechanics under the 8 GB target. The 1 GiB cache evicts heavily, so it is not the no-eviction cache shape; use the 4 GiB active-prompt cache gate for that.
Runs without `--load-missing-experts` are compression-like because they drop selected routed experts; they now fail closed behind the official-teacher compression gate unless explicitly marked as untrusted diagnostics.

RSS-guarded no-cache result:

- mode: `--load-missing-experts --direct-q4-experts --q4-cache-mb 0 --max-rss-gb 8`
- final hidden relative L2: about 4.25e-6
- final hidden max absolute delta: about 5.05e-5
- route exact match rate: 1.0
- route min overlap: 1.0
- q4 cache: disabled
- peak RSS: 1,198,424,064 bytes, about 1.12 GiB

This proves the exact sparse cached-vs-full parity path does not require a
resident expert cache for this short prompt. It is local mechanics evidence
only until the trusted-teacher gate opens.

## Cached Sparse Greedy Generation

Artifacts:

- `docs/plans/qwen3.6-sparse-cached-greedy-france-3tok.json`
- `docs/plans/qwen3.6-sparse-recompute-greedy-france-3tok-for-cached-compare.json`
- `docs/plans/qwen3.6-sparse-cached-vs-recompute-greedy-france-3tok.json`
- `docs/plans/qwen3.6-sparse-cached-greedy-france-3tok-q4cache4096.json`
- `docs/plans/qwen3.6-sparse-cached-greedy-france-3tok-cache-budget-compare.json`

`tools/qwen_sparse_cached_generate.py` uses the cached sparse decode path for generation, then runs the streamed `lm_head` projection for the current hidden state.

3-token raw France result:

- generated text: `The capital of France is Paris, a`
- generated tokens: ` Paris`, `,`, ` a`
- recompute greedy token match: exact
- max absolute top-token score delta versus recompute: about 3.81e-6
- q4 cache budget: 1 GiB
- final q4 cache entries: 606
- resident q4 bytes: 1,072,300,032
- q4 cache hits / misses / evictions: 975 / 1,585 / 979
- peak RSS: 2,486,353,920 bytes, about 2.32 GiB

This is the first local sparse q4 generation path that does not recompute the full prefix for each generated token. The remaining runtime problem is cache efficiency: the 1 GiB cache stays within memory but still evicts often.

The same cached generation with a 4 GiB q4 cache:

- generated tokens: ` Paris`, `,`, ` a`
- token and score match against the 1 GiB cached run: exact
- final q4 cache entries: 1,478
- resident q4 bytes: 2,615,279,616
- q4 cache hits / misses / evictions: 1,082 / 1,478 / 0
- peak RSS: 3,001,286,656 bytes, about 2.80 GiB
- resident q4 bytes added versus 1 GiB run: 1,542,979,584
- evictions removed versus 1 GiB run: 979

For this prompt/window, a larger q4 cache turns cached sparse generation into a no-eviction exact q4 run while staying far below 8 GiB. This is not a general context-length bound.

4 GiB cached no-thinking chat result:

- generated text suffix: `The capital of`
- generated tokens: `The`, ` capital`, ` of`
- recompute greedy token match: exact
- max absolute top-token score delta versus recompute: about 1.34e-5
- final q4 cache entries: 2,427
- resident q4 bytes: 4,294,508,544
- q4 cache hits / misses / evictions: 4,552 / 2,488 / 61
- peak RSS: 3,901,210,624 bytes, about 3.63 GiB
- comparison artifact: `docs/plans/qwen3.6-sparse-cached-vs-recompute-greedy-chat-3tok-q4cache4096.json`

This confirms cached sparse decode preserves the existing sparse recompute trajectory on the no-thinking chat prompt while staying under the 8 GiB target. Unlike the raw-France 4 GiB run, this chat run still evicts q4 expert slots, so the no-eviction chat cache floor is above 4 GiB for this exact window.

5 GiB cached no-thinking chat result:

- generated text suffix: `The capital of France is`
- generated tokens: `The`, ` capital`, ` of`, ` France`, ` is`
- recompute greedy token match: exact
- max absolute top-token score delta versus recompute: about 1.53e-5
- final q4 cache entries: 2,590
- resident q4 bytes: 4,582,932,480
- q4 cache hits / misses / evictions: 5,090 / 2,590 / 0
- peak RSS: 4,127,555,584 bytes, about 3.84 GiB
- comparison artifact: `docs/plans/qwen3.6-sparse-cached-vs-recompute-greedy-chat-5tok-q4cache5120.json`

For this exact prompt/window, 5 GiB is enough for a no-eviction cached sparse chat run while staying well under the 8 GiB RAM cap. This does not prove a longer-context bound; it only establishes the current five-token chat cache floor.

6 GiB cached no-thinking chat answer-token result:

- generated text suffix: `The capital of France is **Paris`
- generated tokens: `The`, ` capital`, ` of`, ` France`, ` is`, ` **`, `Paris`
- recompute greedy token match: exact
- answer token reached: `Paris`
- max absolute top-token score delta versus recompute: about 1.53e-5
- final q4 cache entries: 2,706
- resident q4 bytes: 4,788,191,232
- q4 cache hits / misses / evictions: 5,614 / 2,706 / 0
- peak RSS: 4,345,757,696 bytes, about 4.05 GiB
- comparison artifact: `docs/plans/qwen3.6-sparse-cached-vs-recompute-greedy-chat-7tok-q4cache6144.json`
- derived route/cache artifact: `docs/plans/qwen3.6-cached-chat-answer-token-route-cache-summary.json`
- decode slot-reuse artifact: `docs/plans/qwen3.6-cached-chat-decode-slot-reuse-summary.json`

For this prompt, cached sparse decode can now reach the answer token under the 8 GiB cap without full-prefix recompute and without q4 cache eviction. The leading markdown ` **` is inherited from the local greedy trajectory, not introduced by caching.

Derived from the cached artifact:

- prompt prefill had 2,320 q4 expert slots
- decode through `Paris` added 386 q4 slots
- decode added 683,016,192 resident q4 bytes beyond prefill
- layer-39 route on the `Paris` step: experts 146/110/63/46/12/182/243/114
- layer-39 weights on that step: about 0.258/0.143/0.117/0.104/0.104/0.104/0.097/0.073
- observed generated-token routes account for 337 of the 386 post-prefill q4 slots
- the remaining 49 slots come from processing the final emitted `Paris` token; that route identity needs one more decode step to record
- 269 observed decode-only slots were single-use
- 153 single-use slots had summed route weight below 0.10
- 51 of the low-weight single-use slots were in layers 24-39

These single-use slots are immediate cache-eviction candidates after their last use. They are not safe pre-use pruning or low-rank fallback candidates until a fidelity rerun validates that approximation.

8-token cached route-attribution extension:

- cached artifact: `docs/plans/qwen3.6-sparse-cached-greedy-chat-8tok-q4cache6144.json`
- slot-reuse artifact: `docs/plans/qwen3.6-cached-chat-decode-slot-reuse-summary-8tok.json`
- generated text suffix: `The capital of France is **Paris**.`
- final q4 cache entries: 2,789
- final resident q4 bytes: 4,935,057,408
- q4 cache hits / misses / evictions: 5,851 / 2,789 / 0
- peak RSS: 3,450,748,928 bytes, about 3.21 GiB
- recording the route after processing `Paris` accounts for the previous 49 unknown slots
- observed route slots now cover all 386 post-prefill q4 slots needed through the `Paris` transition
- new unobserved slots: 83, from processing emitted token `**.`
- observed decode-only reuse through step 8: 305 single-use slots, 170 low-weight single-use slots below 0.10 summed route weight, and 55 late-layer low-weight single-use slots in layers 24-39

Tight 8-token q4 cache floor:

- tight artifact: `docs/plans/qwen3.6-sparse-cached-greedy-chat-8tok-q4cache4707.json`
- floor comparison: `docs/plans/qwen3.6-sparse-cached-chat-8tok-cache-floor-compare.json`
- q4 cache budget: 4707 MiB
- generated text matches the 6144 MiB run exactly
- generated token IDs and scores match the 6144 MiB run exactly
- final q4 cache entries: 2,789
- final resident q4 bytes: 4,935,057,408
- q4 cache hits / misses / evictions: 5,851 / 2,789 / 0
- saved q4 cache budget versus the 6144 MiB run: 1437 MiB
- peak RSS: 4,479,647,744 bytes, about 4.17 GiB

For this prompt/window, 4707 MiB is the integer-MiB no-eviction q4 cache floor. This is a measured floor for the current trace, not a general prompt-independent budget.

2 GiB exact-cache tradeoff:

- small-cache artifact: `docs/plans/qwen3.6-sparse-cached-greedy-chat-8tok-q4cache2048.json`
- tradeoff artifact: `docs/plans/qwen3.6-sparse-cached-chat-8tok-2gib-cache-tradeoff.json`
- q4 cache budget: 2048 MiB
- generated text matches the 4707 MiB no-eviction run exactly
- generated token IDs and scores match exactly
- final q4 cache entries: 1,213
- final resident q4 bytes: 2,146,369,536
- q4 cache hits / misses / evictions: 5,012 / 3,628 / 2,415
- peak RSS: 3,581,280,256 bytes, about 3.34 GiB
- RSS saved versus 4707 MiB run: 898,367,488 bytes

Exact sparse decode can run below the no-eviction floor because evicted q4 experts are reloaded exactly when needed. The cost is I/O and reload churn, not fidelity loss.

1 GiB exact-cache tradeoff:

- small-cache artifact: `docs/plans/qwen3.6-sparse-cached-greedy-chat-8tok-q4cache1024.json`
- tradeoff artifact: `docs/plans/qwen3.6-sparse-cached-chat-8tok-1gib-cache-tradeoff.json`
- q4 cache budget: 1024 MiB
- generated text matches the 4707 MiB no-eviction run exactly
- generated token IDs and scores match exactly
- final q4 cache entries: 606
- final resident q4 bytes: 1,072,300,032
- q4 cache hits / misses / evictions: 3,920 / 4,720 / 4,114
- peak RSS: 2,496,299,008 bytes, about 2.32 GiB
- RSS saved versus 4707 MiB run: 1,983,348,736 bytes

For this short prompt/window, a 1 GiB exact q4 cache is enough for correctness. It is not enough for efficient reuse; it reloads heavily.

512 MiB exact-cache tradeoff:

- small-cache artifact: `docs/plans/qwen3.6-sparse-cached-greedy-chat-8tok-q4cache512.json`
- tradeoff artifact: `docs/plans/qwen3.6-sparse-cached-chat-8tok-512mib-cache-tradeoff.json`
- q4 cache budget: 512 MiB
- generated text matches the 4707 MiB no-eviction run exactly
- generated token IDs and scores match exactly
- final q4 cache entries: 303
- final resident q4 bytes: 536,150,016
- q4 cache hits / misses / evictions: 0 / 8,640 / 8,337
- peak RSS: 2,000,420,864 bytes, about 1.86 GiB
- RSS saved versus 4707 MiB run: 2,479,226,880 bytes

This is effectively exact streaming with a small q4 staging cache: correctness holds, but reuse disappears for this trace.

256 MiB exact-staging tradeoff:

- small-cache artifact: `docs/plans/qwen3.6-sparse-cached-greedy-chat-8tok-q4cache256.json`
- tradeoff artifact: `docs/plans/qwen3.6-sparse-cached-chat-8tok-256mib-cache-tradeoff.json`
- q4 cache budget: 256 MiB
- generated text matches the 4707 MiB no-eviction run exactly
- generated token IDs and scores match exactly
- final q4 cache entries: 151
- final resident q4 bytes: 267,190,272
- q4 cache hits / misses / evictions: 0 / 8,640 / 8,489
- peak RSS: 1,686,749,184 bytes, about 1.57 GiB
- RSS saved versus 4707 MiB run: 2,792,898,560 bytes

This is still exact streaming, just with a smaller staging area. For this trace, lowering the cache from 512 MiB to 256 MiB saves about 313 MiB RSS and does not change output, but it also has no reuse.

128 MiB exact-staging tradeoff:

- small-cache artifact: `docs/plans/qwen3.6-sparse-cached-greedy-chat-8tok-q4cache128.json`
- tradeoff artifact: `docs/plans/qwen3.6-sparse-cached-chat-8tok-128mib-cache-tradeoff.json`
- q4 cache budget: 128 MiB
- generated text matches the 4707 MiB no-eviction run exactly
- generated token IDs and scores match exactly
- final q4 cache entries: 75
- final resident q4 bytes: 132,710,400
- q4 cache hits / misses / evictions: 0 / 8,640 / 8,565
- peak RSS: 1,546,928,128 bytes, about 1.44 GiB
- RSS saved versus 4707 MiB run: 2,932,719,616 bytes

The 128 MiB run remains exact but has no reuse. This is useful as a minimum-memory staging data point, not as an efficient cache target.

16 MiB exact-staging tradeoff:

- small-cache artifact: `docs/plans/qwen3.6-sparse-cached-greedy-chat-8tok-q4cache16.json`
- tradeoff artifact: `docs/plans/qwen3.6-sparse-cached-chat-8tok-16mib-cache-tradeoff.json`
- q4 cache budget: 16 MiB
- generated text matches the 4707 MiB no-eviction run exactly
- generated token IDs and scores match exactly
- final q4 cache entries: 9
- final resident q4 bytes: 15,925,248
- q4 cache hits / misses / evictions: 0 / 8,640 / 8,631
- peak RSS: 1,464,844,288 bytes, about 1.36 GiB
- RSS saved versus 4707 MiB run: 3,014,803,456 bytes

For this trace, 16 MiB is enough to stage the exact q4 expert payloads needed by a top-8 routed layer call. It is not a useful cache; it is a lower-memory exact streaming mode.

No resident q4 cache:

- streaming artifact: `docs/plans/qwen3.6-sparse-cached-greedy-chat-8tok-q4cache0.json`
- tradeoff artifact: `docs/plans/qwen3.6-sparse-cached-chat-8tok-no-q4-cache-tradeoff.json`
- q4 cache budget: 0 MiB
- `q4_cache.enabled`: false
- generated text matches the 4707 MiB no-eviction run exactly
- generated token IDs and scores match exactly
- peak RSS: 1,561,264,128 bytes, about 1.45 GiB
- RSS saved versus 4707 MiB run: 2,918,383,616 bytes

This is the exact streaming floor for the current Python runtime: no persistent expert cache, no expert reuse, and no fidelity loss on this trace. The 16 MiB run had slightly lower observed RSS, likely allocator noise; both are in the same memory regime.

RSS-guarded tool prompt smoke:

- artifact: `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-1tok-q4cache0-rssguard.json`
- 12-token artifact: `docs/plans/qwen3.6-sparse-cached-tool-json-no-thinking-12tok-q4cache0-rssguard.json`
- prompt artifact: `docs/plans/qwen3.6-tool-json-no-thinking-prompt.json`
- q4 cache: disabled
- exact missing experts: loaded from source
- direct q4 experts: enabled
- generated first token: `{`
- 12 generated tokens: `{\n  "location": "Paris",\n  "`
- 12-token peak RSS: 1,427,783,680 bytes, about 1.33 GiB
- first-token peak RSS: 1,406,337,024 bytes, about 1.31 GiB
- max RSS guard: 8 GiB, passed
- compression gate: `WAITING_FOR_GOLDEN_TEACHER`

This confirms the current guarded exact sparse cached path still runs locally
under the 8 GB cap on a structured tool-style prompt. The guarded 12-token run
matches the older no-cache token sequence exactly. It remains local mechanics
evidence, not a trusted-teacher or compression result.

Raw-prompt no-cache sweep:

- sweep artifact: `docs/plans/qwen3.6-no-q4-cache-raw3-sweep.json`
- raw France artifact: `docs/plans/qwen3.6-sparse-cached-greedy-raw-france-3tok-q4cache0.json`
- raw fox artifact: `docs/plans/qwen3.6-sparse-cached-greedy-raw-fox-3tok-q4cache0.json`
- raw arithmetic artifact: `docs/plans/qwen3.6-sparse-cached-greedy-raw-arithmetic-3tok-q4cache0.json`
- q4 cache: disabled
- max RSS across the three runs: 1,797,652,480 bytes, about 1.67 GiB
- raw France: `The capital of France is Paris, a`
- raw fox: `The quick brown fox jumps over the`
- raw arithmetic: `2 + 2 = 5 is a`
- raw France no-cache tokens/scores match the existing 4 GiB cached run exactly

This broadens the exact-streaming memory result beyond one chat prompt. It also keeps the quality distinction visible: arithmetic is wrong under greedy local generation, so cache success is not model-quality success.

Arithmetic failure diagnostic:

- diagnostic artifact: `docs/plans/qwen3.6-no-q4-cache-arithmetic-4-vs-5-diagnostic.json`
- summary artifact: `docs/plans/qwen3.6-no-q4-cache-arithmetic-failure-summary.json`
- prompt: `2 + 2 = `
- generated text: `2 + 2 = 5 is a`
- q4 cache: disabled
- generation peak RSS: 1,434,451,968 bytes, about 1.34 GiB
- `5`: rank 1, score about 17.34
- `4`: rank 2, score about 17.08
- wrong-digit margin: about 0.264 logit

This is a local trajectory quality failure under exact streaming, not a sparse-cache fidelity failure. It remains a target for teacher comparison and arithmetic-specific circuit work.

Closed-loop generation smoke:

- artifact: `docs/plans/qwen3.6-greedy-chat-3tok-plain-routeprefetch640.json`
- tighter-cache artifact: `docs/plans/qwen3.6-greedy-chat-3tok-plain-routeprefetch608.json`
- budget comparison: `docs/plans/qwen3.6-routeprefetch-cache-budget-608-vs-640.json`
- cache-delta artifact: `docs/plans/qwen3.6-routeprefetch640-generation-cache-delta.json`
- new-decode-expert artifact: `docs/plans/qwen3.6-routeprefetch608-decode-new-experts.json`
- last-token estimate artifact: `docs/plans/qwen3.6-decode-cache-estimate-chat-3tok-plain-routeprefetch640.json`
- repeatable cache-plan artifact: `docs/plans/qwen3.6-route-replay-cache-plan-plain-with-decode3.json`
- command used the same plain route plan as the prompt source and q4 prefetch source
- generated tokens: `The`, ` capital`, ` of`
- final q4 cache entries: 360
- final resident q4 bytes: 637,009,920
- q4 cache hits / misses / evictions: 1,018 / 360 / 0
- selected missing experts after fallback: 0
- max RSS from `/usr/bin/time -l`: 2,488,188,928 bytes
- full-prefix cache growth beyond prompt prefetch: 24 slots / 42,467,328 q4 bytes
- per-token new full-prefix fallback slots: 0, 10, 14
- cumulative last-token K192-missing slots across generated tokens: 143
- last-token count-pressure layers: 10, 18, 22, 8, 33
- last-token mass-pressure layers: 21, 10, 18, 27, 15
- prompt-prefetch coverage for last-token missing slots:
  - `The`: 49 / 49 already covered by prompt prefetch
  - ` capital`: 50 / 60 covered, 10 new outside prompt prefetch
  - ` of`: 76 / 92 covered, 14 newly introduced slots and 16 total outside prompt prefetch
- top layers for newly introduced decode slots: 22, 0, 18, 37, 10

The generation probe still recomputes the full prefix each token. The useful result is cache shape: a 640 MiB q4 cache holds the exact prompt-local route plan plus the first few decode misses without eviction.

The same generation smoke also passes with `--q4-cache-mb 608`:

- generated tokens: `The`, ` capital`, ` of`
- final q4 cache entries: 360
- final resident q4 bytes: 637,009,920
- q4 cache hits / misses / evictions: 1,018 / 360 / 0
- resident slack at 608 MiB: 524,288 bytes
- saved cache budget versus 640 MiB: 33,554,432 bytes

For this exact prompt and three-token window, 608 MiB is the tightest observed passing q4 cache budget. It is not a general bound for longer decode.

`tools/qwen_route_replay_cache_plan.py --trace` now reproduces that budget from artifacts without running the model:

- prompt-only closure: 336 missing slots / 594,542,592 q4 bytes
- prompt plus first three generated tokens: 360 missing slots / 637,009,920 q4 bytes
- computed minimum q4 cache budget: 608 MiB

Extended 5-token smoke:

- artifact: `docs/plans/qwen3.6-greedy-chat-5tok-plain-routeprefetch704.json`
- cache-plan artifact: `docs/plans/qwen3.6-route-replay-cache-plan-plain-with-decode5.json`
- generated tokens: `The`, ` capital`, ` of`, ` France`, ` is`
- q4 cache budget: 704 MiB
- final q4 cache entries: 385
- final resident q4 bytes: 681,246,720
- q4 cache hits / misses / evictions: 1,751 / 385 / 0
- max RSS from `/usr/bin/time -l`: 2,477,326,336 bytes
- full-prefix fallback slots by token: 336, 346, 360, 373, 385
- prompt plus 5-token minimum q4 cache budget from planner: 650 MiB

For this prompt, cache growth remains modest through five generated tokens: only 49 q4 fallback slots beyond the prompt route plan.

Answer-token continuation:

- artifacts:
  - `docs/plans/qwen3.6-greedy-chat-after-france-is-1tok-routeprefetch704.json`
  - `docs/plans/qwen3.6-greedy-chat-after-france-is-bold-1tok-routeprefetch768.json`
  - `docs/plans/qwen3.6-exact-sparse-chat-paris-answer-summary.json`
  - `docs/plans/qwen3.6-answer-paris-circuit.md`
- continuing from `The capital of France is` generated ` **`
- continuing from that state generated `Paris`
- combined exact sparse text: `The capital of France is **Paris`
- final q4 fallback slots: 419
- final resident q4 bytes: 741,408,768
- minimum no-eviction q4 cache budget: 708 MiB
- max RSS across these continuation probes: 2,580,791,296 bytes

This confirms the current exact sparse path can produce the answer token under the 8 GB cap. The markdown-bold opener is a generation-style issue, not a sparse-fidelity failure.

Circuit note:

- `Paris` rank at layer 31: 8,404
- `Paris` rank at layer 35: 2
- `Paris` rank after the layer-39 mixer: 1
- `Paris` score after the layer-39 mixer: 21.5255
- `Paris` score after final layer-39 MoE: 35.0791

For this prompt, the final MoE sharpens an already-readable answer direction. It does not create the answer from scratch.

## Runtime State Size Estimate

Artifacts:

- `docs/plans/qwen3.6-runtime-state-estimate-q4cache608.json`
- `docs/plans/qwen3.6-runtime-state-estimate-q4cache608-fp32.json`

`tools/qwen_runtime_state_estimate.py` reads `config.json` and estimates resident decode state, excluding checkpoint files and per-layer temporary tensors.

Config-derived shape:

- full-attention layers: 10
- Gated DeltaNet layers: 30
- fp16 KV bytes per token across all full-attention layers: 20,480
- fp16 Gated DeltaNet recurrent plus conv state: 32,931,840 bytes
- q4 expert cache used for this estimate: 637,009,920 bytes
- scratch allowance: 1,073,741,824 bytes

Estimated resident state with q4 cache plus 1 GiB scratch:

| Context tokens | fp16 estimate | fp32 state estimate |
|---:|---:|---:|
| 64 | 1,665 MiB | 1,697 MiB |
| 512 | 1,673 MiB | 1,715 MiB |
| 2,048 | 1,703 MiB | 1,775 MiB |
| 8,192 | 1,823 MiB | 2,015 MiB |
| 32,768 | 2,303 MiB | 2,975 MiB |

The state memory is not the limiting factor under 8 GB. The hard part remains exact expert payload/cache policy and avoiding dequantized expert residency.

Command policy for the passing smoke:

- `--candidate route-replay`
- `--route-replay docs/plans/qwen3.6-chat-exact-route-replay-plan.json`
- `--q4-cache-mb 704`
- `--q4-prefetch-route-plan docs/plans/qwen3.6-chat-exact-route-replay-plan.json`
- `--direct-q4-experts`
- `--load-missing-experts`
- `--layers 4`
- default `hf-offset` RMSNorm, matching the replay plan

Result:

- route-plan K192-missing slots: 368
- inserted q4 slots: 368
- resident q4 bytes: 651,165,696
- q4 cache evictions: 0
- candidate fallback slots served from the prefetched cache: 60
- fidelity pass: yes
- top-20 overlap: 1.0
- top-256 JS: 3.20e-12
- final hidden rel L2: 1.72e-6
- max RSS from `/usr/bin/time -l`: 2,517,532,672 bytes

The same replay plan fails against the `plain` 4-layer source path. That is expected: the plan was generated for the HF-offset path. Route plans are source-path-specific. For the current plain path, generate a plain route plan before treating route-plan prefetch as a local runtime mode.
