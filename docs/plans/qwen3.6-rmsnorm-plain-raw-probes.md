# Qwen3.6 Plain RMSNorm Raw Prompt Probes

Date: 2026-07-01

These probes test the Unsloth MLX 4-bit source path with plain RMSNorm weights instead of the current HF-style `1 + weight` convention in layer RMSNorms.

Artifacts:

- `docs/plans/qwen3.6-rmsnorm-plain-raw-france.json`
- `docs/plans/qwen3.6-rmsnorm-plain-raw-fox.json`
- `docs/plans/qwen3.6-rmsnorm-plain-raw-arithmetic.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-load-missing-fidelity.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-002-france.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-france.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-france-trace.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-raw3.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-minlayer8-raw3.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-minlayer12-raw3.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-minlayer17-raw3.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-minlayer25-raw3.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-minlayer26-raw3.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-minlayer27-raw3.json`
- `docs/plans/qwen3.6-rmsnorm-plain-chat-k192-missing-threshold-003-minlayer26-fidelity.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-directq4-fidelity-france.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-directq4-fidelity-raw3.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-003-skip-summary.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-004-france.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-missing-threshold-005-france.json`
- `docs/plans/qwen3.6-rmsnorm-plain-chat-k192-load-missing-fidelity.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-3tok.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-3tok-minlayer26.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-3tok-minlayer26-q4cache512.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-1tok-minlayer26-q4cache512.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-1tok-minlayer26-directq4.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-chat-3tok.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-chat-3tok-minlayer26.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-8tok.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-8tok-minlayer26.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-8tok-minlayer26-q4cache512.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-8tok-minlayer26-q4cache1024.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-3tok-routes.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-france-8tok-routes.json`
- `docs/plans/qwen3.6-rmsnorm-plain-k192-greedy-chat-3tok-routes.json`
- `docs/plans/qwen3.6-rmsnorm-plain-decode-cache-estimate.json`
- `docs/plans/qwen3.6-rmsnorm-plain-decode-cache-estimate-minlayer26.json`
- `docs/plans/qwen3.6-rmsnorm-plain-decode-cache-estimate-france-8tok.json`

| Prompt | Target | HF-offset rank / top | Plain rank / top | Max RSS |
|---|---:|---:|---:|---:|
| `The capital of France is` | ` Paris` | 22,836 / `ien` | 1 / ` Paris` | 1,683,619,840 bytes |
| `The quick brown fox` | ` jumps` | 3,827 / ` types` | 1 / ` jumps` | 1,663,746,048 bytes |
| `2 + 2 = ` | `4` | 14 / space | 2 / `5` | 1,680,588,800 bytes |

Conclusion:

Plain layer RMSNorm makes raw completion behavior much more plausible under the 8 GB cap. This does not yet make the chat source path trusted; the no-thinking chat prompt still needs comparison against an official or MLX runtime before changing the accepted teacher.

Exact sparse fidelity:

`tools/qwen_sparse_fidelity_check.py --rmsnorm-mode plain --candidate sparse --load-missing-experts --enforce` passed for the same three raw prompts against `generated_packs/qwen3.6-k192-rolling-routed`.

| Prompt | Source top/rank | Sparse top/rank | Top-20 overlap | Final hidden rel L2 | Fallback unique layer/experts |
|---|---:|---:|---:|---:|---:|
| `The capital of France is` | ` Paris` / 1 | ` Paris` / 1 | 1.0 | 1.07e-6 | 171 |
| `The quick brown fox` | ` jumps` / 1 | ` jumps` / 1 | 1.0 | 1.29e-6 | 81 |
| `2 + 2 = ` | `5` / 2 for target `4` | `5` / 2 for target `4` | 1.0 | 1.28e-6 | 145 |

Measured max RSS for the three-case sparse fidelity run: 1,882,931,200 bytes.

Current invariant rerun:

- artifact: `docs/plans/qwen3.6-rmsnorm-plain-k192-load-missing-fidelity.json`
- `exact_topk_invariant` passed for all three cases
- selected/exact routed slots: France 1,600/1,600, fox 1,280/1,280, arithmetic 1,920/1,920
- missing/skipped selected experts: 0
- max RSS: 1,669,316,608 bytes

Approximate missing-expert skipping:

`--missing-min-weight` lets the sparse runner skip source fallback loads for missing experts whose normalized router weight is below the threshold. Default `0.0` keeps exact behavior.

| Prompt | Threshold | Pass | Dropped missing experts | q4 fallback payload | Saved q4 payload | Final hidden rel L2 |
|---|---:|---:|---:|---:|---:|---:|
| `The capital of France is` | 0.02 | yes | 0 | 302,579,712 bytes | 0 bytes | 1.07e-6 |
| `The capital of France is` | 0.03 | yes | 7 | 290,193,408 bytes | 12,386,304 bytes | 6.81e-4 |
| `The capital of France is` | 0.04 | yes | 7 | 290,193,408 bytes | 12,386,304 bytes | 6.81e-4 |
| `The capital of France is` | 0.05 | no | 10 | 284,884,992 bytes | 17,694,720 bytes | 1.56e-3 |

The 0.03/0.04 candidate is the first passing router-weight-only skip for this prompt, but the savings are tiny. The skipped uses were in layers 10, 11, 16, 25, 26, and 30. The 0.05 candidate preserved top token and top-20 overlap, but failed the hidden-drift gate.

Cross-prompt `0.03` check:

| Prompt | Pass | Dropped missing experts | Saved q4 payload | Final hidden rel L2 |
|---|---:|---:|---:|---:|
| `The capital of France is` | yes | 7 | 12,386,304 bytes | 6.81e-4 |
| `The quick brown fox` | no | 9 | 14,155,776 bytes | 7.62e-2 |
| `2 + 2 = ` | no | 8 | 14,155,776 bytes | 1.30e-3 |

So `0.03` is prompt-specific. Exact missing-expert fallback is still the accepted cross-prompt sparse mode.

Early-layer protection sweep:

`--missing-min-layer` keeps exact fallback before a chosen layer and applies `--missing-min-weight` only at or after that layer.

| Threshold | Min layer | Raw-3 pass | Skipped experts / prompt | Saved q4 payload / prompt | Note |
|---:|---:|---:|---:|---:|---|
| 0.03 | 8 | no | 7 | 12,386,304 bytes | fox and arithmetic still fail |
| 0.03 | 12 | no | 4 | 7,077,888 bytes | fox still fails |
| 0.03 | 17 | no | 3 / 3 / 2 | 5,308,416 / 5,308,416 / 3,538,944 bytes | fox still fails |
| 0.03 | 25 | no | 3 / 3 / 2 | 5,308,416 / 5,308,416 / 3,538,944 bytes | fox still fails |
| 0.03 | 26 | yes | 2 | 3,538,944 bytes | layer-26 and layer-30 skips remain |
| 0.03 | 27 | yes | 1 | 1,769,472 bytes | only layer-30 skip remains |

The best cross-prompt accepted approximate policy so far is still small: protect layers 0-25, skip only low-weight missing experts from layer 26 onward. It saves two q4 expert slots per prompt in this three-prompt set. The fox prompt specifically rejects the layer-25 skip.

No-thinking chat with the same policy:

| Prompt | Threshold | Min layer | Pass | Dropped missing experts | Saved q4 payload | Final hidden rel L2 |
|---|---:|---:|---:|---:|---:|---:|
| no-thinking chat France | 0.03 | 26 | yes | 3 | 3,538,944 bytes | 2.11e-4 |

The layer-26 policy is therefore accepted for raw-3 plus this no-thinking chat gate. It is still not meaningful compression by itself.

No-thinking chat exact sparse check:

Using the no-thinking chat prompt from `docs/plans/qwen3.6-chat-exact-route-replay-plan.json` and target `The`, dynamic K192 sparse execution with exact missing-expert fallback matched the plain-RMSNorm source path.

- source top/target: `The`, rank 1
- sparse top/target: `The`, rank 1
- top-20 overlap: 1.0
- top-256 JS: 9.01e-16
- final hidden rel L2: 1.79e-6
- route exact match: 1.0
- remaining dropped experts: 0
- fallback unique layer/experts: 336
- exact q4 fallback payload: 594,542,592 bytes
- measured max RSS: 1,859,731,456 bytes

Greedy generation smoke:

These generation probes use the same plain-RMSNorm K192 sparse path with exact missing-expert fallback. They recompute the prompt for each generated token, so they are quality/mechanics probes, not a fast decoder.

| Prompt | Generated tokens | Final text | Max RSS |
|---|---:|---|---:|
| raw France | ` Paris`, `,`, ` a` | `The capital of France is Paris, a` | 1,888,026,624 bytes |
| no-thinking chat France | `The`, ` capital`, ` of` | chat template + `The capital of` | 1,925,054,464 bytes |

Layer-26 approximate generation smoke:

Using `--missing-min-weight 0.03 --missing-min-layer 26`, raw France matched the exact fallback greedy prefix for eight generated tokens:

- exact tokens: ` Paris`, `,`, ` a`, ` city`, ` renowned`, ` for`, ` its`, ` iconic`
- approximate tokens: ` Paris`, `,`, ` a`, ` city`, ` renowned`, ` for`, ` its`, ` iconic`
- approximate text: `The capital of France is Paris, a city renowned for its iconic`
- approximate max RSS: 1,921,794,048 bytes
- approximate runtime: 193.15 s

This promotes the policy from first-token-only fidelity to a longer closed-loop generation smoke. It is still not a speed path because generation recomputes the whole prefix each token.

Layer-26 approximate chat generation smoke:

The same policy also matched the exact fallback no-thinking chat greedy prefix for three generated tokens:

- exact tokens: `The`, ` capital`, ` of`
- approximate tokens: `The`, ` capital`, ` of`
- approximate max RSS: 1,910,882,304 bytes
- approximate runtime: 122.94 s

Q4 fallback slot cache smoke:

Using `--q4-cache-mb 512` on the layer-26 raw-France 3-token generation:

- generated tokens still matched: ` Paris`, `,`, ` a`
- q4 cache resident bytes: 375,128,064
- q4 cache entries: 212
- hits / misses / evictions: 351 / 212 / 0
- max RSS: 2,253,783,040 bytes
- runtime: 59.09 s

The speedup versus the uncached 3-token run is small; direct q4/q2 kernels are still needed to remove dequantization cost.

On the 8-token raw-France generation, the same 512 MiB q4 cache:

- preserved the exact generated prefix: ` Paris`, `,`, ` a`, ` city`, ` renowned`, ` for`, ` its`, ` iconic`
- q4 cache resident bytes: 536,150,016
- q4 cache entries: 303
- hits / misses / evictions: 1,377 / 558 / 255
- max RSS: 2,462,531,584 bytes
- runtime: 180.76 s versus 193.15 s uncached

With `--q4-cache-mb 1024` on the same 8-token run:

- generated prefix still matched
- q4 cache resident bytes: 553,844,736
- q4 cache entries: 313
- hits / misses / evictions: 1,622 / 313 / 0
- max RSS: 2,478,424,064 bytes
- runtime: 178.83 s

Direct q4 runtime smoke:

Using `--direct-q4-experts` on the layer-26 raw-France 1-token generation:

- token matched the q4-cache dequant/BLAS path: ` Paris`
- score matched exactly: 17.766727
- q4-cache dequant/BLAS runtime: 20.49 s, max RSS 2,170,568,704 bytes
- direct q4 runtime: 20.09 s, max RSS 2,040,414,208 bytes

This is a correctness and memory-shape smoke. It is not enough speedup to replace the default path.

Direct q4 fidelity smoke:

Using `--direct-q4-experts` with the layer-26 policy:

| Prompt | Pass | Top-20 overlap | Top-256 JS | Final hidden rel L2 |
|---|---:|---:|---:|---:|
| `The capital of France is` | yes | 1.0 | 7.15e-8 | 4.10e-4 |
| `The quick brown fox` | yes | 1.0 | 1.46e-8 | 4.25e-4 |
| `2 + 2 = ` | yes | 1.0 | 2.52e-8 | 7.05e-4 |

This accepts direct q4 for the raw-3 first-token fidelity gate.

Packed+fallback direct q4 rerun:

- artifact: `docs/plans/qwen3.6-rmsnorm-plain-k192-packed-directq4-fidelity-raw3.json`
- max RSS: 1,706,803,200 bytes
- runtime: 159.27 s real

| Prompt | Pass | Top-20 overlap | Top-256 JS | Final hidden rel L2 |
|---|---:|---:|---:|---:|
| `The capital of France is` | yes | 1.0 | 7.13e-8 | 4.10e-4 |
| `The quick brown fox` | yes | 1.0 | 1.46e-8 | 4.25e-4 |
| `2 + 2 = ` | yes | 1.0 | 2.53e-8 | 7.05e-4 |

This accepts direct q4 for both resident packed experts and source fallback experts under the raw-3 first-token fidelity gate. It is still not a speed path.

Packed q4 per-layer cache rerun:

- artifact: `docs/plans/qwen3.6-rmsnorm-plain-k192-packed-directq4-cache-fidelity-raw3.json`
- max RSS: 1,793,490,944 bytes
- runtime: 161.26 s real
- max per-layer packed-q4 cache: 60,162,048 bytes
- fidelity: same pass envelope as the uncached packed+fallback direct-q4 run

The JSON sums packed-q4 cache bytes across layers for accounting; resident memory is bounded by the max-layer value because the cache is recreated per layer.

Batched q4 probe:

- artifacts:
  - `docs/plans/qwen3.6-q4-matvec-probe-layer30-expert160-batch1.json`
  - `docs/plans/qwen3.6-q4-matvec-probe-layer30-expert160-batch4.json`
- batch 4 stays numerically close with relative L2 about 1.43e-6
- batch 4 direct q4 is slower than dequant-each plus dense matmul, so grouped expert execution is not enabled

Longer raw France smoke:

- generated tokens: ` Paris`, `,`, ` a`, ` city`, ` renowned`, ` for`, ` its`, ` iconic`
- final text: `The capital of France is Paris, a city renowned for its iconic`
- measured max RSS: 1,747,566,592 bytes
- runtime: 193.42 s real

Route trace summary:

Each row records the route of the last input token used to produce that next token. The fallback byte fields in the raw JSON are full recompute-pass totals. For a future cached decoder, the more relevant number is the cumulative union of K192-missing experts in these last-token routes.

| Prompt | Step | Token | Unique top-1 experts across 40 layers | Fallback unique layer/experts | q4 fallback payload | Mean top-8 route overlap vs previous |
|---|---:|---:|---:|---:|---:|---:|
| raw France | 1 | ` Paris` | 34 | 171 | 288.6 MiB | - |
| raw France | 2 | `,` | 37 | 184 | 310.5 MiB | 0.366 |
| raw France | 3 | ` a` | 35 | 214 | 361.1 MiB | 0.250 |
| chat France | 1 | `The` | 33 | 336 | 567.0 MiB | - |
| chat France | 2 | ` capital` | 35 | 346 | 583.9 MiB | 0.356 |
| chat France | 3 | ` of` | 34 | 360 | 607.5 MiB | 0.316 |

Across adjacent generated tokens, no layer had an exactly identical top-8 route set. This reinforces that reusable prompt packs need on-demand exact fallback for decode; prompt-local closure alone is not enough for generated-token trajectories.

Decoder-cache estimate from last-token routes:

Generated by `tools/qwen_decode_cache_estimate.py`.

| Prompt | Step | Token | Cumulative selected layer/experts | New K192-missing layer/experts | Cumulative K192-missing layer/experts | Cumulative q4 payload |
|---|---:|---:|---:|---:|---:|---:|
| raw France | 1 | ` Paris` | 320 | 67 | 67 | 113.1 MiB |
| raw France | 2 | `,` | 523 | 28 | 95 | 160.3 MiB |
| raw France | 3 | ` a` | 684 | 33 | 128 | 216.0 MiB |
| chat France | 1 | `The` | 320 | 49 | 49 | 82.7 MiB |
| chat France | 2 | ` capital` | 526 | 41 | 90 | 151.9 MiB |
| chat France | 3 | ` of` | 738 | 53 | 143 | 241.3 MiB |

Longer raw France decode-cache estimate:

| Step | Token | New K192-missing layer/experts | Cumulative K192-missing layer/experts | Cumulative q4 payload |
|---:|---|---:|---:|---:|
| 1 | ` Paris` | 67 | 67 | 113.1 MiB |
| 2 | `,` | 28 | 95 | 160.3 MiB |
| 3 | ` a` | 33 | 128 | 216.0 MiB |
| 4 | ` city` | 26 | 154 | 259.9 MiB |
| 5 | ` renowned` | 24 | 178 | 300.4 MiB |
| 6 | ` for` | 26 | 204 | 344.2 MiB |
| 7 | ` its` | 17 | 221 | 372.9 MiB |
| 8 | ` iconic` | 20 | 241 | 406.7 MiB |

After eight generated tokens, exact on-demand decode cache would need 241 K192-missing layer/experts, about 406.7 MiB q4. The highest count pressure layer was layer 28 with 11 missing slots; highest weight pressure was layer 35.

These cumulative numbers are the useful sizing signal for an exact on-demand decode cache. They are smaller than the recompute-pass fallback totals because they only count the final token route per generation step.

Layer-26 policy decode-cache estimate:

`tools/qwen_decode_cache_estimate.py --missing-min-weight 0.03 --missing-min-layer 26` shows no cache reduction on the existing last-token route traces.

| Prompt | Exact cumulative K192-missing slots | Policy-required missing slots | Skipped decode slots | Saved q4 payload |
|---|---:|---:|---:|---:|
| raw France, 3 generated tokens | 128 | 128 | 0 | 0 bytes |
| chat France, 3 generated tokens | 143 | 143 | 0 | 0 bytes |

So the accepted layer-26 policy saves a few full-prefill/recompute expert uses, but it does not reduce the measured decode expert cache on these traces.

Top cumulative K192-missing layers after three generated tokens:

| Prompt | Highest-missing layers |
|---|---|
| raw France | layer 5: 6, layer 10: 6, layers 6/11/18/21/28/30: 5 each |
| chat France | layer 10: 8, layers 18/22: 7 each, layers 8/33: 6 each |

Layer 10 appears in both traces as a decode-cache pressure point. For compression experiments, do not approximate these layers first; use them to test exact cache insertion and eviction behavior.

Weighted missing-route view:

`tools/qwen_decode_cache_estimate.py` also sums router weights for K192-missing slots. Count pressure and weight pressure are not identical.

| Prompt | Cumulative missing weight | Highest missing-weight layers |
|---|---:|---|
| raw France | 24.20 | layer 35: 1.373, layer 6: 1.248, layer 10: 1.148, layer 30: 1.115 |
| chat France | 25.12 | layer 21: 1.519, layer 10: 1.360, layer 18: 1.306, layer 27: 1.266 |

For exact-cache policy, count layers size the cache. For compression policy, weight-heavy missing layers should be protected first; low-count does not automatically mean low impact.
