# Qwen3.6 Route Firing Summary

Date: 2026-07-02

This summarizes existing local traces for `unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit`
under the 8 GB RAM target. These numbers explain local sparse mechanics only.
They are not official teacher evidence until `golden/qwen3.6-official` is
imported and `tools/qwen_compare_source_to_golden.py --enforce` passes.

## What Fires

Each text layer has 256 routed experts. For every token and layer the router
selects 8 routed experts, and a separate shared expert also runs. The local
snapshot stores routed experts as q4 payloads; one routed expert slot is
1,769,472 bytes. One token's top-8 routed path across 40 layers is therefore
about 566,231,040 bytes, or 0.527 GiB, if all selected q4 expert slots had to be
resident at once.

The important unit is a layer/expert slot, not a global expert id. Expert 171 in
layer 21 and expert 171 in layer 4 are different payloads and must be cached,
compressed, or streamed independently.

## Prompt Prefill

For the 19-token no-thinking chat France prompt:

- route selections: 19 tokens x 40 layers x 8 routed experts = 6,080 calls
- unique prompt-local layer/expert slots: 3,297
- exact prompt-cache q4 payload: about 5.43 GiB
- max unique routed slots in one layer: 101 at layer 4
- mean unique routed slots per layer: 82.425
- fixed K64 estimate: 4.22 GiB, but it fails this prompt
- fixed K128 estimate: 8.44 GiB, too large for the 8 GB target
- fixed Kmax=101 estimate: 6.66 GiB

This is why the accepted shape is per-prompt, per-layer exact caching. Fixed K
is either too small for route diversity or too large for the memory target.

Layers with the highest effective routed mass in that prompt were 4, 15, 11, 7,
5, 32, 18, and 23. Layers 0 and 1 still used 90 and 81 unique experts, so early
layers are not safe simply because their route distribution can look lower
entropy by one metric.

## Decode Firing

The cached no-thinking chat answer run generated:

```text
The capital of France is **Paris
```

It used exact online top-8 routing with exact q4 experts:

- prompt prefill cache before first generated token: 2,320 q4 entries /
  4,105,175,040 bytes
- new q4 entries after prompt prefill through `Paris`: 386 entries /
  683,016,192 bytes
- final q4 cache: 2,706 entries / 4,788,191,232 bytes
- peak RSS: about 4.05 GiB
- evictions: 0 with a 6 GiB q4 cache budget

Per generated token, the cache added 61, 57, 50, 35, 67, 67, and 49 q4 entries
for `The`, ` capital`, ` of`, ` France`, ` is`, ` **`, and `Paris`.

The final `Paris` answer step used layer-39 routed experts:

```text
146, 110, 63, 46, 12, 182, 243, 114
```

with router weights about:

```text
0.258, 0.143, 0.117, 0.104, 0.104, 0.104, 0.097, 0.073
```

## Decode Hotspots

`docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-route-profile.json`
profiles the fresh one-token exact native-q4 smoke for raw France. The first
generated token was ` Paris`. For that decision, each of the 40 layers selected
8 routed experts, mean effective routed mass was about 6.88 experts/layer, and
mean route entropy was about 2.00. The K192 scaffold covered 253 of 320 selected
layer/expert slots; the remaining 67 slots were loaded exactly from source q4
tensors, costing about 113.06 MiB. The highest missing-mass layers were 35, 30,
9, 10, and 36. The strongest missing slots were layer 35 expert 152, layer 4
expert 12, layer 30 expert 235, layer 36 expert 49, and layer 7 expert 94.

`docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-route-hotspots.json` turns
the same route into an exact source-fallback budget ladder. A 16 MiB tier covers
9 missing slots and 23.4% of missing route mass; 32 MiB covers 18 slots and
39.8%; 64 MiB covers 37 slots and 67.7%; 128 MiB covers all 67 missing slots and
100% of missing route mass. This is exact source-cache sizing only, not a
pruning rule.

`docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok.json`
now also splits the exact native-q4 runtime path. The latest raw-France
one-token run generated ` Paris`, stayed under the 8 GiB guard at
1,925,414,912 bytes RSS, and executed all 1,920 selected expert slots exactly.
Sparse MoE took about 10.02 s. The routed loop was about 5.65 s; packed q4
payload reads were about 0.13 s, source q4 cache loads/get calls were about
2.32 s, and the fused native C q4 kernel counter was about 3.05 s. The packed
exact path now reuses the layer shard handle and materializes contiguous
layer-local slices instead of cloning every packed payload. The current runtime
target is therefore source-cache load reduction, layer-level MoE fusion,
shared-expert timing, and Python dispatch reduction.

`docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-packedcache3072.json`
tests the existing global packed q4 cache on the same exact path. It preserved
the ` Paris` output and all 1,920 exact selected expert slots, but RSS rose to
2,191,474,688 bytes and wall time rose to about 27.58 s. It reduced packed
payload loads from 1,585 to 1,036, yet the cache overhead made it slower for
this one-token smoke. Do not make packed q4 caching the default from this result.

`docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-packedlayer2048.json`
tests the existing per-layer packed q4 cache. It also preserved exact output
and slot coverage, but wall time was about 25.85 s and RSS rose to
2,424,242,176 bytes. It reduced packed payload reads to the same 1,036 unique
payloads, but still lost to the simpler handle-reuse baseline.

`docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-lowbitlinear1428.json`
tests the tight native low-bit linear cache floor on the same exact route. It
preserved ` Paris`, all 1,920 exact selected expert slots, and zero missing
experts. The latest profiled rerun stayed under the 8 GiB guard at
2,943,139,840 bytes RSS and took about 15.87 s. The lowbit cache held all 310
loaded linears with 1,550 hits and zero evictions. The native breakdown now
reports 240 MoE layer calls, 1,920 native expert calls, about 7.81 s native
compute, about 0.0069 s estimated Python/native dispatch overhead inside the
native expert wrapper, and about 0.191 s q4 load time. The 768 MiB control stayed
exact but had zero hits and 1,691 evictions, while 1440 MiB and 1536 MiB were
larger no-eviction controls. Use 1428 MiB as the current exact one-token
lowbit-cache floor before adding new kernels.

`docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok-native-moe-layer-q4cache0.json`
tests the first native MoE-layer fused q4 path with source q4 cache disabled.
`tools/qwen_sparse_prefix_trace.py` now has an opt-in `q4_moe_layer_bf16` call
behind `--native-moe-layer`; default `--native-q4-experts` remains the prior
per-expert native path. The one-token comparison artifact
`docs/plans/qwen3.6-raw-france-1tok-native-moe-layer-compare.json` shows the
same ` Paris` token, all 1,920 selected expert slots executed exactly, 240
native MoE-layer calls, zero missing experts, zero Python expert calls, and zero
fallback expert calls. The longer 32-token comparison
`docs/plans/qwen3.6-raw-france-32tok-native-moe-layer-compare.json` is the
decision point: it preserved all generated tokens and all 11,840 selected expert
slots exactly, but wall time regressed from about 60.04 s to 65.66 s. Keep the
fused layer path experimental and off by default. This is exact runtime kernel
work only; it does not open the compression gate.

`docs/plans/qwen3.6-runtime-benchmark-smoke-lowbitlinear1428.json` applies that
same exact 1428 MiB native-lowbit setting to the two-prompt smoke benchmark.
Raw France generated ` Paris`; unknown prose generated `,`. Both stayed under
8 GiB, had zero missing experts, preserved exact selected expert execution, and
had zero lowbit linear cache evictions. This is cross-prompt exact-runtime
coverage, not compression approval.

`docs/plans/qwen3.6-runtime-benchmark-first-token-lowbitlinear1428.json` expands
that exact setting to all seven standard prompts for one generated token each.
All seven stayed under 8 GiB with zero missing experts, exact selected expert
execution, and zero lowbit cache evictions. The first tokens were ` Paris`,
` jumps`, `5`, `\n\n`, `\n\n`, ` a`, and `,`; the `5` arithmetic token remains
the known local source-quality failure, not a runtime failure. Each first-token
decision used 320 layer/expert slots, and the compact route summary reports
165-175 distinct expert IDs per prompt. Strongest single-slot weights differed
by prompt: raw France led with `21:95`, raw fox with `13:70`, arithmetic with
`18:30`, tool JSON with `33:127`, instruction France with `38:209`, coding with
`12:16`, and unknown prose with `1:214`.

`docs/plans/qwen3.6-first-token-route-overlap-lowbitlinear1428.json` aggregates
those route summaries. The seven first-token decisions select 2,240 total
layer/expert slots and 1,664 unique slots. Only five slots are shared by all
seven prompts: `16:130`, `21:95`, `33:127`, `38:209`, and `9:95`. Most slots are
prompt-local: 1,291 slots appear in only one prompt. The closest pair is tool
JSON vs instruction France, with 156 shared slots and Jaccard 0.322. This is
evidence against static global pruning from first-token routes; exact cache
scheduling remains the useful memory lever.

`docs/plans/qwen3.6-runtime-hot-missing-k192-plus256-plan.json` is the first
exact hot-missing merged-pack plan. It is generated by
`tools/qwen_build_exact_hotspot_pack_plan.py` from the cross-trace K192 coverage
profile and adds the top 151 K192-missing slots, about 254.8 MiB of exact q4
payload, to the existing K192 scaffold. The strongest added slots are `21:171`,
`35:152`, `20:183`, `10:196`, `29:180`, `30:235`, `5:102`, and `14:104`.
This is a cache-extension plan only; it does not approve pruning or low-rank
replacement, and no merged tensor pack was extracted here.

`docs/plans/qwen3.6-first-token-shared-slot-route-matrix-card.json` inspects
those five shared-all slots (`16:130`, `21:95`, `33:127`, `38:209`, `9:95`)
with the existing q4 matrix-card tool. The route evidence makes them resident
cache anchors, but matrix evidence does not make them compression candidates:
q4 entropy is about 3.68-3.71 bits, rank-128 energy is only about 0.469-0.582,
and rank-256 is about 0.740-0.805. All five remain exact-cache/protection
signals with `compression_approved=false`.

`docs/plans/qwen3.6-first-token-shared-slot-cache-action-card.json` maps the
same five slots onto the current K192 scaffold. All five are already packed
resident, so no source fallback prefetch is needed for this pack. The only
runtime action is to protect them exact when selected. The current policy ledger
does not yet have slot-specific rows for these anchors, so the policy check is
`unknown_requires_fidelity_gate`; the action card carries local evidence only
and does not approve compression.

`docs/plans/qwen3.6-first-token-k192-coverage-lowbitlinear1428.json` then
classifies all weighted first-token route slots against K192. Across the seven
prompts, K192 covers 1,930 of 2,240 selected top-8 slots and about 87.3% of
route mass. The exact source-fallback union is still 271 slots, about 457.3 MiB
of q4 payload. Raw France and coding each leave about 19.3% route mass outside
K192; unknown prose leaves only about 5.1%. This is the practical memory shape:
K192 helps as a resident scaffold, but exact source fallback remains mandatory.

`docs/plans/qwen3.6-first-token-source-fallback-top10-route-matrix-card.json`
inspects the top 10 K192-missing first-token source-fallback slots by summed
route mass: `35:152`, `9:121`, `4:187`, `0:180`, `5:102`, `6:85`, `11:194`,
`6:187`, `2:181`, and `8:82`. Together they account for about 4.16 summed
fallback route mass and 16.875 MiB of exact q4 payload if cached once. The
policy check allows no pruning: 9 slots remain `unknown_requires_fidelity_gate`,
and `5:102` is an existing `cache_prefetch_signal` blocked for pruning. Matrix
readouts keep these in exact-cache territory: q4 entropy spans about 3.35-3.72
bits, rank-128 energy spans about 0.43-0.59, and rank-256 spans about
0.71-0.89. Some projections show block-level low-RMS structure, but that is a
future block-sparse probe signal only after the teacher and fidelity gates pass.

`docs/plans/qwen3.6-runtime-benchmark-raw-france-32tok-lowbitlinear1428.json`
is the first longer exact native-lowbit raw-France run. It generated 32 tokens:
` Paris, a city renowned for its iconic landmarks such as the Eiffel Tower, the
Louvre Museum, and the Notre-Dame Cathedral. Paris is also famous`. It stayed
under the 8 GiB guard at 2,817,589,248 bytes RSS, took about 60.04 s
(0.53 tok/s), and executed all 11,840 selected routed expert calls exactly with
zero missing experts. The native breakdown reports 1,480 MoE layer calls, 1,600
prompt/prefill expert calls plus generated feedback for 11,840 total native
expert calls, about 26.13 s native q4 compute, about 0.64 s q4 load time, and
zero lowbit linear cache evictions.

`docs/plans/qwen3.6-raw-france-32tok-route-hotspots-lowbitlinear1428.json`
turns that run into a route working-set summary. The 32 generated-token feedback
steps used 10,240 routed expert selections over 2,545 unique layer/expert slots.
K192 covered 2,055 unique slots (about 80.7%) and missed 490 slots, about
826.9 MiB of exact q4 payload if cached once. The top missing slots by summed
route weight were `35:152`, `14:104`, `28:30`, `32:171`, `22:181`, `15:237`,
`30:235`, and `10:181`. A 512 MiB exact source tier covers all missing top-1
uses and about 94.7% of missing route mass; this is exact cache sizing only,
not permission to skip the remaining slots.

`docs/plans/qwen3.6-runtime-benchmark-raw-france-32tok-lowbitlinear1428-q4prefetch512.json`
tests that 512 MiB tier as an exact pinned source cache on the same 32-token
prompt, and `docs/plans/qwen3.6-raw-france-32tok-q4prefetch512-compare.json`
compares it with the no-source-cache baseline. Tokens matched exactly. Wall time
improved from about 60.04 s to 47.96 s, while RSS rose from 2,817,589,248 bytes
to 3,278,209,024 bytes, still under the 8 GiB guard. The source cache held 303
pinned entries / 536,150,016 bytes, recorded 2,477 hits, and ended with 71
evictions and 222 skipped insertions because the pinned tier filled the source
cache. This is a good profile-specific exact-cache result, but not a global
default until other 32-token prompts are checked.

`docs/plans/qwen3.6-runtime-benchmark-raw-fox-32tok-lowbitlinear1428.json`
adds the same 32-token exact native-lowbit baseline on `The quick brown fox`.
It generated the repeated sequence ` jumps over the lazy dog.\nThe quick brown
fox...`, stayed under the 8 GiB guard at 2,828,533,760 bytes RSS, took about
50.90 s (0.63 tok/s), and executed all 11,520 selected routed expert calls
exactly with zero missing experts. K192 covered 10,344 selected calls and
source fallback executed 1,176 selected calls.

`docs/plans/qwen3.6-raw-fox-32tok-route-hotspots-lowbitlinear1428.json` turns
that raw-fox run into the same route working-set summary. The generated-token
feedback steps used 10,240 routed selections over 2,387 unique layer/expert
slots. K192 covered 2,054 unique slots (about 86.0%) and missed 333 slots,
about 561.9 MiB of exact q4 payload if cached once. The top missing slots by
summed route weight were `29:232`, `18:182`, `38:14`, `9:121`, `20:193`,
`39:61`, `6:242`, and `2:121`. A 512 MiB exact source tier would cover all
missing top-1 uses and about 98.4% of missing route mass.

`docs/plans/qwen3.6-raw-france-fox-32tok-route-compare-lowbitlinear1428.json`
compares the two 32-token exact raw prompts. France used 2,545 unique routed
slots and had an 826.9 MiB K192 gap; fox used 2,387 unique routed slots and had
a 561.9 MiB K192 gap. Their top-20 missing source-fallback slots had zero
overlap. This is the current strongest evidence that exact cache tiers must be
prompt/profile-specific; a shared static hot-missing pack would miss important
prompt-local routes.

`docs/plans/qwen3.6-runtime-benchmark-raw-fox-32tok-lowbitlinear1428-q4prefetch512.json`
tests the raw-fox 512 MiB exact pinned source-cache tier, and
`docs/plans/qwen3.6-raw-fox-32tok-q4prefetch512-compare.json` compares it with
the no-source-cache baseline. Tokens matched exactly. Wall time changed only
from about 50.90 s to 50.39 s while RSS rose from 2,828,533,760 bytes to
3,286,450,176 bytes. The source cache held 303 pinned entries / 536,150,016
bytes, recorded 1,124 hits, and ended with 19 evictions. Unlike raw France, this
is only a marginal speed result, so 512 MiB profile prefetch stays prompt-gated.

`docs/plans/qwen3.6-runtime-benchmark-raw-arithmetic-32tok-lowbitlinear1428.json`
adds the same 32-token exact native-lowbit baseline on `2 + 2 = `. It preserves
the known local source-quality failure: `2 + 2 = 5 is a famous example of a
mathematical error...`. It stayed under the 8 GiB guard at 2,819,866,624 bytes
RSS, took about 56.78 s (0.56 tok/s), and executed all 12,160 selected routed
expert calls exactly with zero missing experts. K192 covered 10,072 selected
calls and source fallback executed 2,088 selected calls.

`docs/plans/qwen3.6-raw-arithmetic-32tok-route-hotspots-lowbitlinear1428.json`
turns that arithmetic control into the same route working-set summary. The
generated-token feedback steps used 10,240 routed selections over 2,766 unique
layer/expert slots, the largest of the three raw 32-token checks so far. K192
covered 2,305 unique slots and missed 461 slots, about 777.9 MiB of exact q4
payload if cached once. The top missing slots by summed route weight were
`27:210`, `25:250`, `35:151`, `17:2`, `18:68`, `17:139`, `30:68`, and `14:131`.
A 512 MiB exact source tier would cover about 93.2% of missing route mass and
about 99.4% of missing top-1 uses.

`docs/plans/qwen3.6-raw3-32tok-route-compare-lowbitlinear1428.json` compares the
three exact raw 32-token controls. France used 2,545 unique slots with an
826.9 MiB K192 gap; fox used 2,387 unique slots with a 561.9 MiB gap; arithmetic
used 2,766 unique slots with a 777.9 MiB gap. Top-20 K192-missing overlap is
near-zero: France shares none with fox or arithmetic, and fox/arithmetic share
only `15:54`. This keeps pointing away from global hot-missing compression and
toward prompt-specific exact cache schedules.

`docs/plans/qwen3.6-runtime-benchmark-raw-arithmetic-32tok-lowbitlinear1428-q4prefetch512.json`
tests the arithmetic 512 MiB exact pinned source-cache tier, and
`docs/plans/qwen3.6-raw-arithmetic-32tok-q4prefetch512-compare.json` compares it
with the no-source-cache baseline. Tokens matched exactly, preserving the same
local wrong `5` trajectory. Wall time improved from about 56.78 s to 54.09 s,
while RSS rose from 2,819,866,624 bytes to 3,281,043,456 bytes. The source cache
held 303 pinned entries / 536,150,016 bytes, recorded 1,804 hits, and ended with
115 evictions. Across the three raw 32-token controls, the 512 MiB profile tier
is prompt-gated: strong on France, marginal on fox, and modest on arithmetic.

`docs/plans/qwen3.6-runtime-benchmark-tool-json-32tok-lowbitlinear1428.json`
adds a structured tool-style raw prompt:
`Return only valid JSON with keys location and unit for the weather in Paris.`
The local source path did not obey the JSON-only instruction in raw form; it
entered thinking text with `<think>` and analysis tokens. This is prompt/template
behavior, not sparse-runtime failure. The exact runtime still stayed under the
8 GiB guard at 2,832,957,440 bytes RSS, took about 71.64 s (0.45 tok/s), and
executed all 15,040 selected routed expert calls exactly with zero missing
experts.

`docs/plans/qwen3.6-tool-json-32tok-route-hotspots-lowbitlinear1428.json` turns
that structured raw prompt into the same route working-set summary. The
generated-token feedback steps used 10,240 routed selections over 3,065 unique
layer/expert slots, the largest working set so far. K192 covered 2,611 unique
slots and missed 454 slots, about 766.1 MiB of exact q4 payload if cached once.
The top missing slots by summed route weight were `10:196`, `7:125`, `21:254`,
`35:67`, `1:146`, `21:171`, `23:181`, and `11:78`. A 512 MiB exact source tier
would cover all missing top-1 uses and about 90.7% of missing route mass.

`docs/plans/qwen3.6-raw3-tool-json-32tok-route-compare-lowbitlinear1428.json`
compares raw France, raw fox, raw arithmetic, and the tool-style raw prompt. The
tool-style prompt has the largest unique route set at 3,065 slots. Its top-20
K192-missing slots overlap raw France by one slot (`20:183`) and have zero
overlap with raw fox or raw arithmetic. This keeps reinforcing prompt-local
route behavior and exact cache schedules.

`docs/plans/qwen3.6-runtime-benchmark-tool-json-32tok-lowbitlinear1428-q4prefetch512.json`
tests the tool-style 512 MiB exact pinned source-cache tier, and
`docs/plans/qwen3.6-tool-json-32tok-q4prefetch512-compare.json` compares it
with the no-source-cache baseline. Tokens matched exactly, preserving the same
raw-prompt thinking-text trajectory. Wall time improved from about 71.64 s to
66.19 s, while RSS rose from 2,832,957,440 bytes to 3,273,801,728 bytes. The
source cache held 303 pinned entries / 536,150,016 bytes, recorded 1,310 hits,
and ended with 178 evictions. Across the four 32-token controls, the 512 MiB
profile tier remains prompt-gated: strong on France, marginal on fox, modest on
arithmetic, and useful but not decisive on the tool-style raw prompt.

`docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-q4cache128-prefetch-compare.json`
checks that 128 MiB tier as a runtime cache smoke. It preserved the same
` Paris` token/text and stayed under 8 GiB at 1,555,103,744 bytes RSS. The
profiled 67 slots were already resident after prompt prefill and were pinned;
the generated-token feedback step still loaded 28 other exact source-q4 slots.

`docs/plans/qwen3.6-safe-exact-sparse-nativeq4-1tok-q4cache128-policy-compare.json`
adds the plain 128 MiB LRU control. No-cache, 128 MiB LRU, and 128 MiB
pinned-prefetch all preserve ` Paris`. Plain LRU and pinned-prefetch both end
with 216 misses / 141 evictions and both load 28 exact slots during generated
feedback, so profile pinning is not a default policy for this one-token path.

`docs/plans/qwen3.6-raw-france-layer35-expert152-source-ablation-compare.json`
tests the strongest missing slot, layer 35 expert 152, as a source last-token
ablation. Its route weight is about 0.320 and its contribution norm is about
1.796. Dropping just that contribution lowers the ` Paris` score by about 0.324
logit, but ` Paris` stays rank 1. This slot supports the answer feature, but it
is not individually decisive and is not safe to prune from this evidence.

`docs/plans/qwen3.6-raw-france-top-missing-top1-source-ablation-summary.json`
extends that probe to the five highest-mass K192-missing top-1 slots for the
same first-token route: layer 35 expert 152, layer 4 expert 12, layer 30 expert
235, layer 36 expert 49, and layer 7 expert 94. Every single-slot drop preserved
` Paris` as rank 1. The ` Paris` score deltas were -0.324, +0.151, +0.019,
-0.059, and +0.039 respectively. The largest effect still came from layer 35
expert 152, and the mixed signs mean this is route/circuit evidence, not a rule
for dropping missing experts.

The current raw-France cached exact-sparse trace is:

```text
docs/plans/qwen3.6-raw-france-current-8tok-route-hotspots.json
```

It generated:

```text
 Paris, a city renowned for its iconic
```

Generated-token feedback used 2,560 routed expert calls over 1,264 unique
layer/expert slots. K192 covered 1,023 of those slots, about 80.9%, and missed
241 slots. The exact fallback payload for all misses is 426,442,752 bytes, or
about 406.7 MiB. The strongest missing slots by summed route weight were layer
14 expert 104, layer 28 expert 30, layer 30 expert 235, layer 35 expert 152,
and layer 32 expert 171.

A missing-slot source tier sorted by route mass gives this budget ladder:

| Source tier | Slots | Missing mass | Missing top-1 uses |
|---:|---:|---:|---:|
| 64 MiB | 37 | 52.0% | 71.9% |
| 128 MiB | 75 | 73.0% | 91.0% |
| 256 MiB | 151 | 90.5% | 100.0% |
| 512 MiB | 241 | 100.0% | 100.0% |

There were 755 single-use generated-feedback slots. Of those, 376 had summed
route weight below 0.10, and 113 were both low-weight and in layers 24-39. These
are post-use eviction candidates only. They are not safe pre-use pruning
candidates without a fidelity rerun against a trusted teacher.

The same artifact now exports `global_top_missing_slots_by_mass`, so it can be
used directly with `--q4-prefetch-profile`. The first exact smoke is negative as
a default policy:

```text
baseline: docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-q4cache256-current.json
prefetch: docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-q4cache256-prefetch-current.json
pinned:   docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-q4cache256-prefetch-pin-current.json
compare:  docs/plans/qwen3.6-raw-france-current-8tok-prefetch256-pin-compare.json
pinned64: docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-q4cache256-prefetch64-pin-current.json
compare64: docs/plans/qwen3.6-raw-france-current-8tok-prefetch64-pin-compare.json
pinned128: docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-q4cache256-prefetch128-pin-current.json
compare128: docs/plans/qwen3.6-raw-france-current-8tok-prefetch128-pin-compare.json
pinned192: docs/plans/qwen3.6-sparse-cached-greedy-raw-france-8tok-q4cache256-prefetch192-pin-current.json
compare192: docs/plans/qwen3.6-raw-france-current-8tok-prefetch192-pin-compare.json
summary: docs/plans/qwen3.6-raw-france-current-cache-policy-summary.json
```

Both runs preserve the same 8 generated tokens. With a 256 MiB exact source
cache, no prefetch recorded 533 hits / 355 misses / 204 evictions in 55.11 s.
The eager 256 MiB prefetch inserted 76 new slots after prefill, recorded 601
hits / 438 misses / 287 evictions in 57.35 s, and therefore increased churn.
Pinned prefetch protected all 151 resident slots, recorded 689 hits / 350 misses
/ 96 evictions in 55.53 s, and skipped 103 later insertions because the full 256
MiB source cache was pinned. This is better than same-LRU prefetch, but too rigid
as a default. Use a smaller pinned hot tier plus an unpinned exact LRU, or
just-in-time prefetch.

A 64 MiB pinned hot tier protected 37 slots and preserved the same tokens, but
only changed the run to 570 hits / 355 misses / 204 evictions in 56.08 s. That
adds hits but does not reduce misses or evictions versus no prefetch. The useful
tier is therefore above 64 MiB for this trace, or it needs a different trigger
than eager after-prefill insertion.

A 128 MiB pinned hot tier protected 75 slots and preserved the same tokens. It
recorded 615 hits / 348 misses / 197 evictions in 56.11 s with no skipped
insertions. This is the first balanced protected-tier point in the current trace:
it reduces misses and evictions while leaving half the 256 MiB source cache as
normal exact LRU. It still is not a speed result.

A 192 MiB pinned hot tier protected 113 slots and preserved the same tokens. It
recorded 660 hits / 341 misses / 190 evictions in 54.80 s with no skipped
insertions. In this pinned-tier sweep, 192 MiB is the best exact-cache policy
seen so far: it keeps a 64 MiB unpinned exact LRU tail, improves misses and
evictions more than 128 MiB, and avoids the skipped insertions of the fully
pinned 256 MiB source tier.

The no-thinking tool JSON 12-token trace used 3,840 routed calls over 1,607
unique layer/expert slots. It had 824 single-use slots and 783 reused slots. The
most repeated slot was layer 30 expert 223, used on all 12 generated-token
feedback steps. The highest summed-weight slot was layer 21 expert 171 with
summed route weight about 4.11 over 10 uses.

`docs/plans/qwen3.6-tool-json-layer21-expert171-route-presence.json` records the
per-step route presence for that layer 21 expert 171 hotspot. It is selected on
10 of 12 generated-token feedback steps, first appears on step 2, is top-1 on
steps 4-12, and reaches its largest route weight, about 0.843, on the `":`
token. This is not a causal ablation. The existing first-token
`tools/qwen_layer3_logits_probe.py --source-drop-last-token-expert` hook does
not fit this slot because the expert is not selected for the first generated
token; the right causal test is a decode-step replay that drops layer 21 expert
171 on selected steps and compares next-token logits under exact source
fallback.

`docs/plans/qwen3.6-tool-json-layer21-expert171-decode-ablation-compare.json`
is the matching decode-step ablation. The cached sparse generator now has an
interpretability-only `--ablate-feedback-expert L:E` hook. Dropping layer 21
expert 171 while processing generated feedback tokens preserved the same
12-token JSON prefix, `{\n  "location": "Paris",\n  "`, under the 8 GiB RSS
guard. The run skipped the expert on 11 feedback steps with summed skipped
route weight about 4.756, because the final generated token also has a feedback
route that is not visible in the earlier next-logits route-presence rows. The
largest selected-token score movement was about 0.86. This lowers the priority
of this expert as a causal explanation for the short JSON prefix, but it does
not make it safe to prune or approximate.

`docs/plans/qwen3.6-tool-json-layer30-expert223-decode-ablation-compare.json`
checks the most repeated slot from the same trace. Dropping layer 30 expert 223
on all 12 feedback steps also preserved the same 12-token JSON prefix. The
summed skipped route weight was about 2.186, and the largest selected-token
score movement was about 0.696. This is a useful negative result: frequency
alone is not a causal/pruning criterion on this local-source prefix. Layer 30
expert 223 remains useful for cache locality, not for approximation.

`docs/plans/qwen3.6-tool-json-hotspot-ablation-summary.json` combines the two
hotspot ablations. For this structured prefix, neither highest route mass nor
highest reuse count predicted a token-changing intervention. Keep using those
metrics for cache and prefetch policy, not for compression acceptance.

`docs/plans/qwen3.6-tool-json-layer26-expert61-lowweight-decode-ablation-compare.json`
is the late low-weight single-use negative control. Layer 26 expert 61 appears
once with route weight about 0.0478. Dropping it preserved the same 12-token
prefix and moved selected-token scores by at most about 0.0175. That is the
shape expected from a post-use eviction candidate, but it is still not a pre-use
pruning rule. The compact card is
`docs/plans/qwen3.6-tool-json-layer26-expert61-candidate-card.json`; it also
records weak low-rank energy and dense-looking q4 stats, so this slot is not a
low-rank lead.

`docs/plans/qwen3.6-tool-json-route-signal-ablation-summary.json` combines the
high-mass, high-reuse, and low-weight single-use ablations. On this local-source
structured prefix, route signals are policy hints: mass/reuse for exact-cache
and prefetch, low-weight single-use for eviction priority. None of the three is
a standalone compression gate.

`docs/plans/qwen3.6-tool-json-late-lowweight10-decode-ablation-compare.json`
is the first cumulative low-weight ablation. It uses the 10 lowest-weight
late-layer single-use candidates from the baseline trace. The 12-token prefix
still matched. Only 8 of the 10 requested candidates were actually selected
under the perturbed trajectory, with summed skipped route weight about 0.452
and max selected-token score movement about 0.277. The two unselected requested
slots are a small reminder that route drift appears even in low-weight
experiments.

`docs/plans/qwen3.6-tool-json-late-lowweight50-decode-ablation-compare.json`
extends that to the 50 lowest-weight late-layer single-use candidates. The
12-token prefix still matched. The run observed 42 skipped uses across 40
unique requested slots, with skipped route weight about 4.135 and max
selected-token score movement about 0.296. Ten requested baseline slots
disappeared under perturbation, while two requested slots became repeated. This
is useful local evidence for an eviction/compression candidate tier, but the
closed-loop route drift keeps it out of the accepted pruning path.

`docs/plans/qwen3.6-tool-json-late-lowweight-batch-ablation-summary.json`
summarizes the batch trend: batch10, batch50, and batch100 all preserve the
local greedy prefix, but route stability degrades as the ablation set grows.
For batch100, `docs/plans/qwen3.6-tool-json-late-lowweight100-decode-ablation-compare.json`
observed 85 skipped uses across 80 unique requested slots, skipped route weight
about 9.301, and max selected-token score movement about 0.300. Twenty requested
baseline slots disappeared under perturbation, while four requested slots became
repeated. This is a strong local compression-candidate signal, but still not an
accepted pruning rule.

`docs/plans/qwen3.6-raw-france-late-lowweight100-decode-ablation-compare.json`
is the first cross-prompt check for this late-low-weight batch pattern. On raw
France, the 8-token prefix stayed exact: ` Paris, a city renowned for its
iconic`. The run observed 99 skipped uses across 79 unique requested slots,
skipped route weight about 13.282, and max selected-token score movement about
0.100. Twenty-one requested baseline slots disappeared under perturbation.

`docs/plans/qwen3.6-late-lowweight100-cross-prompt-ablation-summary.json`
summarizes the current four-prompt result. Structured tool JSON, raw France, and
raw fox all preserve local greedy tokens under batch100 late-low-weight
ablation, but raw arithmetic fails at generated step 2. The arithmetic artifact
`docs/plans/qwen3.6-raw-arithmetic-late-lowweight100-decode-ablation-compare.json`
changes `5 is a famous example of a mathematical` into
`5\n\n<think>\nHere's a thinking`, with max selected-token score movement about
19.725. This demotes late-low-weight batch100 from a general pruning candidate
to a prompt-gated experiment requiring per-prompt fidelity checks.

`docs/plans/qwen3.6-late-lowweight100-ablation-gate.json` is the machine gate
for that decision. It uses exact token fidelity, RSS guard pass, and max selected
token score delta <= 1.0. The current four-prompt set passes 3 of 4 cases, so
the general policy is rejected.

The same pinned192 exact-cache policy was checked on raw fox:

```text
baseline: docs/plans/qwen3.6-sparse-cached-greedy-raw-fox-8tok-q4cache256-current.json
profile:  docs/plans/qwen3.6-raw-fox-current-8tok-route-hotspots.json
pinned:   docs/plans/qwen3.6-sparse-cached-greedy-raw-fox-8tok-q4cache256-prefetch192-pin-current.json
compare:  docs/plans/qwen3.6-raw-fox-current-8tok-prefetch192-pin-compare.json
summary:  docs/plans/qwen3.6-raw-fox-current-cache-policy-summary.json
```

It generated ` jumps over the lazy dog.\nThe` and preserved the exact token
path. K192 covered 1,109 of 1,261 generated-feedback slots and missed 152 slots,
about 256.5 MiB of exact q4 fallback payload. With a 256 MiB source cache,
no-prefetch recorded 137 hits / 186 misses / 35 evictions in 51.98 s. The
pinned192 run protected 113 slots, recorded 252 hits / 184 misses / 33 evictions
in 45.60 s, and skipped 0 insertions. This supports pinned192 as a useful exact
cache policy on a second raw prompt, but still not as compression.

Raw arithmetic is the counterexample:

```text
baseline: docs/plans/qwen3.6-sparse-cached-greedy-raw-arithmetic-8tok-q4cache256-current.json
profile:  docs/plans/qwen3.6-raw-arithmetic-current-8tok-route-hotspots.json
pinned:   docs/plans/qwen3.6-sparse-cached-greedy-raw-arithmetic-8tok-q4cache256-prefetch192-pin-current.json
compare:  docs/plans/qwen3.6-raw-arithmetic-current-8tok-prefetch192-pin-compare.json
summary:  docs/plans/qwen3.6-raw-arithmetic-current-cache-policy-summary.json
quality:  docs/plans/qwen3.6-arithmetic-source-failure-current-summary.json
```

The local source still takes the wrong greedy path, generating
`5 is a famous example of a mathematical`; this is a source-quality issue, not
a cache issue. The no-cache first-token diagnostic still has `5` rank 1 and
`4` rank 2, with `5` ahead by about 0.264 logit. Pinned192 preserved the exact
same tokens, but worsened cache quality from 315 hits / 282 misses / 131
evictions in 57.83 s to 420 hits / 290 misses / 139 evictions in 61.02 s. So
pinned192 is not a global default. The safe rule is prompt/profile-gated exact
caching: use pinned192 where the profile helps, otherwise use the plain exact
LRU or a later just-in-time policy.

The cross-prompt policy summary is
`docs/plans/qwen3.6-cross-prompt-exact-cache-policy-summary.json`. It records
the current known-prompt table and sets unknown prompts to plain exact LRU until
there is a stronger gate than three prompt profiles.

`tools/qwen_cache_policy_select.py` makes this usable without hardcoding the
table into the generator. It emits `--q4-cache-mb 256` plus prefetch args only
for known prompts where the summary recommends them. Smoke output is saved in
`docs/plans/qwen3.6-cache-policy-selector-smoke.json`; parser compatibility
with `tools/qwen_sparse_cached_generate.py` is saved in
`docs/plans/qwen3.6-cache-policy-selector-parser-smoke.json`.

Regenerating the same hotspot analysis from the RSS-guarded no-cache trace
preserved those counts exactly. Against the current K192 pack, 1,278 of those
1,607 generated-token slots are resident and 329 require exact source fallback,
about 555.2 MiB of q4 payload. A 256 MiB exact source tier covers 151 of those
missing slots, about 83.3% of missing route mass and 96.1% of missing top-1
route uses. A 512 MiB tier covers 303 slots and about 98.6% of missing route
mass. That is useful cache-sizing evidence only; it does not make K192 an
accepted compression result.

The no-thinking chat 8-token trace used 2,560 routed calls over 1,342 unique
layer/expert slots. It had 813 single-use slots and 529 reused slots. The
strongest repeated chat slot was layer 35 expert 152, used on all 8 feedback
steps with summed route weight about 2.45. The next strongest chat slots were
layer 32 expert 232 and layer 22 expert 196.

Across the tool JSON and chat traces:

- generated feedback steps: 20
- routed calls: 6,400
- union unique layer/expert slots: 2,347
- slots shared by both traces: 602
- strongest shared slots: layer 21 expert 171, layer 32 expert 232,
  layer 35 expert 152, layer 20 expert 183, and layer 10 expert 196

These shared slots are better exact-cache or prefetch candidates than
single-prompt hotspots. In the K192 coverage artifact, a 128 MiB source tier
covers 75 of the 110 K192-missing shared slots and about 90.8% of their missing
route mass; 256 MiB covers all shared misses. For the full union of missing
slots, 512 MiB covers 303 slots and about 92.0% of missing mass, while 640 MiB
covers 379 slots and about 96.4%. The prefetch list exports all 472 union
misses in shared-first order. These are still not pruning evidence.

`docs/plans/qwen3.6-nativeq4-raw-vs-tool-route-overlap-summary.json` compares
the latest exact native-q4 raw-France 8-token trace with the structured
tool-JSON 12-token trace. Raw France used 1,264 unique decode layer/expert
slots, tool JSON used 1,607, and their union was 2,476. Only 395 slots were
shared, about 15.95% of the union; raw-only slots were 869 and tool-only slots
were 1,212. Exact q4 for the union would cost about 4,178 MiB, while the shared
subset alone costs about 667 MiB. The strongest shared slots were layer 20
expert 183, layer 8 expert 183, layer 30 expert 1, layer 32 expert 232, and
layer 14 expert 104. Treat these as exact-cache/prefetch leads. The amount of
prompt-exclusive routing is still too high for fixed global pruning.

`docs/plans/qwen3.6-nativeq4-raw-vs-tool-layer-overlap-summary.json` breaks the
same comparison down by layer. Low overlap is not confined to one section:
layers 0-7 have about 0.164 Jaccard, layers 8-23 about 0.179, and layers 24-39
about 0.137. The highest-overlap individual layer is layer 19 at about 0.308;
the lowest-overlap layers are 28, 37, 34, 39, and 29. Layer 0 has the largest
union working set at 104 unique experts across the two prompts. So a static
global keep set would have to be large early, and still would not solve the
late prompt-specific route drift.

`docs/plans/qwen3.6-nativeq4-raw-france-8tok-source-cache-floor.json` uses the
new full route timeline emitted by
`docs/plans/qwen3.6-nativeq4-route-timeline-raw-france-8tok-q4cache256-prefetch192-pin-rssguard.json`.
For the full raw-France 8-token exact native-q4 run, there are 13 processed
route rows: 5 prompt-prefill tokens and 8 generated-feedback tokens. They select
1,911 unique layer/expert slots; 326 are K192-missing source-fallback slots.
Keeping all source fallbacks forever costs about 550.1 MiB. A no-reload
first-use-to-last-use schedule peaks at 117 source-fallback slots, about
197.4 MiB. Pure per-token exact staging peaks at 90 source-fallback slots, about
151.9 MiB, but reloads reused experts. This is the practical exact-cache lever:
load every selected top-8 expert, then evict after last use. It is not pruning.

`docs/plans/qwen3.6-nativeq4-tool-json-12tok-source-cache-floor.json` repeats
that calculation for the structured no-thinking tool-JSON prompt using
`docs/plans/qwen3.6-nativeq4-route-timeline-tool-json-no-thinking-12tok-q4cache512-rssguard.json`.
The 49-row timeline has 37 prompt-prefill tokens and 12 generated-feedback
tokens. It selects 4,053 unique layer/expert slots; 642 are K192-missing
source-fallback slots. Keeping all source fallbacks forever costs about
1,083.4 MiB. A no-reload first-use-to-last-use schedule peaks at 228 slots,
about 384.8 MiB. Per-token exact staging peaks at 88 slots, about 148.5 MiB,
but reloads more. The cross-prompt summary
`docs/plans/qwen3.6-nativeq4-source-cache-floor-cross-prompt-summary.json`
puts the measured no-reload source-fallback tier at about 385 MiB across raw
France and tool JSON. This is exact cache scheduling, not compression.

The reusable reducer is `tools/qwen_route_timeline_cache_floor.py`. The current
tool-generated summary,
`docs/plans/qwen3.6-route-timeline-cache-floor-tool-summary.json`, reproduces
the same raw/tool floors from the two timeline artifacts: 384.75 MiB for the
no-reload source-fallback tier, 151.875 MiB for per-token exact staging, and
1,083.375 MiB if every unique source fallback is retained forever. It now also
emits a concrete `source_fallback_schedule` and per-row `schedule_rows` with
`load_before_slots` and `evict_after_slots`, using the same source cache key
shape as runtime: `["source", layer, expert]`.

## What Is Sparse

The model is structurally sparse in the routed expert branch because only 8 of
256 routed experts fire per token per layer. That is about 3.125% of routed
experts per layer per token, plus the shared expert. The dense parts remain:

- token embedding
- Qwen hybrid mixers, including Gated DeltaNet conv/recurrent state and
  full-attention K/V state
- router projections
- shared expert in every layer
- final norm and separate root `lm_head`

The routed expert payload dominates checkpoint size, about 16.875 GiB of q4
payload. That makes routed experts the right target for exact streaming,
resident caches, later block-sparse kernels, and low-rank cold fallbacks. The
shared experts and lm_head are small enough relative to routed experts that they
should stay exact until the teacher path is trusted.

## What Can Be Compressed Later

Nothing is accepted as compression yet. After source-to-golden passes, the
lowest-risk order is:

1. Exact prompt-local active experts.
2. Exact cross-prompt hot layer/expert slots.
3. Post-use eviction of observed single-use low-weight slots.
4. Block-sparse q4/q2 experiments in middle layers only.
5. Low-rank q4 fallback for cold/off-cache experts.
6. Approximate dropping only when the sparse-fidelity gate predicts and proves
   no trajectory damage.

The following are not accepted:

- more K192/K224/K256 static packs
- pruning based on retained route mass alone
- eager hotspot insertion into a tight LRU cache
- pre-use dropping of single-use or low-weight experts
- shared expert approximation
- aggressive compression of layers 0-7 or late answer-forming layers

## Cache Findings

Exact sparse decoding can run under 8 GB even with no resident q4 cache by
streaming selected q4 expert slots from source. A resident q4 cache is a speed
and I/O lever, not a correctness requirement. Smaller exact caches preserve the
same token trajectory but reload evicted experts more often.

Naive prefetch hurt the tight-cache traces. Eager and after-prefill insertion of
shared hotspots into the same small LRU preserved tokens but caused heavy cache
churn. Hotspots need a protected tier, delayed just-in-time prefetch, layer-aware
cache layout, or larger budget before they should become a default policy.

The cached generator now has `--auto-cache-policy`, which reads
`docs/plans/qwen3.6-cross-prompt-exact-cache-policy-summary.json` directly. The
raw France smoke at
`docs/plans/qwen3.6-sparse-cached-greedy-raw-france-1tok-auto-policy-smoke.json`
selected `pinned192`, generated `The capital of France is Paris`, and stayed
under 8 GiB. The raw fox smoke at
`docs/plans/qwen3.6-sparse-cached-greedy-raw-fox-1tok-auto-policy-smoke.json`
selected `fox_pinned192`, generated `The quick brown fox jumps`, and stayed
under 8 GiB. The raw arithmetic smoke at
`docs/plans/qwen3.6-sparse-cached-greedy-raw-arithmetic-1tok-auto-policy-smoke.json`
selected `arithmetic_no_prefetch`, generated `2 + 2 = 5`, and stayed under
8 GiB. The unknown-prompt smoke at
`docs/plans/qwen3.6-sparse-cached-greedy-unknown-once-1tok-auto-policy-smoke.json`
selected `no_prefetch_plain_exact_lru`, generated `Once upon a time,`, and
stayed under 8 GiB. The compact summary is
`docs/plans/qwen3.6-auto-cache-policy-smoke-summary.json`. This is exact
runtime wiring only, not compression.

The first-token route contrast is saved at
`docs/plans/qwen3.6-auto-policy-first-token-route-contrast.json`. It compares
the 40-layer route for the last prompt token before the first generated token.
Across the four prompts, 946 layer/expert slots appeared in only one prompt and
10 appeared in all four. Pairwise average top-8 route overlap ranged from about
0.078 to 0.188, with no identical top-8 layer routes. Treat this as evidence
for prompt-local expert firing, not as a pruning rule.

K192 coverage for the same first-token routes is saved at
`docs/plans/qwen3.6-auto-policy-first-token-k192-coverage.json`. The resident
scaffold covered 923 of 1,088 union selected layer/expert slots, about 84.8%.
The 165 missing selected slots are about 278.4 MiB of exact q4 fallback if
cached once, and include 18 top-1 route uses. That makes K192 a useful resident
scaffold, but not a closed sparse pack. The same coverage and budget numbers
are reproduced by `tools/qwen_route_hotspots.py` in
`docs/plans/qwen3.6-auto-policy-first-token-route-hotspots-tool.json`.

The exact fallback budget ladder is
`docs/plans/qwen3.6-auto-policy-first-token-k192-gap-budget.json`. For this
first-token set, 64 MiB covers all 18 missing top-1 route uses, while 256 MiB
covers 151 of 165 missing slots and about 96.3% of missing route weight. This is
a cache floor for exact fallback, not a permission to approximate the remaining
slots.

`docs/plans/qwen3.6-unknown-once-firstgap64-cache-compare.json` tests the
64 MiB profile as a pinned exact source tier on the unknown prompt. It preserves
the token `Once upon a time,`. With the `q4_cache_phases` telemetry in
`tools/qwen_sparse_cached_generate.py`, the +31 q4 misses are isolated to
prefetch; generated-token feedback misses are unchanged. Keep it as a mechanism
check, not a default policy.

`docs/plans/qwen3.6-nativeq4-route-firing-summary.json` summarizes the current
native q4 8-token traces for raw France, fox, and arithmetic. Each prompt
touches about 1,260 unique layer/expert slots out of 2,560 selected top-8
slots. The three-prompt union has 2,834 slots, but only 170 are shared by all
three prompts. Mean per-layer top-1 route stability is only 0.375 to 0.444, so
decoded-token routing is still prompt-local and moderately unstable.

`docs/plans/qwen3.6-nativeq4-hot-expert-firing-summary.json` ranks the same
slots by route mass, top-1 calls, and prompt exclusivity. The hot-set ladder is
wide even on 8 generated tokens: 50% route mass needs 203-208 slots per prompt,
and 95% route mass needs 1,028-1,031 slots. The highest route-mass slot differs
by prompt: France uses layer 14 expert 104, fox uses layer 13 expert 70, and
arithmetic uses layer 18 expert 30. Treat these as exact-cache and circuit
inspection leads, not a static pruning list.

`docs/plans/qwen3.6-nativeq4-exact-cache-budget-ladder.json` converts that
ladder into memory using the measured 1,769,472-byte q4 routed expert slot.
The 95% route-mass tier costs about 1.69-1.70 GiB per 8-token raw prompt. The
full observed active set costs about 2.08 GiB per prompt, and the union across
the three checked prompts costs about 4.67 GiB. This fits the 8 GiB exact-cache
direction, but it is not a retained-mass pruning gate.

`docs/plans/qwen3.6-nativeq4-tool-json-route-cache-summary.json` applies the
same route/cache accounting to the structured no-thinking tool JSON prompt. Its
12 generated tokens use 3,840 selected routed slots over 1,607 unique
layer/expert slots. The full observed exact q4 active set would cost about
2.65 GiB, and the 95% route-mass tier costs 1,278 slots / about 2.11 GiB. K192
already covers 1,278 slots and misses 329 slots, about 555.2 MiB of exact q4
fallback payload. The top route-mass slot is layer 21 expert 171.

The layer 21 expert 171 hotspot has a dedicated route-presence artifact:
`docs/plans/qwen3.6-tool-json-layer21-expert171-route-presence.json`. It is
selected on 10 of 12 generated-token feedback steps in the structured
no-thinking trace and is top-1 from steps 4-12. Treat it as an exact-cache,
prefetch, and future decode-ablation lead, not as pruning evidence.

The decode-ablation artifact
`docs/plans/qwen3.6-tool-json-layer21-expert171-decode-ablation-compare.json`
now closes that specific future lead for the short structured prefix: dropping
the expert on feedback steps did not change the 12 greedy tokens. It stays an
interpretability result only.

`docs/plans/qwen3.6-nativeq4-mixed-prompt-route-working-set-summary.json`
combines the three raw native q4 traces with the structured tool JSON trace.
Across 36 generated tokens, the mixed set uses 11,520 selected top-8 slots over
3,788 unique layer/expert slots. The exact q4 union working set costs about
6.24 GiB, which still fits the 8 GiB target as a cache budget. Only 62 slots
appear in all four cases, while 2,558 slots appear in one case only. K192 covers
3,080 union slots and misses 708, about 1.17 GiB of exact fallback payload.

`docs/plans/qwen3.6-route-timeline-cache-floor-tool-summary.json` is now
directly executable by `tools/qwen_sparse_cached_generate.py` through
`--source-cache-schedule`. The raw-France smoke
`docs/plans/qwen3.6-nativeq4-scheduled-source-cache-raw-france-1tok-smoke.json`
loaded source slots before scheduled route rows and evicted them after last
scheduled use. It reproduced the previous first token exactly (` Paris`, score
17.766307830810547) under 1.70 GiB RSS. This validates the load/evict mechanism;
it is not a pruning result.

The full 8-token scheduled-cache comparison is recorded in
`docs/plans/qwen3.6-nativeq4-scheduled-source-cache-raw-france-compare.json`.
Both scheduled runs matched the previous raw-France text, token scores, and
route timeline exactly. `--source-cache-schedule-pin` is the correct exact mode:
it loaded 326 source slots and evicted all 326 at their scheduled last-use rows.
The remaining problem is cache layout, not route fidelity: using one 256 MiB q4
cache for both scheduled source slots and packed experts still creates packed
expert churn.

`docs/plans/qwen3.6-nativeq4-scheduled-source-split-cache-raw-france-compare.json`
separates those concerns. Source256 + packed-layer1024 still matched the exact
trajectory, kept the source schedule bounded to 326 loads / 326 evictions, and
reduced total loaded cache entries from 3,598 to 2,103. The route story did not
change; the runtime story did. Exact source fallback wants scheduled residency,
while packed K192 experts need their own larger or smarter residency policy.

`docs/plans/qwen3.6-nativeq4-scheduled-source-packed-cache-raw-france-compare.json`
is the first raw-France run where both sides are scheduled. The regenerated
route-floor summary says this trace uses 1,585 packed K192 slots with a packed
live floor of about 784.7 MiB. With a global 1024 MiB packed cache, the runtime
loaded each packed slot once, served 3,272 packed hits, and evicted all packed
slots at scheduled rows while preserving the exact route timeline. This is a
cache-layout result: packed experts are useful because they are the exact active
K192 resident experts, not because any extra pruning was accepted.

`docs/plans/qwen3.6-nativeq4-scheduled-source-packed-cache-tool-json-compare.json`
extends the same source+packed schedule to the structured no-thinking tool-JSON
prompt. The scheduled run matched all 12 generated tokens, token scores, and
route rows. It loaded/evicted 642 source fallback slots and 3,411 packed K192
slots, served 13,555 packed hits, and stayed at about 4.11 GB RSS. This is the
strongest current evidence that route-timeline scheduling is the right exact
sparse runtime shape under the 8 GB cap.

`docs/plans/qwen3.6-scheduled-source-packed-cache-budget-recommendations.json`
turns route floors into runnable exact-cache budgets. It now uses the
four-known-prompt route-floor summary
`docs/plans/qwen3.6-route-timeline-cache-floor-cross-prompt-v3-summary.json`.
With 256 MiB rounding, raw-France needs source256 + packed1024, raw-fox needs
source256 + packed1024, raw-code-add needs source512 + packed1536, and
tool-JSON needs source512 + packed2560. The
measured-set global cache budget is still 3,072 MiB, but schedule names remain
trace-specific.

`docs/plans/qwen3.6-known-prompt-route-overlap-summary.json` compares the same
active four known prompts. The selected route union is 5,854 layer/expert slots,
about 9,878.625 MiB if every exact q4 expert stayed resident forever. Only 365
slots, about 615.9375 MiB, appear in all four prompts. The source-fallback union
is 1,085 slots, about 1,830.9375 MiB. Static global pruning is still the wrong
shape; shared slots are cache anchors and prompt-exclusive slots need exact
fallback or prompt-local schedules.

`docs/plans/qwen3.6-known-prompt-per-layer-route-readiness.json` splits that
active four-prompt schedule by layer. Layers 1, 0, 2, 3, and 4 have the largest
selected unions and the highest source-fallback pressure. Mean per-layer
shared-all fraction is only about 0.0646, and the simple readiness heuristic
marks 25 of 40 layers as prompt-local-exact-required. No layer currently has a
strong enough shared fraction to treat it as a static global cache-anchor layer.

`docs/plans/qwen3.6-current-decode-route-profile.json` profiles the generated
decode routes for raw France, tool JSON, raw fox, and raw code against the K192
resident pack. Mean unique experts per layer were about 31.6, 40.2, 31.5, and
36.7 respectively, and the mean experts needed for 90% route mass ranged from
about 22.1 to 27.6. The largest missing-mass layers are prompt-specific: raw
France peaks at layers 35/18/28, tool JSON at 21/18/1, raw fox at 2/3/39, and
raw code at 1/0/34. The top K192-missing slots by decode mass include `21:171`,
`20:183`, `7:125`, `5:102`, and `14:104`; most appear in only one or two traces,
so they are exact fallback/cache targets, not global pruning candidates.

`docs/plans/qwen3.6-current-hot-missing-matrix-card.json` inspects those five
top missing slots directly from the q4 MLX tensors. They are high-entropy q4
payloads, about 3.71-3.72 bits, with 1,769,472 bytes per slot. Rank-128 keeps
only about 43-52% projection energy, and rank-256 keeps about 71-77%. Some
16x64 blocks have low RMS, especially `7:125`, but the policy rows still block
pruning or require fidelity evidence. Treat these as exact fallback/cache
targets before any low-rank or block-sparse experiment.

`docs/plans/qwen3.6-current-hot-missing-policy-check.json` applies the current
ledger to `21:171`, `20:183`, `7:125`, `5:102`, `14:104`, and the earlier
high-reuse `30:223`. All six return `blocked_for_pruning` under
`cache_prefetch_signal`. That is the intended action: keep them as exact
fallback/cache or prefetch leads, not static pruning or low-rank approvals.

`docs/plans/qwen3.6-tool-json-layer7-expert125-decode-ablation-compare.json`
adds the local-source decode ablation for the highest-mass `7:125` tool-JSON
slot. Dropping it during generated-token feedback preserved the same 12-token
JSON prefix, but skipped 11 selected uses, 9 top-1 uses, summed route weight
about 3.703, and moved selected-token scores by up to about 0.600. That is
strong enough to keep it as an exact cache/prefetch lead and too weak/narrow to
approve pruning.

`docs/plans/qwen3.6-tool-json-layer20-expert183-decode-ablation-compare.json`
adds the matching local-source decode ablation for the shared hot-missing
`20:183` slot. Dropping it preserved the same 12-token JSON prefix, skipped 9
selected uses, 8 top-1 uses, summed route weight about 2.460, and moved
selected-token scores by up to about 0.371. This is another cache/prefetch lead,
not a pruning result.

`docs/plans/qwen3.6-tool-json-layer5-expert102-decode-ablation-compare.json`
adds the same decode ablation for `5:102`. Dropping it preserved the same
12-token JSON prefix, skipped 8 selected uses, 5 top-1 uses, summed route weight
about 2.292, and moved selected-token scores by up to about 0.421. This keeps it
in the exact cache/circuit bucket.

`docs/plans/qwen3.6-tool-json-layer14-expert104-decode-ablation-compare.json`
adds the matching local-source decode ablation for `14:104`. Dropping it
preserved the same 12-token JSON prefix, skipped 3 selected uses, summed route
weight about 0.485, and moved selected-token scores by up to about 0.066. This
is useful as exact fallback/cache evidence only while the teacher gate is closed.

`docs/plans/qwen3.6-action-gate-cache-coverage.json` maps all 10 action-gate
slots onto the existing route-floor schedules. `22:181`, `31:8`, `20:183`,
`14:104`, `5:102`, `7:125`, `21:171`, and `30:223` appear as exact source
fallback schedule entries in at least one trace. `39:110` and `26:61` appear as
packed resident schedule entries. In the raw-France pinned-prefetch trace,
`14:104`, `20:183`, `22:181`, and `31:8` were pinned in the final q4 cache with
zero evictions. This confirms the correct runtime treatment is cache/schedule
coverage, not approximation.

`docs/plans/qwen3.6-current-cache-priority-plan.json` reduces that coverage into
an exact-cache priority plan for the MLX q4 runtime. The protected tier is
`22:181` and `31:8`; the source-fallback/prefetch tier is `7:125`, `20:183`,
`21:171`, `5:102`, `14:104`, and `30:223`; the packed-resident tier is `39:110`
and `26:61`. At the measured 1,769,472-byte q4 slot size, all 10 action-gate
slots are only about 16.875 MiB, so they are cheap pin/prefetch hints. They are
not pruning, low-rank, or static-pack approvals.

`docs/plans/qwen3.6-cache-priority-plan-runtime-smoke.json` exercises that plan
through `tools/qwen_sparse_cached_generate.py` on the raw France prompt. The
runner loaded all 10 selected exact slots into the existing q4 caches, pinned 8
source slots and 2 packed slots, generated ` Paris`, and stayed under the 8 GiB
guard at 1,456,717,824 bytes RSS. The artifact still reports
`compression_allowed=false`.

`docs/plans/qwen3.6-cache-priority-plan-runtime-compare.json` compares that run
against the same one-token smoke without the priority preload. The generated
token is unchanged, but under the small 128 MiB source / 16 MiB packed cache
budget the priority preload adds 25 source q4 misses, 25 source evictions, 2
packed misses, and 2 packed evictions. Treat the plan as exact protected-slot
pinning and circuit-cache guidance, not as a proven speed default.

`docs/plans/qwen3.6-cache-priority-plan-3tok-cache256-32-compare.json` repeats
the comparison for three generated tokens with a 256 MiB source / 32 MiB packed
cache. Output is still unchanged, `The capital of France is Paris, a`, and this
single run is about 4.7 seconds faster with priority preloading. It also raises
RSS by about 96 MB and still adds 3 source misses/evictions plus 2 packed
misses/evictions. This is useful conditional evidence, not a default policy.

`docs/plans/qwen3.6-cache-priority-plan-raw-fox-3tok-cache256-32-compare.json`
adds the same check on `The quick brown fox`. Output is unchanged,
`The quick brown fox jumps over the`, and the priority run is about 3.65 seconds
faster in this single run. It costs about 30 MB extra RSS, 8 extra exact source
loads, and 2 extra packed loads/evictions. This keeps priority loading
prompt/profile-gated.

`docs/plans/qwen3.6-cache-priority-plan-raw-arithmetic-3tok-cache256-32-compare.json`
is the negative control. Output is unchanged but still locally wrong,
`2 + 2 = 5 is`; priority preloading is about 1.14 seconds slower and adds 10
source misses/evictions plus 2 packed misses/evictions. This confirms the
priority list must stay prompt/profile-gated rather than automatic.

`docs/plans/qwen3.6-cache-priority-cross-prompt-summary.json` summarizes the
three 3-token checks. All outputs are preserved and all runs stay under 8 GiB.
Priority loading is faster in 2 cases and slower in 1, while cache pressure
still rises overall: +21 source misses, +13 source evictions, +6 packed misses,
and +6 packed evictions. The current decision is exact protected-slot pinning
only, not default cache policy.

`docs/plans/qwen3.6-cache-priority-slot-use-summary.json` mines the generated
step `last_token_routes` from those priority runs. In that partial decode view,
only raw France uses the priority slots: `20:183`, `14:104`, `31:8`, `22:181`,
and `5:102`. The other priority slots are not seen in the logged decode route
states. This is not enough to prune them, because prompt prefill is not fully
covered, but it does rule out treating all 10 slots as a universal resident
core.

`docs/plans/qwen3.6-cache-priority-decode-seen-plan.json` keeps only those 5
logged decode slots. In
`docs/plans/qwen3.6-cache-priority-decode-seen-raw-france-3tok-compare.json`,
the reduced plan preserves `The capital of France is Paris, a`, is faster than
both the no-priority and full-priority runs in this single check, lowers RSS
versus both, and avoids the full plan's extra source/packed misses and
evictions. Treat it as prompt-specific exact pinning evidence only.

`docs/plans/qwen3.6-cache-priority-decode-seen-cross-prompt-summary.json` repeats
that reduced-plan comparison across raw France, raw fox, and raw arithmetic.
The reduced 5-slot source-only plan preserves all outputs, is faster than both
baseline and full priority in all three single-run checks, avoids packed-cache
pressure, and stays below 1.65 GB RSS. It is the current best exact pinning
hint, still gated by prompt/profile because it comes from logged decode routes.

`docs/plans/qwen3.6-cache-priority-decode-seen-nativeq4-raw-france-8tok-compare.json`
extends the reduced-plan check to 8 generated raw-France tokens. The output is
unchanged, `The capital of France is Paris, a city renowned for its iconic`.
The reduced plan is only about 0.63 seconds faster than no-priority native q4,
with the same q4 miss/eviction counts and about 78 MB higher RSS. It is useful
as a tiny exact pinning hint, not a speed policy.

`docs/plans/qwen3.6-cache-priority-decode-seen-unknown-once-3tok-compare.json`
checks the same reduced plan on the unknown prompt `Once upon a time`. The
3-token suffix stays `, there was`. The plan inserts the 5 exact source-q4
priority slots, increasing misses from 124 to 129 with zero evictions; wall time
improved in this one run, but that is not enough to call it a general cache
policy. `docs/plans/qwen3.6-cache-priority-decode-seen-unknown-route-use-summary.json`
shows that none of the five priority slots fired in the unknown prompt's
generated-step routes, so the extra loaded slots are not a universal resident
core signal. This keeps the five slots prompt/profile-gated.

`docs/plans/qwen3.6-cache-priority-decode-seen-matrix-route-card.json` is the
compact interpretability card for the reduced 5-slot plan. It covers
`22:181`, `31:8`, `20:183`, `5:102`, and `14:104`, totaling 8.4375 MiB of
exact q4 payload. All rows remain `compression_approved=false`: q4 code entropy
is high, zero-code occupancy is only about 1.9%, and rank-128/rank-256 energy is
too weak to justify low-rank replacement. The only compression-shaped hint is
per-projection block sparsity for parts of `5:102` and `14:104`, and that stays
behind the trusted-teacher and sparse-fidelity gates.

`docs/plans/qwen3.6-runtime-benchmark-prompts.jsonl` is the standard prompt set
for the next runtime comparisons. `tools/qwen_sparse_cached_generate.py
--benchmark-file` runs each row through the same exact cached sparse path and
summarizes wall time, RSS, cache stats, token IDs, and tokens/sec. Use this
before more cache-policy sweeps; it is still exact-runtime evidence, not
compression.
`docs/plans/qwen3.6-runtime-benchmark-smoke.json` verifies that benchmark mode
executes real prompts under the 8 GiB guard: raw France generated ` Paris`,
unknown prose generated `,`, max RSS was 1,768,636,416 bytes, and
`compression_candidate=false`.

`docs/plans/qwen3.6-runtime-profile-native-breakdown-raw-france-1tok.json` adds
the first compact native breakdown for exact cached sparse generation. It ran
raw France for one generated token with native q4 experts and exact top-8 source
fallback. The run executed 1,920 selected expert slots exactly: 1,585 packed and
335 source fallback. Sparse MoE took about 15.88s: about 1.06s norm/router/top-k,
11.30s routed loop, 2.91s shared expert, and 0.59s shared gate. Fused native q4
expert calls took only about 0.84s inside the routed loop. The next speed target
is therefore layer-level MoE fusion and overhead reduction around routing,
source/cache loads, shared expert work, and Python dispatch.

`docs/plans/qwen3.6-known-prompt-shared-core-cache-plan.json` turns the
shared-all slots into a protected resident-core budget ladder. The complete
shared core is 365 exact q4 slots / 615.9375 MiB. A 256 MiB tier keeps 151
slots and covers about 79.9% of shared-slot route weight. Even the complete
shared core covers only about 18.9% of total route weight across the active
union, so it is a useful cache hint but not a static pruning basis.

`docs/plans/qwen3.6-shared-core-residual-schedule-budget-plan.json` recomputes
each prompt-local schedule after reserving shared-core slots. No-core scheduling
needs the current max rounded cache budget of 3,072 MiB. A tiny 64 MiB protected
core is the best rounded-budget candidate at 2,880 MiB configured, but raw live
memory rises slightly. The generator now has an opt-in
`--shared-core-plan --shared-core-budget-mb` hook that preloads/pins those
anchors inside the existing source/packed q4 caches and filters them out of
scheduled load/evict rows. Runtime smoke
`docs/plans/qwen3.6-shared-core64-auto-schedule-raw-france-8tok.json`
preserved the exact raw-France 8-token output and stayed under 8 GiB at
3,803,856,896 bytes RSS. It protected 37 packed slots and skipped 37 scheduled
packed loads/evictions, but wall time worsened from 14.40 s to 21.83 s on a
single prompt. The suite runner `tools/qwen_sparse_cached_generate_suite.py`
then tested two scheduled prompts in one process. Schedule-only artifact
`docs/plans/qwen3.6-suite-raw-france-fox-schedule-only.json` and shared-core
artifact `docs/plans/qwen3.6-suite-raw-france-fox-shared-core64.json`
preserved exact token IDs for both prompts. With the 64 MiB shared core, the
second prompt hit all 37 shared anchors, total wall time improved from 35.09 s
to 30.65 s, and peak RSS rose from 3,909,206,016 to 4,106,797,056 bytes. This
supports shared-core as an opt-in repeated-prompt cache, not a default static
pruning or compression path.

The full active known-prompt suite then ran raw-France, tool-JSON, raw-fox, and
raw-code-add in one process. Compare artifact
`docs/plans/qwen3.6-suite-known4-shared-core64-compare.json` shows exact token
IDs/text matched for all four prompts. Shared-core stayed under 8 GiB and
improved total wall time only slightly, from 100.20 s to 98.79 s, while peak
RSS rose from 5,079,138,304 to 5,503,188,992 bytes. All prompts after the
first hit the 37 protected shared anchors. That is real cache reuse, but not
enough to make shared-core the default.

`docs/plans/qwen3.6-known-prompt-route-context-cards.json` adds token/phase
cards for the top active slots from that overlap report. The top shared-all
slots look like broad word-route anchors in the trace, led by layer 38 expert
209 and layer 21 expert 95. Prompt-exclusive cards separate by prompt family:
code slots fire around `def`/`add`/punctuation, fox and France slots fire on
generated word continuation, and tool-JSON slots fire around instruction,
newline, and punctuation contexts. These labels are trace summaries only, not
causal circuit claims.

`docs/plans/qwen3.6-feedback-expert-ablation-summary.json` adds the first
causal feedback check. Five single-expert generated-feedback ablations,
including shared `7:245`, France `6:100`, fox `17:71`, code `16:172`, and
tool-JSON `21:20`, all preserved the 8-token greedy path. Four prompt-exclusive
top-4 bundles were then tested. France top-4 `6:100,12:3,22:181,21:0` changed
only token 8 from `iconic` to `rich`; fox, code, and tool-JSON top-4 bundles
preserved their token IDs. All probes stayed under 8 GiB. This shows the
route-card labels need causal filtering: frequent firing can be redundant, but
small bundled circuits can steer later word choice.

`docs/plans/qwen3.6-prefill-vs-feedback-france-top4-ablation.json` checks the
same France top-4 bundle during prompt prefill. Prefill-only ablation skipped
14 expert calls with about 2.32 total routed mass and preserved the exact
8-token output. The feedback-only version of the same bundle changes token 8.
So this route group is phase-sensitive: the generated feedback pass is causal
for the later adjective choice, while prompt-prefill firing is redundant in
this short greedy run.

`docs/plans/qwen3.6-feedback-ablation-drift-raw-france-top4.json` adds hidden
and logit drift to that feedback ablation. The hidden trajectory diverges well
before the greedy token changes: max per-step hidden rel L2 is 0.0736, while
top-20 overlap remains at least 0.95 and top-256 JS remains below 0.0036. The
first token difference is still step 8, where the baseline `iconic` score under
ablation is about 0.312 lower and `rich` wins. This is a better causal gate
than token equality alone.

`docs/plans/qwen3.6-feedback-top4-ablation-drift-summary.json` applies the
same drift gate to all four prompt-exclusive top-4 feedback bundles. The three
token-preserving bundles still move hidden state too much for pruning: max
hidden rel L2 is 0.1693 for fox, 0.1276 for code, and 0.1596 for tool-JSON,
with top-20 overlap dropping to 0.85 on fox and code. A smaller single-expert
check, `docs/plans/qwen3.6-feedback-single-ablation-drift-summary.json`, drops
shared raw-France `7:245`; it preserves tokens with 3 skipped calls and only
0.274 routed mass, but hidden rel L2 still reaches 0.0515. So the current
causal evidence supports interpretation, not pruning.

`docs/plans/qwen3.6-france-top4-single-expert-drift-decomposition.json`
decomposes the France top-4 bundle. Expert `22:181` is individually causal for
the visible adjective choice: dropping it alone changes token 8 from `iconic`
to `rich` and lowers the baseline token score by about 0.322. The other
members, `6:100`, `12:3`, and `21:0`, preserve greedy tokens alone but still
move hidden state. This turns the earlier bundle result into a concrete circuit
hypothesis: `22:181` steers the late France-continuation adjective, while the
other three experts shape the trajectory without owning the final greedy flip.

`docs/plans/qwen3.6-france-e181-circuit-summary.json` then inspects that expert
as a contribution. On the ` its` token, layer 22 routes expert `181` at rank 1
with weight about 0.258. At the layer-22 logit lens, adding this expert raises
` iconic` by about 0.0619 and lowers ` rich` by about 0.0118; its direct
projection is weak but points `iconic` over `rich` by about 0.0118. The later
closed-loop score movement is much larger, about -0.322 on the baseline token
when the expert is dropped, so downstream layers amplify a small steering
direction.

`docs/plans/qwen3.6-france-e181-downstream-amplification-summary.json` traces
that amplification from layers 22-39. Removing only the last-token contribution
from `22:181` changes the final source top-1 from ` iconic` to ` rich`. The
first large `iconic-rich` margin loss is already visible at layer 22 post-layer
(-0.353). The largest margin losses are later, especially layer 26 post-layer
(-0.784), layer 27 post-mixer (-0.801), and layers 31-32. This localizes the
amplification to mid/late downstream layers rather than the expert projection
alone.

`docs/plans/qwen3.6-france-e181-layer26-amplifier-summary.json` zooms in on
layer 26. The post-mixer `iconic-rich` margin is already lower by about -0.458
after dropping `22:181`; after the layer-26 MoE it is lower by about -0.784, so
that MoE adds roughly -0.326 extra loss. The route is mostly stable, 7/8
overlap, but the changed slot matters: baseline expert `135` is replaced by
drop expert `70`. Direct projections show `135` leans `iconic` over `rich`
(+0.0086), while `70` leans the other way (-0.0051). This is the first concrete
downstream route substitution in the circuit.

`docs/plans/qwen3.6-france-e181-layer27-amplifier-summary.json` shows the next
stage behaves differently. Layer 27 post-mixer has the largest observed margin
loss, about -0.801, but the layer-27 MoE reduces that loss to about -0.597. The
route set is unchanged, 8/8 overlap, and expert `27` remains the strongest
direct `iconic`-over-`rich` contributor. So layer 27's routed experts are
partly corrective; the damaging amplification is in the mixer/input state.

`docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-1tok-smoke.json`
proves the generator can now select the right route schedule from the prompt.
`--auto-schedule-cache-policy` selected `raw_france_8tok` and reproduced the
known first token. Unknown prompts fail closed instead of reusing the wrong route
schedule.

`docs/plans/qwen3.6-auto-schedule-cache-policy-tool-json-compare.json` extends
that proof to the harder structured prompt. Auto-selection chose
`tool_json_no_thinking_12tok`, preserved the full 12-token route timeline, and
used the same source512 + packed2560 exact schedule as the explicit run.

`docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-compare.json` closes
the same loop for raw-France. Auto-selection chose `raw_france_8tok`, preserved
the full 8-token route timeline, and used source256 + packed1024.

`docs/plans/qwen3.6-auto-schedule-cache-policy-raw-fox-lowbit-linear-cache1536-compare.json`
adds the raw-fox prompt to the exact auto-schedule path. Auto-selection chose
`raw_fox_8tok`, used source256 + packed1024, preserved
`The quick brown fox jumps over the lazy dog.\nThe`, matched generated token
IDs and all top-8 route expert IDs, and stayed under the 8 GiB guard at about
3.90 GB RSS. Wall time moved from about 23.64 s in the unscheduled exact trace
to about 16.71 s with scheduled source/packed residency and the 1536 MiB
low-bit qlinear cache.

`docs/plans/qwen3.6-auto-schedule-cache-policy-raw-code-add-lowbit-linear-cache1536-compare.json`
adds the raw-code prompt to the same exact auto-schedule path. Auto-selection
chose `raw_code_add_8tok`, used source512 + packed1536, preserved
`def add(a, b):\n    return a + b\n\ndef subtract(a,`, matched generated token
IDs and all top-8 route expert IDs, and stayed under the 8 GiB guard at about
4.49 GB RSS. Wall time moved from about 28.94 s in the unscheduled exact trace
to about 19.28 s with scheduled source/packed residency and the 1536 MiB
low-bit qlinear cache.

`docs/plans/qwen3.6-route-timeline-cache-floor-raw-arithmetic-control-summary.json`
is kept separately as a source-quality control. The current exact native-lowbit
trace preserves the local wrong output `2 + 2 = 5 is a famous example of a
mathematical`, with source119.8125 MiB and packed757.6875 MiB live floors. This
is useful for studying route/cache behavior on a failure case, but it is not in
the default auto-schedule table.

`docs/plans/qwen3.6-four-prompt-decode-route-working-set-summary.json` combines
raw France, tool-JSON, raw fox, and the arithmetic-control decode routes. The
36 generated tokens make 11,520 routed calls over 3,788 unique layer/expert
slots. Only 62 slots appear in all four traces, and K192 already covers 58 of
those shared slots. The union still has 708 K192-missing slots, about 1,194.75
MiB of q4 payload. This is the useful compression lesson for now: shared hot
slots are a small cache hint, not a pruning basis; prompt-local exact schedules
carry most of the working set.

`docs/plans/qwen3.6-route-timeline-cache-floor-four-prompt-with-control-summary.json`
adds arithmetic-control to the full route-timeline floor view. The max live
floors stay source384.75 MiB and packed2333.8125 MiB, still set by tool-JSON,
so adding the control prompt does not change the current known-prompt memory
budget.

`docs/plans/qwen3.6-four-prompt-per-layer-route-compression-readiness.json`
breaks the same four traces down by layer across full prompt+decode timelines.
The union is 5,751 layer/expert slots, and only 495 slots, about 8.6%, are
shared by all four traces. K192 misses 1,038 union slots, about 1,751.625 MiB
of q4 payload. The largest layer unions are early layers 0-4; layers 0 and 1
each miss 47 union slots, about 79.3125 MiB. Even the strongest shared-fraction
layers are modest: layer 8 shares 16/111 slots, layer 18 shares 17/123, and
layer 17 shares 16/127. This is a cache-readiness map, not a compression gate.

`docs/plans/qwen3.6-hot-missing-expert-q4-matrix-stats.json` checks the actual
q4 payloads for 5 shared-hot resident experts and 8 hot K192-missing experts.
Each routed expert is 1,769,472 bytes q4 versus 12,582,912 bytes dequantized
fp32, about 7.11x smaller. Shared and missing experts have similar q4 code
entropy, about 3.70-3.72 bits, and only about 1.9% zero-code nibbles. No sampled
16x64 dequantized block has max abs below 1e-3. Loose low-energy blocks exist,
but exact zero-block sparsity does not; block-sparse compression remains an
approximate, fidelity-gated experiment.

`docs/plans/qwen3.6-hot-missing-expert-lowrank-energy.json` runs SVD energy on
the same sampled experts. Rank-128 is 31.25% of dense projection parameters but
captures only about 46-54% mean Frobenius energy across sampled projections,
with relative Frobenius error about 0.68-0.73. Rank-256 reaches about 73-78%
mean energy, still not an exact substitute. Low-rank replacement is therefore
only a future cold/off-cache fallback candidate after fidelity gates, not a
safe hot-route compression rule.

`docs/plans/qwen3.6-cross-prompt-top-expert-route-presence.json` turns the top
shared-hot and missing-hot slots into token-level route-presence rows. The 5
shared-hot resident slots all appear in all four full timelines, with 271 uses
and summed route weight about 56.30. Layer 38 expert 209 and layer 21 expert 95
are the strongest broad anchors. The 8 missing-hot slots are different: only
layer 35 expert 152 appears in all four prompts, while layer 21 expert 171 is a
tool-JSON-specific driver with 18 full-timeline uses and summed route weight
about 5.91. This is exactly why cache policy can keep shared anchors resident
but must still load prompt-specific missing experts on demand.

`docs/plans/qwen3.6-cross-prompt-top-expert-route-cards.json` adds token-class
context to those same slots. Four of five shared-hot resident slots look like
broad word-route anchors by this route-context heuristic. Layer 38 expert 209
fires strongly on broad text and role/punctuation contexts; layer 21 expert 95
fires broadly on word continuations such as raw fox and raw France tokens. The
missing side is narrower: layer 21 expert 171 is dominated by tool-JSON tokens
such as `location`, quotes, commas, and JSON spacing; layer 7 expert 125 is
also mostly tool/JSON/whitespace context. These are labels for navigation and
future ablation targets, not semantic proof.

`docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-timing-summary.json`
shows the next bottleneck. Exact routing is preserved, but the timed run spends
about 10.89 s loading scheduled packed q4 slots, 3.85 s loading scheduled source
q4 slots, 13.95 s in linear mixers, and 10.05 s in sparse MoE. Further runtime
work should target q4 load batching/prefetch and mixer kernels before more K
selection work.

`docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-batched-packed-load-timing-compare.json`
records the first q4 load-path improvement. Packed schedule loads are now
batched by safetensors shard for each schedule row. The raw-France auto-schedule
run preserved the same text, token IDs, token scores, and route timeline as the
baseline, while `packed_cache_schedule.before` fell from about 10.89 s to about
7.84 s and wall time fell from about 45.57 s to about 42.52 s. The schedule
still loaded the same 1,585 packed slots and served the same 3,272 packed hits;
this is a lower-overhead exact loading path, not a compression result.

`docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-batched-source-packed-load-timing-compare.json`
adds the same handle-reuse idea for scheduled source fallback slots. The
raw-France run again preserved the exact route timeline and generated tokens.
`source_cache_schedule.before` fell from about 3.85 s in the original timed run
to about 1.09 s, and wall time fell to about 40.76 s. Packed schedule timing was
noisy in this run, about 9.81 s, but still below the original unbatched
baseline. This leaves linear mixers and packed/source I/O as the next practical
runtime targets; no pruning claim changes.

`docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-persistent-packed-handles-compare.json`
records a rejected packed-I/O variant. Keeping all 40 packed safetensors shard
handles open across the run preserved exact output and reduced packed load time
to about 8.53 s, but raised RSS by about 2.47 GiB and regressed wall time to
about 41.66 s. Do not make that the default under the 8 GB target.

`docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-native-lowbit-linear-compare.json`
and
`docs/plans/qwen3.6-auto-schedule-cache-policy-tool-json-native-lowbit-linear-compare.json`
record the current fastest exact local runtime path. Mixer projections are q8,
so the useful native path is low-bit qlinear, not q4-only qlinear. It preserves
generated token IDs and top-8 route expert IDs on both measured prompts. Raw
France improves from about 40.76 s to about 24.28 s; tool-JSON improves from
about 138.30 s to about 84.56 s. Score and route-weight deltas are float-noise
scale, so this is now enabled by known-prompt `--auto-schedule-cache-policy`.
The trusted-teacher and compression gates do not change.

`docs/plans/qwen3.6-auto-schedule-cache-policy-lowbit-linear-cache1536-summary.json`
updates that fastest path with a 1536 MiB packed qlinear cache. It stores 310
packed q4/q8 qlinear payloads, about 1.50 GB, and does not store dequantized
matrices. Raw France improves again to about 14.40 s at 3.93 GB RSS; tool-JSON
improves to about 48.00 s at 5.42 GB RSS; raw fox runs in about 16.71 s at
3.90 GB RSS; raw-code-add runs in about 19.28 s at 4.49 GB RSS. The generated
token IDs and top-8 route expert IDs still match the native-lowbit baseline
for all four known prompts. This is now part of the known-prompt auto schedule
policy, still as exact local runtime work only.

`docs/plans/qwen3.6-auto-schedule-cache-policy-raw-france-native-lowbit-head-compare.json`
records a rejected logits variant. Native q8 `lm_head` chunks reduced logits
time on raw France, but the complete run slowed down. Keep
`--native-lowbit-head` as an experiment flag only; the current default still
uses the streamed Torch dequant/matmul head.

## Circuit Notes

For the answer-token trace, `Paris` becomes strong late: rank 2 by layer 35 and
rank 1 after the layer-39 mixer before the final MoE sharpens it. Dropping the
layer-39 routed expert 110 kept `Paris` top with about a 0.81 score loss, while
dropping the layer-39 shared expert cost about 10.19 score points. That makes
the shared expert protected.

For the earlier no-thinking chat punctuation trace, layer-39 shared expert was
causal for the punctuation top token. Removing it changed the top token and
only weakly improved `Paris`. Shared experts are therefore not optional
bookkeeping; they are part of the active circuit.

For the raw-France adjective circuit, layer-22 expert `181` is a causal local
source feature for `iconic` over `rich`, but the later amplification is not a
simple layer-27 expert story. `docs/plans/qwen3.6-france-e181-layer27-attn-head-summary.json`
shows that the layer-27 `iconic-rich` margin loss is already present in the
residual state entering full attention, about -0.784 after dropping `22:181`.
The layer-27 attention output itself is reconstructed to below 4e-7 max error
and its summed direct projection moves only about +0.003 toward `iconic`. So
the layer-27 routed experts and attention output are corrective or near-neutral
in this probe; the harmful signal is inherited state from earlier layers,
especially the layer-26/post-layer boundary.

`docs/plans/qwen3.6-france-e181-layer26-moe-margin-ledger.json` narrows that
boundary. Layer 26 receives a post-mixer margin gap of about -0.458 after the
layer-22 drop. Its shared expert effect slightly offsets the gap, about +0.064,
but routed expert recovery is about -0.390 worse than baseline, ending at the
same -0.784 gap that layer 27 receives. The route swap is `135 -> 70`; treat it
as a causal lead, not a standalone pruning rule.

`docs/plans/qwen3.6-france-e181-margin-propagation-ledger.json` gives the
whole layer-22..39 propagation ledger. The largest damaging transforms are
layer-22 MoE, layer-26 MoE, and layer-31 MoE. The strongest compensator is
layer-27 MoE, about +0.204, which matches the head attribution result: layer 27
inherits a damaged state and then partly repairs it. The final `iconic-rich`
margin delta is only about -0.160, but the original final margin is small
enough that this flips the top token.

`docs/plans/qwen3.6-france-e181-layer31-moe-margin-ledger.json` traces the
third damaging MoE. Layer 31 has the same routed expert IDs in baseline and
drop, so the loss is not a route-closure problem. It enters with the margin
already lower by about -0.489, then routed recovery is about -0.186 worse.
Expert `8` is the strongest direct `rich`-leaning contributor in both runs;
expert `216` is the clearest changed `iconic` support, dropping from about
+0.0121 to +0.0022 direct `iconic-rich`.

`docs/plans/qwen3.6-france-e181-layer31-contrib-vector-drift.json` confirms
that same-route expert outputs can still rotate sharply when the input state
changes. Experts `70`, `197`, and `94` have the largest contribution-vector
drifts, with near-zero or negative baseline/drop cosines. Expert `8` is
vector-stable but remains `rich`-leaning. This is another reason static route
presence is not enough for compression; input-state fidelity still matters.

`docs/plans/qwen3.6-france-layer31-e8-rescue-ablation-summary.json` tests that
`rich`-leaning expert directly. Dropping `31:8` alone improves the final
`iconic-rich` margin, and dropping `22:181,31:8` together restores `iconic` as
top-1 for this prompt. This is useful causal evidence about competing local
features, but it is not pruning approval: expert `8` may support other prompts
or later tokens.

`docs/plans/qwen3.6-layer31-e8-cross-prompt-route-presence.json` checks that
caveat against saved route traces. Expert `31:8` appears 15 times across 114
checked positions, including raw France, tool JSON, chat decode, and the
France adjective probe. It is absent from the checked raw-fox, raw-code-add,
and arithmetic-control timelines. So the right policy is prompt-local causal
labeling plus exact cache/prefetch treatment, not global pruning.

`docs/plans/qwen3.6-current-expert-policy-ledger.json` is the current decision
table. It marks shared experts and exact-mode top-8 selected experts as
protected, route mass/frequency as cache-only signals, `31:8` as prompt-local
causal/cache-only, and low-weight batch pruning as prompt-gated only. The
default remains exact prompt-local scheduling with on-demand fallback until the
official teacher gate opens.

`tools/qwen_policy_check.py` is the machine-readable guard for this table. It
reports protected slots such as `22:181` and `31:8` as
`blocked_for_pruning`, prompt/teacher-gated slots such as `39:110` and
`26:61`, and unknown slots as requiring a fidelity gate. `--enforce-pruning`
exits nonzero for non-allowed candidates.

Cached sparse ablation runs now attach the same policy result as
`ablation_policy_check`, so interpretability drops cannot be confused with an
accepted pruning path.

`docs/plans/qwen3.6-ablation-policy-check-runtime-smoke.json` verifies that in
a real one-token cached sparse run: raw-France still generates ` Paris` under
the 8 GiB guard, while feedback drops of `22:181` and `31:8` are annotated as
`blocked_for_pruning`.

`docs/plans/qwen3.6-protected-expert-matrix-card.json` adds matrix-level
evidence for those same protected slots. Both look dense in the current q4
format: q4 code entropy is about 3.69-3.72 bits, zero-code fraction is about
1.9%, and rank-128 retains only about 50-57% projection energy. That makes
low-rank or block-sparse replacement a future gated experiment, not the default
for these causal slots.

`docs/plans/qwen3.6-protected-expert-circuit-card.json` is the compact
prompt-local circuit readout. Layer-22 expert `181` is the upstream top-1 route
that keeps `iconic` ahead of `rich`; layer-31 expert `8` is the later
rich-leaning counter-feature whose removal rescues `iconic` on this prompt. The
second fact is an interpretability result, not a global pruning rule.

`docs/plans/qwen3.6-gated-candidate-expert-matrix-card.json` applies the same
matrix card to gated candidates `39:110` and `26:61`. `39:110` has somewhat
better low-rank energy than the protected slots, but `26:61` does not; both
still have high q4 code entropy and remain prompt/teacher-gated only.

`docs/plans/qwen3.6-gated-candidate-compression-rank.json` keeps the next
experiments narrow: try `39:110` first for a low-rank approximation experiment,
and `26:61` first for a skip/post-use eviction experiment. This ranking does
not approve either compression path. The compact `26:61` card is
`docs/plans/qwen3.6-tool-json-layer26-expert61-candidate-card.json`. The
ranking artifact now embeds compact card summaries for both candidates so the
rank/order can be read without opening the larger source artifacts.

`docs/plans/qwen3.6-answer-paris-lowrank-layer39-expert110-r256.json`,
`docs/plans/qwen3.6-answer-paris-lowrank-layer39-expert110-r128.json`,
`docs/plans/qwen3.6-answer-paris-lowrank-layer39-expert110-r64.json`, and
`docs/plans/qwen3.6-answer-paris-lowrank-layer39-expert110-r32.json`, and
`docs/plans/qwen3.6-answer-paris-lowrank-layer39-expert110-r16.json` run that
first narrow low-rank probe. They replace only the last-token layer-39
expert-110 contribution with an SVD approximation on the chat-formatted Paris
answer prompt. `Paris` stays top-1 at all five ranks: score 34.8979 for rank
256, 34.7995 for rank 128, 34.7213 for rank 64, 34.4423 for rank 32, and
34.5728 for rank 16, versus 35.0791 baseline and 34.2657 for a full drop.
Rank 256 uses 62.5% of dense
projection parameters with about 34.8% relative contribution delta; rank 128
uses 31.25% with about 55.8% delta; rank 64 uses 15.625% with about 62.2% delta;
rank 32 uses 7.8125% with about 70.0% delta; rank 16 uses 3.90625% with about
79.4% delta. The score is non-monotonic between rank 16 and rank 32, so top-1
alone is not a reliable rank policy. This is local untrusted candidate evidence
only, not low-rank approval. The compact summary is
`docs/plans/qwen3.6-answer-paris-lowrank-layer39-expert110-rank-ladder-summary.json`.

`docs/plans/qwen3.6-current-circuit-ledger.json` is the compact current evidence
map. It links the raw-France `iconic` vs `rich` circuit, the complete tool-JSON
hot-cache ablation set, the late-lowweight100 cross-prompt gate, and the matrix
readouts. Its decision remains exact sparse MLX q4 execution and circuit tracing
under 8 GiB, with no pruning, low-rank replacement, or static pack approval until
the trusted-teacher gate passes.

`docs/plans/qwen3.6-runtime-hot-missing-extension256-plan.json` turns the
cross-trace K192-missing hotspot profile into a small exact extension pack plan:
151 recurring K192-missing slots, about 254.8 MiB of routed q4 payload, and
`compression_approved=false`. The extracted pack is
`generated_packs/qwen3.6-runtime-hot-missing-extension256-routed`, about 295 MiB
on disk because the current pack format also carries router tensors.

`docs/plans/qwen3.6-extension-pack-raw-france-8tok-compare.json` validates the
extension as an exact cache artifact on an 8-token raw-France run. Generated
tokens and text matched the baseline exactly, all 4,160 selected experts were
executed exactly, missing/skipped experts stayed at zero, and 446 selected slots
moved from source fallback to the extension pack. This is evidence for exact
hot-missing cache extension, not pruning or approximation.

`docs/plans/qwen3.6-extension-pack-32tok-lazyopen-cross-prompt-summary.json`
is the current 32-token extension matrix after lazy-opening extension shards
only on actual hits. Raw France, raw fox, raw arithmetic, and tool JSON all
preserve token IDs exactly and execute every selected expert exactly. Total
source fallback slots drop from 7,679 to 5,561; the extension serves 2,118
selected slots and opens 1,522 extension shard handles. Aggregate wall time
improves from about 239.35s baseline to 228.10s with the extension, but raw fox
still slows because it only hits 121 extension slots. This confirms exact
profile-gated cache plumbing, not pruning or approximation.

`docs/plans/qwen3.6-extension-pack-lazyopen-slot-use-summary.json` explains that
profile gate. The visible generated-state route rows hit 138 of the 151
extension slots, but usage is uneven: raw France has 1,211 visible hits, tool
JSON 360, raw fox 109, and arithmetic 51. The most common visible extension
slots are `9:0`, `29:232`, `35:152`, `7:94`, and `32:171`. Low-hit prompts
should keep using exact source fallback instead of paying extension-pack I/O.

`docs/plans/qwen3.6-extension-pack-profile-gate.json` converts that evidence
into a simple exact-runtime gate: enable the extension pack only when a measured
profile has at least a 30% extension-hit rate over baseline source-fallback
slots. It selects raw France and tool JSON, disables raw fox and arithmetic, and
defaults unknown prompts to no extension pack. This is a cache selection rule,
not a compression rule.

`tools/qwen_sparse_cached_generate.py --auto-extension-profile-gate` now applies
that exact gate at runtime by exact prompt match. The smoke
`docs/plans/qwen3.6-extension-pack-auto-profile-gate-raw-france-1tok-smoke.json`
selects the raw-France profile, enables the extension pack, generates `Paris`,
executes all selected experts exactly, and keeps missing/skipped experts at
zero under the 8 GiB guard.

The complementary smoke
`docs/plans/qwen3.6-extension-pack-auto-profile-gate-raw-fox-1tok-smoke.json`
selects raw fox, disables the extension pack, generates `jumps`, and still
executes every selected expert exactly with no missing/skipped experts. That
proves both branches of the exact gate are wired.

`docs/plans/qwen3.6-extension-pack-auto-profile-gate-32tok-expected-summary.json`
applies those gate decisions to the measured 32-token artifacts: extension for
raw France/tool JSON, no extension for raw fox/arithmetic. It preserves baseline
tokens and exact expert execution while improving measured aggregate wall time
from about 239.35s to 224.48s. The two-prompt benchmark smoke
`docs/plans/qwen3.6-extension-pack-auto-profile-gate-2prompt-1tok-benchmark-smoke.json`
also confirms benchmark rows expose the selected gate branch.

`docs/plans/qwen3.6-runtime-benchmark-7prompt-last-token-route-overlap.json`
summarizes the final generated-token route slice from the full seven-prompt
exact benchmark. Each case contributes 320 selected routed slots. The union is
1,920 layer/expert slots, about 3.24 GiB of q4 payload if all were cached
exactly. The current K192 pack covers 1,570 of those slots; the remaining 350
are exact source or extension fallback candidates, about 590.6 MiB q4. No slot
appears in all seven prompts. Only `16:130` appears in six prompts. Pairwise
overlap is also small: raw France vs arithmetic is the highest final-token
overlap at 64 shared slots, Jaccard about 0.111. This reinforces prompt-local
exact caching and does not approve global pruning.

`docs/plans/qwen3.6-last-token-sharedish-slot16-expert130-matrix-card.json`
inspects the only slot that appears in six of the seven final-token route
slices: layer 16 expert 130. The policy ledger has no slot-specific approval,
so the decision is `unknown_requires_fidelity_gate` and pruning is disallowed.
The router row is not especially high-norm: rank 204 of 256 by row norm, with
nearest router-row cosines around 0.62-0.69. The q4 codes are dense-looking:
entropy is about 3.69-3.70 bits across `down_proj`, `gate_proj`, and `up_proj`,
with only about 1.85% zero-code occupancy. Block sparsity is weak: 16x64
low-RMS block fractions are about 12.1% for down, 29.0% for gate, and 4.5% for
up. Low-rank energy is also not strong enough for an accepted replacement:
rank-128 keeps about 53.4-58.2% projection energy and rank-256 keeps about
78.7-80.5%. This makes `16:130` an exact cache/protection anchor, not a
compression candidate.

`docs/plans/qwen3.6-last-token-sharedish-top5-matrix-card.json` extends the
same readout to the five most reused final-token slots: `16:130`, `18:30`,
`26:54`, `20:72`, and `36:73`. The compact summary is
`docs/plans/qwen3.6-last-token-sharedish-top5-matrix-summary.json`. All five
are K192-resident and all five are still `unknown_requires_fidelity_gate`.
Across their 15 projections, q4 entropy spans about 3.687-3.723 bits and
zero-code occupancy stays around 1.85-1.90%, so the codebooks are dense-looking.
Rank-128 keeps only about 44.8-58.2% projection energy, and rank-256 keeps
about 72.4-80.5%. Some isolated 16x64 low-RMS blocks exist, especially in
`18:30` down projection, but the pattern is not enough to approve block-sparse
replacement. These slots are exact-cache/protection anchors only.

`docs/plans/qwen3.6-last-token-missing-top5-matrix-card.json` inspects the five
highest-mass K192-missing final-token slots: `16:231`, `21:9`, `14:104`,
`6:187`, and `29:232`. The compact summary is
`docs/plans/qwen3.6-last-token-missing-top5-matrix-summary.json`. These are
source/extension fallback candidates, not compression approvals. Four are
`unknown_requires_fidelity_gate`; `14:104` is already `blocked_for_pruning`.
The q4 codebooks are still dense-looking, with entropy about 3.707-3.723 bits
and zero-code occupancy about 1.87-1.90%. Low-rank energy remains weak:
rank-128 keeps about 43.6-56.4%, and rank-256 keeps about 71.7-79.0%. The
interesting signal is block-local: `14:104` and `6:187` have some projections
with high 16x64 low-RMS block fractions, so they are future block-sparse probe
leads after teacher parity, not accepted replacements now.

`docs/plans/qwen3.6-block-sparse-probe-plan.json` turns those two hints into a
future-only probe queue. Candidate projections are `14:104` down/up and
`6:187` up/down/gate. The gate remains `WAITING_FOR_GOLDEN_TEACHER`; the only
allowed work now is exact selected top-8 execution, exact cache observation, and
descriptive matrix analysis. Accepted block-sparse replacement, pruning, and
low-rank replacement remain blocked.

`docs/plans/qwen3.6-block-sparse-dryrun-estimate.json` sizes that queue without
changing runtime behavior. Under a hypothetical 16x64 BSR q4 layout, the two
high-priority projections (`14:104` down and `6:187` up) would be about 11.4%
of dense q4 projection payload. Across all six queued projections, the estimate
is about 39.8%. This is only a storage model for later teacher-gated probes;
low-RMS blocks are not exact zero blocks and no replacement is approved.

## Current Gate

The route-firing evidence supports prompt-local exact sparse execution with
on-demand expert loading. It does not yet support compression. The next required
step is still:

```bash
python3 tools/qwen_compare_source_to_golden.py \
  --local-dir /Users/<user>/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/snapshots/6700c3e5bdeb050a379c8d2a4133f43f3647f20f \
  --golden-dir golden/qwen3.6-official \
  --rmsnorm-mode plain \
  --enforce
```

Until that passes, the correct label is `LOCAL_SOURCE_OK_UNTRUSTED` plus
`SPARSE_OK_AGAINST_LOCAL_SOURCE`.
