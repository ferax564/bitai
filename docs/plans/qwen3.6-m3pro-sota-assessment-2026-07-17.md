# Qwen3.6 M3 Pro Result vs Public State of the Art

Date: 2026-07-17

## Verdict

The 10 token/s objective is achieved for the measured warm same-route case,
but this is not an absolute throughput record. The defensible claim is narrower
and more useful: this is BitAi's best memory-constrained Apple-Silicon result,
running Qwen3.6-35B-A3B on an 18 GB, 14-GPU-core M3 Pro with every selected
source-q4 expert preserved.

No public benchmark found is apples-to-apples on model revision, quantization,
hardware, prompt length, cache state, and timing definition. Public results
therefore position this work; they do not establish a leaderboard rank.

## Local Result

The checked-in three-process artifact records:

- 22.51 token/s median warm same-route inter-output throughput;
- 11.85 token/s median for the timed warm request including re-prefill, but
  excluding startup and the prompt-specific cold fill;
- 10.85-13.37 seconds for the initial prompt-specific fill;
- 6.26 GiB maximum MLX Metal allocation and 7.86 GiB maximum observed process
  RSS (8.44 decimal GB), reported separately because Apple unified-memory
  accounting can overlap;
- 8 / 8 saved local-reference greedy token IDs in all runs, stable within-MLX
  route hash, zero measured cache misses, and no selected expert dropped.

This is one five-token prompt followed by eight returned tokens. It does not
prove unseen-prompt throughput, cross-runtime route parity, bit-exact logits,
trusted-teacher parity, or model quality. The source checkpoint remains about
20.15 GiB on disk; this is selective residency and paging, not compression.
The 7.86 GiB RSS observation is below 8 GiB but above a strict 8 GB decimal
budget and leaves too little operational headroom for a busy 18 GB Mac. Treat
the 4,000 MiB expert-cache configuration as an explicit performance profile,
never run several copies concurrently, and use the cacheless default for
constrained work.

Source: [local benchmark artifact](qwen3.6-m3pro-mlx-sparse-10tps.json).

## Strict-8-GB Comparisons on the Same M3 Pro

The most relevant public baselines are smaller 4-bit models whose project-hosted
oMLX artifacts report less than 8 GB peak memory on the same 14-GPU-core M3 Pro.
They are still not exact protocol matches: their numbers use 1k/4k prompts,
whereas BitAi's decode result is a five-token, same-route resident case.

| Model/runtime | PP at 1k | TG at 4k | Peak at 4k | Position versus BitAi TG |
|---|---:|---:|---:|---:|
| BitAi Qwen3.6-35B-A3B source-q4 paging | not measured comparably | 22.51 tok/s, narrow warm route | 6.26 GiB Metal; 8.44 GB RSS | outside strict 8 GB by 5.4% |
| oMLX Qwen3.5-9B q4 | 258.1 tok/s | 25.6 tok/s | 6.5 GB | BitAi is 87.9% |
| oMLX Qwen3.5-4B q4 | 484.5 tok/s | 43.0 tok/s | 4.2 GB | BitAi is 52.4% |
| oMLX Gemma-4-E4B-it q4 | 667.6 tok/s | 41.4 tok/s | 4.5 GB | BitAi is 54.4% |

Sources: [Qwen3.5-9B](https://omlx.ai/benchmarks/wvlf0emz),
[Qwen3.5-4B](https://omlx.ai/benchmarks/sigxc8ek), and
[Gemma-4-E4B-it](https://omlx.ai/benchmarks/m82eust8). These are oMLX community
artifacts hosted by the runtime project, not vendor-neutral audited results.

This changes the competitive conclusion. BitAi is not the throughput or memory
leader and the recorded performance profile does not meet a strict 8 GB RSS
budget. Its differentiator is that it can page a 35B-total / roughly 3B-active
MoE through a near-8-GiB process envelope while preserving every selected
source-q4 expert. Whether that larger total model delivers better quality than
the 4B/9B baselines is unmeasured and must not be inferred from parameter count.

Apple's upstream MLX-LM table provides a useful hardware upper bound, not a
same-Mac comparison: on an M4 Max 64 GB its Qwen3-4B q4 result is 1,622.27 PP
tok/s, 134.52 TG tok/s, and 3.35 GB using `p=2048, g=128`. See the
[official MLX-LM benchmark protocol and table](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/BENCHMARKS.md).

## Same-Model References Above 8 GB

| Runtime | Hardware and case | Decode/TG | Reported memory | Interpretation |
|---|---|---:|---:|---|
| BitAi | M3 Pro 14 GPU, 18 GB; 5-token prompt, 8-token warm same-route decode | 22.51 tok/s | 6.26 GiB peak Metal; 7.86 GiB peak RSS | Local narrow result |
| oMLX community artifact | M3 Pro 14 GPU, 36 GB; Qwen3.6-35B-A3B-UD q4, 4k context | 38.3 tok/s | 21.2 GB | Closest chip/model-family reference, but twice the RAM and a different workload |
| llama.cpp issue artifact | M1 Pro, 32 GB; Qwen3.6-35B-A3B Q4_K_M, 4k context, 64 greedy tokens | 26.23 tok/s | 21.6 GiB mapped model buffer | Different chip, format, runtime, and prompt |

The oMLX artifact also reports 36.5 token/s at 8k and 21.5 GB peak. It shows
that a more resident implementation is faster when enough memory is available,
but its reported footprint does not fit this 18 GB machine. The llama.cpp issue
is a user-submitted diagnostic rather than a controlled benchmark; it is useful
mainly as a second public scale reference. See the
[oMLX M3 Pro artifact](https://omlx.ai/benchmarks/9rvthxq5) and
[llama.cpp Qwen3.6 Apple-Metal issue](https://github.com/ggml-org/llama.cpp/issues/23011).

The result is consequently a promising memory/throughput Pareto point, not
throughput SOTA. A formal Pareto claim still needs the same benchmark protocol
run across BitAi, stock MLX, oMLX, and llama.cpp.

## Prefill Result and Rejected Optimizations

The runner now has a direct `--prefill-only` measurement. It follows MLX-LM's
fresh-KV prompt loop through the first-token argmax and stops before the decode
lookahead. This fixes the old five-token `stream_generate.prompt_tps` ambiguity:
the sparse runner's per-layer CPU synchronization could otherwise execute part
of the next decode step before the first response was yielded.

Under the constrained single-process profile (`expert-cache-mb=0`, no warmup,
5 GiB Metal/RSS acceptance limits):

| Local case | PP | Peak Metal | Peak RSS | Result |
|---|---:|---:|---:|---|
| Known 5-token prompt | 0.90 tok/s | 2.80 GiB | 2.50 GiB | first token matched; top-8 complete |
| Deterministic 65-token diagnostic | 3.93 tok/s | 3.18 GiB | 4.22 GiB | retained baseline |
| Full-layer slab candidate, 65 tokens | 2.25 tok/s | 3.26 GiB | 6.37 GiB | rejected: slower and unsafe headroom |
| Selective range-batch candidate, 65 tokens | 2.18 tok/s | 3.10 GiB | 3.28 GiB | rejected: slower |

The 65-token result is deliberately a diagnostic, not an oMLX/MLX comparison.
The published small-model figures start at 1k tokens, and increasing the local
prompt solely to manufacture a comparison was stopped after memory pressure on
the Mac. The current measured bottleneck is source-row ingestion: 14.28 of
16.53 seconds in the retained 65-token run.

The next credible prefill improvement is therefore not another Python-level
slab heuristic. It is a native, bounded-memory source-row gather/layout plus
native q4 QMM and attention paths. oMLX's merged Qwen prefill work validates the
kernel direction: FA-256, native affine q4-q8 QMM, GatedDeltaNet helpers, and a
native MoE weighted sum improved Qwen3.6-27B prefill by 0.8% at 1k, 4.1% at 4k,
and 32.6% at 64k while preserving token IDs in its 16k parity run. See
[oMLX PR #2100](https://github.com/jundot/omlx/pull/2100). For BitAi, contiguous
expert-source layout must come first because per-row safetensor I/O dominates
well before attention kernels do.

Source: [local constrained-prefill artifact](qwen3.6-m3pro-mlx-sparse-prefill.json).

## What Colibri Teaches Us

[Colibri](https://github.com/JustVugg/colibri) applies the same central idea at
a much larger scale: keep the dense core resident, place routed experts in a
storage hierarchy, and use per-layer caches and hot-expert pinning. Its GLM-5.2
target is 744B total / roughly 40B active, versus 35B / roughly 3B active here,
so token/s numbers are not comparable. Its public Apple measurements instead
validate the architecture: an M4 Max warm-cache run improved from 0.30 to 0.42
token/s with Metal, and an M5 Max with a 46.9 GB hot pin reached 2.06 token/s.

The directly applicable Colibri ideas are:

1. persist multi-prompt expert heat rather than warming one known route;
2. use per-layer segmented LRU/LFU placement and periodically repin the hot set;
3. overlap source reads with resident-expert compute through asynchronous
   readahead and hits-first execution;
4. publish cold, warming, and resident metrics separately, including bytes
   read per token and cache hit rate.

BitAi's useful specialization is the Apple/MLX execution path: selected q4 rows
are batched through Metal `gather_qmm` while the mixed-quantized core remains
resident. That could become a Colibri-compatible Apple backend experiment, but
it should not replace Colibri's pure-C, zero-dependency core.

The paging concept itself is prior art. For example,
[MoE-Infinity](https://arxiv.org/abs/2401.14361) combines activation-aware
expert caching, tracing, and prefetch on personal machines. BitAi's current
contribution is therefore implementation and measurement in the constrained
Apple/MLX regime, not invention of expert paging.

## Quantized-Model Compression Position

Compression is still correctly blocked on the trusted-teacher gate. Two public
directions should become baselines after that gate opens:

- [oMLX oQ](https://github.com/jundot/omlx/blob/main/docs/oQ_Quantization.md)
  uses calibration-driven mixed precision, protects the router and language
  head, and publishes roughly 2.9 to 4.6 bits/weight tiers from oQ2 to oQ4.
- [APEX](https://github.com/localai-org/apex-quant/blob/main/paper/APEX_Technical_Report.md)
  reports role- and layer-aware Qwen3.5-35B-A3B variants from 21.3 to 12.2 GB
  using stock llama.cpp formats. Its smaller tiers suggest that a lossy,
  full-resident model may eventually beat paging on 18 GB, but only if it passes
  the same teacher, KL/PPL, coding, tool-use, and generation gates.

The next compression comparison should therefore be source-q4 paging versus an
oQ3/APEX-Compact-like full-resident candidate, with routers, shared experts,
the language head, and sensitive edge layers protected. Until those quality
checks pass, no compression or quality claim should be made.

## Required Benchmark Before a SOTA Claim

1. Add an enforced 5 GiB constrained profile and abort-on-pressure monitor
   before running 1k, 4k, or 8k prompts; run only one process at a time on this
   Mac. Then use 128 generated tokens and at least three fresh processes per
   cell, expanding only after the envelope holds.
2. Cover prose, code, math, multilingual, tool JSON, and unknown prompts in
   cold, warming, and resident states.
3. Report TTFT, median and p95 inter-token latency, request throughput, expert
   hit/miss/eviction counts, source bytes read, peak Metal allocation, process
   RSS, and energy.
4. Validate greedy tokens and route sets against the trusted source, then add
   KL/PPL and downstream quality checks for any lossy candidate.
5. Run the identical protocol on stock MLX, oMLX, and llama.cpp on this same
   M3 Pro.

Until then the publication wording should remain: **22.51 token/s on a fully
resident measured route, above 10 token/s for that narrow case and 87.9% of the
same-Mac Qwen3.5-9B q4 4k TG result; no absolute SOTA, unseen-prompt,
compression, prefill, or quality claim.**
