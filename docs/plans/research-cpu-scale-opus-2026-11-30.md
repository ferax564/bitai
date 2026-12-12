# Scaling XRAC to Fully Utilize Modern CPUs (Opus 5.5 Research)

Key facts checked. Two of them change the brief: BitNet 2B4T **already uses ReLU²** ([model card](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T), [tech report](https://arxiv.org/abs/2504.12285)), and Apple publishes **no CPU-only bandwidth figure** for M4 Max.

`★ Insight ─────────────────────────────────────`
- At batch-1 decode, cost is set by **bytes read per token**, not by multiplies. Zero-multiply only matters for prefill, energy and determinism. It does not make decode faster.
- A dense ternary RNN and a dense ternary Transformer of the same size read the **same weight bytes** (about 12d² per layer). XRAC's speed edge appears only through the KV cache and through sparsity.
- Your R5 sparse kernel skips rows of **w2 only**. w1 sees dense normed inputs. Amdahl's law cuts the end-to-end gain sharply.
`─────────────────────────────────────────────────`

---

## 1. Roofline (batch-1 decode)

**Assumptions**
- Layer cost is 12d² ternary weights: 4d² recurrent projections + 8d² MLP with hid=4d.
- Weights cost 0.26 B/param: 2-bit plus scale overhead.
- Vocab is 32K with an int8 head.
- Q4_0 costs 0.5625 B/param, with a Q6_K head.
- The comparison Transformer uses GQA with fp16 KV, about 57–131 KB per token depending on size.

**Effective CPU bandwidth** (derated, since batch-1 decode never hits peak):

| CPU | Peak | Assumed CPU-achievable for decode |
|---|---|---|
| M4 base | 120 GB/s | ~80 |
| x86 laptop DDR5-5600 2ch | 90 | ~60 |
| M4 Max | 546 | **~200**, a guess: Apple CPU clusters historically get about half of SoC bandwidth |
| EPYC Zen 5 12ch | 576 (~460 STREAM) | ~250 at batch-1, because of NUMA and barriers |

**Bytes per token (MB) and resident state:**

| Body | XRAC dense | XRAC sparse-w2 (p=20%) | + w1 predictor | Q4_0 Transformer @4K | Q4_0 @32K | XRAC state |
|---|---|---|---|---|---|---|
| 100M (d768, L12) | 47 (**head = 52%**) | 41 | 36 | 68+50 | 68+400 | 37 KB |
| 500M (d1280, L24) | 164 | 131 | 102 | 300+100 | 300+800 | 123 KB |
| 1.5B (d2048, L28) | 432 | 334 | 248 | 846+233 | 846+1870 | 229 KB |
| 3B (d2560, L36) | 818 | 622 | 450 | 1659+300 | 1659+2400 | 369 KB |
| 7B (d4096, L32) | 1806 | 1359 | 969 | 3730+537 | 3730+4300 | 524 KB |

**Bandwidth-ceiling decode tok/s.** Expect 60–80% of these in a real implementation.

| Model | M4 | x86 laptop | M4 Max CPU | EPYC Z5 |
|---|---|---|---|---|
| 1.5B XRAC sparse-w2 | 240 | 180 | 600 | ~600 (sync) |
| 1.5B Q4_0 @4K / @32K | 74 / 29 | 56 / 22 | 185 / 74 | 232 / 92 |
| 3B XRAC sparse-w2 | 129 | 96 | 322 | 400 |
| 3B Q4_0 @4K / @32K | 41 / 20 | 31 / 15 | 102 / 49 | 128 / 62 |
| 7B XRAC sparse-w2 | 59 | 44 | 147 | 184 |
| 7B Q4_0 @4K / @32K | 19 / 10 | 14 / 7.5 | 47 / 25 | 59 / 31 |
| **BitNet-style ternary Transformer, same N, @4K** | ≈ XRAC dense minus KV | same | same | same |

**Calibration against published numbers**
- T-MAC: BitNet-3B runs at 30 tok/s on one M2 Ultra core and 71 tok/s on 8 cores ([T-MAC](https://arxiv.org/abs/2407.00088)). That works out to about 58 GB/s effective on a chip with 800 GB/s. Multi-core scaling is poor, so my ceilings are optimistic.
- BitNet 2B4T: 29 ms/token on CPU ([model card](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T)).
- bitnet.cpp: 2.37–6.17× over llama.cpp on x86 and 1.37–5.07× on ARM ([paper](https://arxiv.org/abs/2410.16144)). Those speedups are mostly against FP16/Q4, not against other ternary kernels.

**What actually limits speed, by size:**

| Size | Limit |
|---|---|
| ≤300M | Per-token overhead, barriers and the **LM head**: 32K×768 int8 is more than half the bytes. Not bandwidth. |
| 0.5–7B | DRAM bandwidth on M4, laptops and M4 Max CPU. |
| EPYC, ≤1.5B | Barrier and NUMA sync: about 140 barriers × 3–5 µs ≈ 0.5 ms per token. |
| EPYC + ternary 1.5B (0.43 GB) | Can sit **partitioned across 16 CCD L3s** (512 MB aggregate) with static row ownership, so it becomes compute- and sync-bound. Q4_0 at 0.85 GB cannot. This is a real ternary cache-cliff advantage, but BitNet gets it equally. |

**Compute is not the wall.** LUT kernels reach about 90–100 G ternary weights/s per P-core (T-MAC single-core figure). That is about 25 GB/s-equivalent per core, so 4–8 cores saturate DRAM.

**Prefill is compute-bound.** At 2N ops per token, using int8 dot units (SDOT, AVX-512 VNNI, M4 SME) with ternary weights expanded to int8, 1.5B gives roughly:
- M4 base: ~400 tok/s
- M4 Max: ~1.2K tok/s
- Laptop: ~700 tok/s
- EPYC: ~10K tok/s

The LUT path is slower for prefill. Use int8 GEMM there: it is still integer and bit-exact.

**Sparsity reality.** Skipping only w2 at p=20% changes 12d² to 8.8d², which is **1.36×, not 3–6×**. At p=10% it is 1.43×.
- Getting 2× needs a w1 predictor (Deja Vu / PowerInfer style). With 85–90% ReLU² sparsity the predictor needs about 99% recall, which is a real quality risk.
- Widening the MLP (hid=8d, p=10%) gives about 1.56×.
- Your 4.2–6.1× is measured against Q4_0. Against **dense ternary** it is roughly 1.9–2.8×, on w2 only. You have not benchmarked against bitnet.cpp TL2/I2_S. That is the baseline that counts.

---

## 2. What breaks at 1–7B

**State capacity is the killer.**
- A 1.5B XRAC holds 57K scalars of state. A 4K-context KV cache holds about 117M, roughly 2000× more.
- Literature agrees:
  - Fixed-state models cannot copy long strings ("Repeat After Me", Jelassi et al. 2024).
  - MQAR and recall-throughput tradeoff: Zoology and Based (Arora et al.).
  - Hawk fails retrieval where Griffin recovers (De et al. 2024).
  - NVIDIA's 8B study: pure Mamba-2 lags on MMLU 5-shot and phonebook recall. A hybrid with about 7% attention beats the Transformer on all 12 tasks (Waleffe et al. 2024).
- Your Bet B2 result (3.07× teacher PPL) is that same signal. Lag-256 single-key recall at 98–100% does **not** measure capacity. MQAR with 64–256 pairs does.
- Industry has converged on about **3:1 linear-matrix-state : attention** (Qwen3-Next with Gated DeltaNet, Kimi Linear with KDA).

**Options compared:**

| | Recall | Zero-multiply? | CPU cost per token |
|---|---|---|---|
| (a) Pure scalar XRAC | Fails at 1B+ | Yes | ~0 |
| (b) Matrix state, "shift-DeltaNet" | Good up to about dk keys per head | **Yes, if** q/k are ternary, v is int8, β and decay are pow2 shifts. Then `S·k`, `k vᵀ` and `qᵀS` are all add/sub. | ~3·d·dk adds per layer (<1% of matvec). State is 14 MB at d=2048, dk=64, int32. Fits in L3. |
| (c) Hybrid with SWA, W=4K, int8 KV | Local recall exact | No. QK needs int8 multiplies via SDOT/VNNI. Integer softmax keeps it **bit-exact**. | +~28 MB constant |

**Minimum fix: (b)+(c).** Pure (a) at scale is a dead end.

**Activation width**
- Go to int8 activations with a **pow2 per-token scale** (absmax rounded up to the next shift). It stays integer and multiply-free. Expect up to about 1 bit of precision loss.
- BitNet a4.8 shows 4-bit activations survive, so int8 is low-risk. Still, ablate it at d=192/512 first (1 day; gate ≤1% PPL).
- LUT tables are built from **sums** of activations. Each entry needs int16 (3×127 = 381), so split hi/lo bytes the way T-MAC does.
- LUT is also natively zero-multiply: table build is adds, lookup is `vtbl`/`vpshufb`, accumulate is adds. The two goals line up.

**int32 headroom**
- With int8 inputs, 127 × 11008 = 1.4M. Not an issue.
- With current Q16 clipped to ±2: 2¹⁷ × 11008 ≈ 2^30.4. That passes with no margin.
- Unclipped post-ReLU MLP activations in Q16 **will overflow**. Move to int8 matmul inputs, or Q12 if staying wide.
- The L1 norm sum over d=4096 is fine (2^29).

**Prefill and training**
- On CPU, the nonlinear floor-shift scan is **free**. If gates and k depend on x_t only, as in MLGRU/HGRN, prefill is parallel GEMM plus a sequential elementwise scan. That scan is about d/16 SIMD steps per token per layer, around 1 µs per token for the whole model.
- Do **not** use a float parallel scan. It is unnecessary and it breaks bit-exactness.
- The real penalty is GPU training of an exact integer delta rule. It is sequential with no chunked WY form, so it is several times slower. Train the float chunked Gated-DeltaNet with quantization noise, then run a short exact sequential fine-tune.
- Risk: integer delta-rule rounding drift is unverified.

---

## 3. Differentiation, honestly

**XRAC wins:**
1. **Long context, by a lot.** At 32K, 1.5B sparse XRAC gets about 240 tok/s against 29 for Q4_0 on an M4 (~8×). At 128K, RAM stays flat (~0.5 GB) while Q4+KV runs about 8 GB. **This only matters if long-context quality holds**, so it requires the hybrid.
2. **Bit-exact integer inference across ISAs and thread counts.** llama.cpp is not reproducible across backends and thread counts. The niches (audit, replay, consensus, MCU) are real but small.
3. **Shipping a sparse ternary kernel first.** That is a **kernel** moat, not an architecture moat. BitNet 2B4T already has ReLU², so Microsoft can add your trick in a quarter.

**BitNet and llama.cpp still win:**
- At ≤4K context, a dense XRAC has **the same bytes** as BitNet.
- Quality per parameter: BitNet 2B4T trained on 4T tokens. Your training budget is the real gap.
- Ecosystem and model availability.
- **On Macs specifically:** Metal or MLX on the GPU gets about 54% of 546 GB/s, against roughly half that for CPU. CPU-only on a Mac is the wrong fight unless the GPU is busy.

---

## 4. Verdict and blueprint

**Verdict: scaling pure XRAC is no. A narrow, conditional yes** for "long-context, CPU-resident, always-on 0.5–1.5B models on x86 laptops and servers", with BitNet treated as a kernel peer rather than an enemy. The opportunity is about 4–8× at ≥32K context. At short context it is about 1.3× (sparsity), and that gain is copyable.

**XRAC-v2-CPU (MVP)**
- **Size:** 1.0–1.5B, d=2048, L=24–28, vocab 32K, int4/int8 head.
- **Block pattern (repeat ×7):** 2× XRAC-fixR scalar layers + 1× shift-DeltaNet (ternary q/k, int8 v, pow2 β and decay, dk=64) + 1× SWA (W=4K, GQA n_kv=4, int8 KV, integer softmax).
- **Optional:** one global-attention layer per 8 for true 128K recall, at about 230 MB int8 KV at 128K. It gives up O(1), so ship it as a separate SKU.
- **Weights and activations:** ternary 2-bit weights; int8 activations with pow2 scale; int32 accumulators; int16/int32 state.
- **MLP:** ReLU², hid 4–8d.
- **Kernels:** sparse-w2 axpy kernel; dense LUT (`vtbl`/`vpshufb`) for everything else; int8 GEMM for prefill.

**1-week experiment, with kill gates**

*Systems (days 1–3).* Use random weights at the exact architecture: speed does not depend on the weight values. One caveat: real sparsity patterns are not random, so replay real ReLU² masks from a small trained checkpoint.

**Hardware:**
- M4
- x86 laptop
- EPYC Zen 5 VM

**Comparisons**, using `llama-bench -d` for depth:
- bitnet.cpp on Falcon3-{1,3,7}B-1.58bit, size-matched and supported in the repo, plus BitNet 2B4T.
- llama.cpp Q4_0 on Llama-3.2-1B/3B and Qwen2.5-7B.

**Measure:**
- Decode tok/s at depth 1K, 8K, 32K and 128K.
- Prefill tok/s.
- Peak RSS.
- Identical token streams across NEON, AVX2, AVX-512 and thread counts 1/4/16.

**Gates:**

| Context | Requirement |
|---|---|
| 1K | ≥1.2× bitnet.cpp, otherwise sparsity is not real end-to-end |
| 32K | ≥3× bitnet.cpp and ≥4× Q4_0 |
| All runs | 0 token mismatches across platforms |

*Quality (days 1–7, cloud, parallel).*
- **Setup:** 350M models, about 10B tokens or distillation from SmolLM2-360M.
- **Compute:** about 1.5e19 FLOPs per arm, a few H100-hours each.
- **Arms:** pure XRAC / +shift-DeltaNet / +SWA / both / ternary-Transformer baseline.
- **Evals:** val PPL, MQAR with 64–256 pairs, RULER NIAH at 4–16K, lm-eval zero-shot.
- **Gate:** the hybrid lands within 3% of the ternary-Transformer PPL and gets ≥90% NIAH at 16K.
- **Expected result:** pure XRAC fails MQAR. That confirms B2 and kills (a) for good.
- **Also run:** the int8-activation ablation at d=192/512 on day 1.

`★ Insight ─────────────────────────────────────`
- Separating the systems proof (random weights, real masks) from the quality proof (350M) fits both into one week. Neither needs a trained 1.5B model.
- Shift-DeltaNet is the interesting novel piece. A delta-rule matrix state can be built entirely from add/sub/shift once q and k are ternary, which keeps the XRAC identity and fixes capacity.
`─────────────────────────────────────────────────`

**Sources**
- [BitNet 2B4T report](https://arxiv.org/abs/2504.12285)
- [BitNet 2B4T model card](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T)
- [bitnet.cpp paper](https://arxiv.org/abs/2410.16144)
- [bitnet.cpp repo](https://github.com/microsoft/BitNet)
- [T-MAC](https://arxiv.org/abs/2407.00088)
- [Tom's Hardware, M4 Max](https://www.tomshardware.com/desktops/exploring-apple-silicons-local-ai-performance-with-the-mac-studio-and-m4-max-m4-max-beats-gb10-and-strix-halo-in-decode-throughput-but-memory-bandwidth-isnt-everything)
- [llama.cpp M4 Max GPU ~296 GB/s](https://markaicode.com/benchmarks/llamacpp-m4-max-benchmark/)
- Papers cited from memory, not re-fetched: Griffin, Waleffe et al., Repeat After Me, Zoology/Based, RWKV-7, Gated DeltaNet, Qwen3-Next, Kimi Linear.

I didn't check: the M4 Max CPU bandwidth (~200 GB/s is a guess), per-core LUT rates on Zen 5 (taken from T-MAC's Apple numbers), or the precision of BitNet 2B4T's embedding/head. If that head is kept at f16, it alone is about 656 MB/token, which would make BitNet slower than the table shows.

The main risk is the quality of the shift-DeltaNet integer delta rule (rounding drift), which nobody has validated yet.
