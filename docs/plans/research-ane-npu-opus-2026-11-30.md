# Is Apple's Neural Engine a good target for XRAC? (Opus 5.5 Research)

**Short answer: no.** The Neural Engine (ANE) has the wrong arithmetic and the wrong call model for XRAC. The one case worth a test is a relaxed FP16 version of a 50–150M model with 2-bit palettized weights, and only for energy. The Apple CPU is the real Apple target, and you can use it today by compiling your existing C reference.

`★ Insight ─────────────────────────────────────`
- XRAC's selling point is bit-exact integer arithmetic with no multipliers. The ANE computes only in FP16 on fixed multiply-accumulate arrays. Running XRAC there gives up the property without saving any energy.
- The thing that actually costs energy at 50M+ parameters is moving weights through memory, not doing the arithmetic. Packing weights to 2 bits pays off on every target; avoiding multiplies pays off only on custom silicon.
`─────────────────────────────────────────────────`

---

## 1. What the ANE executes, and why "zero-multiply" doesn't matter there

**Measured facts (M4, from maderix's reverse-engineering of the private `_ANEClient` API):**

| Property | Value |
|---|---|
| Native compute | FP16. Measured peak is about 19 TFLOPS; Apple's "38 TOPS" is that figure counted as INT8 = 2× FP16 |
| INT8 | Weights are converted to FP16 before compute; INT8 and FP16 throughput are about equal. INT8 saves memory traffic, not compute cycles |
| On-chip SRAM | About 32 MB, inferred from where performance falls off. It behaves like a cache, not a scratchpad you control |
| Peak power and efficiency | About 2.8 W at peak, about 6.6 TFLOPS/W; idle is power-gated to about 0 |
| Per-call overhead | About 95 µs through the private API. Core ML adds roughly 2–4× on small operations, so about 0.2–0.4 ms per prediction |
| Utilisation | One matmul uses about 30% of peak; deep graphs of 32+ layers reach about 94% |

**How each XRAC operation fares on the ANE:**

| XRAC operation | Likely outcome |
|---|---|
| Wrapping `int32` add-accumulate | ✗ The ANE has no int32 datapath. Integer tensors go to the CPU or get cast to FP16. FP16 represents integers exactly only up to 2048, and ternary dot products over d ≥ 256 pass that easily, so results stop being bit-exact |
| `x >> k` | ~ Can be written as multiply by 2^-k then `floor`. That is exact in FP16 only while values are small enough. Native int shifts are not an ANE op |
| `floor(log2(s))` | ~ Needs a log + floor or a chain of compares. Placement on the ANE is not documented |
| 15 threshold compares + select (`fixR`) | ~ Becomes elementwise compare/select chains in FP16. These may run on the ANE, but small elementwise operations are where it is least efficient |
| `clip`, ReLU | ✓ Fine |

**Graph splits:**
- Apple publishes no list of which MIL ops run on the ANE.
- An Apple forum report describes a model that loaded with no error but ran every operation on the CPU after the ANE compiler refused the graph.
- The only reliable check is `MLComputePlan` on the real model and device.
- A full-int32 XRAC graph would almost certainly fall back to CPU, either whole or split. Each split adds another dispatch and memory round-trip.

**Does dropping multipliers save energy on the ANE?** No. The FP16 multiply arrays are fixed in the silicon and fire either way, so multiplying by ±1 costs the same as any multiply. Zero-multiply only saves energy on silicon you design yourself.

---

## 2. 2-bit palettization and SRAM residency

**What Core ML supports:**
- 2-bit palettization stores 4 entries per lookup table, so ternary {-1, 0, +1} fits with no loss.
- iOS 18 / macOS 15 added lookup tables per group of channels, INT8 tables, and a per-channel scale stored alongside the table.
- Your 2-term CSD scale (2^-e1 ± 2^-e2) can therefore be the per-channel scale, and it is exact in FP16.
- Apple's own on-device foundation model ships with about 2-bit weights trained with quantization-aware training, so the format is well used in production.

**Does the ANE decompress 2-bit weights on the fly?** Weights are expanded to FP16 before the multiply arrays. Apple does not say where the expansion happens, and its own docs say "the decompression strategy varies per hardware and compute unit". The benefit is smaller weight storage and memory traffic, not faster compute. Apple's 2-bit benchmarks show almost no latency change on small convnets: MobileNetV2 0.47 vs 0.48 ms, ResNet50 1.43 vs 1.52 ms.

**How much fits in ~32 MB of SRAM** (at 2 bits per weight, about 4 weights per byte):

| Model size | Weight bytes | Fits? |
|---|---|---|
| 20M params | ~5 MB | ✓ |
| 100M params | ~25 MB | Borderline: the ~32 MB has to hold weights, FP16 activations and intermediates |
| 150M params | ~37 MB | ✗ |

**The catch:** whether weights stay in SRAM between predictions is undocumented. I found no evidence they survive from one call to the next. The likely default is that each call streams the weights in again.

**Estimated DRAM cost per token:**
- Streaming 25 MB (200 Mbit) at an assumed ~4–10 pJ/bit for LPDDR5 costs about **0.8–2 mJ per token in memory traffic alone**.
- That cost would swamp the ANE's compute-efficiency advantage.
- Not having a KV cache does not help here: XRAC's state is already tiny, so the weights are the problem.

**Published ANE decode measurements:**

| Setup | Result |
|---|---|
| Gemma 4 E2B 4-bit, iPhone 17 Pro | ANE 33 tok/s burst → 22 sustained (keeps 67%); MLX GPU 48 → 18; LiteRT GPU 56 → 27 |
| Same model, M4 Max package power | ANE 12.7 W vs GPU 24.7 W. This is whole-package power, not ANE alone |
| 27B model moved fully onto the ANE, M5 Max | Decode fell from 39.7 to 22.3 tok/s; GPU power fell from about 8 W to 0.5 W |
| Hybrid ANE prefill + GPU decode | ANE prefill dropped GPU power from 62 W to 0.22 W; decode stayed on the GPU |

The pattern: the ANE wins on tokens per watt and sustained speed under thermal limits, and loses on peak tokens per second. No one has published ANE decode measurements for models in XRAC's size range (0.4–150M).

---

## 3. Per-call overhead, MLState, and the crossover

**MLState (iOS 18):**
- It keeps state buffers on the device between predictions, so `h` doesn't have to cross the API on every token.
- It does not remove the per-call overhead; that is fixed per prediction.
- Field reports describe state-update operations silently falling back to GPU or CPU, crashes after about 30–40 calls, and buffers that must be 32-aligned.
- A single, unverified A17 Pro report: 22 ms/token on CPU + ANE vs 95 ms CPU-only.

**Two XRAC-specific problems:**
1. **One call per token.** Autoregressive feedback forces this, so the ~0.1–0.4 ms overhead is a floor on time per token.
2. **No parallel prefill.** The bit-exact `fixR` update, `h += (u-h) >> k`, rounds with `floor`. That makes it nonlinear, so there is no exact parallel scan, and prefill is sequential too. Prefill is the ANE's strongest workload, and XRAC can't use it unless you give up exactness.

**Crossover, rough estimates:**

| Model | ANE compute per token | ANE total (overhead-bound) | CPU, one P-core |
|---|---|---|---|
| 0.4–10M | under 5 µs | ~2.5k–10k tok/s, limited by the call overhead | ~9k–200k tok/s, weights fit in L2 (scaled from T-MAC) |
| 50–150M | ~20–50 µs | ~2–4k tok/s; at ≥100M the DRAM question above decides energy | ~600–1.8k tok/s at ~2–3 W, or ~0.2–0.5k tok/s on an E-core at ~0.4 W |
| ≥1B | ≥1 ms | Compute and bandwidth dominate; overhead stops mattering | Bandwidth-bound |

Below about 50M the CPU wins outright. From about 100M up, the ANE *may* use 3–10× less energy per token, but only if the whole graph stays on the ANE and the weights stay in SRAM. Both are unverified.

**A point that matters more than the crossover:** at reading speed (~30 tok/s), a 100M XRAC uses well under 100 mW of extra power on any of these targets, while the phone's display draws about 1 W. The choice of target only matters for always-on/background work or bulk throughput. Apple's always-on processor, which would suit always-on work, is not open to third-party code.

---

## 4. Head-to-head

Throughput and power figures are my estimates except where the table names a published source.

| Target | Zero-mul benefit? | Bit-exact int32? | Best parameter range | tok/s and power (batch 1) | Effort | Verdict |
|---|---|---|---|---|---|---|
| **ANE via Core ML** (2-bit palettized, FP16) | None | **No** (FP16; order and precision not specified) | 50–150M, relaxed FP16 only | ~2–4k tok/s, probably sub-watt ANE power; not measured for XRAC | High: per-op placement fights, MLState bugs, `[1,C,1,S]` tensor layout | Trap for XRAC's thesis; one kill-test at most |
| **CPU, your existing C** (`clang -O3`, auto-vectorized) | Small | **Yes** | 0.4–50M | Thousands of tok/s on 1 P-core at ~2 W | **Zero**: it already exists | **Do this first** |
| **CPU NEON kernel** (`vtbl` lookup tables à la T-MAC, or bitnet.cpp's SDOT-based I2_S) | Indirect: the gain comes from 2-bit weights saving bandwidth. SDOT multiplies are cheap anyway | **Yes**, with int16/int32 accumulation | 10M–1B | Published: T-MAC runs BitNet-3B at 30 tok/s on 1 core and 71 on 8 cores (M2 Ultra), with 60–70% less energy than llama.cpp | Medium, about 1–2 weeks | Real target if a product needs it |
| **SME / SME2** (M4) | None (outer-product multiply units) | int8 SMOPA can be | Batched only | Poor at batch 1 (matrix-vector work, streaming-mode switch cost) | Medium–high | Skip |
| **GPU via Metal / MLX** | None | Possible with custom integer shaders | Training and batched scoring | Kernel-launch-bound for small models, several watts, throttles fastest (5 s to lose 10%) | Medium | Skip for decode; fine for training |
| **Custom ASIC / your M2 milestone** | **Yes**: no multiply arrays saves area and leakage | Yes | 0.4–100M, weights in SRAM | Design-dependent | Very high | The only place zero-multiply pays off |

A note on the CPU kernel: T-MAC's lookup tables are built from activations at runtime, so XRAC needs int8 activations or activations narrowed to int8. Table entries then become int16, which T-MAC handles by splitting into high and low byte tables. If XRAC's activations are wider, use the SDOT/I2_S path instead.

---

## 5. Verdict and recommendation

**Is the ANE a good XRAC target? No.**
1. The ANE gets no benefit from zero-multiply.
2. It cannot run XRAC bit-exactly.
3. Its per-call overhead and sequential-only prefill erase its strengths for small recurrent models.

The only arguable case is an FP16-relaxed 50–150M model with 2-bit weights where energy per token matters most. Even there, Apple's own ~3B 2-bit model already sits on the ANE and will outperform a 100M XRAC.

**The CPU is the better Apple target.** It runs XRAC bit-exactly with no multiplies today, and you could have numbers this week. The thing to say clearly in any pitch: the energy win on Apple CPUs comes from 2-bit weights saving bandwidth, not from avoiding multiplies.

**What I'd do, in the gated style you've been using:**
1. **Now, about 0 effort.** Build the existing C reference for arm64 (`-mcpu=apple-m4`). Measure tok/s at 1M, 10M and 100M, and mJ/token with `sudo powermetrics --samplers cpu_power`. Check it still produces 0 mismatches against Python.
2. **Gate.** Only if a product needs more than about 10× that speed, write the NEON kernel: `vtbl` lookups or SDOT/I2_S.
3. **Optional one-day ANE kill-test.** Export a 100M FP16-relaxed, 2-bit-palettized model with coremltools.
   - Kill if `MLComputePlan` shows any operation off the ANE.
   - Kill if one prediction takes more than 300 µs on the device.
   - Kill if it doesn't beat the CPU on mJ/token by at least 3×.
4. **Keep MCU + custom ASIC (M2) as the strategic target.** It is the only one where XRAC's defining property becomes a physical advantage.

`★ Insight ─────────────────────────────────────`
- The kill-test is designed to fail cheaply. The three failure modes (falling back to CPU, call overhead, DRAM traffic) can each be measured in a day, and any one of them alone sinks the ANE case.
- Running both the bit-exact CPU build and an FP16 ANE build would also tell you how far FP16 drifts from your int32 reference, which is useful evidence even if the ANE build is dropped.
`─────────────────────────────────────────────────`

**Sources:**
- [maderix — Inside the M4 ANE pt. 2](https://maderix.substack.com/p/inside-the-m4-apple-neural-engine-615)
- [coremltools palettization overview](https://apple.github.io/coremltools/docs-guides/source/opt-palettization-overview.html)
- [coremltools palettization performance](https://apple.github.io/coremltools/docs-guides/source/opt-palettization-perf.html)
- [coremltools what's new](https://apple.github.io/coremltools/docs-guides/source/opt-whats-new.html)
- [Apple forum: model silently runs every op on CPU](https://developer.apple.com/forums/thread/856356)
- [ANEForge paper](https://arxiv.org/html/2606.17090)
- [rlx-coreml: integer handling in Core ML](https://docs.rs/crate/rlx-coreml/0.2.8/source/src/mil/helpers.rs)
- [Apple MLState docs](https://developer.apple.com/documentation/coreml/mlstate.md)
- [MLState stateful models write-up](https://dev.to/software_mvp-factory/wiring-apples-neural-engine-to-core-mls-stateful-models-24m1)
- [Seven ways Core ML's state APIs crash](https://dev.to/nagayu/seven-ways-core-mls-state-apis-crash-a-stateful-vlm-5102)
- [Apple forum: state tensor width must be 32-aligned](https://developer.apple.com/forums/thread/810987)
- [TokForge Qwen2.5-3B ANE model card](https://huggingface.co/darkmaniac7/TokForge-Qwen2.5-3B-CoreML-ANE-INT8)
- [CoreML-LLM](https://github.com/john-rocky/CoreML-LLM)
- [GPU wins the sprint, ANE wins the marathon](https://dev.to/john-rocky/iphone-on-device-llm-the-gpu-wins-the-sprint-the-neural-engine-wins-the-marathon-42lo)
- [Hybrid ANE + MLX benchmark](https://atomgradient.github.io/hybrid-ane-mlx-bench/)
- [ANE for local LLMs in 2026](https://runaihome.com/blog/apple-neural-engine-llm-inference-2026/)
- [ANE LLM inference guide](https://insiderllm.com/guides/apple-neural-engine-llm-inference/)
- [T-MAC paper](https://arxiv.org/html/2407.00088v2)

Not verified: the A18/A19 and M5 ANE internals, which ops actually land on the ANE (Apple publishes no list), and whether weights stay in SRAM between calls. All XRAC throughput and power figures are scaled estimates, not measurements. The DRAM energy figure rests on an assumed ~4–10 pJ/bit. I ran no benchmark and touched no code.
