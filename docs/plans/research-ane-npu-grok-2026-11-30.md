I'll verify ANE op support, 2-bit palettization, `MLState`, and published decode numbers against current Apple docs and the projects that actually run models on it.

The 2026 reverse-engineering paper contradicts the usual “32 MB ANE SRAM” claim. I’m pulling the measured datapath, weight-stream, and energy numbers before drawing a verdict.

**No. The Apple Neural Engine is a bad target for XRAC as XRAC.** It is a fixed-function FP16 (and, on later chips, INT8) MAC array. It cannot run the bit-exact `int32` shift machine, and deleting multiplies does not turn those MAC units off. The Apple target that actually preserves the architecture is the CPU: NEON `TBL` / predicated add-sub. Keep the custom ASIC as the place where zero-multiply changes the silicon.

## 1. What the ANE executes

Measured and decompiled in Bryngelson, *Apple Neural Engine* (arXiv:2606.22283, v2, Oct 2026; silicon on M1 and M5):

- Datapath is **FP16 in, FP16 weights, FP16 out**, with a wide (FP32-class) accumulator. The frontend accepts `fp32` / `int32` / `bf16` **annotations**; the backend does not implement them.
- Compressed weights are **reconstructed to FP16 before the multiplier**. An INT4 lookup-table weight still does an FP16 multiply. INT8 doubles the MAC lanes versus FP16; it does not become a shift ALU. Anemll’s March 2026 M5 W8A8 microbench is about **1.88×** FP16, from narrower L2 activation traffic plus that INT8 path, not from removing multiplies.
- Native ops are conv / matmul, FP16 elementwise (add, mul, compare), ReLU and piecewise-linear LUT activations, pooling, norm, and data movement. **`gru`, `lstm`, and `rnn` have no path on any family.** `reduce_prod` has none. 3D conv is advertised and does not lower. Gather on M1 is a narrow software envelope.
- On-chip limit that was actually measured: a **2 MB working set** on M1, not 16–32 MB. Past that, tiles stream from unified DRAM. M1 Max envelope: about **12 FP16 TFLOP/s**, about **85 GB/s**, ridge near **141 FLOP/byte**, about **0.37 pJ/FLOP** at the compute optimum and **0.5 pJ/FLOP** sustained. Marketed figures (M4 **38 TOPS**, M5 **42 TOPS**, 16-core NPU) are not this roofline. On an M5 Pro the same author’s energy paper (arXiv:2611.19101, Nov 2026) measured fused GEMM around **10.2 TFLOP/s** against a GPU at **30.9**.

`fixR` (`>>`, 15 integer compares, wrapping `int32` accumulation) and `fixA` (`floor(log2)`, L1 shift-norm, 2-term CSD) are not ANE instructions. Core ML will either refuse them, leave them on the CPU, or you rewrite them as FP16 mul / compare / LUT-`log` so the graph can fuse. Any of those outcomes destroys bit-exact `int32` and the “zero multiply” claim. A per-layer ANE↔CPU split is fatal: a tiny conv+ReLU+mean on M1 was **~190 µs/call, ~98% of it dispatch**, and the paper’s single-dispatch floor is **0.23 ms**. Twelve splits is already >2 ms before useful work.

**Zero-multiply saves no MAC energy here.** The multipliers are the machine. The only ANE saving available to ternary weights is **fewer weight bytes**.

## 2. 2-bit palettes do not make it SRAM-resident

Core ML palettization (`nbits ∈ {1,2,3,4,6,8}`) is real, and a 4-entry LUT holds `{-1, 0, +1}` exactly. From iOS 17 / macOS 14, Neural Engine decompresses palettized weights **just in time** rather than always expanding them in DRAM first; iOS 18 adds grouped-channel LUTs and INT8 LUT entries. Bryngelson: INT4 LUT weights **stream** (they are not pre-expanded) on the generations he tabulated, and run about **2.37×** an FP16 weight stream on the direct path. W8A8 activation quantization is the one Apple documents as accelerated on **A17 Pro and M4**.

Shahir (arXiv:2608.22110, Sep 2026) is the right ternary measurement. Single-token Core ML forwards on an M1, unique-value 2-bit LUTs:

| Model | Stored | CPU+ANE | Bytes moved / call |
| --- | ---: | ---: | ---: |
| ~28M ternary (`q25`) | 10.7 MB | **0.638 ms** (~1.6k tok/s) | 11.1 MB (≈ stored size) |
| ~51M ternary (`q50`) | 17.4 MB | **0.909 ms** | 17.9 MB |
| ~3.5 MB ternary alt | 3.5 MB | **0.331 ms** | — |
| ~16.8 MB ternary alt | 16.8 MB | **0.859 ms** | — |

Traffic tracks the **compressed** inventory, so the 2-bit form is not being expanded to FP16 in DRAM before the call. The MAC is still FP16. The M3 “ANE mJ” column in that paper is explicitly **not energy per token**.

Residency, packed 2-bit, against the measured **2 MB** working set:

- 2 MB holds on the order of **8M ternary weights** if the tile budget is entirely weights. Activations share it. A 0.4M–a few M model can sit in that working set.
- 20M ternary ≈ **5 MB**. 100M ≈ **25 MB**. 500M ≈ **125 MB**. These stream every token. Apple’s own on-device stack agrees: AFM’s ~3B decoder is 2-bit palettized in **DRAM** (~1.4 GB class), and AFM 3 Core Advanced (2026) is a 20B sparse model with experts in **NAND**, not in an ANE scratchpad. There is no 32 MB private ANE SRAM that swallows a 100M model with zero DRAM traffic. O(1) state removes KV growth (1.5–100 KB). It does not remove the weight stream.

Published decode power is for ordinary quantized transformers, not XRAC. Treat these as ceilings/context:

- Anemone, M3 Pro, 2026-10-24, whole-package: Qwen3-8B on ANE **16.2 tok/s, 17.4 W, 1.10 J/tok**; same model plus a GPU drafter **45.9 tok/s, 20.8 W, 0.49 J/tok**; MLX 4-bit GPU **30.4 tok/s, 33.8 W, 1.20 J/tok**.
- A fused 4B-class INT4 net on iPhone 17 Pro ANE has been shown around **14 tok/s** (CoreML-LLM, Gemma 4 E4B). That is a different architecture and a much larger weight stream.

ANE incremental power at full compute is **watts** (M1 optimum 0.37 pJ/FLOP × ~12 TFLOP/s ≈ 4 W). It power-gates when idle. It is not a milliwatt recurrent core.

## 3. Dispatch and `MLState`

`MLState` (iOS 18 / macOS 15, still the public API) does what it says: the runtime keeps named tensors across `predict` calls, and the host does not have to re-feed them. A few kilobytes of `h` fit. Two catches:

- State is whatever dtype the graph uses. The documented path is FP16/FP32 tensors, and ANE has failed stateful buffers whose width is not a multiple of 32 (Apple Developer Forums, macOS 15.2). Pad `h`.
- The host can read the buffer between calls and must not touch it during a call. Serial use only. That persists state. It does not legalize `int32` shifts, and it does not remove the **~0.2 ms** dispatch floor.

Crossover, batch=1, seq=1, one fused program, using the M1 ternary latencies above plus T-MAC’s scaling (arXiv:2407.00088: BitNet b1.58 **3B**, **30 tok/s on one M2 Ultra core**, **71 tok/s on eight**; `g=4` fits one NEON `TBL`):

- **0.4M–10M.** CPU wins. A 3.5 MB ternary forward is already **0.33 ms** on ANE, mostly overhead. The same add/sub GEMV plus scalar `fixR` on one core, weights in the P-cluster L2 (**16 MB on M4**), is tens of microseconds. Dispatch is the whole ANE step.
- **~10–50M.** Rough tie on a Mac if the ANE graph is truly one program (~0.6–0.9 ms measured for 11–17 MB ternary on M1). A decent NEON kernel still matches or beats it, because 50M×2-bit is ~12 MB and still near L2/SLC. On an iPhone the ANE can win **energy** in this band only after you have paid for a fused FP16 port.
- **50M–150M.** First band where ANE is rational, and only as a **2-bit palettized FP16 approximation**. Weight traffic dominates (~12–40 MB/token). M5 Pro weight-stream GEMV bandwidth rose to about **130–143 GB/s** and beat the GPU only up to **K≈2048**; above that the GPU’s unified-memory path was faster (up to ~221 GB/s). XRAC’s narrow layers sit on the ANE side of that ridge. Expect on the order of **1–2k tok/s on a recent Mac** and a few hundred on a phone, at a handful of watts, **if** `fixR`/`fixA` are rewritten in FP16 and fused. Unfused, you lose.
- **500M.** Bandwidth-bound everywhere (~125 MB/token at 2-bit). GPU tok/s wins; ANE can win J/tok. Still not bit-exact, still not zero-mul.

## 4. Four targets

| Target | Zero-mul helps? | Bit-exact int32? | Best size | tok/s and power (honest range) | Effort | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| **ANE via Core ML** | No. INT4/2-bit LUT only cuts **bytes**; MAC is still FP16/INT8. | No. `int32` is an annotation. Shifts and `floor(log2)` split or become FP16. | 50M–150M as a **different numerics model** | M1 ternary proxies: ~0.3 ms at ~3.5 MB, ~0.6 ms at ~11 MB, ~0.9 ms at ~17 MB. Large transformers: ~10–60 tok/s at ~2–20 W package, not mW. | Months. Alignment, 4D layout, fusion, `MLState`, specialization cache. Private ISA breaks across OS updates; Bryngelson says not to ship on it. | Trap for this architecture. |
| **CPU NEON `TBL` / add-sub** | **Yes.** Ternary is add, sub, or skip. `TBL` (`g=4`, one 16-byte table) if you want T-MAC-style packing. SME/AMX is the wrong unit: M4 SME is an FP32 matrix pipe (~2 TFLOP/s class), i.e. dequant-then-multiply. | **Yes.** Shifts, compares, wrapping adds are the ISA. Your C model already matches Python. | **0.4M–50M**, still sensible toward ~100M on Mac L2/SLC | T-MAC: 30 tok/s/core for a **3B** ternary model on M2 Ultra. A 10M model is ~300× less weight; expect **thousands of tok/s on one P-core** until scalar `fixR` or DRAM dominates. One busy P-core is ~1–5 W, an E-core a few hundred mW. | Low. You already have bit-exact C. | **The Apple port.** |
| **GPU (Metal / MLX)** | Only with a custom integer/ternary shader. Stock MLX is FP16/INT4 MAC. M5’s per-GPU-core tensor units are the same idea. | Possible if you write the shift kernel; not the default path. | **≥100M–500M** when tok/s matters more than watts or exactness | M3 Pro MLX 8B 4-bit: **30 tok/s at 34 W**. Narrow ternary GEMVs can be bandwidth-competitive and will not hit peak TFLOP/s. | Medium-high for a correct integer shader. | Optional speed path. Not the proof. |
| **Custom ASIC / M2** (and an MCU for the tiny models) | **Yes. This is the only target where the multiplier is absent.** | **Yes, by construction.** | Whatever SRAM you size. O(1) `h` is 1.5–100 KB, so the die is weights plus a shift/add datapath. | mW–tens of mW if the design is actually shift-add and SRAM-resident. No 0.2 ms OS dispatch. | The hardware program you already scoped. | **Where the thesis pays rent.** |

## 5. Recommendation

Do not spend a porting cycle on ANE to “run XRAC.” You would ship a palettized FP16 cousin that matches XRAC only as far as the weight alphabet, and you would still pay FP16 MAC energy plus a ~0.2 ms dispatch tax. The 2 MB working-set cliff kills the “20M–100M fully on-chip, zero DRAM” story.

Spend the Apple time on **NEON**, because the C reference is already the kernel: 2-bit ternary add/sub (or `TBL`), then the existing `fixR` / `fixA` integer code. That keeps 0 mismatches, keeps zero multiplies, and beats ANE from 0.4M through tens of millions of parameters.

Keep **MCU + ASIC** as the product path. Use a Mac NEON build as the bit-exact bring-up vehicle. Revisit ANE only if a product requirement is “50M–150M, battery, next to iOS, quality judged in FP16,” and treat that as a second model, not as a verification target.
