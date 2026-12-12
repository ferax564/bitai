The decision turns on which of your measured wins are about bytes and silicon, and which are about removing multiplies. I am checking the current hybrid-linear literature and your measured state bounds so the recommendation stays tied to those results.

**Split the program. Strict 0-multiply is a real silicon result and a bad CPU/GPU LLM strategy. It does not become a CPU/GPU advantage at larger scale.**

On an EPYC or a GPU, a multiply is already almost free next to a DRAM byte. Your own `bitnet.cpp` run is the proof: decode is bandwidth-bound, the tied FP16 `lm_head` is 55.3% of bytes, and unstructured `ReLU²` skipping got slower at 4 threads. Qwen3-Next and Kimi Linear (2025) already took the part of your stack that does transfer — Gated DeltaNet in a **3:1 hybrid with real attention** — and scaled it to 3B–80B. They did it with floating-point state and tensor-core matmuls.

## Q1. What actually transfers to a 100M–3B LLM

**Weight LUTs do not.** Ternary weights plus a lookup-add GEMM is BitNet / T-MAC / `bitnet.cpp`. Same 1.58 bits/weight, same DRAM roof. LUT-81 does not change bytes moved, so it will not beat a tuned `bitnet.cpp` kernel on an EPYC. The open holes on that machine are elsewhere:

| Piece | Transfers to CPU/GPU LLMs? | Why |
|---|---|---|
| 1.58-bit weights | Already shipped | Bandwidth win is real; it is BitNet’s, and you did not beat their kernel |
| LUT-81 / 0-mul GEMM | No | Roofline is bytes, not multiplies |
| Unstructured `ReLU²` column-skip | No | You measured 0.93–0.97× at 4 threads |
| `O(1)` / hybrid recurrence | Yes, the memory curve only | Kills KV growth. Float GDN does this too |
| int32 `DN4` state | No | `max\|S\| = 908K` does not fit in int16. int32 state is **2× the bytes of BF16** |
| 1-token shift | Only as a local mixer | Your gap sweep: it fixes `gap=0` and fails `gap≥1` |
| Ternary / int8 `lm_head` | Yes, and it is the real 2B lever | Body compression made the FP16 head the dominant array |

**Long context.** A pure 1.58-bit `Shift-DeltaNet` does **not** make a 100M–3B model dramatically better. A 3:1 hybrid does, and only for RAM and long-context throughput, not because the multiplies are gone.

Kimi Linear’s measured version of this, at 3B active / 48B total, cut KV cache by up to 75% and raised decode throughput by up to 6× at 1M context, with KDA (finer-grained Gated DeltaNet) plus MLA, ratio 3:1. Qwen3-Next is the same 3:1 pattern (48 layers, every 4th layer is attention). Those papers also kept a short convolution. That matches your gap result exactly.

What your MQAR numbers say will happen if you scale or hybridize:

- The `DN4` vs FP-GDN gap (94.5% vs 99.8% at `P=32`, 71.8% vs 94.0% at `P=64`, 37.1% vs 62% at `P=128`) is a **write-precision** failure. Ternary `q,k` with a power-of-two norm can only write a few discrete directions into the state. More layers do not fix that. Wider state helps capacity linearly; it does not restore the missing mantissa.
- A 3:1 hybrid will look much better on any pair that falls inside an attention window. That is the attention layer doing the recall. On a span longer than the window, or on `gap≥1` if you still only have a 1-tap shift, you fall back onto the MQAR curve you already measured.
- Expect the hybrid to close most of the `P=32` gap and only part of the `P=64` gap. Expect it to miss `gap∈{1,2}` unless the linear layer grows a kernel-4 mixer (the Mamba/GDN conv) or the attention window covers the gap.

**Integer state is the wrong bandwidth optimization.** You load the state once per token. You load every weight every token. For a 1B model the recurrent state is a few megabytes and sits in L3; the weights are hundreds of megabytes. Quantizing `S` cannot move tok/s. And the format you actually verified is int32, which is larger than the BF16 state a normal GDN kernel already uses. A shift-only update also refuses tensor cores, so on a GPU prefill it is slower than the chunked GDN matmul Kimi and Qwen ship.

**`lm_head` and the 2.2× context slope are different bugs.**

- The 2.2× from ctx 128→4096 is KV bytes plus attention, getting worse out to 128K. Hybrid linear attention flattens about three quarters of it. Pure `DN4` would flatten all of it and fail retrieval. 0-mul is irrelevant to that curve.
- The 55.3% `lm_head` is a vocabulary×`d_model` FP16 array that exists because the body got small. Nothing in `XRAC`/`DN4` shrinks it. An int8 or ternary head might. That is a BitNet ablation, and it is worth more on CPU than another 0-mul FFN.

## Q2. Two tracks. Do not insist.

**Verdict: split.**

- **Silicon track — strict 0-mul.** Target **10M–100M, and only while weights stay on-chip.** Ternary 100M is about 20 MB. That is the largest model that still matches the machine where you measured a win: no hardware multiplier (`RV32IC`, `m=false`), multiplier area gone (`0 $mul`, 3.68× smaller Sky130 tile, 2.1× `f_max`). iCE40UP5K (128 KB SPRAM, 0 DSP) is the ~0.5–1M-param end of the same thesis. Your M7 KWS setup is the right experiment.
- **Systems track — LLM efficiency.** 1.58-bit weights + float Gated DeltaNet hybrid + a normal conv + sliding or full attention every 4th block. Let those layers multiply. Compare against BitNet and against FP-GDN, not against a pure transformer only.

**0-mul never becomes a commercial CPU/GPU advantage, at 10M or at 3B.** Those chips are memory-bound. A MAC costs well under 1 pJ; the DRAM byte that feeds it costs 10–100× that. Removing the MAC changes area on Sky130. It does not change tok/s or joules on an EPYC once the bytes are fixed. The advantage flips to ASIC/FPGA/MCU the moment the part has a multiplier or a memory bus — which is the definition of the commercial CPU/GPU target, at every parameter count.

Above ~100M you are on DRAM. Energy per token then tracks bytes. A 0-mul ternary model and a BitNet ternary model move almost the same bytes, so the silicon story collapses into “we are BitNet, but worse at recall.”

**Would a converged 100M–300M 0-mul LM get a real review?** Not as a language-model breakthrough.

Your LM number is 7.87M params, **6.14M tokens, one seed**. A Chinchilla-scale budget for that model is on the order of 1–2×10⁸ tokens. You are at a few percent of one minimum pass. The −14% PPL vs BitNet and the flat length-extrapolation are legal at matched budget, and they are exactly the kind of gap that shows up early and dies by 10–20 tokens/param. One seed makes it non-publishable as a quality claim. INT8 GRU already matching you at 98–100% vs 99.2% on Demo B says the same thing on the MCU: the win is the datapath, not the learned function.

Kimi already published “hybrid delta beats full attention” at 15T-scale pretraining. A 100M CPU run does not outflank that at NeurIPS or ICLR. It gets desk-rejected as undertrained. Distilling SmolLM2 or Qwen3 into the hybrid is a legitimate **representation** claim if you label it QAT and distill the BitNet and FP-GDN baselines the same way. It is not an architecture-learns-language claim.

Where a finished version of *this* evidence does land: MLSys, ISCA/MICRO, DATE/FPGA, TinyML. The bar there is bit-exact parity, a real chip or place-and-route, energy, and a task the chip can actually hold (KWS now, a SRAM-resident 30–100M LM only if the quality holds after a real token budget).

## Q3. One parallel experiment

Run the hybrid falsifier on the MQAR harness you are finishing. Do not start a 100M pretrain on the 8-vCPU box.

**Option A — `boat.dev`, 1–4 hours, no GPU.**

Three new models, same width and train budget as Milestone 6, same eval (`P = 32/64/128`, `gap ∈ {0,1,2,4}`):

1. `0-mul DN4` with a **4-tap** mixer (depthwise conv, or four shifts). The 1-tap shift is already known to fail `gap>0`.
2. **3:1 hybrid**: three `0-mul DN4` blocks, one sliding-window attention block, window 128.
3. **3:1 control**: three FP-GDN blocks, same attention block.

**Kill, pre-registered:** if (2) is under 95% at `P=64, gap=0`, or under 80% at `gap=2`, stop talking about a 0-mul LLM. The retrieval path reviewers will demand does not survive your constraint. If (2) is within 2 points of (3) at both of those points, the GPU run below is justified. If (2) only wins because of the attention layer, write that down and keep 0-mul on the silicon track.

**Option B — one rented GPU, a few hours, about $5–$20.**

Only if A survives. Matched ladder on FineWeb-Edu, BPE-4096, val BPB every checkpoint, plus the same MQAR/passkey at the trained length, plus `max|S|` and the fraction of int32 states past `2^30`.

- 30M params, four models, at least **10 tokens/param** (300M tokens): FP transformer, BitNet-b1.58 transformer, 3:1 FP-GDN+SWA, 3:1 `0-mul DN4`+SWA.
- Promote only the hybrids to 100M if the 30M gap is small. Target ≥5 tokens/param. One 4090 for ~4 h is enough for the 30M rung and a partial 100M rung; an H100 gets you further inside the same dollar cap.
- **Kill:** relative val BPB of 0-mul hybrid worse than FP-GDN hybrid by **>3%** at 20% of the budget and still widening — stop. Also kill if `|S|` saturates or BPB blows up past length 2048.
- Side measurement, one extra fine-tune, not a fifth architecture: int8 `lm_head` and ternary `lm_head` on the BitNet 30M run, BPB versus head bytes. That is the 55% byte problem. If int8 costs ≤0.005 BPB, it is a larger CPU win than 0-mul, and it is a kernel change rather than a new model family.

Do not rent the GPU to “scale DN4 to 300M and see.” A single undertrained 300M run cannot answer the question. The ladder can.

## Q4. What you can defend today

- The publishable result is the vertical stack you already measured: multiply-free `XRAC` / `Shift-DeltaNet`, bit-exact from Python through WASM and `RV32IC` (`m=false`) to Sky130 (`0/29.16M` mismatches, `0 $mul`, 3.68× area, 2.1× `f_max`, modeled on-chip energy 1.4× vs M1 and about 2.4–3× vs INT8). Pair it with the negative results. Unstructured activation sparsity does not survive DRAM. Host NPUs with a fixed FP16 MAC and a dispatch floor do not benefit. INT8 GRU matches accuracy when a multiplier exists.
- The MQAR matrix is part of the paper, including the losses. One shift fixes `gap=0`. It does not fix longer gaps. 0-mul `DN4` falls off faster than FP-GDN as the number of pairs grows (71.8% vs 94% at `P=64`). That is the result that tells the community where the method stops.
- The 115.7 / 117.9 PPL numbers stay in the paper only as a matched-budget, early-training, one-seed observation at 8M. They are not a claim that you beat BitNet.
- The trap is “0-mul makes real LLMs faster on CPUs and GPUs, so scale it to 1B.” Physics and your 2B4T profile say the opposite. The second trap is a hybrid that uses FP attention for recall and is still described as 100% multiply-free. The third is calling int32 state a memory reduction. It is bigger than BF16, and you have not measured it past 2,048 tokens.

Keep Milestone 7 pointed at Speech Commands versus INT8 DS-CNN on the iCE40, with 0 DSP. That is the scale at which every number you have already measured is the right number.
