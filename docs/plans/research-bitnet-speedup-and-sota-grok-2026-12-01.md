I'll verify the 2024–2026 papers, `bitnet.cpp` issues, and the byte math before estimating any speedup. Starting with the architecture numbers and the literature that actually overlaps XRAC and Shift-DeltaNet.

**About 1.05–1.15× end-to-end on AVX-512 for a zero-retrain `ffn_down` skip on stock `bitnet.cpp`, and about 1.00–1.05× on AVX2.** The byte ceiling on today’s `BitNet-b1.58-2B-4T` graph is **1.13× even if every down-projection column is skipped**. The larger levers people quote (2–5×, 80% sparsity, “sub-2-bit”) belong to different models, different baselines, or a retrain. The unoccupied work is `Shift-DeltaNet` and a multiplier-free, bit-exact stack — not a faster ternary GEMV.

## 1. Byte budget of `BitNet-b1.58-2B-4T`

Config is `d=2560`, `intermediate=6912`, `L=30`, 20 query heads, 5 KV heads, `head_dim=128`, vocab `128256`, context 4096, tied embeddings, `hidden_act=relu2`. The Hugging Face graph has `gate_proj` as well as `up_proj` / `down_proj`. Counted parameters are **2,412,820,480** (the “2.4B” figure): three FFN matrices, not two. The technical report’s “ReLU² instead of SwiGLU” is the nonlinearity on that gated FFN, not the deletion of the gate ([arXiv:2504.12285](https://arxiv.org/abs/2504.12285)).

| Tensor | Params | Stored bytes in the shipping graph |
|---|---:|---:|
| Q, O | 393.2M | 98.3 MB at 2.00 bpw (`I2_S`) |
| K, V | 98.3M | 24.6 MB at 2.00 bpw |
| `ffn_gate`, `ffn_up`, `ffn_down` | 530.8M each | **132.7 MB each** |
| Norms | 0.44M | ~1 MB |
| Tied `lm_head` / embedding | 328.3M | **656.7 MB at fp16** |
| **Weights read per token** | | **1,178 MB** |

`I2_S` really is 2 bits per weight (`-1,0,+1 → 00,01,10`), not 1.58. The report’s **0.4 GB non-embedding** is `log2(3)` arithmetic (2.084B × 1.585/8 ≈ 0.41 GB). The file you actually stream is the ~1.19 GB `I2_S` GGUF: ~521 MB ternary body + 657 MB fp16 table. Official decode is **29 ms/token (34.5 tok/s)** on an i7-13800H, 8 threads, 128 generated tokens ([model card](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T), [arXiv:2504.12285](https://arxiv.org/abs/2504.12285)). 1,178 MB / 29 ms = **41 GB/s**, which is a real laptop STREAM number, so that fp16 head is in the critical path. The **0.028 J/token** figure is a 7 nm energy model, not a wall measurement.

KV cache, fp16, GQA: `30 × 2 × 5 × 128 × T × 2 = 76,800 × T` bytes.

| Context | KV | `ffn_down` share of traffic |
|---|---:|---:|
| ~128 (the 29 ms setup) | ~5–10 MB | **11.3%** |
| 1K | 79 MB | 10.6% |
| 4K | 315 MB | **8.9%** |
| 32K | 2.52 GB | 3.6% |
| 128K | 10.1 GB | 1.2% |

On your Zen 5 box (39.5 GB/s STREAM) the stock graph’s bandwidth ceiling is `39.5 / 1.178 ≈ 34 tok/s` if the fp16 head is read every token, or `39.5 / 0.603 ≈ 66 tok/s` if that head is also ternary. Your 1.5B model at 75–97 tok/s is consistent with a graph that does not drag a 128k fp16 vocabulary.

## 2. Tier 1 — zero retrain

### What ReLU² sparsity actually is

There is **no published exact-zero measurement on the 2B4T checkpoint**. The number that matters is in [BitNet a4.8, arXiv:2411.04965](https://arxiv.org/abs/2411.04965), and it is much smaller than the abstract’s “over 80%”:

| Model | Down-proj sparsity | Overall sparsity |
|---|---:|---:|
| BitNet b1.58, ~0.7B–7B, their Table | **21.8% / 22.8% / 30.0% / 24.2%** | **6.2–8.2%** |
| BitNet a4.8, same sizes, after ReLU²GLU + top-K continue-train | **80.9–85.6%** | **42.5–44.7%** (≈55% of parameters active) |

Q, K, V, up, and gate on vanilla b1.58 are ~1% sparse. The 80% figure is a **retrained** a4.8 gate, not a property of the released weights. [ReLU² Wins, arXiv:2402.03804](https://arxiv.org/abs/2402.03804) gets ~90% only by **thresholding magnitudes** on models trained with ReLU², and they estimate a 56% FLOP cut, not a measured `bitnet.cpp` speedup. Meta’s 2:4 ReLU² kernel ([arXiv:2503.16672](https://arxiv.org/abs/2503.16672)) is **1.3× on the FFN**, on GPU, after the activation was trained in.

Until you histogram `down_proj` inputs on 2B4T, the honest prior is **~25–40% exact zeros** (the b1.58 table, plus some gain from ReLU²). Treat **≥70%** as a hypothesis, not a fact.

### Amdahl, down-skip only

Speedup if the kernel is perfectly bandwidth-bound and skipping a zero column loads no weight bytes: `1 / (1 − s × 0.1127)` on the stock fp16-head graph.

| Exact-zero rate `s` on `ffn_down` | Short context | 4K context |
|---|---:|---:|
| 0.25 (likely) | **1.03×** | 1.02× |
| 0.40 | **1.05×** | 1.04× |
| 0.55 | 1.07× | 1.05× |
| 0.80 (a4.8, not measured here) | **1.10×** | 1.08× |
| 1.00 (impossible ceiling) | **1.13×** | 1.10× |

`TL2` / `I2_S` pack along K in tiles (`I2_S` group 128; `TL2` is a LUT tile at 1.67 bpw, per [Vec-LUT, arXiv:2512.06443](https://arxiv.org/abs/2512.06443)). A zero rate of 40% almost never zeros a whole group of 128, so a masked tile **does not move fewer bytes**. You only get the table above if you change the layout to column-contiguous and write a new GEMV. That layout fights the LUT that makes `TL2` faster than `T-MAC` ([bitnet.cpp paper, arXiv:2502.11880](https://arxiv.org/abs/2502.11880): TL2 up to 2.32× vs T-MAC, 1.33× vs llama.cpp `TQ1_0`, on an i7-13700H).

Your own sparse-`w2` kernel is the right efficiency prior: **1.19× mean on AVX-512, 1.01× on AVX2**, and in your model that matrix is a much larger share of traffic than 11%. [PR #374](https://github.com/microsoft/BitNet/pull/374) (Jan 2026, unmerged RFC) measured the same trap: at **40% sparsity the sparse kernel was 0.93× the dense SIMD kernel**. The “5×” in that RFC is not a result.

Platform call, stock 2B4T, down-skip only, short context:

- **AVX-512 (Zen 5 / Sapphire Rapids): 1.05–1.15×** if `s` is actually high and you replace the GEMV. Near 1.03× if `s≈0.25`.
- **AVX2 laptops: 1.00–1.05×.** This is the machine behind the 29 ms number. Your AVX2 result was 1.01×.
- **Apple NEON / `TL1` / T-MAC: 1.03–1.12×.** `vtbl` LUT tiles want dense K. A gather-skip kernel gives back much of the byte win. Independent reference: [bitnet.c](https://github.com/ahadalichowdhury/bitnet.c) already does **1.67× vs bitnet.cpp `I2_S`** on an M1 (40 vs 24 tok/s, 4 threads) with a dense kernel and no sparsity.

### Other zero-retrain ideas, ranked by bytes

1. **Quantize the tied fp16 head.** It is **56% of weight traffic**. Ternary head (82 MB) drops the token from 1,178 MB to 603 MB: ceiling **1.95×** if logits survive. Int8 head (328 MB) is a ceiling of **1.39×**. This is already the direction of the merged Jan 2026 embedding-quant work ([PR #379](https://github.com/microsoft/BitNet/pull/379), README “1.15×–2.1×” from parallel kernels **and** embedding quant — not from sparsity). Logit error is the risk. This is not your idea, and it dwarfs down-skip.
2. **1.60 bpw packing** (5 trits/byte: llama.cpp `TQ1_0`, TerEffic, [PENSA, arXiv:2611.10648](https://arxiv.org/abs/2611.10648)). Saves 20% of the **body only** → **≤1.10×** on the stock graph. `TL2` is already 1.67 bpw. Packing and column-skip want opposite layouts; do not multiply the speedups.
3. **Int8 power-of-two scales, fused ReLU²+absmax, deleting float RMSNorm from the CPU path.** These are `O(d)` per layer. Against a ~1 GB matvec they are **1–3% of decode**, under **1.03×**. They matter for your ASIC energy paper, not for `bitnet.cpp` tok/s. Absmax and SubLN stay in Microsoft’s own kernels on purpose.
4. **KV int8.** At the official 128-token decode, KV is ~5 MB. Speedup **≈1.00×**. At 4K, halving 315 MB on a 1,492 MB working set is **~1.12×**. At 32K it would be ~1.5×, but 2B4T was trained at 4K. llama.cpp already ships KV quant. a4.8’s “3-bit KV, no loss” is a trained result.

**Tier-1 total, not the product of the rows above:** **1.05–1.20×** on AVX-512 for down-skip plus the kernel work you can actually land without touching weights. **1.15–1.30×** only if a quantized `lm_head` keeps quality **and** down-sparsity is high. **Not 1.4×.** AVX2 stays inside **1.00–1.10×**. The Amdahl wall for down-skip alone is **1.13×**.

## 3. Tier 2 — predictors and a4.8-style tuning

a4.8 continue-trains W1.58A8 → hybrid 4-bit inputs + 8-bit sparse intermediates (95B+5B in their 100B recipe). Down-proj goes to ~81–86% sparse, up-proj to ~66–71%, attention output is top-50%, **gate stays ~12% sparse**. Abstract: **55% of parameters active**, 3-bit KV, accuracy “comparable” to b1.58 ([arXiv:2411.04965](https://arxiv.org/abs/2411.04965)).

On the stock traffic model, 45% sparsity over the 521 MB body saves ~233 MB. Short-context ceiling **1,178 / 945 ≈ 1.25×**. That is only **~1.13× on top of a perfect 85% down-skip (1.11×)**. You pay a retrain and you still owe the fp16 head.

[TENET, arXiv:2509.13765](https://arxiv.org/abs/2509.13765) (Microsoft, Sep 2025) is the hardware version of this: dynamic N:M activation sparsity, LUT ternary core, 64B:80B weight unpack. Their continue-trained BitNet+DAS cuts ~50% of linear work for **0.24–0.31 points** average accuracy at 1.3B/3B. TENET-ASIC is **27.9× vs bitnet.cpp on a 12700** and **2.7× vs an A100** — a different chip, not a patch.

The 2–5× numbers do not transfer:

- [TurboSparse, arXiv:2406.05955](https://arxiv.org/abs/2406.05955): dReLU, ~90%+ sparsity, Mistral/Mixtral. **2–5×** decode; PowerInfer-2 gets **11 tok/s and 22× vs llama.cpp** on a phone because the dense INT4 MoE does not fit in DRAM. Active params drop to 2.5B / 4.3B.
- [ProSparse, arXiv:2402.13516](https://arxiv.org/abs/2402.13516): 89% on LLaMA2-7B/13B after ReLU swap plus L1 fine-tune. **Up to 4.52× inside PowerInfer**, vs a dense fp16/int baseline.
- [PowerInfer](https://github.com/Tiiny-AI/PowerInfer) only supports ReLU / ReGLU / ReLU², and the speedup is predictor + hot/cold offload.

Those baselines are memory-capacity bound, with FFNs that dominate a 16-bit (or INT4) weight tensor. 2B4T is already ~2-bit and resident. **Tier 2 on this checkpoint is ~1.2–1.4× decode if the retrain reproduces a4.8 sparsity and the head is still fp16, maybe ~1.5–1.8× if the head is quantized too.** It is not 2–5×. Predictor error is an accuracy cost PowerInfer accepts and a bit-exact pipeline cannot.

## 4. Tier 3 — replace attention with `Shift-DeltaNet`

At 1K–4K, attention is not the bandwidth. QKVO is **10.4%** of stock weight traffic, and your own `Shift-DeltaNet` kernel was **60.6 µs/token, 0.48% of decode**. DeltaNet still has `q`, `k`, `v`, and an output projection; the delta update replaces the `O(T)` score, not those matvecs. KV at 4K is 315 MB of 1,492 MB: deleting it is **~1.27×** and ~300 MB RAM. At 32K–128K the same deletion is **~3× and ~10×** on bandwidth and gigabytes of RAM, **if** the model were trained there. 2B4T is not.

That long-context trade is already shipping, in float:

- [Gated DeltaNet, ICLR 2025, arXiv:2412.06464](https://arxiv.org/abs/2412.06464), code [NVlabs/GatedDeltaNet](https://github.com/NVlabs/GatedDeltaNet). The update is `S ← S (α (I − β k kᵀ)) + β v kᵀ` with **float** `α`, `β`, L2-normalized `k`, SiLU, short conv, RMSNorm.
- Qwen3-Next: 3 Gated DeltaNet layers per 1 full attention. Qwen’s claim is **~4× decode at 4K and >10× past 32K vs Qwen3-32B**, mostly because 80B-A3B activates ~3B, not because the mixer is free ([model card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct)).
- Kimi Linear: Kimi Delta Attention, **75% less KV, 6.3× TPOT at 1M tokens vs MLA** (1.84 ms vs 11.48 ms).
- RWKV-7 and Mamba-2 already give `O(1)` state. Hybrids (Nemotron-H ~8% attention layers, Jamba, Falcon-H1) are the production pattern, because pure recurrent mixers lose retrieval. Your MQAR curve (99.95% → 82% from `P=8` to `P=64`, **45.76% at OOD `P=128`**) is the same wall Gated DeltaNet’s authors measured against plain DeltaNet.

[Gated DeltaNet-2](https://research.nvidia.com/publication/2026-12_gated-deltanet-2-decoupling-erase-and-write-linear-attention) (NVIDIA, 2026) and [arXiv:2606.06034](https://arxiv.org/abs/2606.06034) (quantized Gated DeltaNet, **matmul** Neumann inverse for NPUs) move this line further from integer add/sub/shift, not toward it.

## 5. Who is on the same four lines

**Sparse ternary / `bitnet.cpp`.** Occupied by Microsoft. [a4.8](https://arxiv.org/abs/2411.04965) (Nov 2024), [2B4T](https://arxiv.org/abs/2504.12285) (Apr 2025), [bitnet.cpp](https://arxiv.org/abs/2502.11880) (Feb 2025, ACL), [TENET](https://arxiv.org/abs/2509.13765) (Sep 2025), [BitNet v2, TPAMI Nov 2026](https://doi.org/10.1109/TPAMI.2026.3717905). Kernels: `I2_S` (2.00 bpw), `TL1` (ARM, 2.00), `TL2` (x86, 1.67), llama.cpp `TQ1_0`/`TQ2_0` (1.60 / 2.06), [T-MAC](https://arxiv.org/abs/2502.11880). I found **no merged PR** that adds ReLU² column-skip. Open traffic is build breaks, ARM `I2_S` garbage, and the real bug [#588 / #602](https://github.com/microsoft/BitNet/issues/588): several backends ran **SiLU instead of ReLU²** (perplexity ~100 vs ~17). [#374](https://github.com/microsoft/BitNet/pull/374) is an unmerged sparse-ternary RFC whose own table says the sparse kernel loses at BitNet’s sparsity. [#689](https://github.com/microsoft/BitNet/pull/689) (Nov 2026, “Fisher-guided sparse CSR”) has no credible benchmark.

**MatMul-free silicon.** [Zhu et al., arXiv:2406.02528](https://arxiv.org/abs/2406.02528) (v6, Jul 2025; [code](https://github.com/ridgerchu/matmulfreellm)) is the ancestor, and it does **not** remove multipliers. The paper’s own definition is ternary accumulation **plus element-wise Hadamard products**. MLGRU is

`f = σ(x ⊛ W_f)`, `c = τ(x ⊛ W_c)`, `h = f ⊙ h + (1−f) ⊙ c`, `o = (g ⊙ σ(h)) ⊛ W_o`

with **sigmoid, SiLU, and ⊙ multiplies**. The GLU channel mixer is Swish then another Hadamard. They fuse RMSNorm but still compute it. Loihi 2 gets a fixed-point RMSNorm; that is not `0 $mul`. Ternary weight sparsity is ~35% and they say the GPU cannot use it. [ShiftAddLLM](https://arxiv.org/abs/2406.02528) (cited there) reparameterizes **pretrained dense layers** to shift-add; attention stays matmul.

2025–2026 accelerators keep the float residue:

- [TerEffic, arXiv:2502.16473](https://arxiv.org/abs/2502.16473): 1.6 bpw, TMat, **RMSNorm still a module**. 16,300 tok/s on a 370M on-chip FPGA; 727 tok/s on a 2.7B at 46 W.
- [TeLLMe / v2, arXiv:2504.16266](https://arxiv.org/abs/2504.16266), [arXiv:2510.15926](https://arxiv.org/abs/2510.15926), [FPGA 2026 code](https://github.com/UCI-CORSA/TeLLMe_FPGA_2026): LUT matmul, and the authors write that **RMSNorm, absmax, dequant, and SiLU/SwiGLU remain**, fused as **floating-point** elementwise. KV260, ~5 W, up to 25 tok/s.
- [T-SAR, arXiv:2511.13676](https://arxiv.org/abs/2511.13676), DATE 2026: in-register LUT, CPU SIMD, not a multiplier-free norm.
- [VitaLLM, arXiv:2605.00320](https://arxiv.org/abs/2605.00320) / [arXiv:2604.27396](https://arxiv.org/abs/2604.27396): multiplier-free **TINT core for projections only**. Attention is still INT8×INT8 on a Booth path. 16 nm, ~70 tok/s, ~0.2 mm².
- [PENSA, arXiv:2611.10648](https://arxiv.org/abs/2611.10648): end-to-end 2B4T on an Alveo U50, **58 tok/s at context 128, 25 tok/s at 2048**, unchanged model, so the float attention and norm are still there.

No paper in this set reports `0 $mul` in a Sky130 (or any) gate netlist once gating, norm, and scaling are included.

**Ternary + linear attention.** [Ternary Mamba, arXiv:2606.18114](https://arxiv.org/abs/2606.18114) quantizes `in_proj`/`out_proj` to ternary and **leaves embeddings, SSM parameters, norms, and the conv in fp16**. Bi-Mamba ([arXiv:2411.11843](https://arxiv.org/abs/2411.11843), TMLR 2025) and Slender-Mamba (COLING 2025) are 1.58-bit SSM weights, not an integer delta rule. I found **no paper and no repo** with a zero-multiply integer DeltaNet: ternary `q,k`, `||k||² = 2^m` exact, shift-only `α/β`, and an add/sub/shift state update. Float Gated DeltaNet is the occupied neighbor, and it depends on the multiplies you removed (L2 norm of `k`, real `β`, outer products).

**Bit-exact cross-implementation.** I-BERT and I-ViT integerize BERT/ViT, not a generative loop, and they do not hash PyTorch against a placed netlist. PENSA and TeLLMe are deterministic enough to run one model on one FPGA; they do not claim a five-target integer chain. The closest public remark is a 2026 FPGA writeup that **rejected** int8 KV and a cheaper norm because the author wanted bit-exact outputs — a one-board project, not a PyTorch ↔ Sky130 ↔ RV32IC ↔ wasm ↔ AVX identity.

## 6. Novelty and what to do

| Claim | Status |
|---|---|
| Ternary W1.58A8, ReLU², `bitnet.cpp`, TL/I2_S, 1.6 bpw, LUT FPGA/ASIC for the **linear** layers | Crowded. Microsoft, T-MAC, llama.cpp, TerEffic, TeLLMe, TENET, PENSA, T-SAR, VitaLLM. |
| ReLU² / predictor FFN skip as a speedup idea | Crowded. a4.8, TENET, ProSparse, TurboSparse, PowerInfer, ReLU² Wins. On **this** graph the win is ~1.1×. |
| `O(1)` state instead of KV at long context | Crowded. Mamba-2, RWKV-7, Gated DeltaNet, Qwen3-Next, Kimi Linear. They keep a few softmax layers because pure recurrence drops retrieval (your `P=128` MQAR at 46% is the same phenomenon). |
| **Integer `Shift-DeltaNet`** (power-of-two `‖k‖²`, shift `α/β`, add/sub/shift delta, bit-stable `S`) | Unoccupied in what is published through late 2026. |
| **`fixR` / `fixA` / `fixC` with `0 $mul` including norm, gate, and scale**, Sky130HD, and one hash across PyTorch, placed gates, `RV32IC`, wasm32, AVX-512/AVX2 | Unoccupied. Zhu et al. still multiply. Every ternary FPGA paper above still runs a float or INT8×INT8 norm/attention path. |
| `LUT-81` at 2.21 instr/trit vs 5.1–5.3 for a multiply GRU | An implementation of the row above, not a prior kernel. |

**Publish `XRAC` + `Shift-DeltaNet`.** That is the result that is not already a Microsoft paper or a Qwen/NVIDIA hybrid.

**Do not lead with a `bitnet.cpp` PR.** A down-skip PR is worth opening only after a measurement, on the real 2B4T weights, shows exact-zero rate **≥ ~70%** and the new kernel beats **both** `I2_S` and `TL2` by **≥ 1.10× end-to-end at unchanged logits** on AVX-512. If the histogram looks like a4.8’s b1.58 column (22–30%), the PR will lose to the dense kernel, which PR #374 already showed at 40%. The repo is also still digesting correctness bugs (SiLU vs ReLU², ARM `I2_S`). A sparsity patch will sit behind those, and the ceiling if it lands is a few percent to low teens, not a systems paper.

One measurement decides Tier 1: the fraction of exact zeros in `down_proj` inputs of `microsoft/bitnet-b1.58-2B-4T` over a few thousand real tokens, split by layer. Everything else in the Tier-1 range above is algebra on the file you would actually load.
