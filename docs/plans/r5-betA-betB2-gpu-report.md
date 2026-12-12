# Round 5: Bet A (contextual MLP sparsity × Metal sparse/T128 stack) and Bet B2 (distilling SmolLM2 attention into an O(1)-state MLGRU)

- **Date:** 2026-11-29
- **Hardware / software:** Apple M3 Pro, 18 GB. MLX 0.32.5 / mlx-lm 0.32.2 (`.venv-mlx`).
- **Scripts:**
  - `tools/bench_r5_mlp_sparsity.py`: `--self-test`, `--gate0`, `--gate0b`, `--gate1 [--g1-recall-only]`, `--gate2`
  - `tools/bench_r5_distill_mlgru.py`: `--self-test`, `--run`
  - Both `--self-test` suites are green (§3).
- **Raw JSON (not committed):** `/tmp/r5_betA.json` (gate0, gate0b, gate1, gate1_recall, gate2) and `/tmp/r5_betB2.json`. Logs are `/tmp/r5_g0*.log`, `/tmp/r5_g0b.log`, `/tmp/r5_g1*.log`, `/tmp/r5_g2.log` and `/tmp/r5_b2.log`.
- **Models:** only the cached `HuggingFaceTB/SmolLM2-135M` and `mlx-community/Qwen2.5-3B-Instruct-4bit`. Nothing was downloaded and no model above 3B was loaded. Phase 1 and Phase 2 ran strictly one after the other on the GPU.
- **Eval text:** `docs/**/*.md`, snapshotted once to `/tmp/r5_docs_<model>.npy` so concurrent doc edits cannot shift it. Gate 0/1 PPL uses 2 contiguous windows of L = 2048 (4096 tokens).

## Verdicts

| Gate | Verdict | One-line reason |
|---|---|---|
| A-0 zero-shot oracle MLP sparsity | **KILL (zero-shot)** | Qwen-3B needs p = 50 % to get near +1 % (best oracle score: +1.08 %; the `full` score: +1.16 %). SmolLM2 is +1.7 % at p = 50 %. SwiGLU is not sparse zero-shot. p = 25 % costs +7.5–8.9 % on Qwen. |
| A-0B trained sparsity (Smol, 1 M tokens) | **FAIL** | Against a dense finetune with the same data and steps: SiLU+top-25 % is +12.5 % docs / +20.1 % text8. ReLU+top-25 % is +91 % / +75 %. ReLU+top-15 % is +103 % / +91 %. 500 steps is far too little to ReLUfy. |
| A-1 2-bit WHT sketch + scalar τ | **KILL** | Best recall at 2× overselect: p = 25 % gives 0.755 mean (gate+up sketch, ds = 1024), and only 3/36 layers reach ≥ 0.95. Gate-only latency is 9.4 % of dense MLP time (passes), but recall fails. Diagnosis: the scalar τ is fine (the exact oracle score under one τ reaches 0.985–0.999). The limit is the gate signal itself: the exact fp gate scores only 0.55–0.62. |
| A-2 sparse Metal MLP kernel | **Speed PASS, gate FAIL** | Bit-exact (rel L2 ≤ 1e-6). 4-bit sparse MLP is **4.07× vs MLX 4-bit at p = 25 %** and 2.42× at p = 50 %. No p meets ≤ +1 % PPL (oracle p = 50 % is already +1.16 %, plus +0.64 % for the W_downᵀ re-quantization). Measured end-to-end decode with the real predictor is 1.19× at p = 25 % and 1.49× at p = 10 %, but greedy agreement is only 10–15 % (broken output). T128 × sparse does **not** multiply: at p = 25 % it is slower than sparse 4-bit (0.154 vs 0.102 ms). |
| B2 distillation into O(1) MLGRU | **KILL** | After T_distill = 2.0 M tokens, S1 (m1) has PPL **88.25 vs teacher 28.79 at L = 2048 (3.07×)**, well past the 1.5× kill line. It does beat equal-budget scratch by 4.3× in PPL. Scratch did not reach S1's PPL even at 2× the tokens (4 M). A power-law extrapolation puts the token multiplier at **6.5–9.6×, below 10×**. The m3 − m1 gap is +3.0 %, so m3 is **not** flagged ASIC-only. The state is 34.6 KB, constant, vs 47 MB to 755 MB of KV. |

Peak memory stayed under the 4 GB rule for every completed run:

| Run | ru_maxrss | MLX peak |
|---|---|---|
| A-0 Qwen | 1.90 GB | 2.72 GB |
| A-0B Smol finetune (grad-checkpointed) | 1.14 GB | 3.52 GB |
| A-1 Qwen | 2.19 GB | 2.64 GB |
| A-2 kernels + e2e (36 sparse layers resident) | 3.61 GB | 3.31 GB |
| B2 S1/S2 distill (Stage 2 grad-checkpointed) | 0.78 GB | 2.53 GB |
| B2 scratch (148 M params fp32 + Adam) | 0.78 GB | 3.21 GB |

Three first attempts tripped the scripts' 4 GB guard and aborted on purpose:

- **Qwen Gate 0:** 4.14 GB, caused by evaluating 36 dequantized `W_down` column norms in one batch. Now evaluated one layer at a time.
- **Smol finetune:** 5.11 GB of activations. Now uses per-layer gradient checkpointing, plus `mx.set_memory_limit(3.6 GB)`.
- **B2 Stage 1:** 5.16 GB, from 30 mixers' fp32 scans held at once. Per-layer gradients are now computed and evaluated one at a time; the math is identical because the layers are teacher-forced and independent.

The Mac never froze.

---

## Part 1: Bet A (contextual MLP sparsity)

### Gate 0: zero-shot oracle top-p % MLP sparsity (exact end-to-end PPL, all layers)

At every MLP layer and every token, the script keeps the top-p % of the H intermediate neurons by score, sets the rest to zero, and applies `down_proj`. Scores:

- `full` = |silu(g)·u|·‖W_down[:, i]‖₂
- `act` = |silu(g)·u|
- `gate` = |g|

The p = 100 % path is checked to be identical to the unpatched model.

**Qwen2.5-3B-Instruct-4bit** (H = 11008, dense PPL 4.5346)

| p | full | act | gate |
|---|---|---|---|
| 5 % | 2676 (+58924 %) | 1265 | 4.2e5 |
| 10 % | 7.568 (+66.9 %) | 7.430 (+63.8 %) | 1.1e5 |
| 15 % | 5.847 (+28.9 %) | 5.782 (+27.5 %) | 1.8e5 |
| 25 % | 4.936 (+8.9 %) | 4.876 (+7.5 %) | 3.2e4 |
| 35 % | 4.715 (+4.0 %) | 4.689 (+3.4 %) | 2.4e4 |
| 50 % | 4.587 (**+1.16 %**) | 4.584 (**+1.08 %**) | 9580 |

**SmolLM2-135M** (H = 1536, dense PPL 7.0584)

| p | full | act | gate |
|---|---|---|---|
| 10 % | 25.97 (+268 %) | 27.37 (+288 %) | 2497 |
| 25 % | 8.562 (+21.3 %) | 8.583 (+21.6 %) | 50.25 |
| 35 % | 7.566 (+7.2 %) | 7.573 (+7.3 %) | 18.45 |
| 50 % | 7.197 (+2.0 %) | 7.178 (+1.7 %) | 9.386 |

**Observations**

- **Verdict:** no p ≤ 50 % reaches ≤ +1 % on either model. That is the KILL condition: SwiGLU is not sparse zero-shot.
- **Ranking:** `act` is marginally better than `full`. Weighting by the column norm of `W_down` does not help.
- **|gate| is catastrophic** on both models. Large negative gates are kept, although silu crushes them; this is also why signed-gate predictors are needed in Gate 1.

**Cost of the sparse layout.** Active neuron i needs column i of `W_down`, and MLX 4-bit groups run along H. The sparse kernel therefore re-quantizes `W_downᵀ [H, D]` along D, starting from the already-4-bit weights. That double quantization costs PPL on its own, with no sparsity at all:

| W_downᵀ re-quant | PPL | Δ |
|---|---|---|
| 4-bit g64 (4.5 bpw) | 4.609 | **+1.64 %** |
| 4-bit g32 (5.0 bpw), **used in Gate 2** | 4.564 | +0.64 % |
| 8-bit g64 | 4.532 | −0.05 % |

A real deployment should re-quantize from the bf16 checkpoint, which is not cached here, so this is a pessimistic bound. Inside this budget, though, it uses up most of the 1 % allowance.

### Gate 0B: trained-in sparsity on SmolLM2-135M (pure MLX GPU)

**Setup**

- **Trainable:** the 30 MLPs only (fp32 copies). Attention, norms and embeddings are frozen.
- **Optimizer:** AdamW, lr 2e-4, 30-step warmup, cosine decay. 500 steps × 4 × 512 = **1.02 M tokens** per arm.
- **Data:** alternating text8[0 : 5 M chars] and docs. The docs data excludes the first 12,288 tokens, so the 4096 eval tokens are held out.
- **Mask:** a top-p mask on |a|·‖W_down col‖, with stop-gradient on the score.
- **Eval:** docs (the Gate 0 windows) and text8[99.00 M : 99.04 M].
- **Control:** a dense SiLU finetune with identical steps and data. It is needed because the finetune itself shifts domain (docs 7.05 → 7.68, text8 38.5 → 34.2).

| arm | measured active % | PPL docs (zero-shot → FT) | PPL text8 (zero-shot → FT) | Δ vs dense-FT, docs / text8 |
|---|---|---|---|---|
| SiLU dense (control) | 100 % | 7.053 → 7.676 | 38.54 → 34.23 | 0 / 0 |
| SiLU + top-25 % | 25.0 % | 8.502 → 8.632 | 53.46 → 41.12 | **+12.5 % / +20.1 %** |
| ReLU + top-25 % | 22.8 % (ReLU>0: 31 %) | 67585 → 14.70 | 22119 → 59.77 | +91.5 % / +74.6 % |
| ReLU + top-15 % | 14.8 % (ReLU>0: 31 %) | 65034 → 15.58 | 18659 → 65.34 | +102.9 % / +90.9 % |

**Answer to the pre-check:** no. About 1 M tokens of light finetuning cannot get SwiGLU to 10–20 % active neurons within a 2–5 % PPL delta.

- **ReLU arms:** swapping in ReLU destroys the model (PPL ~6.7e4). The finetune recovers only to about 2× the control's PPL. Natural ReLU sparsity settles at about 31 % positive.
- **SiLU + top-25 % arm:** the best arm, and still at +12.5 % (docs).
- **Literature comparison (not re-measured):** published ReLUfication work uses on the order of 10⁹–10¹¹ tokens, roughly 10³–10⁵× this budget, so this is a budget-limited FAIL rather than a proof of impossibility. Each arm took about 7–8 min.

### Gate 1: 2-bit randomized-WHT sketch with one scalar τ per layer (no argpartition, no sort)

**Sketch construction**

- W rows are transformed as Q₂(H_D(σ ⊙ W)[:, :d_s]):
  - σ is a random ±1 vector.
  - H_D is `mx.hadamard_transform` over D = 2048.
  - The first d_s coordinates are kept.
  - Q₂ is MLX affine 2-bit quantization, g64 (2.5 bpw including scale and bias).
- **Score:** `gate` mode uses the signed ĝ = (D/d_s)·⟨Q₂(Wσ), H(σx)[:d_s]⟩. `gateup` mode uses |silu(ĝ)·û|·‖W_down col‖.

**Calibration and test**

- **Calibration:** τ_l is the (1 − m·p) quantile of the score over 512 calibration tokens (docs offset 12,288).
- **Test:** the next 512 tokens.
- **Recall:** per token, Σ_{selected ∩ top-p} s\* / Σ_{top-p} s\*, where s\* is the exact `full` oracle score. It is then averaged over tokens and over the 36 layers.

**Mass recall** (Qwen, mean over 36 layers, with the worst layer and the count of layers ≥ 0.95)

| predictor (bpw rel. to W_gate) | p = 10 %, 1.5× | p = 10 %, 2× | p = 25 %, 1.5× | p = 25 %, 2× | p = 50 %, 1.5× |
|---|---|---|---|---|---|
| **exact oracle score, scalar τ (ceiling)** | **0.985** (min 0.87, 33/36) | 0.997 (35/36) | **0.999** (36/36) | 1.000 | 1.000 |
| exact fp gate, scalar τ | 0.583 (2/36) | 0.606 | 0.554 | 0.619 (9/36) | 0.803 |
| 2-bit gate, no WHT, d_s = 2048 (2.5) | 0.553 | 0.586 | 0.560 | 0.629 | 0.803 |
| 2-bit gate, WHT, d_s = 2048 (2.5) | 0.553 | 0.584 | 0.556 | 0.625 | 0.801 |
| 2-bit gate, WHT, d_s = 1024 (1.25) | 0.453 | 0.504 | 0.547 | 0.632 | 0.797 |
| 2-bit gate, WHT, d_s = 512 (0.62) | 0.376 | 0.438 | 0.529 | 0.625 | 0.794 |
| 2-bit gate+up, WHT, d_s = 1024 (2.5) | 0.513 | 0.582 | 0.663 | **0.755** (min 0.66, 3/36) | 0.869 |
| 2-bit gate+up, WHT, d_s = 512 (1.25) | 0.388 | 0.457 | 0.572 | 0.675 | 0.831 |

**End-to-end PPL with predicted masks** (all 36 layers, Qwen dense 4.5346; original `down_proj`)

| predictor | target p, m | measured active | PPL | Δ |
|---|---|---|---|---|
| gate, d_s = 1024 | 25 %, 1.5× | 37.8 % | 46.25 | +920 % |
| gate, d_s = 1024 | 25 %, 2× (= 50 %, 1×) | 49.3 % | 20.35 | +349 % |
| gate, d_s = 1024 | 50 %, 1.5× | 74.2 % | 6.890 | +52 % |
| gate+up, d_s = 512 | 25 %, 1.5× | 36.6 % | 11.07 | +144 % |
| gate+up, d_s = 512 | 25 %, 2× | 49.1 % | 7.452 | +64 % |
| gate+up, d_s = 512 | 50 %, 1.5× | 74.7 % | 5.235 | +15.4 % |

**Predictor latency** (batch-1 decode, 12 distinct layers cycled, ms per layer; dense MLX 4-bit MLP = 0.446 ms)

| predictor | ms | % of dense MLP |
|---|---|---|
| gate d_s = 2048 | 0.072 | 16.2 % |
| **gate d_s = 1024** | **0.042** | **9.4 %** ✓ |
| gate d_s = 512 | 0.025 | 5.7 % |
| gate+up d_s = 1024 | 0.089 | 19.9 % |
| gate+up d_s = 512 | 0.053 | 11.8 % |

**Reading**

1. **The scalar threshold is not the problem.** With perfect scores, one τ per layer captures ≥ 98.5 % of the oracle mass at 1.5× overselect. Removing argpartition costs almost nothing.
2. **The gate alone is the problem.** Exact fp32 `x·W_gate` under the same τ reaches only 0.55–0.62 recall at p ≤ 25 %. In Qwen-3B, |silu(g)·u| is dominated by `u` and by negative-g/large-u neurons as often as by g. The 2-bit sketch loses essentially nothing relative to the exact gate (0.553 vs 0.583). WHT rotation brings no measurable recall gain at full dimension. Sub-sampling to d_s = 1024 costs about 0.1 at p = 10 %.
3. **Adding `up` helps (0.63 → 0.755) but doubles the cost.** At 2.5 bpw-equivalent (d_s = 1024 for both), the predictor costs 20 % of the MLP, which fails the ≤ 10 % latency bar while still failing recall. **Gate 1: KILL.** The 95 % recall bar needs a predictor that estimates the product, such as a learned low-rank predictor (Deja Vu) or a ReLU-fied model, not a gate sketch.

### Gate 2: sparse Metal MLP kernels (Qwen2.5-3B shape D = 2048, H = 11008, batch 1)

**Kernels** (in `tools/bench_r5_mlp_sparsity.py`, via `mx.fast.metal_kernel`)

- **gate/up kernel** (one simdgroup per neuron):
  - Reads the predictor score and the scalar τ directly. Inactive simdgroups exit before touching weights.
  - Active ones stream their `W_gate`/`W_up` rows: MLX 4-bit g64 as `uint4` loads, or T128 5-trits/byte rows.
  - Fuses silu(g)·u.
- **down kernel:**
  - One thread per output word. The grid's y axis splits H into chunks of `CH` (swept: q4 best at 128, T128 at 64).
  - It skips rows with a uniform branch on `score > τ` and accumulates aⱼ·`W_downᵀ[j]` with atomics.
  - T128 rotates on the output side: y = T₁₂₈(Σ aⱼ r̂ⱼ). Input-side rotation would make the sparse `a` dense within each 128-block.
- No argpartition, sort, compaction or host sync anywhere.
- T128 rows are packed with `pack_ternary_g128` from `tools/bonsai_ternary_g128.py` (read-only import). They are ternarized real Qwen weights, so this tests speed only. Zero-shot ternary Qwen is not a usable model, and no quality is claimed for T128.

**Exactness** against the dense dequantized fp32/fp64 reference with the same mask, rel L2:

| path | a | y |
|---|---|---|
| sparse 4-bit, real Qwen layer 0, p = 25 % | 3.8e-7 | 4.4e-7 |
| sparse 4-bit, p = 100 % | 4.1e-7 | 4.6e-7 |
| sparse T128, Qwen layer 0, p = 25 % | 2.6e-7 | 9.3e-7 |

All are below the 1e-4 bar. The first Gate 2 run reported 1.6e-4 for q4, which was an artifact of dequantizing the reference with Qwen's fp16 scales. With an fp32 reference it is 3.8e-7, as above. The self-test also covers random weights at p ∈ {0.3, 1.0}.

**Timing method:**

- 6 distinct real Qwen layers (0, 6, …, 30) are cycled, at 38–45 MB per layer per format, well above the SLC.
- Each timing is 30 reps × 6 layers per eval, median of 3.
- Masks are random at density p (contextual sparsity is unstructured).
- Dense MLX 4-bit MLP (`gate_proj`/`up_proj`/swiglu/`down_proj`) = **0.415 ms**. Dense FP16 = 0.986 ms.

| p | sparse 4-bit ms | × vs MLX 4-bit | × vs FP16 | sparse T128 ms | × vs MLX 4-bit | × vs FP16 | bytes-theory × (q4 / T128 vs q4) |
|---|---|---|---|---|---|---|---|
| 10 % | 0.085 | **4.90** | 11.7 | 0.091 | 4.54 | 10.8 | 9.6 / 25.7 |
| 20 % | 0.093 | **4.47** | 10.6 | 0.132 | 3.15 | 7.5 | 4.8 / 12.9 |
| 25 % | 0.102 | **4.07** | 9.7 | 0.154 | 2.69 | 6.4 | 3.9 / 10.3 |
| 50 % | 0.171 | **2.42** | 5.8 | 0.278 | 1.49 | 3.5 | 1.9 / 5.1 |
| 100 % | 0.319 | 1.30 | 3.1 | 0.529 | 0.78 | 1.9 | 0.96 / 2.6 |

**Notes**

- **Fusion inflates the ratios.** At p = 100 % the sparse 4-bit kernel is already 1.30× faster than MLX's 4-op MLP (2 launches, fused swiglu, 124 GB/s), so about 1.3× of every ratio comes from fusion, not sparsity. Measured q4 speedups exceed the bytes-only theory at p ≥ 25 % for that reason. At p ≤ 10 % they fall below it because a ~0.08 ms launch/latency floor dominates.
- **T128 × sparse does not multiply on M3 Pro.** The ternary decode (5 trits per byte, div/mod by 3) is compute-bound. At equal p, T128 is 1.1–1.7× *slower* than sparse 4-bit even though it moves 2.6× fewer bytes. At p = 10 %, both sit on the launch floor. The best stack measured is 4.5× vs MLX 4-bit, against the 25.7× bytes theory.

**Full pipeline** (2-bit gate sketch with d_s = 1024 + calibrated τ at 2× overselect + sparse kernels; predictor alone 0.039 ms)

| target p (×2 overselect) | sparse 4-bit ms | × vs MLX 4-bit | × vs FP16 | sparse T128 ms | × vs MLX 4-bit |
|---|---|---|---|---|---|
| 10 % (≈ 20 % active) | 0.142 | 2.93 | 7.0 | 0.187 | 2.22 |
| 25 % (≈ 50 % active) | 0.222 | 1.87 | 4.4 | 0.332 | 1.25 |
| 50 % (≈ 100 % active) | 0.364 | 1.14 | 2.7 | 0.573 | 0.72 |

**Measured end-to-end decode** (Qwen2.5-3B-4bit, all 36 MLPs replaced by predictor + sparse 4-bit kernels; ctx 512, 48 greedy tokens, best of 2)

| config | ms/token | speedup | greedy agreement with dense |
|---|---|---|---|
| dense (mlx-lm) | 14.46 | 1.00× | 100 % |
| p = 50 %, 2× (≈ 100 % active) | 17.71 | 0.82× | 98 % |
| p = 25 %, 2× (≈ 49 % active) | 12.12 | 1.19× | **10 %** |
| p = 10 %, 2× (≈ 19 % active) | 9.70 | 1.49× | **15 %** |

**Projected vs measured.** Using the microbench numbers, the p = 10 % pipeline would save 36 × (0.415 − 0.142) = 9.8 ms per token, projecting 4.6 ms/token (3.1×). The measured saving is only 4.8 ms (1.49×). Two effects explain the gap:

- Isolated per-call timings overstate. 36 × 0.415 ms = 14.9 ms already exceeds the whole 14.46 ms decode step, because in a real graph the dense MLP launches overlap.
- The p = 50 %/2× case is slower than dense: its predictor selects almost everything, and the sparse kernels at 100 % lose their fusion edge in situ.

**Gate 2 verdict.** The kernel-level speed criterion passes: ≥ 2× vs MLX 4-bit for p ≤ 50 % (4.07× at p = 25 %). The gate's quality condition fails, because no p achieves ≤ +1 % PPL:

- oracle p = 50 % = +1.16 % before the +0.64 % layout cost
- the real predictor at 2× overselect = +64 % to +349 %
- measured end-to-end, the only configurations faster than dense produce different text (≤ 15 % greedy agreement)

The theoretical T128 × sparse stack at p = 10/20/25 % is 25.7× / 12.9× / 10.3× vs MLX 4-bit by bytes. Measured, it reaches 4.5× / 3.2× / 2.7× and never beats plain sparse 4-bit. **Gate 2: FAIL** (speed yes, quality no).

**Bet A bottom line.** The mechanism (thresholded sparse kernels with no sort) is real and bit-exact. It is up to 4.9× faster at the kernel level and 1.5× faster measured end to end. But Qwen2.5-3B's SwiGLU MLP has no exploitable zero-shot sparsity at ≤ 1 % PPL, and a cheap gate sketch cannot find the sparsity that does exist. The next step, if pursued: ReLUfication at a real token budget (≥ 1e9 tokens, so not on this Mac), and a learned product predictor.

---

## Part 2: Bet B2 (distilling SmolLM2-135M attention into an O(1)-state MLGRU)

### Setup

**Teacher.** `SmolLM2-135M` frozen bf16: 30 layers, d = 576, GQA with 9 q heads / 3 kv heads, head dim 64.

**Student.** The teacher, with every attention block replaced by an MLGRU mixer (d = 576, state 576 per layer). Embeddings, all MLPs and the LM head are copied from the teacher and frozen; the self-test checks they stay bit-identical. The mixer:

- f, c, g = W_f x + b_f, W_c x, W_g x, all ternary {−1, 0, +1} × absmean scale (STE).
- **S1 (m1):** a = sigmoid(f).
- **S2 (m3):** a = 1 − 2^−k, k = clip(round(softplus f / ln 2), 1, 8) with STE. This is exactly h ← h + ((c − h) >> k).
- h_t = a_t h_{t−1} + (1 − a_t) c_t, and y = W_o(sigmoid(g) ⊙ h).
- **Init (RADLADS-style transfer):** W_c ← GQA-expanded teacher `v_proj`; W_o ← teacher `o_proj`; b_f spreads k = 1…8 time scales across channels. W_f and W_g are random.
- Trainable: 39.9 M mixer parameters, plus the norms in Stage 2.

**Data.** All of text8 tokenized once with the SmolLM2 tokenizer (19.6 M training tokens; the last 100 K are held out). A fixed-seed permutation of non-overlapping 513-token windows gives every arm an identical stream.

**Eval.** Two held-out sets of 8192 tokens each, at L = 512 (16 windows) and L = 2048 (4 windows):

- in-domain: the last 8192 text8 tokens
- OOD: the first 8192 tokens of the `docs` snapshot

The student is a recurrent scan, so L = 2048 is a 4× length extrapolation over the T = 512 training length.

**Training stages**

- **Stage 1** (per-layer attention → recurrence transfer):
  - Teacher-forced: each mixer gets the teacher's normalized input to attention at its layer, and the target is the teacher's attention-block output.
  - Loss: normalized MSE averaged over the 30 layers.
  - Adam lr 1e-3 with cosine decay; 244 steps × 8 × 512 = **0.999 M tokens**.
- **Stage 2** (end-to-end logit KD):
  - Loss: KL(teacher ‖ student) on full 49,152-way logits.
  - Mixers and all RMSNorms train (fp32 master weights computing in bf16). MLPs and embeddings stay frozen.
  - Adam lr 1e-4, 100-step warmup, cosine decay; 976 steps × 2 × 512 = **0.999 M tokens**. Gradients are checkpointed per layer.
- **T_distill = 1,998,848 tokens per student**, counting both stages.

**S-scratch (control).** Same m1 architecture, with *every* weight re-initialized (148 M parameters, fp32, Adam lr 1e-3, CE). It trains on the identical token stream for **2 × T_distill = 3,999,744 tokens**, with trajectory evals every 0.5 M tokens.

A first Stage 2 attempt at lr 3e-4 with a 2-step warmup diverged in the smoke test (KL 3.2 → 6.4). It was fixed to lr 1e-4 with a 100-step warmup before the real run.

### Results: held-out PPL

| model | tokens trained | text8 L = 512 | text8 L = 2048 | docs L = 512 | docs L = 2048 | ×teacher, text8 L = 2048 |
|---|---|---|---|---|---|---|
| Teacher SmolLM2-135M | (2 T pretrain) | 34.28 | **28.79** | 11.56 | 7.33 | 1.00 |
| S1 m1-distill, after Stage 1 only | 1.0 M | 200.8 | 194.8 | 1215 | 1202 | 6.77 |
| **S1 m1-distill, final** | **2.0 M** | 95.05 | **88.25** | 618.9 | 642.7 | **3.07** |
| S2 m3-distill, after Stage 1 only | 1.0 M | 206.5 | 200.0 | 1171 | 1189 | 6.95 |
| **S2 m3-distill, final** | **2.0 M** | 97.45 | **90.94** | 601.6 | 608.9 | **3.16** |
| S-scratch, final | 4.0 M (2× budget) | 255.4 | 253.6 | 5.3e5 | 5.2e5 | 8.81 |

**Trajectory.** Quick metric: text8 L = 512 on 4096 held-out tokens. Token counts are total training tokens.

| total tokens | S1 m1 | S2 m3 | S-scratch |
|---|---|---|---|
| 0.5 M | — | — | 975.4 |
| 1.0 M (end of Stage 1) | 200.8* | 206.5* | 691.4 |
| 1.25 M | 108.9 | 113.6 | — |
| 1.5 M | 95.2 | 97.7 | 528.5 |
| 1.75 M | 84.1 | 87.6 | — |
| **2.0 M (= T_distill)** | **82.2** | **84.9** | **357.6** |
| 2.5 M | | | 313.1 |
| 3.0 M | | | 266.8 |
| 3.5 M | | | 241.2 |
| 4.0 M | | | 232.3 |

\*16-window full eval. S1 is still improving at the end of Stage 2 (84.1 → 82.2 over the last 0.25 M tokens), so the curve is flattening but has not converged.

**O(1) state vs KV cache** (fp16 bytes; asserted in the self-test)

| L | teacher KV (30 × 2 × 3 × 64 × L × 2 B) | student MLGRU state (30 × 576 × 2 B) | ratio |
|---|---|---|---|
| 2,048 | 47.2 MB | **34.6 KB** | 1,365× |
| 8,192 | 188.7 MB | 34.6 KB | 5,461× |
| 32,768 | 755.0 MB | 34.6 KB | 21,845× |

### Verdict

1. **Quality: KILL.** S1 reaches 3.07× teacher PPL at L = 2048 in-domain, past the 1.5× line (PASS needs ≤ 1.25×). OOD on docs it is 88× the teacher (643 vs 7.3). A 576-wide elementwise recurrent state cannot hold what 30 layers × 2048 tokens of KV hold, and 2 M tokens does not close that gap. Length extrapolation is fine: L = 2048 PPL is lower than L = 512 for every student, so the recurrence generalizes past its T = 512 training length.
2. **Token efficiency: below 10×.** At equal budget (2 M tokens), S1 beats scratch by 4.35× in PPL (82.2 vs 357.6). Scratch at 2× the budget (232.3) is still 2.8× worse than S1, so the measured tokens-to-equal-PPL multiplier is **> 2×**. Power-law fits to the scratch trajectory (log-log over the last 6 or 4 points, or with an additive floor of 20 or 30) put scratch's tokens to reach PPL 82.2 at **13–19 M**, which is **6.5–9.6× T_distill**. All fits fall below 10×. Early-training extrapolations usually flatten later, which would raise the multiplier, so ≥ 10× is plausible but **not established**. By the stated gate this is not a PASS.
3. **The scratch comparison is lopsided OOD.** Scratch PPL on docs is 5.2e5, essentially no knowledge outside text8, while the distilled students keep 600-ish PPL because the teacher's frozen MLPs and embeddings carry general knowledge. That asymmetry is the real value of distillation here, but it is not what the token gate measures.
4. **m3 vs m1: +3.0 % PPL** (90.94 vs 88.25 at L = 2048), below the 5 % flag, so **m3 is not ASIC-only** under distillation. At OOD docs, m3 is slightly *better* (608.9 vs 642.7). The multiply-free shift-leak recurrence costs only about 3 % once the rest of the network is pretrained, compared with +0.10 BPB from scratch in R4.

**Bottom line.** The distillation pipeline works: Stage 1 transfer plus KD beats scratch 4.35× at equal tokens and keeps OOD knowledge. But an O(1)-state, d = 576 MLGRU does not recover near-teacher quality within 2 M tokens (3.07×), and the ≥ 10× token-efficiency claim is not demonstrated (extrapolated 6.5–9.6×). The most likely fixes, none tested here:

- larger state (multi-head matrix state, as in GLA or RWKV-7 style, with d_k × d_v per head)
- more Stage 2 tokens (the curve is still falling)
- a short-window attention hybrid

---

## 3. Self-tests

Both suites were re-run after the final code edits.

`tools/bench_r5_mlp_sparsity.py --self-test` covers the sparse Metal kernels, the WHT sketch with the scalar-τ predictor, and the oracle pruning identity:

```
[PASS] sparse 4-bit MLP p=0.3 (rel L2 a/y < 1e-4) 4.6e-07/5.9e-07
  [PASS] sparse 4-bit inactive rows exactly 0 (p=0.3) 
  [PASS] sparse T128 MLP p=0.3 (rel L2 a/y < 1e-4) 2.3e-07/4.5e-07
  [PASS] sparse 4-bit MLP p=1.0 (rel L2 a/y < 1e-4) 4.9e-07/8.5e-07
  [PASS] sparse 4-bit inactive rows exactly 0 (p=1.0) 
  [PASS] sparse T128 MLP p=1.0 (rel L2 a/y < 1e-4) 2.5e-07/7.0e-07
  [PASS] mx.hadamard_transform blocks == t128_numpy 
  [PASS] WHT identity: 8-bit full-dim sketch == x.W^T (rel < 1e-2) 5.4e-03
  [PASS] 2-bit ds=D/2 sketch correlates with exact gate (r > 0.6) r=0.650
  [PASS] scalar tau hits target fraction on calibration 0.200
  [PASS] mass recall bookkeeping (4/(4+3)) 
  [PASS] patched dense == unpatched PPL 50.56189 vs 50.56189
  [PASS] oracle p=100% == dense PPL 
  [PASS] oracle keeps exactly k=round(p*H) neurons per token [384 384 384] k=384
  [PASS] oracle p=25% changes PPL (mask active) 63.8418 > 50.5619
  [PASS] requantized W_down^T quantized_matmul(transpose=False) == a @ deq(W_down^T) 6.7e-07
self-test ALL GREEN {'peak_rss_gb': 0.64, 'mlx_peak_gb': 0.518}
```

`tools/bench_r5_distill_mlgru.py --self-test` covers MLGRU scan parity, frozen-MLP gradient isolation and O(1) state accounting:

```
[PASS] chunked scan == sequential recurrence (max |err| < 1e-4) 4.8e-06
  [PASS] m1: recurrent step-decode == parallel scan (fixed [B,d] state) 7.5e-08
  [PASS] m3: recurrent step-decode == parallel scan (fixed [B,d] state) 1.4e-07
  [PASS] m3 decay is exactly 1 - 2^-k, k integer in [1, 8] 
  [PASS] trainable = mixers + norms only (no mlp/embed) 211 tensors
  [PASS] gradient tree has no MLP / embedding entries 
  [PASS] MLP + embedding weights bit-identical after an optimizer step 91 tensors
  [PASS] mixer weights moved 
  [PASS] W_c init == GQA-expanded teacher v_proj (head 4 <- kv 1) 
  [PASS] student state constant in L (30*576*2 B = 34,560 B) 
  [PASS] teacher KV = 23,040 B/token (matches R4) 
self-test ALL GREEN {'peak_rss_gb': 0.948, 'mlx_peak_gb': 1.619}
```
