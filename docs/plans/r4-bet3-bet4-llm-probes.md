# Round 4 — Bet 3 (1-bit Hadamard XNOR prefilter attention) + Bet 4 (multiply-free shift-leak MLGRU, Butterfly-WHT pre-check)

Date: 2026-11-29 · Hardware: Apple M3 Pro, 18 GB · MLX 0.32.5 / mlx-lm 0.32.2 · venv `.venv-mlx`
Scripts: `tools/bench_bet3_xnor_attn.py`, `tools/bench_bet4_shift_mlgru_wht.py` (both `--self-test` green, see §5).
Raw JSON (not committed): `/tmp/bet3_g0k.json`, `/tmp/bet3_kernel2.json`, `/tmp/bet3_g1_{smol,smol_cg,qwen8k}.json`,
`/tmp/bet3_g1_qwen.log` (Qwen 2K/4K per-variant lines), `/tmp/bet4_mlgru.json`, `/tmp/bet4_recall_seed1.json`, `/tmp/bet4_bfly.json`.
Models: only `HuggingFaceTB/SmolLM2-135M` and `mlx-community/Qwen2.5-3B-Instruct-4bit` (cached). No download, no >3B model.

## Verdicts

| Probe | Verdict | One-line reason |
|---|---|---|
| Bet 3 Gate 0 (attention share) | **FLAG** | Qwen-3B attention is 10.0 % of decode at 4K and 16.5 % at 8K. It crosses 15 % only at L\* ≈ 6.8K and reaches 50 % only at ≈ 38K. |
| Bet 3 Gate 1 (1-bit XNOR prefilter) | **KILL** | Best 1-bit variant at Qwen 4K, k=128 + sinks + local window: mass 0.79, **70 % of heads < 0.90**, PPL **+3.1 %**. At 8K it is worse (79 % of heads < 0.90, +6.6 %). Fails both kill tests. |
| Bet 3 Gate 1 (2-bit WHT reference) | KILL on mass, near-pass on PPL | Qwen 2K k=128: PPL +0.36 %, 4K: +1.05 %, 8K: +1.48 %. Mass still < 0.90 on 45–64 % of heads. The 1-bit → 2-bit cliff is large. |
| Bet 3 Metal `popcount(xnor)` kernel | Works, but no end-to-end win | Bit-exact. 2.5–11× faster than FP16 Q·Kᵀ scoring. The full prefilter pipeline (score → top-k → gather → exact attention) is **0.3–0.6× of dense SDPA speed**, because MLX `argpartition` dominates. |
| Bet 4A M3 complementary shift-leak | **Mechanism PASS, quality FAIL** | M3 ≫ M2 on long recall (lag 256: 84 / 91 % vs 7 / 7 %, 2 seeds). Int32 zero-multiply forward verified (ΔBPB 1e-4). But text8 BPB is **+0.102 worse than M1**: fails the ≤ 0.03 PASS bar and sits right on the +0.10 KILL line. M3 does not beat M2 on BPB. |
| Bet 4B post-hoc Butterfly-WHT | **KILL** | Best held-out activation rel-L2 is 0.43, far from < 0.15. At d=8 fp16 it beats equal-byte activation-aware SVD on only 1 of 9 matrices. From-scratch training remains a separate question. |

Peak memory stayed under the 4 GB rule for every run:

| Run | ru_maxrss | MLX peak |
|---|---|---|
| Gate 0 + kernel | 2.13 GB | 2.57 GB |
| Qwen Gate 1, 8K | 1.89 GB | 3.18 GB |
| MLGRU | ≤ 0.68 GB | 1.75 GB |
| Butterfly | 0.48 GB | 2.28 GB |

The first Qwen 8K attempt hit the script's 4 GB guard (4.14 GB) and aborted on purpose. Halving the simulation's score-slab chunk fixed it.

---

## Part A — Bet 3

### Gate 0: decode latency breakdown (batch 1, mlx-lm KV cache, 24 timed tokens)

- **Total:** full `model(y, cache)` step at context L, timed after a chunked prefill.
- **Attention:** 36 (or 30) isolated `mx.fast.scaled_dot_product_attention` calls on (1,Hq,1,D) × (1,Hk,L,D) fp16, using distinct per-layer buffers.
- **Δ:** total(L) − total(32).

| model | L | decode ms/tok | attn (SDPA×layers) ms | attn share | Δ vs L=32 | KV cache | KV / weights |
|---|---|---|---|---|---|---|---|
| Qwen2.5-3B-4bit (16q/2kv, d=128, 36 L) | 512 | 15.46 | 0.49 | 3.1 % | +0.35 | 18 MB | 0.011 |
| | 2048 | 16.34 | 1.22 | 7.4 % | +1.22 | 72 MB | 0.044 |
| | 4096 | 17.03 | 1.70 | **10.0 %** | +1.92 | 144 MB | 0.087 |
| | 8192 | 18.80 | 3.11 | **16.5 %** | +3.69 | 288 MB | 0.174 |
| SmolLM2-135M (9q/3kv, d=64, 30 L) | 512 | 3.93 | 0.32 | 8.2 % | — | 11 MB | 0.044 |
| | 2048 | 4.28 | 0.77 | 18.1 % | +0.13 | 45 MB | 0.175 |
| | 4096 | 4.66 | 1.16 | 25.0 % | +0.51 | 90 MB | 0.351 |
| | 8192 | 5.35 | 1.68 | 31.4 % | +1.20 | 180 MB | 0.702 |

Linear fit: attention cost = slope · L, and everything else is roughly constant.

| | attention ms per 1K tokens | non-attention ms | L\* at 15 % | L\* at 50 % |
|---|---|---|---|---|
| Qwen-3B | 0.398 | 15.3 | **≈ 6.8K** | **≈ 38K** |
| Smol-135M | 0.229 | 3.57 | ≈ 2.7K | ≈ 15.6K |

The KV cache is 36,864 B/token for Qwen (weights 1.66 GB) and 23,040 B/token for Smol (weights 257 MB).
The Δ-based share is higher than the isolated-SDPA share at 8K (21 % vs 16.5 % for Qwen). The difference is KV-cache slicing/update overhead that the isolated microbench leaves out.

**Gate 0 reading:** on a 4-bit 3B model with aggressive GQA (2 KV heads), KV reads are a minority of decode time until roughly 7K tokens. The prefilter could save at most about 10 % at 4K and about 16 % at 8K, even with perfect selection. It only becomes a big lever above about 32K, or at larger batch.

### Gate 1: attention-mass capture and end-to-end PPL

**Setup**

- **Text:** contiguous concatenation of `BitAi/docs/**/*.md`, tokenized by each model's own tokenizer. This is real prose, tables and code, with no network.
- **Patch:** inside prefill, mlx-lm's `scaled_dot_product_attention` is monkeypatched (llama and qwen2 modules).
- **Scoring:** every causal key is scored with the binary code. `sign(Qc)·sign(Kc) = 2·popcount(xnor) − D` is an exact integer identity, checked in the self-test.
- **Selection:** keep the top-k by score (ties broken toward recent keys). The **guard** variant forces the 4 sink tokens and the 32 most recent tokens on top of k. The **pure** variant takes the top-k only.
- **Attention:** exact fp32 softmax and V over the kept set only. Selection is per query head (GQA keys repeated).
- **Mass:** measured on the dense trajectory, so layers are independent. Averaged over queries in the second half of the context, `i ≥ L/2`, then per (layer, head).
- **PPL:** sparse attention in *all* layers. The reference is the same fp32 path with every key kept. It differs from the fused bf16/fp16 SDPA by ≤ 0.15 % (Smol 7.522 vs 7.511; Qwen 8K 3.7335 vs 3.7335).

**Variants**

- `raw`: sign(K), sign(Q).
- `wht`: sign(KH), sign(QH).
- `cwht`: running causal per-head key mean subtracted before WHT.
- `cwhtg`: context-global key mean. Added as an order-preserving upper bound for centering.
- `2bit`: 4-level Lloyd-Max of WHT(K − μ_run) and WHT(Q).

**Qwen2.5-3B-4bit, guard (4 sinks + 32 local + k).** "mass" is the mean captured softmax mass. "≥.98" and "<.90" are the fractions of (layer, head) pairs at k=128.

| L | variant | mass k64 | mass k128 | heads ≥.98 | heads <.90 | ΔPPL k32 | k64 | k128 | k256 |
|---|---|---|---|---|---|---|---|---|---|
| 2048 (dense 4.850) | raw | 0.738 | 0.783 | 5 % | 70 % | +24.4 % | +15.0 % | +7.9 % | +2.8 % |
| | wht | 0.758 | 0.807 | 5 % | 70 % | +13.3 % | +5.9 % | +2.0 % | +0.52 % |
| | cwht | 0.775 | 0.827 | 5 % | 67 % | +9.2 % | +5.7 % | +2.0 % | +0.52 % |
| | cwhtg | 0.780 | 0.832 | 6 % | 66 % | +10.5 % | +5.3 % | +1.7 % | +0.15 % |
| | 2bit | 0.842 | 0.890 | 16 % | 45 % | +3.9 % | +1.3 % | **+0.36 %** | +0.08 % |
| 4096 (dense 3.732) | raw | 0.706 | 0.743 | 3 % | 74 % | +35.7 % | +21.2 % | +11.8 % | +4.8 % |
| | wht | 0.728 | 0.769 | 3 % | 73 % | +20.7 % | +10.0 % | +4.8 % | +1.6 % |
| | cwht | 0.742 | 0.787 | 3 % | 71 % | +16.4 % | +8.1 % | +3.4 % | +1.4 % |
| | cwhtg | 0.747 | 0.793 | 3 % | 70 % | +14.7 % | +7.0 % | +3.1 % | +1.3 % |
| | 2bit | 0.814 | 0.860 | 11 % | 57 % | +5.0 % | +2.2 % | +1.05 % | +0.35 % |
| 8192 (dense 3.734) | wht | 0.695 | 0.732 | 1 % | 79 % | +28.5 % | +13.9 % | +6.6 % | +2.4 % |
| | 2bit | 0.784 | 0.827 | 6 % | 64 % | +6.9 % | +3.4 % | +1.5 % | +0.50 % |

At Qwen 8K only `wht` and `2bit` were run; a full 5-variant sweep at 8K would take hours with this O(L²) simulator.

**Pure Hamming top-k (no sinks / local), Qwen, ΔPPL at k=64 / k=128**

| L | raw | wht | cwht | cwhtg | 2bit |
|---|---|---|---|---|---|
| 2048 | +1562 / +436 % | +1453 / +213 % | +1443 / +622 % | **+17 / +5.3 %** | +546 / +404 % |
| 4096 | +2948 / +934 % | +11979 / +3057 % | +3439 / +1129 % | **+38 / +11.6 %** | +532 / +436 % |
| 8192 | — | +171973 / +91622 % | — | — | +540 / +417 % |

Without the guard, PPL is catastrophic. The binary codes do not rank the attention-sink token (BOS / first token) at the top. Its key is a huge-norm outlier that sign() flattens.

Global centering (`cwhtg`) is the exception: subtracting the true mean makes the sink's code distinctive. Running centering (`cwht`) is *worse* than none in pure mode, because μ changes over time. That makes `q·(k_j − μ_j)` no longer order-preserving across keys j, and early keys are centred with a poor mean.

**SmolLM2-135M, guard, k=128**

| L | variant | mass k128 | heads ≥.98 | heads <.90 | ΔPPL k64 | k128 | k256 | pure k128 |
|---|---|---|---|---|---|---|---|---|
| 1024 (dense 10.87) | raw | 0.810 | 10 % | 63 % | +11.2 % | +4.6 % | +1.5 % | +156 % |
| | wht | 0.896 | 17 % | 40 % | +4.2 % | +2.1 % | +0.72 % | +7.1 % |
| | cwht | 0.895 | 16 % | 38 % | +5.1 % | +1.6 % | +0.52 % | +196 % |
| | cwhtg | 0.902 | 18 % | 35 % | +3.5 % | +1.1 % | +0.30 % | +15 % |
| | 2bit | 0.946 | 41 % | 12 % | +1.4 % | +0.49 % | +0.27 % | +168 % |
| 2048 (dense 7.52) | raw | 0.729 | 6 % | 73 % | +29.1 % | +14.4 % | +6.8 % | +323 % |
| | wht | 0.850 | 10 % | 57 % | +8.7 % | +4.0 % | +1.25 % | +16 % |
| | cwht | 0.837 | 9 % | 60 % | +9.9 % | +4.0 % | +1.3 % | +288 % |
| | cwhtg | 0.860 | 11 % | 52 % | +7.9 % | +3.0 % | +0.97 % | +24 % |
| | 2bit | 0.911 | 28 % | 29 % | +2.2 % | +0.66 % | +0.05 % | +206 % |

**Gate 1 reading**

- **Fable's PASS needs** ≥ 0.98 mass on ≥ 90 % of heads. No configuration gets above 41 % of heads (Smol 1K 2-bit). On Qwen, 1-bit never exceeds 6 %.
- **The KILL condition** (< 0.90 mass on > 25 % of heads) is met by every 1-bit configuration on both models. ΔPPL > 3 % is also met for 1-bit at Qwen 4K/8K with k ≤ 128.
- **Hadamard rotation helps.** `raw` → `wht` halves the PPL damage.
- **Centering helps only a little** under the guard. The running version is harmful without it.
- **Accuracy degrades with context length.** It gets worse from 2K to 8K at fixed k, which is the opposite of what the bandwidth story needs. Fixed k becomes a smaller fraction of L, and attention in later layers is spread across more tokens.
- **The 1-bit → 2-bit cliff is steep.** 2-bit plus guard at k=128 is within ~1 % PPL up to 4K. Even 2-bit fails the mass gate, though: PPL survives because the uncaptured mass is diffuse low-value tail.

### Metal `popcount(xnor)` kernel microbenchmark (Qwen layout: 16 q-heads, 2 kv-heads, D=128)

**Kernel**

- `mx.fast.metal_kernel` with one thread per (kv-head, key).
- K_bin is packed as 4 × uint32 = **16 B/token/kv-head**, against 256 B fp16 (16× smaller).
- Each thread loops over the 8 grouped queries with `popcount(~(q ^ k))`, with zero multiplies, and writes uint8 scores.
- Bit-exact against a numpy reference at every L (and in the self-test across D=64/128 and GQA ratios 1/3/8).
- Timed over 12–36 distinct layer buffers per L, so the system-level cache cannot serve repeat reads. Quiet GPU.

| L | FP16 Q·Kᵀ µs | XNOR µs | XNOR speed-up | dense SDPA µs | prefilter pipeline µs | pipeline vs dense | of which top-k (argpartition) µs | gather + exact attn µs |
|---|---|---|---|---|---|---|---|---|
| 2,048 | 24.6 | 9.7 | 2.5× | 35.7 | 121.4 | 0.29× | 25.6 | 104.9 |
| 8,192 | 72.8 | 15.7 | 4.6× | 94.4 | 187.4 | 0.50× | 100.2 | 80.9 |
| 16,384 | 132.8 | 20.7 | 6.4× | 169.7 | 275.6 | 0.62× | 194.7 | 75.8 |
| 32,768 | 263.2 | 38.8 | 6.8× | 310.0 | 580.9 | 0.53× | 478.5 | 95.4 |
| 65,536 | 485.7 | 44.6 | **10.9×** | 580.1 | 1064.8 | 0.54× | **800.7** | 88.0 |

The pipeline is WHT(q) → pack → XNOR → `argpartition` top-(128+36) → gather K,V → exact SDPA.

**What the kernel shows**

- **Scoring is cheap.** 1-bit scoring is 11× cheaper than FP16 scoring at 64K, and close to its byte ratio once launch overhead amortizes. XNOR reaches 47 GB/s of K_bin, and FP16 Q·Kᵀ reaches 69 GB/s.
- **Selection is the bottleneck.** MLX `argpartition` over (16, L) costs 18× the scoring at 64K, so the end-to-end prefilter is about 2× *slower* than dense fused SDPA at every L.
- **What would fix it:** a fused score + threshold/bucket-select kernel (a radix/histogram top-k with 129 possible scores is trivial). That is required before any wall-clock win, and it is moot until Gate 1 accuracy passes.
- **GQA caveat:** selection here is per query head. A real KV-bandwidth saving needs a group-shared selection (one index set per kv-head), which would lose more mass than reported above.

---

## Part B — Bet 4A: multiply-free complementary shift-leak MLGRU

**Model and training**

- Byte-level LM: vocab 256, 4 layers, d=256, MLP hidden 512, **2.23 M params** (all arms identical).
- Each block is norm → MLGRU token mixer (f, c, g, o projections; forget gate has a bias) → residual, then norm → MLP → residual.
- Chunked closed-form linear scan; the self-test checks it against the sequential recurrence.
- 1500 AdamW steps, batch 32 × 256, on `text8[0:2M]`, about 5–6 min/arm on a shared GPU. Val is `text8[90M:90.05M]`, 195 non-overlapping 256-byte windows with h₀ = 0.

**Arms**

| arm | projections | recurrence | norm / gates / activations |
|---|---|---|---|
| m0 | fp | `h = f·h + (1−f)·SiLU(c)` | RMSNorm, σ output gate, SiLU MLP |
| m1 | ternary STE, absmean fp scale | same as m0 | same as m0 (fp gate and RMSNorm) |
| m2 | ternary STE, power-of-2 scale | naive `h = (h >> k) + u`, k∈0..7 | shift-norm, pow2 gate, ReLU |
| m3 | ternary STE, power-of-2 scale | complementary `h = h + ((u − h) >> k)`, k∈1..8 | shift-norm, pow2 gate, ReLU |

Details for m2/m3:

- **k:** chosen from the gate pre-activation by STE. For m2, k = round(−log₂σ(f)). For m3, k = round(softplus(f)/ln2) = round(−log₂(1 − σ(f))).
- **u:** `clip(c, −2, 2)`.
- **Shift-norm:** `x · 2^−⌊log₂ mean|x|⌋ · 2^round(log₂ g)`. It uses an L1 statistic because RMS would need squares.
- **Output gate:** `2^−j` with j ∈ 0..3, or 0.
- **Ternary head**, with power-of-2 scales.

**Recall task**

- One `KEY k v` triple, then `lag` random filler letters, then `QRY k`; predict v (16 values, chance 6.25 %).
- Trained separately per arm for 1200 steps, with a lag curriculum ramping 8 → 256 over the first 60 % of steps.
- The original 4-pair fixed-lag task stayed at chance for m0, so it was replaced.

| arm | val BPB | train BPB (50K) | Δ vs m1 | recall lag32 / 128 / 256 (seed 0) | (seed 1) | k histogram (val) |
|---|---|---|---|---|---|---|
| m0 fp-mlgru | **2.023** | — | −0.055 | 48 / 50 / 49 % | 61 / 63 / 64 % | — |
| m1 ternary + fp gate | 2.078 | 1.674 | 0 | 5 / 4 / 5 % (did not learn) | **100 / 100 / 100 %** | — |
| m2 zero-mul naive decay | 2.148 | 1.826 | +0.071 | 57 / 61 / **7 %** | 78 / 81 / **7 %** | k=0: 38 %, k=7: 21 % |
| m3 zero-mul comp-leak | 2.180 | 1.792 | **+0.102** | **99.8 / 98.4 / 84 %** | **96 / 100 / 91 %** | k=1: 51 %, k=8: 24 % |

m0 "train BPB" is missing because that column was added after m0's LM run. The val–train gap (~0.4 BPB) is small-corpus overfitting: 2M bytes trained for ~6 epochs.

**Pure-integer forward of trained weights** (int64 storage, values certified < 2³¹, Q16 fixed point; ops: `+ − >> <<`, compares, select)

| arm | STE-sim BPB | int BPB | Δ | argmax agreement | max abs int | int32-safe |
|---|---|---|---|---|---|---|
| m2 | 2.1484 | 2.1483 | −5e-5 | 99.996 % | 5.5e7 | yes |
| m3 | 2.1800 | 2.1799 | −1e-4 | 99.97 % | 2.9e7 | yes |

How each operation is done without a multiply:

- **Ternary mat-vec:** a masked add/sub. For speed it is computed as an exact float64 BLAS product with the {−1,0,1} matrix. Every partial sum is < 2⁵³, so the result is bit-identical to the loop adder, which the self-test checks.
- **k and gate j:** comparisons against precomputed thresholds, because the threshold rule equals `clip(round(softplus/ln2))` exactly.
- **floor(log₂):** a sum of compares.
- **Shifts:** round-half-up.
- **Logits:** produced multiply-free. Softmax/BPB is only the measurement.

The parity gate (≤ 0.01 BPB) passes by 100×.

**Reading**

- **Astra's resolution-hole diagnosis is confirmed on memory.** On both seeds the naive power-of-2 decay (m2) collapses at lag 256 to chance (7 %), while it still works at 32/128 by running its k=0 integrator. The complementary leak (m3) keeps 84–91 %, the best of the zero-multiply arms and ≥ 80 % of m1 at lag 128–256 on seed 1 (100 % and 91 %). The m3 retention histogram is bimodal: k=1 (fast, a ≈ 0.5) and k=8 (a ≈ 0.996). The network uses exactly the near-1 levels the naive scheme cannot express.
- **Language modelling does not follow.** m3 is 0.03 BPB *worse* than m2 and 0.102 worse than m1. That fails the "≤ 0.03 of M1" PASS clause and crosses the +0.10 KILL line by 0.002.
- **The text gap probably isn't the leak.** It is probably the bundle of other zero-multiply substitutions: ReLU/clip instead of SiLU, L1 shift-norm, power-of-2 output gate and projection scales. m2 shares all of them and lands at +0.07. This is a single seed and a short (1500-step) run, so ±0.02 noise is plausible.
- **Verdict:** keep the complementary shift-leak as the recurrence for any zero-multiply recurrent design. It is strictly better than naive decay for memory and costs nothing. Do not claim "matches M1": the +0.10 BPB quality tax of the full zero-multiply stack is unresolved.
- **Next ablation to separate the causes** (not run here): m1 + only the comp-leak recurrence, and m1 + only shift-norm.

## Part C — Bet 4B: post-hoc Butterfly-Hadamard (`< 0.5 bpw`) pre-check

**Setup**

- **Matrices:** SmolLM2-135M `up/gate/down_proj` at layers 0, 15 and 29.
- **Activations:** real MLP-input activations (for down: `silu(gate x)·up x`). 512 tokens of text8[0:] are used for fitting, and 512 held-out tokens of text8[50M:] for evaluation.
- **Chain:** W_hat = D_d H P_{d−1} … P_1 D_1 H, with an add-only FWHT, fixed random permutations, and N = 1024/2048 padding.
- **Diagonals:** fp16, or power-of-2 shift diagonals (STE, sign + exponent in 1 byte).
- **Fit:** 800 Adam steps on the activation-weighted objective. Frobenius fits are also run for fp16.
- **Baselines at equal bytes:** plain truncated SVD, and activation-aware SVD (`U_r U_rᵀ W` with U from SVD(W X_fit), optimal for rank r on X). Also T128 ternary from `bonsai_ternary_g128.pack_ternary_g128` at 1.75 bpw plus padding (1.94 bpw for the 576-input matrices).

Held-out activation rel-L2 `‖(W − Ŵ)X_val‖ / ‖W X_val‖`:

| layer · matrix | T128 ternary | SVD @0.5 bpw (plain / act) | bfly d2 fp16 (0.074 bpw) | d4 fp16 (0.148) | d8 fp16 (0.296) | d8 shift (0.148) | act-SVD at d8-fp16 bytes |
|---|---|---|---|---|---|---|---|
| L0 up | 0.577 | 0.975 / 0.901 | 0.958 | 0.947 | 0.938 | 1.000\* | 0.920 |
| L0 gate | 0.386 | 0.653 / 0.571 | 0.855 | 0.623 | 0.609 | 0.634 | 0.588 |
| L0 down | 0.308 | 0.791 / 0.772 | 0.870 | 0.843 | 0.859 | 0.798 | 0.798 |
| L15 up | 0.460 | 0.900 / 0.791 | 0.890 | 0.868 | 0.850 | 0.861 | 0.814 |
| L15 gate | 0.358 | 0.659 / 0.622 | 0.830 | 0.730 | 0.687 | 0.718 | 0.653 |
| L15 down | 0.434 | 0.923 / 0.900 | 0.981 | 0.988 | 0.988 | 0.959 | 0.917 |
| L29 up | 0.465 | 0.624 / 0.559 | 0.697 | 0.643 | 0.632 | 0.651 | 0.583 |
| L29 gate | 0.294 | 0.371 / 0.362 | 0.483 | 0.441 | 0.427 | 0.441 | 0.380 |
| L29 down | 0.400 | 0.774 / 0.486 | 0.642 | 0.497 | **0.437** | 0.589 | 0.560 |

\*The L0-up d8-shift fit collapsed (fit loss 1.0). The STE likely drove a diagonal entry through 0, which zeroes the chain. This is a fit failure, not a property of the format.

Frobenius-fit butterflies are worse still (rel ≈ 1.0 at L0 up, all depths): weight-space fitting of a d·N-parameter chain to a trained W is hopeless.

**Results**

- **Against plain equal-byte SVD:** butterfly wins most cells, because rank 1–7 is tiny.
- **Against activation-aware SVD:** at d8-fp16, butterfly wins on only 1 of 9 matrices (L29 down, 0.437 vs 0.560).
- **Against the < 0.15 bar:** no cell gets anywhere near it. The best is 0.43, and even the 1.94-bpw ternary is at 0.29–0.58 post hoc.

**KILL post-hoc Butterfly-WHT.** Whether a from-scratch-trained butterfly-Hadamard layer is competitive is a separate question that this probe does not answer.

---

## 5. Verification

`--self-test` outputs (final versions of both scripts):

```
bench_bet3_xnor_attn.py --self-test
ok  WHT orthogonal + add-only butterfly == H matrix (d=64,128)
ok  Metal popcount(xnor) bit-exact vs CPU, == (D+sign.sign)/2, mx packer == numpy
ok  key centering preserves exact per-query ranking
ok  dense == full-k sparse (4 variants, random) and SmolLM2 nll 3.8724 == 3.8741; k=4 -> 9.6243; full mass=1
SELF-TEST PASS

bench_bet4_shift_mlgru_wht.py --self-test
ok  chunked closed-form scan == sequential recurrence
ok  complementary retention [0.5 … 0.99609] vs naive [1.0 … 0.0078]
ok  comparison-threshold k == clip(round(softplus/ln2)) for M3 and M2
ok  int shift-norm (L1 stat, floor-log2 via compares, shifts) == float; mean|y| in [1,2)
ok  ternary masked-sum == loop adder; rounding shift correct
ok  m2 int forward ~ STE sim: bpb … argmax agree 0.811 (random init; integrator never forgets a Q16 flip)
ok  m3 int forward ~ STE sim: argmax agree 0.998, 97% positions |dlogit|<0.05, max|int| < 2^31
ok  butterfly-Hadamard chain with unit diagonals is orthogonal
SELF-TEST PASS
```

The "dense == full-k sparse" check compares the bf16 fused SDPA against the fp32 sparse path, so a 0.04 % nll gap is expected. That is why Gate 1 deltas use the fp32 full-k path as their reference.

## 6. Caveats

- **Bet 3:** Qwen 8K only ran `wht` and `2bit`. Selection is per query head; group-shared GQA selection is untested and would be worse. The text is BitAi docs, which are markdown- and table-heavy.
- **Bet 4A:**
  - The LM is one seed per arm and recall is two seeds; recall in particular shows big seed variance (m1 0 % → 100 %).
  - Runs are short: 12M training tokens per arm.
  - The m2/m3 zero-multiply arms change several components at once versus m1.
- **Gate 0:** the attention share comes from isolated-SDPA timing. The Δ method gives a somewhat higher share (21 % at Qwen 8K) because it includes KV-cache update and slicing.
