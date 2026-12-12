# Milestone 5B: matched-budget BPE-4096 (FP-Transformer vs BitNet-b1.58 vs XRAC-I8R2 vs DN4-I8R2), converged INT8 GRU, 3-seed I8R2

**Date:** 2026-12-01 · **Compute:** one `boat.dev large` VM (`m5b-scale-bpe-converged`, `bx_er58ukkk`, 8 vCPU / 16 GB, AMD EPYC). PyTorch `2.15.0+cpu`, NumPy `2.5.5`, tokenizers `0.23.3`. VM created 18:37:45 UTC, experiments 18:41:30 → 20:13:37 UTC (**92 min**, 4 lanes × `OMP_NUM_THREADS=2`), VM **stopped 20:14:41 UTC** (`boat info`: `stopped`). No other VM was touched.
**Mac compute:** no training, torch or numpy ran on the Mac. One slip: a `python3 -c 1` no-op was executed once inside a shell loop while listing files. It ran nothing.
**Scripts:**
- `tools/bench_m5b_converged_scale.py`: new. Covers 5B-3: BPE prep, 4 arms, LR sweep, full eval and integer parity. It imports `bench_m4_int8_shift_deltanet.py` and `bench_r5_m3_ablation.py` read-only.
- `tools/bench_m4_int8_shift_deltanet.py`: unchanged. Used for 5B-1.
- `esp32_xrac/baseline_int8_gru.py`: unchanged. Used for 5B-2.
- `tools/vm_m5b_setup.sh`, `tools/vm_m5b_lanes.sh` (VM orchestration) and `tools/m5b_aggregate.py` (summary).

**Raw evidence:** `results/m5b_scale/`:
- `summary.json`: every number in this report
- `bpe/`: 4 run JSONs with curves and samples, plus 2 sweep JSONs
- `hygiene/`: 4 new seeds, with `reused_m4/` holding 5 M4 seeds
- `gru/d76`, `gru/d128`: train JSON, integer golden and C headers
- `logs/`: self-tests, pilot, timeline and every training log

Checkpoints (`.pt`) were not kept.

## 1. Executive summary

- **5B-3: the zero-multiply arms beat BitNet-b1.58 on test PPL, by −14.4% (XRAC-I8R2) and −12.8% (DN4-I8R2).** Fable's pass gate is "≤ +5% vs BitNet", so it **passes by a wide margin**. The kill gate (> +10%) is far away.
  - **Big caveat: this is early training.** Each arm saw **6.14M tokens** (1,500 steps × 16 × 256). That is 3.8× M1's budget, not the 10× the brief asked for (§2). Every loss curve is still falling.
  - The train-loss gap between the recurrent and transformer arms fell from 0.30 nats at step 500 to 0.16 nats at step 1,500. Recurrent models are known to converge faster early on. **The ranking at convergence is unknown.** Do not claim "XRAC beats BitNet". Claim "matched-budget, early-training, 1 seed, 7.9M params".
- **5B-3, integer parity: PASS.** |int − sim| on the untouched test split is 0.00042 (XRAC) and 0.00040 (DN4) BPB, against a 0.002 gate. On 4 × 2,048-token windows it is 0.00079 and 0.00004.
  - max|acc| ≤ 10,568, max|int| ≤ 3.99M (0.19% of 2³¹), DN4 max|S| ≤ 908K, recurrence drift ≤ 17.5 Q16 LSB.
- **5B-3, length extrapolation (T_train = 256, eval up to 2,048):** from the [0,256) bucket to the [1024,2048) bucket, RoPE PPL rises **+34.7% for FP and +21.5% for BitNet**. The O(1)-state arms change by only **+2.2% (XRAC) and +1.3% (DN4)**. In the 1,024–2,048 bucket XRAC is **−27.7%** PPL vs BitNet.
- **5B-3, the ternary tax on the Transformer is about zero at this budget.** FP vs BitNet is −1.3% test PPL and +1.4% val PPL. Both LR sweeps found an interior optimum: FP at 2e-3, BitNet at 3e-3.
- **5B-2: Fable was right. The converged INT8 GRU closes the Demo B gap.** At 12,000 steps (lr 3e-3):

  | Model | Steps | Exact, 500 held-out | Unseen pairs, 125 | Hand-written prompts | Last-1,000-step loss |
  |---|---|---|---|---|---|
  | INT8-GRU d=76 (iso-byte) | 3,000 (M3.5) | 53.2% | 47.2% | — | 0.03–0.04 |
  | INT8-GRU d=76 (iso-byte) | 12,000 | **98.0%** | **98.4%** | 10/10 | 0.0017 |
  | INT8-GRU d=128 (iso-width) | 3,000 (M3.5) | 91.2% | 91.2% | — | — |
  | INT8-GRU d=128 (iso-width) | 12,000 | **100.0%** | **100.0%** | 10/10 | ≈0.0000 |
  | XRAC (M3.5) | 3,000 | 99.2% | 99.2% | 10/10 | 0.0002 |

  **"99.2% vs 53.2%" was a training-budget artifact and must be retracted.** XRAC's remaining Demo B edge is hardware only: zero multiplies, and no `mul` in the ELF. At iso-byte it no longer has an accuracy edge.
- **5B-1, 3 seeds, d=192 text8:**

  | Arm | Val BPB (mean ± σ) | MLP active fraction p |
  |---|---|---|
  | I8R2 | **2.1315 ± 0.0064** | **0.194 ± 0.002** |
  | Q16 | 2.1403 ± 0.0077 | — |
  | I8 | 2.1422 ± 0.0097 | 0.246 ± 0.001 |

  - I8R2 − Q16 = −0.0089 BPB, Welch t ≈ −1.5 with n = 3. **That is a statistical tie, nominally in I8R2's favour.** "I8R2 is no worse than Q16" is now settled on 3 seeds. "I8R2 beats Q16" is not.
  - The p reduction from ReLU² is robust: −21%, with σ about 0.002.

### Gate table

| Gate | Result | Verdict |
|---|---|---|
| Param match within 5% | 7,867,776 / 7,871,360 / 7,869,312 / 7,886,256 (spread 0.23%) | **PASS** |
| FP-Transformer LR-tuned (300-step sweep) | 1e-3: 2.1234 · **2e-3: 2.1062** · 3e-3: 2.1173 val BPB (interior optimum) | **PASS** |
| BitNet LR-tuned | 2e-3: 2.1164 · **3e-3: 2.1133** · 5e-3: 2.1178 (interior optimum) | **PASS** |
| Fable pass: XRAC/DN4 test PPL ≤ +5% vs BitNet | XRAC **−14.44%**, DN4 **−12.80%** (val: −13.07%, −10.30%) | **PASS** (early-training, 1 seed) |
| Fable kill: > +10% PPL vs BitNet | not triggered | **no KILL** |
| \|int − sim\| ≤ 0.002 BPB on the test split | XRAC −0.00042, DN4 +0.00040; at T=2048: +0.00079, +0.00004 | **PASS** |
| int32 safety | max\|int\| 3.99M (0.19% of 2³¹); max\|acc\| 10,568; DN4 max\|S\| 908,044 | **PASS** |
| No PPL collapse beyond T_train | XRAC +2.2%, DN4 +1.3% (vs FP +34.7%, BitNet +21.5%) from [0,256) to [1024,2048) | **PASS** |
| ≥ 10× M1's token budget (brief) | 6.14M vs 1.6M tokens = **3.8×** | **FAIL** (wall-time bound, §2) |
| "Converged" BPE run (brief) | loss still falling about 0.05 nats per 100 steps at the end | **FAIL**: not converged |
| 2 seeds per BPE arm | 1 seed per arm | **FAIL** (wall-time bound) |
| GRU loss plateau < 0.005 | d76 last-1k mean 0.0017 (max 0.0022); d128 ≈ 0.0000 | **PASS** |
| I8R2 3-seed: ties or beats Q16 | −0.0089 ± 0.0058 (SE), t ≈ −1.5 | **TIE** (not significant) |
| 3-seed \|int − sim\| | max over 9 runs 0.00248 (I8R2 s0); every other run ≤ 0.00147 | PASS at the M4 bound (0.0025) |

## 2. Budget, pilot and what was cut

The 30-second pilot ran all 4 BPE arms concurrently, each at `OMP=2` with B=16×256:

| Arm | s/step | tok/s |
|---|---|---|
| FP | 1.426 | 2,873 |
| BitNet | 1.501 | 2,728 |
| XRAC-I8R2 | 1.695 | 2,416 |
| DN4-I8R2 | 1.949 | 2,102 |

Note: the real full-run rates were about 10% faster (XRAC 1.49 s/step, DN4 1.79 s/step).

At 1.95 s/step, the brief's 3,000–4,000 steps would take **97–130 min for DN4 alone**. Add the LR sweeps (2 × 3 × 300 steps ≈ 22 min each), the 12,000-step GRUs (33 and 46 min) and the 4 hygiene runs (16–17 min each), and the total breaks the 90–120 min rule. I chose **1,500 steps** so all three experiments fit in one 92-minute 4-lane schedule (`logs/timeline.txt`).

The costs of that choice:
- 3.8× M1's tokens, not 10×.
- 1 seed per BPE arm.
- XRAC and DN4 were **not** LR-swept. They kept the M4 recipe of 2e-3, while both transformers got a tuned LR. That choice, if anything, handicaps the zero-multiply arms.
- The GRU lr 6e-3 arm was not run. The M3.5 sweep already showed 6e-3 worse than 3e-3 at 3,000 steps (49.8% vs 53.8%), and 3e-3 reached the plateau gate.
- `XRAC-v2-HYB` (XDXD) was not run. Per M4, pure DDDD (DN4) replaces it.

## 3. Experiment 5B-3: BPE-4096, d=384, 4 layers

**Data.** `text8` (100 MB) was fetched on the VM.
- Byte-level BPE-4096 (HF `tokenizers`) was trained on `text8[0..20M]`.
- Train split `[0..80M)` = **19,800,748 tokens**. The arms consumed only 6.14M of them in random windows, so **no epoch repetition**.
- Val `[90M..90.2M)` = 48,778 tokens. Untouched test `[95M..95.2M)` = 51,107 tokens.
- Asserted: `decode(encode(x)) == x` on val and test, and Σ token byte-lengths equals the span's chars. So BPB = total bits / text8 chars exactly.

**Arms.** All arms share these settings:
- Untied embedding and head, V=4096, T_train=256, B=16.
- Same seed and therefore the same batch stream.
- AdamW (wd 0) with clip 1.0. Warmup is 100 steps, then cosine to 1e-5.

| Arm | Mixer | FFN | Quantization | Inference arithmetic |
|---|---|---|---|---|
| FP | pre-RMSNorm, RoPE, H=6 (d_h 64), SDPA | SwiGLU hid 512 | none | float |
| BITNET | same, plus SubLN RMSNorm before o_proj and down_proj | ReLU²-GLU hid 512 | every q/k/v/o/gate/up/down linear: absmean ternary weights + per-token absmax int8 activations (STE); float norms, RoPE, softmax, emb, head | float + ternary GEMM |
| XRAC | 4× XBlock (fixR + fixA + fixC), int8 pow2 inputs everywhere incl. ternary head | ReLU² via SQ_LUT hid 768 | M4 I8R2 | **0 mul, 0 float** |
| DN4 | 4× Shift-DeltaNet (H=6, d_k 64, top-8 trits, 1-token half-channel shift) | ReLU² via SQ_LUT hid 576 | M4 I8R2 | **0 mul, 0 float** |

**Self-test** (`logs/selftest_m5b.txt`), all checks pass:
- Spans and toklen sums.
- Param match within 0.23%.
- **Causality:** perturbing future tokens leaves earlier logits unchanged, checked for all 4 arms. This rules out a leak that could explain the recurrent arms' lead.
- BitNet quantizer codes.
- Random-init int parity at d=384, V=4096: XRAC 2.7890 vs 2.7890, DN4 2.7622 vs 2.7620.
- M4's own `--self-test` also passes on this VM.

### 3.1 In-window quality (T=256, 1 seed, 6.14M tokens)

| Arm | Params | lr | Final train loss | Val BPB | Val PPL | **Test BPB** | **Test PPL** | Test PPL vs BitNet | Train s |
|---|---|---|---|---|---|---|---|---|---|
| FP-Transformer | 7,867,776 | 2e-3 (swept) | 4.7378 | 1.6962 | 124.19 | 1.8038 | 133.43 | −1.30% | 2,008 |
| BitNet-b1.58 | 7,871,360 | 3e-3 (swept) | 4.7430 | 1.6914 | 122.48 | 1.8087 | 135.19 | — | 2,117 |
| **XRAC-I8R2** | 7,869,312 | 2e-3 (fixed) | **4.5759** | **1.6421** | **106.47** | **1.7512** | **115.66** | **−14.44%** | 2,238 |
| **DN4-I8R2** | 7,886,256 | 2e-3 (fixed) | 4.6006 | 1.6531 | 109.87 | 1.7582 | 117.88 | **−12.80%** | 2,692 |

Train-loss trajectory (mean loss per 100-step window, nats/token; from `bpe/lm_*.json` `curve`):

| Step | 200 | 500 | 800 | 1000 | 1300 | 1499 |
|---|---|---|---|---|---|---|
| FP | 6.219 | 5.456 | 5.085 | 4.940 | 4.776 | 4.738 |
| BitNet | 6.246 | 5.472 | 5.083 | 4.943 | 4.786 | 4.743 |
| XRAC | 5.869 | 5.177 | 4.893 | 4.785 | 4.626 | 4.576 |
| DN4 | 5.797 | 5.148 | 4.886 | 4.782 | 4.643 | 4.601 |
| Gap, BitNet − XRAC | 0.377 | 0.295 | 0.190 | 0.158 | 0.160 | 0.167 |

The gap shrinks fast early and then flattens during the cosine tail. Whether it closes at 10–100× the tokens is the open question. This run cannot answer it.

### 3.2 Length extrapolation (test, 24 windows × 2,048 tokens, T_train = 256)

| Arm | PPL [0,256) | [256,512) | [512,1024) | [1024,2048) | Full 2,048 PPL | Δ [1024,2048) vs [0,256) |
|---|---|---|---|---|---|---|
| FP (RoPE) | 124.89 | 149.64 | 164.03 | **168.24** | 158.73 | **+34.7%** |
| BitNet (RoPE) | 127.32 | 146.91 | 156.37 | **154.74** | 150.43 | **+21.5%** |
| XRAC-I8R2 | 109.52 | 120.06 | 118.37 | **111.89** | 114.18 | **+2.2%** |
| DN4-I8R2 | 112.42 | 122.60 | 121.89 | **113.93** | 116.74 | **+1.3%** |
| XRAC vs BitNet, same bucket | −14.0% | −18.3% | −24.3% | **−27.7%** | −24.1% | |

The buckets cover different text, so read the columns across arms, not down a row. The [256,512) bucket is harder for every arm. RoPE transformers degrade beyond their window, as expected. The recurrent arms do not degrade, and their full-2,048 PPL is lower than their own T=256 PPL (114.2 vs 115.7 for XRAC), so they use the extra context a little. Caveat: this is perplexity beyond the window, not associative recall. MQAR at > 2K associations (Fable's other kill condition) was **not** tested here.

### 3.3 Exact pure-integer forward (0 mul, 0 float; float only for scoring)

| Arm | Split | Int BPB | Sim BPB | **\|int − sim\|** | Argmax agree | max\|acc\| | max\|int\| | max\|S\| per layer | Drift vs exact-real shadow (Q16 LSB) | p (w2 input, per layer) |
|---|---|---|---|---|---|---|---|---|---|---|
| XRAC | test T=256 (199 win.) | 1.75075 | 1.75117 | **0.00042** | 0.9761 | 10,202 | 3,441,619 | — | — | .187 / .070 / .059 / .065 |
| XRAC | test 4 × 2,048 | 1.77739 | 1.77660 | 0.00079 | 0.9769 | 9,444 | 3,224,091 | — | — | .178 / .066 / .055 / .064 |
| DN4 | test T=256 (199 win.) | 1.75856 | 1.75816 | **0.00040** | 0.9541 | 10,568 | 3,993,430 | 300,870 / 781,009 / 666,107 / 908,044 | — | .242 / .128 / .095 / .082 |
| DN4 | test 4 × 2,048 | 1.77254 | 1.77249 | 0.00004 | 0.9476 | 9,827 | 3,727,215 | 278,900 / 701,200 / 653,719 / 884,247 | 4.2 / 10.4 / 17.5 / 17.5 | .233 / .123 / .094 / .078 |

Every matmul input is |x| ≤ 127. At d=384 the I8R2 ReLU² sparsity is much stronger than at d=192: layers 1–3 of XRAC have only **6–7% active** w2 inputs, against p ≈ 0.19 at d=192. That is measured on real text and helps the sparse-w2 kernel from M4 §2.2. The 2,048-token integer state stays far inside int32, so integer drift does not grow with sequence length here.

### 3.4 Samples (prompt "the history of the"; all 4 models; full set in `bpe/lm_*_s0.json`)

- **FP, greedy:** "…the united states of the united states of the united states…" (loop)
- **FP, T=0.7:** "the history of the fifth and the country s party and in one nine nine nine the foundation s treaty is an officially referring to the merchant and the central government and the european parliamentary constitution are elected"
- **BitNet, greedy:** "…the united states the united states of the united states…" (loop)
- **BitNet, T=0.7:** "the history of the fifth church of christian church of the church that a judiciogue has no orthodox church of the old church the church of the holy church…"
- **XRAC, greedy:** "the history of the united states and the united states of america and the united states of america…" (loop)
- **XRAC, T=0.7:** "the history of the fifth year one eight two nine and one eight a one nine three nine ten years iq is now the oldest the first major merits of the one nine two six nine yu ka"
- **DN4, greedy:** "the history of the united states and the united states of america s first major league baseball team one nine nine eight the first two zero zero zero zero…"
- **DN4, T=0.7:** "the history of theologian and andrew d two zero zero eight one nine nine nine isbn zero eight three three one six december five one nine eight two…"

Honest read: at 6M tokens all four models make locally grammatical text8-style prose, and the greedy outputs all loop. **None is coherent beyond a clause.** The samples cannot tell the arms apart. The PPL numbers are the evidence.

## 4. Experiment 5B-2: converged INT8 GRU on Demo B

The script `esp32_xrac/baseline_int8_gru.py` was unchanged: same split (500 held-out, 125 on 6 never-trained (room, dev) pairs), B=64, AdamW, cosine. The only change was **12,000 steps** (4× M3.5) at lr 3e-3. Accuracies are from the bit-exact integer pipeline (`int_step`), which is the Python mirror of `int8_gru_infer.h`. The RV32 QEMU binaries were **not** rebuilt or re-run in M5B.

| Model | Params | int8 weight bytes | Steps | Train loss, last 1k (mean / max) | Exact, 500 | Exact, 125 unseen pairs | Exact, 375 seen | Valid JSON | Hand-written prompts |
|---|---|---|---|---|---|---|---|---|---|
| INT8-GRU d=76, M3.5 | 124,920 | 113,696 | 3,000 | ~0.03–0.04 | 53.2% | 47.2% | 55.2% | 100% | 5/10 |
| **INT8-GRU d=76, M5B** | 124,920 | 113,696 | 12,000 | **0.0017 / 0.0022** | **98.0%** | **98.4%** | 97.9% | 100% | **10/10** |
| INT8-GRU d=128, M3.5 | 330,112 | 311,296 | 3,000 | ~0.007 | 91.2% | 91.2% | — | 100% | — |
| **INT8-GRU d=128, M5B** | 330,112 | 311,296 | 12,000 | **≈0.0000** | **100.0%** | **100.0%** | 100.0% | 100% | **10/10** |
| XRAC d=128, M3.5 (QEMU, bit-exact) | 427,264 | 102,400 ternary | 3,000 | 0.0002 | 99.2% | 99.2% | — | 100% | 10/10 |

Loss curves, every 1,000 steps:
- d76: 0.056 → 0.058 → 0.048 → 0.037 → 0.034 → 0.013 → 0.012 → 0.007 → 0.003 → 0.002 → 0.002 → 0.0014.
- d128: 0.036 → 0.008 → 0.002 → 0.0001 → … → 0.0000.

All remaining d76 errors are in `val`, the numeric value field. Room, dev, op and at are all 100%.

**Verdict.** Once converged, the INT8 GRU matches XRAC on accuracy:
- Iso-byte d76 is 1.2 pp below XRAC.
- Iso-width d128 is 0.8 pp above it.

The XRAC ran 3,000 steps against the GRU's 12,000, but it had already plateaued at loss 0.0002. **The "XRAC 99.2% vs INT8 53.2%" headline is dead.** What survives is the arithmetic and footprint argument:
- 0 multiplies and no `mul` in the ELF.
- 102 KB of ternary weights against 311 KB for d128.

At iso-byte, the M3.5 instruction counts favour INT8: 600K vs 903K instr/token for LUT81.

## 5. Experiment 5B-1: I8R2 vs Q16 vs I8 on 3 seeds (d=192, text8 bytes, 1,200 steps × 32×256)

All runs use the same script (`bench_m4_int8_shift_deltanet.py`, unchanged since M4) and the same torch `2.15.0+cpu`. Seeds Q16 s0/s1, I8 s0/s1 and I8R2 s0 are the M4 runs (copied to `hygiene/reused_m4/`). Q16 s2, I8 s2, I8R2 s1 and I8R2 s2 are new. They took about 1,010 s each at `OMP=2`.

| Arm | s0 | s1 | s2 | **Val BPB mean ± σ** | Int BPB mean ± σ | \|int − sim\| max | max\|acc\| mean | **p (mean over layers)** |
|---|---|---|---|---|---|---|---|---|
| Q16 | 2.1455 | 2.1315 | 2.1440 | 2.1403 ± 0.0077 | 2.1400 ± 0.0080 | 0.00082 | 22,950,149 | — |
| I8 | 2.1334 | 2.1526 | 2.1405 | 2.1422 ± 0.0097 | 2.1418 ± 0.0091 | 0.00147 | 7,164 | 0.2457 ± 0.0014 |
| **I8R2** | 2.1273 | 2.1388 | 2.1283 | **2.1315 ± 0.0064** | 2.1311 ± 0.0078 | 0.00248 | 8,197 | **0.1938 ± 0.0023** |

- **I8R2 − Q16 = −0.0089 BPB.** The Welch SE is 0.0058, so t ≈ −1.5 at n = 3. That is not significant. The verdict is **a tie, with I8R2 nominally ahead**. It does not beat Q16 at 3 seeds.
- **I8 − Q16 = +0.0018:** int8 pow2 activations cost nothing measurable. This confirms M4's +0.0045 on 2 seeds.
- **ReLU² via SQ_LUT cuts the active w2 fraction by 21%** (0.246 → 0.194). σ is about 0.002, so the reduction is robust.
- Integer parity holds on all 9 runs: |Δ| ≤ 0.0025.

## 6. Brutally honest assessment against Fable's gates

1. **The quality result is good, but it is an early-training result.** At 7.9M params and 6.14M matched tokens, both zero-multiply integer models beat a properly LR-tuned BitNet-b1.58 and a tuned FP Transformer by 13–14% test PPL. Fable's ≤ +5% gate passes with a lot of room.
   - **Why not to over-read it:** 1 seed. 3.8× M1's tokens, not 10×. Every curve is still falling. A known early-convergence advantage of recurrent models.
   - The train-loss gap stopped shrinking in the last 500 steps (0.158 → 0.167 nats), but that window is the cosine LR tail, which compresses everything.
   - **Fable's 8.5+ condition is met on PPL and int parity only for this budget.** The number that would make it robust is the same comparison at 50–100M tokens with 2 seeds.
2. **Length extrapolation clearly favours the O(1)-state models.** Their PPL is flat to 2,048 while RoPE degrades 22–35%. This is expected of any recurrent model, and the honest baseline for long context is RWKV or Mamba, not a 256-window RoPE Transformer. Recall beyond ~2K associations (Fable's second kill test) was not run.
3. **Integer exactness at scale holds:** |int − sim| ≤ 0.0008 BPB at d=384, V=4096, out to 2,048 tokens, inside 0.19% of int32.
4. **Demo B: the INT8-GRU critique was correct.** Converged INT8 GRUs reach 98.0% (iso-byte) and 100% (iso-width), against XRAC's 99.2%. Retract any "99% vs 53%" or accuracy-win claim on MCU. Keep the claims "zero multiplies" and "fewer weight bytes at iso-width".
5. **I8R2 is a tie with Q16 on 3 seeds**, with 21% fewer active MLP columns. Claim the sparsity, not the BPB.
6. **Process:**
   - Total compute was 92 min, inside the budget.
   - The brief's 10× token target, "converged" BPE and 2 BPE seeds were **not** met.
   - XRAC and DN4 were not LR-swept, while both transformers were.
   - The QEMU re-check of the new GRU weights was not done.
