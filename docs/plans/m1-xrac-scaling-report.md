# Milestone 1: XRAC ML credibility gate (width scaling d = 192 / 384 / 512 vs FP baselines, BPE-4096, int32 headroom, lag-1024 recall)

- **Date:** 2026-11-30
- **Spec:** `docs/plans/fable-review-round7-2026-11-30.md` §2 and §4 (M1)
- **Hardware:** one `boat.dev` `large` VM `m1-xrac-scaling` (`bx_v3m3d4av`, 8 vCPU / 16 GB). PyTorch `2.15.0+cpu`, NumPy `2.5.5`, tokenizers `0.23.3`, in a venv at `/tmp/venv` because the system pip is externally managed. No compute ran on the Mac. `bx_xae4e3df` and `m2-xrac-rtl` were not touched. The VM was stopped at the end; see §8.
- **Script:** `tools/bench_m1_xrac_scaling.py` (new). It imports the XRAC/M1 math from `tools/bench_r5_m3_ablation.py` unchanged and read-only.
- **Data:** `text8` was fetched on the VM: `100,000,000` bytes, sha256 `6e890197040d37d85beb962ae1f041ff1d9a9ca8d20c7d99c85027eebf51dca7` (verified).
  - Byte splits: train `text8[0..20M]`, val `[90M..90.1M]`, untouched test `[95M..95.1M]`.
  - BPE-4096 (HF `tokenizers`, byte-level BPE): trained on `text8[0..2M]`. Train `[0..20M]` = 5,064,261 tokens; val `[90M..90.2M]` = 50,739 tokens; test `[95M..95.2M]` = 51,957 tokens (~3.9 bytes/token). The round trip `decode(encode(x)) == x` is exact on all three splits.
- **Raw outputs:** `/tmp/m1_out/` holds the JSONs, logs, pilot results and job list. Golden vectors are in `/tmp/m1_xrac_golden/`.

---

## TL;DR: NOT a full PASS. No KILL fires. Every comparison is from a short, unconverged training budget

| Gate (Fable M1) | Result | Verdict |
|---|---|---|
| **G1** `XRAC − M1 ≤ max(0.01, σ)` at every width and on BPE | byte val: **−0.126 / −0.078 / −0.057** (d = 192/384/512). XRAC is *better* than M1 at every width. BPE d=384: **−0.0044** val, **+0.0053** test | **PASS** |
| **G2** gap `XRAC − FPGRU` does not widen with d, and is ≤ 0.10 BPB / ≤ 10 % PPL | byte val: **+0.049 / +0.021 / +0.023**. It does not widen and stays ≤ 0.05. BPE d=384: **+0.039 BPB**, but **PPL +11.4 % (val) / +12.2 % (test)** | **byte PASS; BPE FAIL on the 10 % PPL bound** (it passes the 0.10 BPB bound) |
| **G3** int32 parity `|Δ| < 0.002` at d=512 with `max|int| < 25 %` of 2³¹ | d=512: **\|Δ\| ≤ 0.00044**, max\|int\| **1.81 %** of 2³¹. Worst case over every width and task: \|Δ\| 0.00062, max\|int\| 1.85 % | **PASS** (int64 not needed; headroom about 13× under the bound) |
| **G4** lag-1024 recall ≥ 95 % on XRAC | **100.0 % at lag 32/128/256/512/1024 on both seeds** (wave 2, slower curriculum). `k_max = 8` is enough; `k_max = 10` adds nothing (XRAC10 s1 is also 100 %). Wave 1, with a fast curriculum, was at chance for **every** family | **PASS** (after the curriculum fix) |
| **KILL** `XRAC − M1 > 0.03` at d=512, or the FP gap widens monotonically, or int64 is needed | −0.057; gaps 0.049 → 0.021 → 0.023 (not monotone); int32 fits | **No KILL** |

**Overall: 4 of 5 gate rows pass; one fails narrowly (BPE PPL +11.4 % vs a 10 % bound). No KILL condition fires.** **The budget caveat applies to every row above.** The required grid (48 runs) plus a 45–75 min budget on 8 vCPU allowed only **400 steps × 16×256 tokens (1.6M tokens) per run**. That is far from converged text8: d=512 sits at **~2.19 BPB**, against the 1.65–1.80 target in the spec. Within each width the comparisons are fair (same tokens, same seeds, same data order), but they are **early-training** comparisons:

- **XRAC's lead over M1 is probably a convergence-speed effect, not a capacity effect.** The lead shrinks monotonically with width (−0.126 → −0.078 → −0.057) and disappears on BPE (−0.004). The R6 run at d=192 with 6× more tokens showed parity (+0.003). A converged run will likely show parity, not a lead. Do not claim "XRAC beats M1".
- **The FP-Transformer baseline is undertrained.** It ran 400 steps at lr 1e-3 and lost to FP-MLGRU everywhere (by 0.30 BPB on BPE). "XRAC − FPTF < 0" is not evidence against Transformers at convergence.
- **d=512 has 2 seeds, not 3.** 3 seeds did not fit the budget (see §1).

---

## 1. Throughput pilot (XRAC / FPGRU / M1 / FPTF, B = 16 × 256, 10 timed steps after 2 warm-up steps)

Thread configuration, XRAC d=384 byte:

| Config | s/step per job | Aggregate steps/s |
|---|---|---|
| **`OMP=2` × 4 parallel** | 0.870–0.889 | **4.53** |
| `OMP=4` × 2 parallel | 0.580–0.604 | 3.39 |
| `OMP=8` × 1 | 0.312 | 3.21 |

Per-family s/step at `OMP=2` with 4 jobs sharing the VM:

| | d=192 | d=384 | d=512 | BPE d=384 | recall d=192 (late, lag ≤ 1024) |
|---|---|---|---|---|---|
| XRAC | 0.281 | 0.88 | 1.372 | 1.01 | 0.468 |
| FPGRU | 0.229 | — | 1.22 | — | — |
| M1 | 0.23 | — | 1.232 | — | 0.362 |
| FPTF | 0.27 | — | 1.351 | 0.992 | — |

**Budget decision.** The full grid costs ~32–37 slot-s per training step. At 4 slots × 75 min this allows **400 steps** for every LM run (equal tokens at every width, so the trend across widths is not confounded by training length). That leaves d=512 at **2 seeds** and d=192/384 at 3 seeds. Measured training times per run: d=192 ~100–117 s, d=384 ~290–355 s, d=512 ~470–565 s, BPE ~380–420 s. XRAC int32 evals added 14 / 40 / 56 / 29 s. The grid ran 20:23–21:38 on the VM clock (75 min). The extra recall wave (§5) went beyond the budget.

## 2. Part A: byte text8 width-scaling curve (400 steps, B=16×256, AdamW, warm-up 40 + cosine)

lr is 2e-3 for the MLGRUs (the R5 recipe) and 1e-3 for FPTF. σ is the seed standard deviation (ddof = 1).

| d | family | params | val BPB | test BPB | train-sample BPB (`text8[0..100k]`) |
|---|---|---|---|---|---|
| 192 | FPGRU | 1,280,448 | 2.2876 ± 0.0132 (n=3) | 2.3609 ± 0.0038 (n=3) | 2.2458 |
| 192 | FPTF | 1,279,680 | 2.4156 ± 0.0008 (n=3) | 2.4699 ± 0.0072 (n=3) | 2.3851 |
| 192 | M1 | 1,280,448 | 2.4625 ± 0.0082 (n=3) | 2.5061 ± 0.0053 (n=3) | 2.4341 |
| 192 | **XRAC** | 1,280,448 | **2.3369 ± 0.0110** (n=3) | **2.4034 ± 0.0019** (n=3) | 2.2893 |
| 384 | FPGRU | 4,920,192 | 2.1841 ± 0.0128 (n=3) | 2.2701 ± 0.0049 (n=3) | 2.1320 |
| 384 | FPTF | 4,918,656 | 2.2620 ± 0.0053 (n=3) | 2.3439 ± 0.0024 (n=3) | 2.2222 |
| 384 | M1 | 4,920,192 | 2.2834 ± 0.0050 (n=3) | 2.3579 ± 0.0041 (n=3) | 2.2445 |
| 384 | **XRAC** | 4,920,192 | **2.2050 ± 0.0096** (n=3) | **2.2886 ± 0.0089** (n=3) | 2.1456 |
| 512 | FPGRU | 8,657,408 | 2.1650 ± 0.0081 (n=2) | 2.2598 ± 0.0070 (n=2) | 2.1244 |
| 512 | FPTF | 8,657,408 | 2.2790 ± 0.0265 (n=2) | 2.3578 ± 0.0239 (n=2) | 2.2438 |
| 512 | M1 | 8,657,408 | 2.2450 ± 0.0099 (n=2) | 2.3230 ± 0.0009 (n=2) | 2.2004 |
| 512 | **XRAC** | 8,657,408 | **2.1876 ± 0.0020** (n=2) | **2.2763 ± 0.0005** (n=2) | 2.1426 |

The d=192 FPGRU and FPTF rows were recomputed from the run JSONs in `/tmp/m1_out/out/`, because the console copy of `--report` was truncated.

XRAC deltas (difference of means; σ_pool = √((σ_XRAC² + σ_ref²)/2)):

| d | split | XRAC − M1 | XRAC − FPGRU | XRAC − FPTF |
|---|---|---|---|---|
| 192 | val | **−0.1256** (0.0097) | +0.0493 (0.0122) | −0.0788 (0.0078) |
| 192 | test | −0.1027 (0.0040) | +0.0425 (0.0030) | −0.0665 (0.0052) |
| 384 | val | **−0.0783** (0.0077) | +0.0209 (0.0113) | −0.0570 (0.0078) |
| 384 | test | −0.0693 (0.0069) | +0.0185 (0.0072) | −0.0553 (0.0065) |
| 512 | val | **−0.0574** (0.0071) | +0.0227 (0.0059) | −0.0914 (0.0188) |
| 512 | test | −0.0467 (0.0007) | +0.0165 (0.0049) | −0.0816 (0.0169) |

Reading the deltas:
- **Ranking is identical at every width and on both splits:** FPGRU < XRAC < (FPTF, M1). The test split is uniformly ~0.05–0.09 BPB harder than val for every arm, so the deltas match across splits.
- **The zero-multiply tax against full FP is flat, not growing:** +0.049 → +0.021 → +0.023. This is the question Fable asked ("does the zero-mul tax stay flat as d grows?"), and at this budget the answer is yes.
- **XRAC beats M1 (ternary + FP gating) by a shrinking margin.** XRAC's fixR includes a fast-forget level, a = 0.25 (R5: 38–40 % of channels use it). That likely speeds early learning over M1's sigmoid gate. The margin shrinking with d and with tokens (R6: parity at 9.8M tokens) is what that hypothesis predicts. **Treat G1 as "XRAC ≥ M1 at equal tokens", not as a win at convergence.**
- **No overfitting:** train-sample BPB is only ~0.04–0.05 below val. Each run sees 1.6M of the 20M training bytes, under one epoch.

## 3. Part B: subword BPE-4096 at d = 384 (2 seeds, 400 steps, V = 4096, untied embedding and head for every family)

| family | params | val BPB | test BPB | val PPL | test PPL |
|---|---|---|---|---|---|
| FPGRU | 7,869,312 | 1.8163 ± 0.0057 | 1.9179 ± 0.0052 | 143.01 ± 2.22 | 167.10 ± 2.32 |
| FPTF | 7,867,776 | 2.1154 ± 0.0118 | 2.1765 ± 0.0107 | 323.81 ± 10.42 | 333.29 ± 9.48 |
| M1 | 7,869,312 | 1.8602 ± 0.0001 | 1.9559 ± 0.0031 | 161.21 ± 0.03 | 184.92 ± 1.54 |
| **XRAC** | 7,869,312 | **1.8558 ± 0.0040** | **1.9612 ± 0.0007** | **159.28 ± 1.74** | **187.57 ± 0.37** |

Raw BPB = total target-token NLL in bits ÷ the exact bytes of those target tokens. PPL is per BPE token.

| split | XRAC − M1 | XRAC − FPGRU | XRAC − FPTF | PPL XRAC / FPGRU − 1 |
|---|---|---|---|---|
| val | **−0.0044** (0.0028) | +0.0394 (0.0049) | −0.2596 | **+11.38 %** |
| test | **+0.0053** (0.0023) | +0.0433 (0.0037) | −0.2153 | **+12.24 %** |

- **XRAC equals M1 on subword data** (−0.004 val / +0.005 test, both inside max(0.01, σ)). This is the cleanest parity result in the study.
- **G2 on BPE fails narrowly on PPL.** The 10 % PPL bound and the 0.10 BPB bound disagree at this tokenization: PPL ratio = 2^(ΔBPB × bytes/token), and +0.039 BPB × 3.94 bytes/token gives +11 %. **10 % PPL corresponds to only ~0.035 BPB here.** The XRAC − FPGRU gap on BPE (+0.039) is also larger than on byte d=384 (+0.021).
- FPTF on BPE is badly undertrained: 400 steps is too few for a 4096-way softmax Transformer at lr 1e-3.

## 4. Part C: pure-integer int32 forward on trained XRAC checkpoints (only `+ − >> <<`, compares and selects)

All runs use the untouched test split (byte: 390 windows × 256; BPE: 202 windows × 256). The integer path is `bench_r5_m3_ablation.int_forward` / `IntOps`. The final Q16 logits are also range-checked.

| task | d | seed | int BPB | STE-sim BPB | int − sim | argmax agree | max \|int\| | % of 2³¹ |
|---|---|---|---|---|---|---|---|---|
| byte | 192 | 0 | 2.40449 | 2.40460 | −0.000110 | 99.680 % | 21,244,690 | 0.989 % |
| byte | 192 | 1 | 2.40441 | 2.40443 | −0.000019 | 99.079 % | 19,825,925 | 0.923 % |
| byte | 192 | 2 | 2.40190 | 2.40128 | +0.000615 | 99.114 % | 21,240,426 | 0.989 % |
| byte | 384 | 0 | 2.29014 | 2.29023 | −0.000088 | 99.878 % | 39,740,839 | 1.851 % |
| byte | 384 | 1 | 2.29670 | 2.29664 | +0.000064 | 99.816 % | 37,607,899 | 1.751 % |
| byte | 384 | 2 | 2.27895 | 2.27901 | −0.000056 | 99.423 % | 38,255,977 | 1.781 % |
| byte | **512** | 0 | 2.27633 | 2.27588 | **+0.000444** | 98.456 % | 38,929,480 | **1.813 %** |
| byte | **512** | 1 | 2.27658 | 2.27662 | **−0.000039** | 99.964 % | 38,807,332 | **1.807 %** |
| bpe | 384 | 0 | 1.96060 | 1.96066 | −0.000059 | 99.826 % | 35,291,136 | 1.643 % |
| bpe | 384 | 1 | 1.96173 | 1.96172 | +0.000016 | 99.896 % | 33,131,910 | 1.543 % |

- **G3 PASS.** At d=512, |Δ| ≤ 0.00044 (bound 0.002) and max|int| = 1.81 % of 2³¹ (bound 25 %). int64 is not needed.
- **Headroom does not grow with width.** It goes from ~1.0 % (d=192) to ~1.8 % (d=384) and stays ~1.8 % at d=512. I did not record which tensor holds the maximum. My guess is that per-layer L1 shift-norm re-scaling bounds the inputs to every d-wide ternary sum, but that is not measured. d=512 BPE was not run (Part B is specified at d=384); its byte twin has the same width.
- **Golden vectors** (for M2 / RTL co-sim) are in `/tmp/m1_xrac_golden/`; nothing was copied into `rtl_xrac/`:
  - `xrac_byte_d192.pt`: trained XRAC byte d=192 seed 0 checkpoint.
  - `xrac_int_weights_d192.npz`: exported integer weights. Ternary `{−1,0,+1}` int8 matrices `(in, out)`, CSD scale triples `(e1, s, e2)`, Q16 biases and embedding, CSD norm gains.
  - `golden_int32_d192.npz`: `tokens` (1 × 1000, `text8[95,000,000:95,001,000]`), `logits_q16`, and **4,043 int32 intermediate tensors** `act000…` in exact `int_forward` order. That covers the embedding; per layer the norm outputs, ternary sums, every scan state h_t, residuals and MLP sums; and finally the head. max|int| is 18,069,599.
  - `README.json`: the layout.

## 5. Part D: associative recall to lag 1024 (`KEY k v … QRY k`, d = 192, n = 512 held-out queries per lag)

**Wave 1** (spec-default attempt: 1000 steps, B = 16, lag curriculum linear 8 → 1024 by 60 % of steps) **failed to train for every family.** All arms sit at chance (1/16 = 6.25 %). M1 s0 and FPGRU s0 give *identical* accuracies, which is the signature of a constant prediction:

| family | seed | lag 32 | lag 128 | lag 256 | lag 512 | lag 1024 |
|---|---|---|---|---|---|---|
| FPGRU | 0 / 1 | 4.7 / 5.9 % | 8.0 / 7.4 % | 6.0 / 6.5 % | 7.2 / 7.6 % | 5.1 / 6.0 % |
| M1 | 0 / 1 | 4.7 / 5.7 % | 8.0 / 7.6 % | 6.0 / 5.7 % | 7.2 / 7.2 % | 5.1 / 6.5 % |
| XRAC | 0 / 1 | 6.6 / 5.7 % | 6.5 / 7.6 % | 6.2 / 5.3 % | 7.8 / 7.0 % | 7.0 / 6.8 % |
| XRAC10 | 0 / 1 | 7.2 / 5.3 % | 6.2 / 6.8 % | 6.0 / 6.5 % | 5.9 / 7.2 % | 7.6 / 6.2 % |

This is a curriculum failure, not an architecture result. The lag ramp was too fast: max lag 170 by step 100. R6 learned the same task with a ramp to 256 at 1200 steps × B=32.

**Wave 2** (`M1_RCURR=geo`, 1500 steps, B = 32, max lag = 8·128^(t / 0.7T), i.e. 256 at step ~750 and 1024 at step 1050, then 450 steps at full range; 8 jobs × 1 thread in parallel):

| family | seed | steps | lag 32 | lag 128 | lag 256 | lag 512 | **lag 1024** |
|---|---|---|---|---|---|---|---|
| **XRAC** (k_max = 8, a_max = 0.9961) | 0 | 1500 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | **100.0 %** |
| **XRAC** (k_max = 8) | 1 | 1500 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | **100.0 %** |
| XRAC10 (k_max = 10, a_max = 0.99902) | 1 | 1500 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| M1 | 0 | 1500 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| FPGRU | 0 | 1500 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % |

- **G4 PASS.** XRAC reaches 100 % at lag 1024 on both seeds.
- **`k_max = 8` is enough.** The 0.9961¹⁰²⁴ ≈ 0.018 attenuation does not hurt recall in practice. I did not probe why; candidates are a large stored-value magnitude, or channels with a ≈ 1 under the rounding shift. `k_max = 10` is not needed. It also reaches 100 %, so it is a free option if a harder task needs it later.
- **Memory deviation (OOM).** On the first wave-2 attempt, 8 jobs ran at once on 16 GB. Five of them, XRAC10 s0, M1 s0/s1 and FPGRU s0/s1, were OOM-killed (rc = 137) during training at long lags. The fp-gated scans hold more autograd state than XRAC at T ≈ 1030, B = 32. M1 s0 and FPGRU s0 were rerun 2 at a time with 4 threads each, using the same code, seed and curriculum, and both finished rc = 0. **M1, FPGRU and XRAC10 therefore have 1 seed each, not 2**, to limit the budget overrun. XRAC itself has the required 2 seeds.
- At this setting the task saturates for every family: one `KEY k v` pair, 16 values. **It does not separate XRAC from the FP baselines**; it only shows that XRAC loses nothing at lag 1024. Separating them needs a harder variant, such as multi-pair (NPAIR > 1), more values, or interference.

## 6. Self-test (run on the VM, all checks green)

```
ok  1 chunked scan == sequential recurrence (T=70, 5 chunks)
ok  2 XRAC d=192 int32 forward == STE sim: |ΔBPB| 0.000056 < 0.002, argmax 0.9951, max|int| 9257592 (0.431% of 2^31), levels 16
ok  2 XRAC d=384 int32 forward == STE sim: |ΔBPB| 0.000218 < 0.002, argmax 0.9922, max|int| 14452482 (0.673% of 2^31), levels 16
ok  2 XRAC d=512 int32 forward == STE sim: |ΔBPB| 0.001300 < 0.002, argmax 0.9883, max|int| 11099796 (0.517% of 2^31), levels 16
ok  2 XRAC10 d=192 int32 forward == STE sim: |ΔBPB| 0.000056 < 0.002, argmax 0.9951, max|int| 9257592 (0.431% of 2^31), levels 20
ok  3 BPE-4096 roundtrip exact on train/val/test (5,064,261 / 50,739 / 51,957 tokens)
ok  4 params V=256  d=192/384/512: M1 == XRAC == FPGRU = 1,280,448 / 4,920,192 / 8,657,408; FPTF −0.060 / −0.031 / +0.000 %
ok  4 params V=4096 d=192/384/512: 2,755,008 / 7,869,312 / 12,589,568; FPTF −0.028 / −0.020 / +0.000 %
ok  5 FPGRU / FPTF / M1 / XRAC: no future leakage (max|Δ| at positions < 40 = 0.0, after = 0.8–2.6)
SELF-TEST PASS
```

Notes on the self-test:
- In check 2, random-init parity at d=512 (0.0013) is much looser than trained parity (≤ 0.00044). Near-uniform random logits make argmax flips cheap. The trained-checkpoint numbers in §4 are what matter for the gate.
- The wave-2 `M1_RCURR=geo` code path was added after the self-test. The self-test does not cover the curriculum; its own JSONs record `"curriculum": "geo"`.

## 7. Implementation notes

- **Families share code.** FPGRU is R5's `M1` LM with `TLinear.qweight` returning the raw fp32 weight, so FPGRU, M1 and XRAC have bit-identical init under a seed and identical param counts.
- **FPTF is param-matched by construction.** It uses pre-norm RMSNorm, RoPE, `d/64` heads and SwiGLU with hidden `round((4d+1)/3)`. MLGRU block = `8d²+3d`; TF block = `4d² + 3d·h + 2d`.
- **XRAC10** uses `set_kmax(10)`: 20 leak levels, δ ∈ {2⁻¹…2⁻¹⁰, 0.75·2⁰…0.75·2⁻⁹}, a_max = 1 − 2⁻¹⁰ = 0.99902. It is still 0 multiplies (≤ 2 shifts + adds per step), and its int32 parity is verified in self-test check 2.
- Every run saw the same number of tokens. No hyperparameter search: the MLGRUs use the R5 recipe; FPTF uses lr 1e-3 untuned, which is a known weakness of this baseline.

## 8. Run log and deviations

- The `--setup-file` pip step failed (`externally-managed-environment`). I fixed it with a venv on the VM. text8 was verified.
- **Deviation:** 400 steps instead of "converged". This is forced by the 45–75 min single-VM budget and stated in the TL;DR.
- **Deviation:** d=512 ran 2 seeds (pilot: 3 did not fit).
- **Deviation:** recall wave 1 failed (chance), so I ran wave 2 with a slower curriculum. Wave 2 had 5 OOM kills, so wave 3 reran M1 s0 and FPGRU s0. Together this took the VM ~55 min beyond the 75 min budget.
- All jobs were awaited on PIDs: `xargs -P4` under `wait $XPID`, and wave 2 used `wait $p` per PID. No `wc -l` polling. 48/48 grid jobs exited rc=0.
- VM `m1-xrac-scaling` (`bx_v3m3d4av`) final state: **stopped** at 2026-11-30T22:27:06Z (`boat info` → `stopped`; `boat list --all` shows `bx_v3m3d4av m1-xrac-scaling stopped`). Total VM time was ~2 h 10 min: the grid took 75 min, and recall waves 1–3 took the rest.

## 9. Next steps

1. **A converged rerun is required before any publication claim.** Use ≥ 10× tokens (e.g. 4000 steps × 32×256 at d=512) on a bigger VM or a GPU for the FP arms. Only that resolves "XRAC ≥ M1" (likely parity) and shows whether the FP gap stays ~0.02.
2. **Re-tune the FPTF baseline** (lr sweep, longer warm-up) before quoting any Transformer comparison.
3. **BPE G2:** decide which bound is binding (10 % PPL ≈ 0.035 BPB at 3.9 bytes/token), then re-measure at convergence.
