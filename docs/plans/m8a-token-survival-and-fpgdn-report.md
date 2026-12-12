# M8A (Gate A1): token-budget survival and the missing FP-GatedDeltaNet baseline

**Date:** 2026-12-01/02 · **Script:** `tools/bench_m8a_token_survival.py` (new; imports M4/M5B model code read-only) · **Results:** `results/m8a_token_survival/` (`summary.json`, `lm_*.json`, `traj_*.json`, `sweep_*.json`, `prep.json`, `logs/`). No `.pt` weights were copied back.

## TL;DR

The M5B result (DN4 −12.8% PPL vs BitNet at 0.78 tok/param) was an **early-training artifact**. On fresh FineWeb-Edu tokens at 7.8 tok/param, DN4 lost to every baseline:

| arm (≈4.205M params, 32.77M tokens, 1 seed) | test BPB | test PPL | Δ PPL vs DN4 |
|---|---|---|---|
| FPTF (RoPE transformer) | **1.6269** | **45.82** | DN4 is +35.5% worse |
| FPGDN (FP Gated DeltaNet + shift) | 1.6274 | 45.87 | DN4 is +35.3% worse |
| BITNET (b1.58) | 1.6866 | 52.72 | DN4 is +17.8% worse |
| DN4 (DN4-I8R2, 0-mul / 0-float) | 1.7561 | 62.08 | — |

| gate | result | verdict |
|---|---|---|
| G1 survival vs BitNet (≤ +3% pass, > +5% kill) | DN4 **+17.75%** test PPL | **KILL** |
| G2 0-multiply tax vs FPGDN (≤ +5% pass, > +10% kill) | DN4 **+35.33%** test PPL | **KILL**: stop Track-2 pure-DN4 scaling |
| G3 length extrapolation (≤ +5% from `[0,256)` to `[1024,2048)`) | DN4 −8.2% (flat); FPGDN −4.3%; FPTF +300%; BitNet +155% | **PASS** (as good as FPGDN, not better) |
| G4 integer stability (\|int − sim\| ≤ 0.002 BPB, no int32 overflow) | +0.00017 (T=256), −0.00073 (T=2048); max\|int\| 0.49% of 2³¹ | **PASS** |
| int16 block-exponent state probe (≤ 0.005 BPB) | +0.00017 (T=256), +0.00049 (T=2048) | **PASS on BPB**, but with clipping (see §6) |

**A rented-GPU scaling ladder ($10–$25) for pure DN4 is not scientifically justified.** DN4 is behind FPGDN by 35% at matched params and tokens, and the gap grew with tokens. It did not shrink. The zero-multiply engineering (G4 and the int16 state) is solid; the model quality is not.

## 1. Hardware, runtime and VM log

- One `boat.dev large` VM, **`bx_xsv74ufh`** (`m8a-token-survival`), AMD EPYC, 8 vCPU / 16 GB. PyTorch `2.15.0+cpu`, NumPy `2.5.5`, tokenizers `0.23.3`, datasets `5.2.0`. These are the same torch/numpy/tokenizers versions as M5B.
- No compute ran on the Mac. I did not touch any other VM (`bx_xae4e3df`, `bx_57m3jp39`, `bx_xwfgy7dy` stayed `idle`, and I sent them no commands).

| UTC | event |
|---|---|
| 21:34:25 | VM created |
| 21:36 | venv + deps; corpus prep (22 s) |
| 21:37 | self-test; 30 s 4-lane pilot |
| 21:37–21:46 | 5 parallel 300-step LR checks |
| 21:46:50 | main run start, 4 lanes × `OMP_NUM_THREADS=2`, N = 8,000 steps |
| 23:35:58 / 23:48:08 / 00:09:03 / 00:18:18 | FPTF / BITNET / FPGDN / DN4 done (train + full eval) |
| 00:18:19 | report + `summary.json` |
| 00:18:40 | `boat stop bx_xsv74ufh` |
| 00:18:45 | `boat info`: **`stopped`**. `boat list --all`: `bx_xsv74ufh m8a-token-survival stopped 2026-12-02T00:18:45Z` |

Total VM wall time: **2 h 44 min** (cap 3.5 h).

## 2. Data

- **FineWeb-Edu was reachable** (`HuggingFaceFW/fineweb-edu`, `sample-10BT`, streamed): 61,842 docs, 300 MB in 4 s. No WikiText fallback was needed.
- Docs are joined with `"\n\n"`. The first ~3 MB of stream docs form the held-out pool, and the rest is train. Unused held-out docs are discarded.
- **Tokenizer:** byte-level BPE-4096, same config as M5B (`ByteLevel(add_prefix_space=False)`, ByteLevel alphabet). It was trained on the first 20.0 MB of *train* docs only.
- **Splits:**

| split | size |
|---|---|
| train | 86,521,468 tokens, 297.1 MB |
| val | 50,000 tokens |
| test | 50,000 tokens |
| long_test | 16 docs × 2,049 tokens (each window starts at a doc start). The first 4 are the spec set. |

- Average 3.43 bytes/token.
- **Asserted:**
  - `decode(encode(x)) == x` on val, test, every long doc and a 2,000-doc train probe.
  - Σ token byte lengths == UTF-8 bytes on val and test, so **BPB = total bits / UTF-8 bytes exactly**. ByteLevel maps one vocab char to one byte.
- **Zero repetition:** train windows are a seeded permutation of non-overlapping 256-token windows, and each is used at most once. M5B instead drew random windows with replacement. 8,000 × 16 × 256 = 32.77M of the 86.5M train tokens were seen, **each exactly once**. All arms saw the identical stream (seed 0).

## 3. Arms, self-test, pilot, LR check

All arms use d=256, L=4, H=4, d_k=64, untied V=4096 emb + head, T=256, B=16, AdamW wd 0, clip 1.0, and the M5B schedule (100-step warmup, then cosine to 1e-5).

| arm | definition | FFN | params |
|---|---|---|---|
| FPTF | M5B `TLM(False)`: pre-RMSNorm, **RoPE θ=1e4** (asserted: q·k depends only on relative offset; no positional parameters), SDPA | SwiGLU 344 | 4,204,800 |
| BITNET | M5B `TLM(True)`: RoPE, SubLN, absmean ternary W, per-token absmax int8 A (STE) | ReLU²-GLU 344 | 4,207,200 |
| FPGDN | M6 `FPGDNS` mixer (`m4.FPGDN`: short conv + SiLU, L2 q/k, sigmoid α/β, head RMSNorm, SiLU out-gate) on the **same half-channel 1-token shift** as DN4 | float SwiGLU 252 | 4,205,088 |
| DN4 | `m4.LMv2("DDDD", H=4, K=8)`, I8R2: top-8 ternary q/k, shift α/β, int8 pow2 inputs, ReLU² LUT, ternary head | ReLU² LUT 384 | 4,204,832 |

**Self-test** (`logs/selftest.txt`):
- PASS: split sizes; RoPE; **param match 0.057%** (gate ≤ 3%); **causality for all 4 arms** (perturbing tokens ≥ t+1 leaves logits ≤ t unchanged); non-overlapping train stream.
- **FAIL: DN4 random-init int-vs-sim on the pre-registered 4×64-token sample: +0.00343 BPB** (gate 0.002). I report it as failed.
- Diagnostic (`logs/selftest_parity_diag.txt`), 3 seeds:
  - At 4×64 tokens the error is +0.0034 / −0.0022 / −0.0034, so the sign flips.
  - At 8×256 tokens it is +0.0008 / +0.0010 / −0.0019.
  - So it is noise from near-uniform random-init logits, not a systematic bias. M4/M5B also treated random-init DN4 parity as report-only.
  - I went ahead because G4 is measured on the trained model. That is a deviation from a strict reading of the self-test gate.

**Pilot** (4 concurrent lanes, OMP=2, s/step):

| arm | pilot | full run |
|---|---|---|
| FPTF | 0.888 | 0.813 |
| BITNET | 0.940 | 0.904 |
| FPGDN | 1.119 | 1.061 |
| DN4 | 1.188 | 1.121 |

At the pilot DN4 rate, 12,000 steps would need about 238 min of training. That breaks the 3.5 h cap once setup, LR checks and evals are added. I used the spec floor, **N = 8,000 steps = 32.77M tokens = 7.79 tok/param**, not the ~12 tok/param target.

**LR check** (300 steps, val BPB; `sweep_*.json`):

| arm | LRs tried (val BPB) | picked |
|---|---|---|
| FPGDN | 1.5e-3 → 2.3994, 2.5e-3 → 2.3407, 4e-3 → **2.3370** | 4e-3 |
| DN4 | 2e-3 → 2.1589, 3e-3 → **2.1156** | 3e-3 |
| FPTF | not re-swept | M5B optimum 2e-3 |
| BITNET | not re-swept | M5B optimum 3e-3 |

## 4. Token trajectory (val PPL, same 50k-token val split)

| train tokens | FPTF | BITNET | FPGDN | DN4 | DN4 − BITNET | DN4 − FPGDN | DN4 − FPTF |
|---|---|---|---|---|---|---|---|
| 1.5M | 198.2 | 228.6 | 199.8 | **166.4** | **−27.2%** | −16.7% | −16.1% |
| 3M | 127.5 | 137.9 | **116.8** | 126.4 | −8.4% | +8.2% | −0.9% |
| 6M | 90.6 | 99.9 | **82.5** | 100.3 | +0.5% | +21.6% | +10.8% |
| 12M | 67.6 | 75.5 | **62.0** | 82.4 | +9.1% | +32.9% | +21.9% |
| 18M | 53.3 | 63.5 | **52.1** | 72.9 | +14.7% | +39.8% | +36.8% |
| 24M | 47.1 | 55.0 | **46.6** | 66.5 | +20.9% | +42.8% | +41.3% |
| 32.77M (final) | 44.4 | 50.4 | **43.9** | 59.6 | +18.4% | +35.8% | +34.2% |

The 36M and 48M marks were not reached (N = 8,000).

**Gap slope.** DN4 − BITNET changes by +18.8 pp (1.5→3M), +8.8 pp (3→6M), +8.6 pp (6→12M), +11.8 pp (12→24M), then −2.5 pp (24M→final).
- DN4's lead is gone by 6M tokens (≈1.4 tok/param), and it falls further behind until the end of the cosine anneal.
- The last-segment narrowing (−2.5 pp vs BitNet, −7 pp vs FPGDN) happens during LR decay. It fits DN4 gaining more from annealing, but one seed cannot show a trend reversal. It does not come close to closing the gap.
- DN4 − FPGDN has the same shape: −16.7% at 1.5M tokens to +42.8% at 24M. **The reviewers' "early-training artifact" hypothesis is confirmed.**

## 5. Final test and length extrapolation

The final test numbers (T=256) are in the TL;DR table. Final train loss over the last 200 steps: FPTF 3.814, BITNET 3.943, FPGDN 3.794, DN4 4.098 nats/token.

Length extrapolation, PPL per position bucket (trained at T=256; windows start at document starts):

| arm | set | [0,256) | [256,512) | [512,1024) | [1024,2048) | last/first − 1 |
|---|---|---|---|---|---|---|
| FPTF | spec 4 | 44.7 | 88.1 | 143.0 | 178.8 | **+300%** |
| BITNET | spec 4 | 56.8 | 72.8 | 97.4 | 144.7 | **+155%** |
| FPGDN | spec 4 | 50.3 | 39.1 | 43.4 | 48.1 | −4.3% |
| DN4 | spec 4 | 71.7 | 55.7 | 59.7 | 65.9 | −8.2% |
| FPTF | all 16 | 44.9 | 83.0 | 147.6 | 168.3 | +275% |
| BITNET | all 16 | 51.9 | 68.7 | 100.8 | 129.6 | +149% |
| FPGDN | all 16 | 44.9 | 40.7 | 44.8 | 44.1 | −1.8% |
| DN4 | all 16 | 60.4 | 57.5 | 60.4 | 59.7 | −1.2% |

The `[0,256)` bucket contains each document's opening, which is the hardest text to predict. So "flat or negative" is the right reading for the recurrent arms, not "improves with length". With only 4 windows the spec numbers are noisy. The 16-window set agrees.

DN4 extrapolates as flatly as FPGDN, but **not better**: −1.2% vs −1.8% on 16 windows. The shift + gated-delta recurrence gives the flat curve; zero-multiply quantization adds nothing to it. In absolute terms FPGDN is better at every length, and from 512 tokens on it even beats FPTF's in-distribution PPL.

## 6. DN4 pure-integer verification (trained model)

| | test, T=256 (195 windows) | long_test, T=2048 (4 windows) |
|---|---|---|
| int BPB / sim BPB | 1.75625 / 1.75608 | 1.80370 / 1.80443 |
| **int − sim** | **+0.00017** | **−0.00073** |
| int/sim argmax agreement | 93.7% | 94.0% |
| max\|int\| | 10,484,035 (0.49% of 2³¹) | 7,471,257 (0.35% of 2³¹) |
| max\|acc\| (ternary accumulator) | 9,769 (0.00046% of 2³¹) | 7,972 |
| max\|S\| per layer (Q16) | 342,838 / 523,192 / 868,332 / 648,585 | 279,701 / 520,452 / 679,891 / 641,270 |
| max\|S\| vs 2³¹ | 0.040% | 0.032% |
| **S fits int16?** | **no** (868,332 ≫ 32,767) | **no** |
| recurrence drift vs exact-real shadow (Q16 LSB, over 2,048 tokens) | — | 3.1 / 17.8 / 15.9 / 10.3 |

**G4 PASS**: |int − sim| ≤ 0.002 at both lengths, int32-safe with ~200× headroom, and drift stays ≤ 18 LSB (≈2.7e-4 in real units) over 2,048 tokens.

**int16 block-exponent state probe** (`int_forward_s16`). The state is held as int16 with a per-(sequence, head) shared shift exponent. After each write, any head with max|S| > 16384 is right-shifted. Only shifts, adds and compares are used.

| | T=256 | T=2048 |
|---|---|---|
| int16 BPB | 1.75642 | 1.80419 |
| int16 − int32 | **+0.00017** | **+0.00049** |
| max exponent | 6 | 6 |
| saturating writes (clip to ±32767) per layer | 311k / 475k / 365k / 568k | 7.0k / 10.2k / 9.3k / 11.5k |

- **Passes the ≤ 0.005 BPB gate.** It halves state bytes to BF16 size.
- **Not clean**: about 0.3–0.6% of element writes saturate. A single delta write can exceed the 2× headroom before renormalization.
- A production kernel should renormalize *before* the write (check |row| + |δ| headroom) instead of clipping. The BPB result says the clipping is harmless here, but I did not prove it harmless in general.

## 7. Verdicts

- **G1: KILL.** DN4 is +17.75% test PPL vs BitNet, far past the +5% kill line.
  - The secondary trajectory clause, read verbatim, is *not* what triggers the kill. The gap sequence 6M/12M/24M/final is +0.47 / +9.09 / +20.89 / +18.37%. It is not strictly monotone (the final value narrows), and the sign flip happened *before* 6M (−8.4% at 3M → +0.5% at 6M).
  - The +5% clause alone is decisive.
- **G2: KILL.** The 0-multiply quantization tax vs FPGDN+shift is **+35.3% PPL** (+0.129 BPB), more than 3× the +10% kill line. Track-2 pure-DN4 scaling is killed.
- **G3: PASS.** DN4 is flat (−8.2% spec, −1.2% on 16 windows), far better than RoPE FPTF (+300%) and BitNet (+155%), and it matches FPGDN (−4.3% / −1.8%). The flat extrapolation belongs to the recurrent family, not to DN4's quantization.
- **G4: PASS.** +0.00017 / −0.00073 BPB, int32-safe. The int16 block-exponent state also passes on BPB, with the clipping caveat above.

### Is a $10–$25 rented-GPU scaling ladder justified?

**No, not for pure DN4.** The question a ladder would answer is "does DN4's gap close with scale?". Within this run the gap to both float baselines grew from 3M to 24M tokens; it narrowed only modestly during the final anneal and stayed at +35% vs FPGDN. Nothing here predicts that more tokens or more params will rescue it.

The useful next step costs nothing and stays on CPU: a **quantizer-ablation ladder at this exact scale and stream**. Go FPGDN+shift → Float-DN4 (M6 `FDN4S`) → + top-8 trits → + shift α/β → + int8 pow2 → + ternary weights/head. That locates which of DN4's quantizers costs the 35%. Spend GPU money only if one cheap fix gets DN4 within +10% of FPGDN.

## 8. Caveats and deviations

1. **7.79 tok/param, not ~12.** I used 8,000 steps (the spec floor) because of the wall-clock cap. 36M/48M checkpoints are missing.
2. **One seed per arm.** The 17.8% and 35.3% gaps are far larger than the seed noise M5B saw (~1%), but there are no error bars.
3. **LR edges.** The picked FPGDN (4e-3) and DN4 (3e-3) LRs are the top edge of their 300-step grids, and FPGDN 4e-3 vs 2.5e-3 is a near-tie (0.004 BPB). FPTF/BITNET reused M5B's d=384 optima without re-checking at d=256. If anything, this favours DN4 (tuned here) over the transformers (not re-tuned), and FPGDN still beat DN4 by 35%.
4. **Self-test DN4 random-init parity failed on its pre-registered 4×64 sample** (+0.0034). The diagnostic shows sign-flipping noise, and the trained-model gate G4 passes (§3).
5. **Long-test windows start at document starts.** This inflates `[0,256)` for every arm, so negative "extrapolation" values are expected.
6. **Cosmetic logging bug.** In `traj_*.json` checkpoint records, the `tokens` and `chars` fields are the val-split counts (49,920 tokens / 175,985 bytes), not train tokens. Train tokens = `step` × 4,096, and `mark` holds the target. `summary.json` uses `mark`. `chars` here means UTF-8 bytes.
7. **FPGDN keeps `m4.FPGDN`'s short conv (k=4) as well as the shift**, as in M6's `FPGDNS`. So it has slightly more local mixing than DN4 (≈3k params per layer, inside the 0.06% match).
