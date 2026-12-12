# M9: LM quantizer ablation (0-mul conv4, non-ternary head, Float-DN4, BitNet-1.58 GatedDeltaNet)

**Date:** 2026-12-02 · **Script:** `tools/bench_m9_lm_ablation.py` (new). It imports the M8A and M8B code read-only. · **Results:** `results/m9_lm_ablation/` (`summary.json`, `lm_*.json`, `traj_*.json`, `sweep_*.json`, `logs/`). No `.pt` weights were synced.

## TL;DR

Same corpus, tokenizer, splits, seed-0 zero-repetition stream and schedule as M8A. All arms: d=256, L=4, H=4, d_k=64, N=8,000 steps = 32.77M tokens, 1 seed.

| arm | params | LR | test BPB | **test PPL** | vs FPGDN 45.87 | vs BITNET 52.72 | vs DN4 62.08 | extrap. `[0,256)→[1024,2048)` (16 docs / spec 4) |
|---|---|---|---|---|---|---|---|---|
| A1 Float-DN4 + float conv4 + ReLU² + float head | 4,217,120 | 4e-3 | 1.5794 | **40.98** | **−10.65%** | −22.26% | −33.98% | −5.0% / +4.6% |
| A2 0-mul body + 0-mul conv4 + **FP head** | 4,217,120 | 4e-3 | 1.7616 | **62.89** | +37.09% | +19.28% | +1.30% | +1.9% / −1.6% |
| A2 with post-training **per-row int8 head** | — | — | 1.7616 | 62.89 | | | | +1.9% |
| A3 0-mul end to end (conv4 + ternary head) | 4,217,120 | 3e-3 | 1.7903 | **67.28** | +46.67% | +27.61% | **+8.37%** | +3.3% / −1.6% |
| A4 BitNet-1.58 GatedDeltaNet (+shift) | 4,207,120 | 4e-3 | 1.6880 | **52.90** | +15.33% | **+0.35%** | −14.78% | **−1.1%** / −9.8% |

| gate | result | verdict |
|---|---|---|
| **G1**: does a 0-mul body + conv4 + non-ternary head rescue Track-2 0-mul? | A2 = 62.89 (sim float head 62.885; post-train int8 head 62.892; exact int body + int8 head ≈ 62.91 i32 / 62.86 i16) > 52.72 (and > 50.5 / 49.54) | **KILL**. Strict 0-mul belongs on Track 1 (silicon). |
| **G2**: recipe-level gap deltas (path-dependent, LR-confounded on A2→A3 & A3→DN4) | see §3. The 0-mul body bundle (A1→A2, same LR `4e-3`) is **+21.90 PPL (+53.44%)**, larger than the whole M8A gap. | reported |
| **G3**: A4 ≤ 52.72 and extrapolation ≤ +5% (+ paired suffix NLL pending) | 52.902 (**+0.35%**, misses by 0.182 PPL); position-bucket `−1.1%` (vs BitNet `+149%`; paired suffix check open) | **FAIL as pre-registered**. |
| **G4**: pre-write int16 state, 0 clips, \|Δ\| ≤ 0.002 BPB | A2 and A3: **0 clipped writes** across 408.9M (T=256) and 67.1M (T=2048) nominal `K×d_v` candidate writes (incl. `β=0` steps); \|i16 − i32\| ≤ **0.00053** BPB. *Arithmetic existence proof only: `i16pre` uses per-token whole-head max scans (not hardware-sparse; M10a tracked `B_h` fixes this).* | **PASS** (arithmetic proof) |

The headline findings (scoped per Fable 5.2 + Astra read-only audits):

1. **The 0-mul body bundle is the dominant LM cost (`A1 → A2 = +21.90 PPL / +53.44%`, same LR `4e-3`).** Both `A2` (sim float/int8 head and exact integer body + int8 head) and `A3` fail G1 decisively.
2. **A1 (`Float-DN4 + float conv4 + ReLU²`, 1 seed, bundle candidate) reached `40.983` test PPL** (`−10.65%` vs `FPGDN 45.87` and `−10.56%` vs `FPTF 45.82`), making the end-to-end `A3/A1` gap `+64%` PPL (vs `+53.44%` body bundle `A2/A1`). Because `A1` changes 7 architectural elements simultaneously on 1 seed and all swept arms picked the top LR grid edge (`4e-3`), treat `A1` as a strong candidate recipe rather than an isolated single-variable win.
3. **LR-confounded chain steps & head cost:** The tested `A3` conv4 recipe (`67.277` PPL at `3e-3`) lost to M8A `DN4` (`62.08` at matched `3e-3`) at every validation mark, supporting shift over this conv4 recipe on this LM budget, though `A3` was unswept (`3e-3`) while `A2` ran `4e-3` — so neither `A2→A3` (`+4.39` PPL) nor `A3→DN4` cleanly isolates an LR-matched single factor. On the same `A2` checkpoint, post-training per-row `int8` head quantization cost `+0.0000` BPB (`62.885 → 62.892` PPL) while halving head bytes (note: `int8` head uses multiplies).
4. **LR grid edge & pending M9 closure:** All three swept arms (`A1`, `A2`, `A4`) picked the top tested LR (`4e-3`), so `"LR-limited at 8,000 steps"` remains a hypothesis. Because `.pt` checkpoints were not synced back, paired full-vs-256-history suffix NLL on `[1024, 2048)` is tracked as an open deliverable (scheduled in M10b-pre).

## 1. Runtime and VM log

One `boat.dev large` VM, **`bx_6evfum93`** (`m9-lm-ablation`), 8 vCPU / 16 GB, PyTorch `2.15.0+cpu`, NumPy `2.5.5`, tokenizers `0.23.3`, datasets `5.2.0`. These are the M8A versions. No compute ran on the Mac. No other VM was touched.

| UTC | event |
|---|---|
| 06:20:10 | VM created (TTL extended to 5 h) |
| 06:24 | venv; `bench_m8a_token_survival.py --prep` regenerated the corpus (29 s) |
| 06:26:06 | self-test PASS; main script started (4 lanes × `OMP_NUM_THREADS=2`) |
| 06:26–06:42 | A3 training; the other 3 lanes ran 300-step LR checks plus an M8A DN4 reproduction check |
| 08:37 / 08:44 / 08:45 / 08:59 | A1 / A3 / A4 / A2 done (train + full eval + integer audits), all rc=0 |
| 09:01:06 | `boat stop bx_6evfum93`; `boat info`: **`stopped`**, `stoppedAt 2026-12-02T09:01:09Z` |

Total VM wall time is 2 h 41 min. Training speed in s/step: A1 0.871, A2 0.995, A3 1.003, A4 0.925.

## 2. Pre-run checks (`logs/selftest.txt`)

1. **Corpus identical to M8A.** The regenerated `prep.json` matches M8A's exactly: fetch bytes, tokenizer training bytes, and token and byte counts for val (50,000), test (50,000), long_test (16 × 2,049) and train (86,521,468). sha256 prefixes are recorded for the future: val `2a1cfa7b6e66d8b0`, test `56e1c1476e1669bc`, long `1038b77eee00f4d3`, bpe `cdb95b2130835931`.
   - **Stream reproduction:** M8A's DN4 300-step check at lr 3e-3, re-run here, gives **val BPB 2.1156, the same as M8A to 4 decimals** (`sweep_DN4_lr0.003.json`).
2. **Param match 0.293%** across all 4 arms and all M8A arms. Conv4 adds 3,072 params/layer. **Causality** holds for all 4 arms. **Stream check:** the 8,000-step stream is 128,000 non-overlapping windows, each used once.
3. **LR checks** (300 steps, val BPB):

| arm | 2e-3 | 3e-3 | 4e-3 | picked |
|---|---|---|---|---|
| A1 | — | 2.0419 | **2.0301** | 4e-3 |
| A2 | 2.1428 | 2.1213 | **2.1083** | 4e-3 |
| A4 | 2.3558 | 2.2582 | **2.2172** | 4e-3 |
| A3 | not re-swept (spec) | 3e-3 (= M8A DN4) | | 3e-3 |

   **All three swept arms picked the top edge of the grid.** A4's curve is still steep (−0.041 BPB from 3e-3 to 4e-3), so A4 is probably LR-limited. See caveats.
4. **Pure-integer forward:**
   - My `int_body` + ternary head is **bit-exact** against M4 `int_forward_v2` on M8A DN4.
   - The pre-write int16 mode with lim = ∞ is bit-exact against int32 on the A2/A3 conv bodies.
   - With the real lim (2^14), random-init A2/A3 have 0 clips.
   - Random-init int − sim is +0.008 / +0.005 BPB. That is near-uniform-logit noise, as in M8A; the trained audit (§5) decides.

## 3. Gate 2: attribution (test PPL)

| step | Δ PPL | relative | share of M8A's 16.21-PPL gap |
|---|---|---|---|
| FPGDN 45.87 → A1 40.98 (architecture/FFN: Float-DN4 + float conv4 + ReLU² 384, no SwiGLU, no SiLU out-gate, no shift) | **−4.89** | −10.65% | −30% |
| A1 40.98 → A2 62.89 (0-mul body: top-8 trits, shift α/β, int8 pow2 acts, shift-norm, ternary W, ternary conv4) | **+21.90** | **+53.44%** | **+135%** |
| A2 62.89 → A3 67.28 (ternary lm_head) | +4.39 | +6.98% | +27% |
| A3 67.28 → M8A DN4 62.08 (conv4 replaced by M8A's 1-token shift) | **−5.20** | −7.72% | −32% |
| A2 FP head → per-row int8 head (post-training, halves head bytes vs fp16) | +0.007 | **+0.0000 BPB** | — |

The four steps sum to +16.21 = 62.08 − 45.87. Read this way, M8A's +35% gap was really a ~+64% body-quantization tax (vs A1), partly hidden because FPGDN was a weaker float reference than Float-DN4+conv4 and because the 1-token shift beats the 0-mul conv4.

**Caveat on the A3 → DN4 step:** A3 used lr 3e-3. A2's sweep preferred 4e-3 (−0.013 BPB at 300 steps), so A3 may be slightly LR-handicapped. A2 cannot fill in that number for A3 at 4e-3: A2 has the FP head, and at 4e-3 it still lands *above* DN4 (62.89 vs 62.08). The conv4 harm is not an LR artifact.

## 4. Trajectory (val PPL; M8A arms copied verbatim from M8A `summary.json`)

| tokens | A1 | A2 | A3 | A4 | M8A FPTF | M8A FPGDN | M8A BITNET | M8A DN4 |
|---|---|---|---|---|---|---|---|---|
| 1.5M | **135.0** | 164.5 | 172.9 | 168.4 | 198.2 | 199.8 | 228.6 | 166.4 |
| 3M | **100.4** | 132.1 | 134.8 | 114.8 | 127.5 | 116.8 | 137.9 | 126.4 |
| 6M | **76.4** | 101.8 | 117.7 | 87.1 | 90.6 | 82.5 | 99.9 | 100.3 |
| 12M | **56.6** | 88.1 | 102.3 | 69.4 | 67.6 | 62.0 | 75.5 | 82.4 |
| 18M | **47.5** | 71.8 | 77.7 | 59.7 | 53.3 | 52.1 | 63.5 | 72.9 |
| 24M | **42.1** | 64.5 | 68.6 | 54.1 | 47.1 | 46.6 | 55.0 | 66.5 |
| 32.77M | **39.8** | 59.1 | 63.7 | 50.0 | 44.4 | 43.9 | 50.4 | 59.6 |

- **A1 leads at every mark.**
- **A4 vs BITNET:** A4 leads on val at every mark from 1.5M to 24M, by −13% to −8%. At the final mark it is −0.8% on val but +0.35% on test. One seed cannot separate those.
- **A3 vs DN4:** A3 is worse at every mark.
- **A2 vs DN4:** A2 is ahead at 1.5M and 18M–final, and behind at 3M–12M. Even with an FP head, A2 never clearly beats DN4.

## 5. Gate 4: integer audit and pre-write int16 state (trained A2, A3)

Writes audited: 408.9M element writes at T=256 (195 windows) and 67.1M at T=2048 (4 windows).

| | A2 T=256 | A2 T=2048 | A3 T=256 | A3 T=2048 |
|---|---|---|---|---|
| int32 − sim BPB | +0.00015 | +0.00154 | +0.00039 | −0.00123 |
| int/sim argmax agreement | 93.3% | 93.7% | 92.6% | 92.7% |
| max\|S\| int32 (Q16) | 712,111 | 693,322 | 826,504 | 672,309 |
| max\|int\| | 5.67M (0.26% of 2³¹) | 5.37M | 6.54M | 6.94M |
| **M8A post-write int16: clipped writes** | 1,620,083 (0.40%) | 35,479 | 1,619,647 (0.40%) | 36,250 |
| post-write int16 − int32 BPB | −0.00010 | −0.00081 | +0.00013 | +0.00099 |
| **pre-write int16: clipped writes** | **0** | **0** | **0** | **0** |
| **pre-write int16 − int32 BPB** | **−0.00039** | **−0.00027** | **+0.00014** | **+0.00053** |
| pre-write max exponent per layer | 5/6/6/6 | 5/6/5/6 | 5/5/6/6 | 5/5/6/6 |
| pre-write headroom shifts (L0..L3) | 152k/59k/60k/49k | 25k/9.6k/9.0k/7.1k | 150k/52k/69k/57k | 25k/8.0k/10.5k/8.6k |

**How pre-write renorm works.** Before a row write it checks `max|M_h| + max|δ>>e_h| > 2^14`. If so, it shifts down M_h and increments e_h, then adds. After the write it shifts back up while `max|M_h|<<u ≤ 2^14`. Everything is compare/shift only. By construction |M| ≤ 2^14 + 2 after any write, so clipping cannot happen, and the counter confirms 0.

**G4 PASS** for both arms. The M8A clipping problem (0.40% of writes) is fixed at no BPB cost. All int16-vs-int32 deltas are well inside 0.002; the T=2048 i32 − sim of +0.00154 is also inside the 0.002 bound.

## 6. Gate 3: A4 BitNet-1.58 GatedDeltaNet

- Test PPL **52.90 vs BitNet 52.72 (+0.35%)**. That fails the pre-registered "≤ 52.72" by 0.18 PPL (0.0014 BPB), which is well inside M5B's ~1% seed noise.
- Length extrapolation on 16 docs: **−1.1%** (bucket PPLs 51.6 / 48.1 / 51.3 / 51.0) vs BitNet **+149%**. In the `[1024,2048)` bucket A4 is at 51.0 PPL vs BitNet's 129.6.
- Verdict: **FAIL by the letter**, a tie on in-distribution PPL, and a decisive win on length. Track 2 should take the 1.58-bit O(1)-state GDN seriously, especially since its LR check was still improving at the grid edge.
- What is ternary: qkv/g/o and the FFN gate/up/down linears, with per-token int8 activations, SubLN before o and before down, and ReLU²-GLU hid 252. What stays float: emb, head, norms, α/β projections (2 × 256×4), and the short conv.

## 7. Caveats (do not skip)

1. **One seed per arm.** The A4-vs-BitNet margin (+0.35%) is below the noise floor. The other conclusions (A1 −10.6%; A1→A2 +53%; A3 vs DN4 +8.4%) are far above it.
2. **LR edges.** A1, A2 and A4 all picked 4e-3, the top of the pre-registered grid. M8A's FPGDN did the same, and FPTF/BITNET were not re-swept at d=256. A4 in particular looks LR-limited. A3 was not swept, by spec.
3. **A1 is not a single-variable change from FPGDN.** It changes the mixer (no SiLU on conv output, no head-norm, sigmoid out-gate, no 1-token shift, v clamp ±2) and the FFN (ReLU² 384 vs SwiGLU 252). The −10.6% is the bundle.
4. **The int8 head** is post-training per-row symmetric (absmax/127) on the int8 pow2 head input. Its integer path does an exact int8×int8 dot product plus one float rescale per logit, so it is not 0-mul. Only A3 is 0-mul end to end.
5. **Cosmetic, inherited from M8A's `train()`:** in `traj_*.json`, the checkpoint `tokens`/`chars` fields are val-split counts. Train tokens = `step` × 4,096, and `mark` holds the target.
6. The conv4 STE used M8B's `tern_topk_safe`. All 0-mul runs trained without divergence, but gradient norms were not logged, so the absence of the `t=0` grad spike is inferred, not measured.

## 8. What this means

- **Track 2 (scaled CPU/GPU LLMs — paused pending Track 1 M10b).** Strict 0-mul is dead (G1 KILL; body bundle `+53.44%` PPL even with an FP/int8 head). If Track 2 is reopened after M10b, run equal validation-only LR tuning across `{2e-3, 3e-3, 4e-3, 6e-3, 8e-3}` for `A4`, `BITNET`, `A1`, and `FPGDN`, then 3 paired seeds plus paired full-vs-256-history suffix NLL.
- **Track 1 (silicon).** Pre-write `int16` block-exponent arithmetic halves mantissa bytes with `0` clips and `≤ 0.00053` BPB delta (paired with M10a's tracked `B_h` to avoid per-token whole-head max scans). Keep the 1-token shift for LMs; if one non-0-mul element is allowed, a per-row `int8` head is effectively free vs FP (`+0.0000` BPB).
- *Audit note (Astra/Fable):* Post-write clip counter in `tools/bench_m9_lm_ablation.py` used `abs(new) > 32767` (flagging valid `−32768`); zero pre-write clips survive correction to `(new < -32768) | (new > 32767)`. Missing `shift + float head` factorial cell and matched-LR `A2/A3` are deferred.

## Reproduce (on a boat VM, never locally)
```
python tools/bench_m8a_token_survival.py --prep --data ~/m9_data
python tools/bench_m9_lm_ablation.py --self-test
results/m9_lm_ablation/logs/m9_main.sh 8000
python tools/bench_m9_lm_ablation.py --report
```
