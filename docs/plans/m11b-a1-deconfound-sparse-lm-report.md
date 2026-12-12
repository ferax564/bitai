# M11b (Track 2 Priority 2): deconfounding A1 and measuring the Float-A1 + top-K sparse-key LM cell

**Date:** 2026-12-03 · **Script:** `tools/bench_m11b_a1_sparse_lm.py` (imports M8A, M9 and M8B read-only). · **Results:** `results/m11b_a1_sparse_lm/` (`selftest.json`, `sweeps/`, `runs/`, `summary.json`, `report_tables.md`, `wave5_decision.json`, `logs/`, `manifest.json`). No `.pt` weights are committed; the 16 checkpoint names and SHA-256 digests are recorded in `manifest.json` (`checkpoint_bytes_committed: false`; checkpoint bytes are unavailable for off-VM verification).

**Post-audit local rebuild (no retraining):** Following read-only forensic audits by Astra ([astra-review-m11b-2026-12-03.md](astra-review-m11b-2026-12-03.md)) and Fable 5.2 ([fable-review-m11b-2026-12-03.md](fable-review-m11b-2026-12-03.md)), all 16 raw `runs/*.json`, 42 raw `sweeps/*.json`, `selftest.json`, `wave5_decision.json`, and VM logs were preserved verbatim while hardening `--report`, `--manifest`, `--verify-manifest`, and `logs/m11b_main.sh`, adding paired between-arm L3 contrasts, recording the original training-harness digest (`2b31ef20…3de7c4d`) and imported module digests in `manifest.json`, and rebuilding `summary.json`, `report_tables.md`, and `manifest.json` (`11/11` negative-case certification regression checks pass).

## TL;DR

| gate | result | verdict |
|---|---|---|
| **L1**: A1 vs LR-tuned FPGDN, 3 paired seeds | **−10.323%** test PPL, 95% CI **[−11.455, −9.194]**. Per seed: −9.922 / −9.421 / −11.611%. Every seed improves. | **PASS** (stretch ≥ 5% also met) |
| **L2**: float top-8 sparse q/k vs dense A1, 3 paired seeds | `dk64` (matched 4 heads): **+21.543%** [+19.798, +23.418]. `dk256` (`H=1` full config): **+30.866%** [+28.563, +33.407]. Every seed is past +8% on both. | **KILL** (both arms exceed +8%; clean kill stands on 4-head `dk64` alone) |
| **L3**: paired suffix NLL on `[1024,2048)` × 16 docs (within-arm & **between-arm** paired contrasts) | Pooled within-arm rolling-256: A1 **−0.02511** [−0.04173, −0.01032]; FPGDN −0.00452; dk64 −0.00297; dk256 −0.00078. **Direct between-arm contrasts (rolling-256 / reset@768):** `A1 − FPGDN` = **−0.02058 [−0.03192, −0.01033]** / **−0.00622 [−0.01021, −0.00250]**; `dk64 − A1` = **+0.02214 [+0.00965, +0.03533]** / **+0.00687**; `dk256 − A1` = **+0.02433 [+0.01068, +0.03908]** / **+0.00704**. | **REPORTED.** Dense A1 has a directly measurable history advantage over FPGDN and both sparse arms under both controls; sparse-vs-FPGDN and `dk256`-vs-`dk64` contrasts are not resolved. |
| Leave-one-out (**seed 0 only**, swept LRs) | `A1_shift` (at `8e-3`, 2× A1's LR): **+11.175%** vs A1; rolling suffix contrast `A1_shift − A1` = **+0.02763 [+0.01466, +0.04134]**. `A1_swiglu` (`6e-3`): +3.515% (suffix contrast +0.00903). `A1_ogate` (`4e-3`): +3.458% (suffix contrast +0.01128). | Largest measured seed-0 substitution cost / leading candidate: **`A1_shift` (conv4 → shift)**, confounded by 2× LR and gate-input shift (§5). |

What this means:

1. **The A1 quality claim survives 3-seed LR deconfounding.** Every arm received its own validation-only 300-step LR sweep over `{2,3,4,6,8}e-3`, with interior optima confirmed after automatic edge extensions. Across 3 paired seeds, dense `A1` beats LR-tuned `FPGDN` by **−10.323%** (`[−11.455, −9.194]`) and beats `FPTF` on seed 0 by **−10.553%**. Historical anchors reproduce exactly: `A1` s0 = **40.983** (matching M9) and `FPTF` s0 = **45.818** (matching M8A).
2. **Within A1 (seed 0), the `conv4` local mixer is the leading candidate driver — with explicit confounds to isolate next.** Replacing `A1`'s learned 4-tap `conv4` (initialized near identity on Q/V and lag 1 on K, with noise and no post-conv SiLU) with `A1_shift` (half-channel 1-token input shift that also shifts decay/β/output-gate inputs, run at `8e-3` = 2× A1's LR) incurs the largest measured seed-0 PPL cost (**+11.175%**) and removes ~95.5% of A1's rolling suffix benefit (`+0.02763 [+0.01466, +0.04134]`). `A1_swiglu` and `A1_ogate` also produce smaller but measurable seed-0 reductions in history benefit (`+0.00903` and `+0.01128`).
3. **Hard Top-8 sole-address sparse keys are retired from Track 2 LMs at this scale.** Joint real-valued Top-8 Q/K sparsification loses **+21.543%** at matched 4-head `d_k=64` (and **+30.866%** for the full `H=1, d_k=256` configuration). Under the pre-registered rule, **Priorities 3–5 (the Track 2 `PK-DN` mega-state LM campaign and its dependent hybrid, retrofit, and sparse-kernel work) are not unlocked.** Product-key addressing itself was not trained here and remains a separate exact-retrieval/MQAR hypothesis; any optional sparse residual/sidecar path is untested and separate.

## 1. Runtime and VM log

One `boat.dev large` VM, **`bx_z32zvcft`** (`m11b-a1-sparse-lm`), 8 vCPU (AMD EPYC), 16 GB RAM. Software pinned to M9 versions: PyTorch `2.15.0+cpu`, NumPy `2.5.5`, tokenizers `0.23.3`, datasets `5.2.0`; 4 lanes × `OMP_NUM_THREADS=2`. Nothing ran on the Mac; `bx_xae4e3df`, `bx_7pc3w2dr`, and `m11a-head-diet` were untouched.

| UTC | event |
|---|---|
| 12-02 19:32:56 | VM created (TTL 16 h) |
| 19:41:37 | `bench_m8a_token_survival.py --prep` regenerated the corpus |
| 19:49:08 | self-test PASS |
| 19:49–21:42 | 8-arm LR sweep (42 short runs incl. 2 edge extensions) |
| ~21:50 | **Re-plan:** host measured at ~2.0 s/step vs M9's 0.87 s/step (~5% steal); TTL extended to 26 h; protocol unchanged |
| 12-03 02:15–03:01 | wave 1 done (`FPGDN`, `A1`, `dk64`, `dk256`, seed 0) |
| 06:23–07:44 | wave 2 done (seed 1) |
| 10:06–12:01 | wave 3 done (seed 2) |
| 12:33–15:10 | wave 4 done (`FPTF`, `A1_shift`, `A1_swiglu`, `A1_ogate`, seed 0) |
| 15:10:16 | Wave 5 **SKIPPED** per pre-registered rule (elapsed `70,639 s = 19.622 h ≥ 8.5 h`) |
| 15:10:18 | `--report`, `--manifest`, `--verify-manifest` ran on VM; results pulled; `boat stop bx_z32zvcft` confirmed absent from `boat list` at 15:12:06 |
| post-audit (local) | Hardened certification & added paired between-arm L3 contrasts; rebuilt `summary.json`, `report_tables.md`, and `manifest.json` from frozen raw observations (`93` files, `0` mismatches, `0` `.pt`, `0` path leaks; `11/11` negative regression checks pass) |

Total VM wall time was **19.6 h** (not 6–9 h) due to host throughput varying over the day (`~2.06 s/step` in wave 1 → `~1.3–1.7` later). **So `s/step` is only comparable within a wave**, not across waves.

## 2. Pre-run checks (`selftest.json`, `logs/selftest.log`)

1. **Corpus identity:** All 6 `prep.json` fields match M8A (`val`, `test`, `long_test`, `train`, `bytes`, `tok_train_bytes`), and **all 5** SHA-256 prefixes match M9 (`val 2a1cfa7b6e66d8b0`, `test 56e1c1476e1669bc`, `long 1038b77eee00f4d3`, `train 429cfbfdf1ca4117`, `bpe cdb95b2130835931`).
2. **M8A reproduction:** DN4, 300 steps at lr `3e-3`, gives val BPB **2.1156 == 2.1156**.
3. **Parameters within ±1.0% of 4.21M** (range −0.124% to +0.169%):

| arm | params | Δ vs 4.21M |
|---|---|---|
| FPGDN | 4,205,088 | −0.117% |
| FPTF | 4,204,800 | −0.124% |
| A1 / A1_swiglu / A1_ogate / A1_topk8_dk64 | 4,217,120 | +0.169% |
| A1_shift | 4,204,832 | −0.123% |
| A1_topk8_dk256 | 4,210,952 | +0.023% |

4. **Controlled design, enforced in code:**
   - `GLM` with the A1 config is **bit-identical** to `m9.CLM((0,0,0,0), False)` (`state_dict` and logits at seeds 0 and 1).
   - Tensor diffs vs A1 asserted: `A1_shift` drops `conv.w` (note: in `forward()`, `A1_shift` also routes `m4.tshift(xn)` into `wa`/`wb`/`wg`, which tensor-diff alone does not capture); `A1_swiglu` changes `w1` 384→512 rows & `w2` 384→256 cols (exact FFN param match); `A1_ogate` and `A1_topk8_dk64` have zero tensor diffs; `A1_topk8_dk256` changes `wa`/`wb` from 4 heads to 1.
5. **Sparse keys:** `nnz == 8` exactly at every head-step for both `q` and `k` (init and after 20 training steps), real-valued, unit L2 norm; STE delivers nonzero gradient to unselected entries.
6. **Causality & window streams:** Causality passed on all 8 arms **at initialization (`seed 1`, `T=64`, perturbing positions ≥ 41)** — not re-checked on trained checkpoints. Within each seed, the 8,000-step stream uses **128,000 distinct, non-overlapping windows** paired across arms; **across seeds**, streams draw from the same 337,974-window pool (sharing ~48.3k–48.6k windows per seed pair; held-out documents are disjoint from training during prep).

**Sparse-key recipe tested:** `idx = topk(|x|, 8)`, forward `x · mask` keeping the 8 real values, straight-through identity backward through the mask, then L2 normalization over the 8 active entries, applied to both `q` and `k` per head after `conv4`. For `A1_topk8_dk256`, the full configuration changes `H=4 → 1`, `d_k = d_v = 64 → 256`, state elements `16,384 → 65,536`/layer, total active coordinates per Q or K `32 → 8`, density `12.5% → 3.125%`, and independent decay timescales `4 → 1`.

## 3. LR sweep (300 steps, validation only, seed 0; val BPB)

| arm | 1.5e-3 | 2e-3 | 3e-3 | 4e-3 | 6e-3 | 8e-3 | 1.2e-2 | picked |
|---|---|---|---|---|---|---|---|---|
| FPGDN | — | 2.3551 | 2.3383 | 2.3370 | **2.3318** | 2.3407 | — | 6e-3 |
| FPTF | 2.3355 | **2.3142** | 2.3303 | 2.3337 | 2.3740 | 2.4065 | — | 2e-3 |
| A1 | — | 2.0746 | 2.0419 | **2.0301** | 2.0323 | 2.0309 | — | 4e-3 |
| A1_shift | — | 2.0670 | 2.0334 | 2.0210 | 2.0207 | **2.0172** | 2.0309 | 8e-3 |
| A1_swiglu | — | 2.0749 | 2.0495 | 2.0328 | **2.0292** | 2.0338 | — | 6e-3 |
| A1_ogate | — | 2.0658 | 2.0342 | **2.0249** | 2.0273 | 2.0292 | — | 4e-3 |
| A1_topk8_dk64 | — | 2.0915 | 2.0602 | 2.0500 | **2.0462** | 2.0590 | — | 6e-3 |
| A1_topk8_dk256 | — | 2.1015 | 2.0773 | 2.0686 | **2.0670** | 2.0787 | — | 6e-3 |

- **Every 300-step optimum is interior** (FPTF extended to `1.5e-3`, `A1_shift` extended to `1.2e-2`). Note that 300-step LR picks do not guarantee 8,000-step optimality: **`A1_shift` rank-inverts between 300 and 8,000 steps** (`2.0172` val BPB beating `A1`'s `2.0301` at 300 steps, yet trailing by `+11.175%` test PPL at 8,000 steps; see §5).
- Compared to the historical M8A **seed-0 reference** (`FPGDN` 45.874 at `4e-3`), LR-tuned `FPGDN` at `6e-3` gave 45.497 on seed 0 and `45.88 ± 0.85` across 3 seeds.

## 4. Results (test T=256, 195 windows × 256 tokens)

| arm | LR | seeds | test PPL per seed | mean ± sd | s/step (mean) | counted train FLOPs* |
|---|---|---|---|---|---|---|
| FPGDN | 6e-3 | 0,1,2 | 45.497, 45.290, 46.855 | 45.881 ± 0.850 | 1.771 | 1.31e15 |
| FPTF (**seed 0 only**) | 2e-3 | 0 | 45.818 | — | 1.050 | 7.40e14 |
| **A1** | 4e-3 | 0,1,2 | **40.983, 41.023, 41.414** | **41.140 ± 0.238** | 1.883 | 6.90e14 |
| A1_shift (**seed 0 only**) | 8e-3 | 0 | 45.563 | — | 1.292 | 6.90e14 |
| A1_swiglu (**seed 0 only**) | 6e-3 | 0 | 42.424 | — | 1.484 | 6.90e14 |
| A1_ogate (**seed 0 only**) | 4e-3 | 0 | 42.401 | — | 1.374 | 6.90e14 |
| A1_topk8_dk64 | 6e-3 | 0,1,2 | 49.176, 49.615, 51.241 | 50.011 ± 1.088 | 1.943 | 6.90e14 |
| A1_topk8_dk256 | 6e-3 | 0,1,2 | 54.198, 53.354, 53.966 | 53.839 ± 0.436 | 2.020 | 7.97e14 |

\* Partial FLOP counts from `torch.utils.flop_counter` (matmul, `conv1d`, SDPA only; omits elementwise ops, A1's elementwise `conv4`, and `solve_triangular`). Treat as lower bounds, not a cost comparison.

### Paired comparisons (relative test PPL; per-window paired bootstrap, 10,000 resamples; pooled = windows averaged over seeds)

| comparison | seeds | pooled [95% CI] | s0 | s1 | s2 |
|---|---|---|---|---|---|
| **A1 vs FPGDN** | 3 | **−10.323% [−11.455, −9.194]** | −9.922 | −9.421 | −11.611 |
| **dk64 vs A1** | 3 | **+21.543% [+19.798, +23.418]** | +19.991 | +20.942 | +23.728 |
| **dk256 vs A1** | 3 | **+30.866% [+28.563, +33.407]** | +32.245 | +30.057 | +30.306 |
| dk256 vs dk64 *(full config change)* | 3 | +7.670% [+6.998, +8.370] | +10.213 | +7.537 | +5.317 |
| dk64 vs FPGDN | 3 | +8.997% [+8.333, +9.678] | +8.086 | +9.549 | +9.362 |
| dk256 vs FPGDN | 3 | +17.357% [+16.329, +18.472] | +19.124 | +17.805 | +15.176 |
| A1 vs FPTF (**seed 0 only**) | 1 | −10.553% [−11.606, −9.509] | −10.553 | | |
| FPGDN vs FPTF (**seed 0 only**) | 1 | −0.701% [−2.051, +0.691] | −0.701 | | |

Window-bootstrap CIs measure window-sampling uncertainty conditional on the trained seeds; per-seed columns and seed SDs show across-seed spread. For `L2`, the clean negative result for joint hard Top-8 Q/K at the original 4-head layout rests on `dk64` alone (`+21.543%`); `+7.670%` for `dk256 vs dk64` reflects the full `H=4→1, d_k=64→256, active coords 32→8, timescales 4→1` configuration change, not width in isolation.

## 5. Leave-one-out attribution of A1 (**seed 0 only**, each arm at its own swept LR)

| arm (**seed 0**, one substitution) | LR | vs A1 [95% CI] | vs FPGDN [95% CI] | paired rolling suffix `arm − A1` [95% CI] | paired reset@768 `arm − A1` [95% CI] |
|---|---:|---:|---:|---:|---:|
| A1 (seed 0 reference) | 4e-3 | — | −9.922% | *(within-arm −0.02893)* | *(within-arm −0.00755)* |
| **A1_shift** (conv4 → input shift) | 8e-3 | **+11.175% [+9.303, +13.157]** | +0.144% [−0.775, +1.113] | **+0.02763 [+0.01466, +0.04134]** | **+0.00717 [+0.00217, +0.01221]** |
| A1_swiglu (ReLU² 384 → SwiGLU 256) | 6e-3 | +3.515% [+2.625, +4.415] | −6.756% [−7.904, −5.628] | **+0.00903 [+0.00443, +0.01365]** | **+0.00572 [+0.00210, +0.00924]** |
| A1_ogate (sigmoid → SiLU out-gate) | 4e-3 | +3.458% [+2.599, +4.368] | −6.806% [−7.889, −5.711] | **+0.01128 [+0.00561, +0.01739]** | **+0.00313 [+0.00023, +0.00604]** |

- **Leading candidate (not yet isolated causally):** `A1_shift` shows the largest measured seed-0 substitution cost (**+11.175%** test PPL) and removes ~95.5% of A1's seed-0 rolling suffix benefit (`+0.02763` nats/tok). Both `A1_swiglu` and `A1_ogate` also have measurable seed-0 reductions in distant-context benefit (`+0.00903` and `+0.01128` rolling; `+0.00572` and `+0.00313` reset@768).
- **Four explicit caveats on Wave 4:**
  1. **Single seed only:** Wave 5 skipped (`19.622 h ≥ 8.5 h`), so FPTF and all three LOO arms rest on seed 0; `A1`'s seed SD does not establish replication for LOO contrasts, and `A1_shift vs FPGDN` having a CI crossing zero (`+0.144% [−0.781, +1.108]`) does **not** establish equivalence.
  2. **2× LR confound & rank inversion:** `A1_shift` ran at `8e-3` (2× `A1`'s `4e-3`). At 300 steps `A1_shift` beat `A1` (`2.0172` vs `2.0301`), then inverted by 8,000 steps (`45.563` vs `40.983`). Thus `+11.175%` mixes removing `conv4` with a potentially suboptimal long-horizon LR.
  3. **Gate-input timing confound:** `A1_shift` removes a **learned** 4-tap Q/K/V conv (initialized near identity on Q/V and lag 1 on K, with noise and no post-conv SiLU) and replaces it with `m4.tshift(xn)` on the normed mixer input — which **also shifts the inputs to the decay (`wa`), write (`wb`), and output (`wg`) gates**.
  4. **Conditional single-factor effects:** Adding single-factor LOO costs does not estimate factorial interactions, and `FPGDN` already has its own short conv + SiLU + head RMSNorm + shift wrapper, so which `FPGDN` component handicaps it is not isolated here.

## 6. Gate L3: paired suffix NLL (identical targets `[1024,2048)`, 16 docs; negative = distant context helps)

### Within-arm pooled suffix NLL (`report_tables.md` §D2)

| arm | seeds | full − rolling-256 (nats/tok) [95% doc CI] | docs better | full − reset@768 [95% CI] |
|---|---|---:|---:|---:|
| **A1** | 3 (pooled) | **−0.02511 [−0.04173, −0.01032]** | 11/16 | **−0.00681 [−0.01199, −0.00205]** |
| FPGDN | 3 (pooled) | −0.00452 [−0.01048, +0.00115] | 10/16 | −0.00059 [−0.00197, +0.00078] |
| A1_topk8_dk64 | 3 (pooled) | −0.00297 [−0.00773, +0.00089] | 8/16 | +0.00006 [−0.00093, +0.00111] |
| A1_topk8_dk256 | 3 (pooled) | −0.00078 [−0.00333, +0.00114] | 10/16 | +0.00023 [+0.00002, +0.00043] |
| A1_ogate / A1_swiglu / A1_shift (**seed 0**) | 1 | −0.01765 / −0.01990 / −0.00130 | 12 / 11 / 7 | −0.00442 / −0.00183 / −0.00038 |
| FPTF (**seed 0**) | 1 | +1.36676 [+1.29437, +1.44022] | 0/16 | +0.25336 [+0.21999, +0.28980] |

### Paired between-arm suffix NLL contrasts (`report_tables.md` §D3; negative = first arm benefits more from full history)

| contrast (`A − B`) | seeds | rolling-256 diff [95% doc CI] | docs A>B | reset@768 diff [95% doc CI] | per-seed rolling-256 | per-seed reset@768 |
|---|---|---:|---:|---:|---|---|
| **`A1 − FPGDN`** | 3 | **−0.02058 [−0.03192, −0.01033]** | 13/16 | **−0.00622 [−0.01021, −0.00250]** | s0 −0.02180, s1 −0.02455, s2 −0.01541 | s0 −0.00596, s1 −0.00855, s2 −0.00416 |
| **`dk64 − A1`** | 3 | **+0.02214 [+0.00965, +0.03533]** | 4/16 | **+0.00687 [+0.00258, +0.01137]** | s0 +0.02202, s1 +0.02528, s2 +0.01912 | s0 +0.00662, s1 +0.00898, s2 +0.00501 |
| **`dk256 − A1`** | 3 | **+0.02433 [+0.01068, +0.03908]** | 4/16 | **+0.00704 [+0.00227, +0.01222]** | s0 +0.02727, s1 +0.02790, s2 +0.01782 | s0 +0.00729, s1 +0.00869, s2 +0.00515 |
| `dk256 − dk64` | 3 | +0.00219 [−0.00023, +0.00482] | 6/16 | +0.00017 [−0.00079, +0.00112] | s0 +0.00525, s1 +0.00262, s2 −0.00131 | s0 +0.00067, s1 −0.00029, s2 +0.00014 |
| `dk64 − FPGDN` | 3 | +0.00156 [−0.00211, +0.00510] | 5/16 | +0.00065 [−0.00055, +0.00181] | s0 +0.00022, s1 +0.00073, s2 +0.00371 | s0 +0.00066, s1 +0.00043, s2 +0.00084 |
| `dk256 − FPGDN` | 3 | +0.00374 [−0.00060, +0.00833] | 7/16 | +0.00082 [−0.00056, +0.00220] | s0 +0.00547, s1 +0.00335, s2 +0.00241 | s0 +0.00133, s1 +0.00014, s2 +0.00098 |
| `A1_shift − A1` (**seed 0**) | 1 | **+0.02763 [+0.01466, +0.04134]** | 3/16 | **+0.00717 [+0.00217, +0.01221]** | s0 +0.02763 | s0 +0.00717 |
| `A1_swiglu − A1` (**seed 0**) | 1 | **+0.00903 [+0.00443, +0.01365]** | 3/16 | **+0.00572 [+0.00210, +0.00924]** | s0 +0.00903 | s0 +0.00572 |
| `A1_ogate − A1` (**seed 0**) | 1 | **+0.01128 [+0.00561, +0.01739]** | 3/16 | **+0.00313 [+0.00023, +0.00604]** | s0 +0.01128 | s0 +0.00313 |

- **Among the four 3-seed core arms, dense `A1` is the only arm whose pooled rolling-256 CI excludes 0** (note: single-seed `FPGDN` s0, `A1_ogate` s0, and `A1_swiglu` s0 also have negative rolling CIs).
- **Direct paired between-arm contrasts confirm A1's history edge:** `A1 − FPGDN` is **−0.02058 [−0.03192, −0.01033]** rolling (13/16 docs; single largest document, index 6, accounts for **24.5%** of the pooled sum; excluding doc 6 leaves **−0.01658** nats/tok) and **−0.00622 [−0.01021, −0.00250]** under `reset@768`. Both sparse arms lose history benefit directly relative to dense `A1` (`+0.02214` and `+0.02433` rolling; `+0.00687` and `+0.00704` reset@768).
- **Unresolved contrasts:** L3 does **not** resolve either sparse arm against `FPGDN` (`+0.00156 [−0.00211, +0.00510]`, `+0.00374 [−0.00060, +0.00833]`) or `dk256` against `dk64` (`+0.00219 [−0.00023, +0.00482]`).
- **`FPTF` (`+1.367` nats) is a RoPE length-extrapolation failure** (`T=256 → 2048`), not a memory comparison.
- **Relation to M10b-pre P5:** M10b-pre P5's negative was on quantized sparse `DN4`. With dense float keys + `conv4` (`A1`), a 4.2M recurrent LM does use history beyond 256 tokens, and joint hard Top-8 sparsification directly degrades that advantage relative to dense `A1`.

## 7. Caveats (do not skip)

1. **Scope of the L2 KILL:** Tested one recipe — joint hard Top-8 on both `q` and `k` after `conv4`, identity STE, as sole LM address at 4.2M params / 32.8M tokens. Product-key addressing, dense-Q/sparse-K, larger `K`, residual/sidecar sparse memory, and larger model scales were not trained here.
2. **300-step LR sweeps:** The 300-step optimum can diverge from the 8,000-step optimum (as shown by `A1_shift`'s rank inversion).
3. **Single-seed Wave 4 & confounds:** `FPTF`, `A1_shift`, `A1_swiglu`, and `A1_ogate` are seed 0 only; `A1_shift` mixes `2×` LR and gate-input shift; `dk256` mixes `H=4→1`, active coords `32→8`, and timescales `4→1`.
4. **Stream overlap & init-only causality:** Within each seed the 128,000 windows are non-overlapping, while seeds 0/1/2 share ~48.5k windows from the same 337,974-window pool; causality was tested at initialization (`T=64`), not on trained checkpoints.
5. **Throughput & FLOPs:** `s/step` is host- and wave-dependent (§1); FLOP counts are partial (§4); scale is 4.2M params, `T=256`, 16 long docs; checkpoint bytes are not committed (`checkpoint_bytes_committed: false`).

## 8. Decision

- **L1 PASS:** Carry **A1** as Track 2's float recurrent baseline and select **Branch A** for the next causal experiment (`M12`): fixed `4e-3` LR, 3 paired seeds, isolating `A1_shift @ 4e-3`, QKV-only shift vs gate-input shift, `FPGDN + A1-conv4` (plus single-factor SiLU / head-norm checks), and explicit fixed per-head K delays `{0,0,0,0}`, `{1,1,1,1}`, `{1,1,2,4}` before any cumulative dyadic decay / CPU-decode investment.
- **L2 KILL:** Retire hard Top-8 sole-address sparse keys and the **Track 2 `PK-DN` mega-state LM campaign** (Priorities 3–5: mega-state sweep, sparse hybrid/retrofit, sparse LM kernel) under the pre-registered rule. `O(K)` sparse addressing remains a Track 1 (ASIC state-traffic) result.

## Reproduce (fresh run on a boat VM, never locally)

```bash
# Pass T0=<vm-creation-epoch> to match the original Wave-5 clock (which began at VM creation, ~8 min before driver start).
# Driver performs --prep internally, refuses to reuse a non-empty output dir unless RESUME=1, propagates every lane and
# wave-5 failure, and freezes manifest strictly after --report succeeds. (Note: the hardened driver writes logs/wave5.out,
# yielding 94 manifest files on a fresh rerun vs 93 in the frozen original package.)
T0=<vm-creation-epoch> M11B_OUT=results/m11b_a1_sparse_lm_repro bash results/m11b_a1_sparse_lm/logs/m11b_main.sh

# Local artifact verification only (zero training / zero VM):
python3 tools/bench_m11b_a1_sparse_lm.py --report
python3 tools/bench_m11b_a1_sparse_lm.py --verify-manifest
python3 tools/bench_m11b_a1_sparse_lm.py --self-test-report
```
