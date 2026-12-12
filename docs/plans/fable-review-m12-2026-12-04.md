# M12 forensic audit — Track 2 Branch A + CPU microbench

**Verdict: `CONDITIONAL GO (local fixes only)`.** Evidence sound, numbers reproduce from raw JSONs, no leakage found. Fixes = one stray file + report wording. No rerun needed.

**Track 2 score: 6 / 10** (M11b 5–6). Causal story cleaner; scale, seeds, CPU claim still thin.

## 1. Manifest / hygiene / repro

| Check | Result | Evidence |
|---|---|---|
| 57 files listed | ✅ | `results/m12_branch_a/manifest.json`; disk has 58 = 57 + manifest |
| Tool digest == provenance copy == every run stamp | ✅ | `9b2ddbef…ec55e` in manifest, `runs/A1_anchor_s0.json`, `cpu_microbench.json` |
| Corpus SHA prefixes | ✅ | run JSON `corpus_sha256_prefix`; `_check_run` asserts == `M9_SHA` |
| `evidence_valid = true` | ✅ | `results/m12_branch_a/summary.json` line 4241 (not in manifest itself) |
| Zero `.pt`, 20 ckpt digests | ✅ | glob + `checkpoints_not_committed` |
| Home-path leaks | ✅ none | grep over results tree |
| Anchor 40.983, max \|ΔNLL\| 0.0 | ✅ | `runs/A1_anchor_s0.json` vs `results/m11b_a1_sparse_lm/runs/A1_s0.json`: PPL, BPB, val, per-window NLL identical on all rows read |
| Per-seed PPL / suffix vs summary vs report | ✅ | `summary.json` `runs` block == `report_tables.md` == report |

- **AppleDouble `logs/._m12_main.sh`**: listed in manifest, so delete ⇒ `--verify-manifest` fails (`FILE SET MISMATCH`). Delete, then rerun `--manifest --verify-manifest`. `manifest()` needs no checkpoints (reads digests from run JSONs), so local regen works if local tool bytes still hash to `9b2ddbef…`.
- **Path note**: M11b dir is `results/m11b_a1_sparse_lm/`, not `m11b_a1_deconfound/`.
- **Tool audit** (`tools/bench_m12_branch_a.py`): gates decide on unrounded values; scalar-vs-vector recompute; suffix CI recompute; 28 negative regressions. No gate/parser bug found.
- **Weak spots**:
  - Anchor gate enforces 3-decimal PPL only; window diff is diagnostic, not gated. Drift under ~1e-5 nats passes.
  - Pooled CIs average windows over seeds, then resample windows. Seed variance invisible.
  - 195 test windows contiguous ⇒ bootstrap iid assumption optimistic.

## 2. Architecture / causal wiring

- **L0/L1/LM**: `lag_delay` left-zero-pads time, reads `k[t−l]` per head. Six projections all get unshifted `xn`. 4,204,832 params each, same seed ⇒ same init + same window stream (`m8a.window_order`, 128k non-overlapping windows). Differ only in K delay. ✅
- **Causality**: init + trained, all 20 runs `max_abs_pre41_logit_diff = 0.0`. Coverage thin: T=64, one perturb point, lag ≤4. Adequate for this wiring.
- **Gate rules**: G1 lost 0.977 ✅; G2 rolling −0.02179, reset −0.00679, all seeds negative ✅; G3 FAIL correct (LM +7.84% vs L1, suffix CI crosses 0); G5 split correct (−1.70% paired, −2.50% scalar).
- **G4 `LAG1_INIT_MATTERS` overstated.** C0 per seed +13.0 / +5.7 / **+1.9%**. Seed 2 under the +2% line and beats L1 s2 by −2.7% with suffix −0.0169. Pooled CI [+5.8, +7.8] hides sd 2.13 PPL. Honest reading: lag-0 init makes finding the lag unreliable at 8k steps, not impossible.
- **G5 under-identified.** FPGDN already has input `tshift` + its own conv + head norm; port only moves K init tap. Reference tuned at 6e-3, arm at 4e-3, one seed. PARTIAL fair; says little. (`m4.FPGDN` internals not read.)
- **Single-seed Wave 4/5**: headnorm +15.3%, SiLU +2.7%, shift arms: all n=1, LR untuned. Directional only.

`★ Insight ─────────────────────────────────────`
- L1 writes `v_t` under key `k_{t−1}`. Query `q_t` then retrieves "what followed a token like me" = induction / successor binding. L0 writes `v_t` under `k_t`: retrieval returns the token itself, useless for next-token prediction.
- `A1_shift` delays Q, K, V inputs together ⇒ no relative K–V offset ⇒ gain gone (45.07 ≈ FPGDN 45.88). Operative variable = relative K-vs-V lag, not "a shift somewhere".
- Size check: L1−L0 = ln(42.964/47.228) = −0.095 nats/tok; long-suffix part only −0.022. "All suffix benefit" true, but ~3/4 of gain is short-range, inside T=256.
`─────────────────────────────────────────────────`

- **Headnorm**: 47.263 ≈ L0 47.228, yet keeps ~half the suffix gain (−0.0132). Plausible: per-head RMS kills readout magnitude = retrieval confidence. Unproven at n=1.
- **Novelty**: modest. Short-conv necessity known (DeltaNet / Gated DeltaNet / Mamba ablations), RWKV token-shift, induction heads. Real contribution = zero-param K-only lag recovers most of conv gain (L1 +4.4% vs A1, suffix parity +0.0029, CI spans 0). Good for hardware: one delay register replaces 12k conv params.

## 3. CPU microbench

- **Kernels** (`tools/bench_m12_cpu_microbench.c`): correct. Bit checks valid (heads independent, 4T == 1T == scalar).
- **`-ffp-contract=off` not "equal"**: FP32 has 3 contractible sites, INT16 2. Penalty lands slightly more on FP32. Report wording wrong; effect small at 4T, matters at 1T.
- **Apportioning 1.89× (4T)**:
  - FP32 scales 1T→4T only 2.16× (0.872→0.403 ms); INT16 3.51× (0.765→0.218). FP32 hits a memory wall; INT16 does not.
  - Genuine compute edge ≈ 1T figure **1.135×**, and that is noisy: per-round ratios 1.0005–1.317, FP32 1T spread 0.774–1.010 ms.
  - Remainder (~1.6×) = footprint halving at one size (31.5 MB vs 15.7 MB). Real property of INT16, but size-specific: smaller model ⇒ ~1.1×; much larger ⇒ both miss cache.
  - FMA share: unmeasured. No FMA-on build exists.
- **Accuracy**: rel-RMS 1.3% / 16.7% after 24 steps, last step's outputs only. `(r*aq)>>15` floors ⇒ negative bias; long-horizon drift and saturation during timing unmeasured. Dyadic 16.7% not quality-matched: its 2.06× is not a usable number.
- **`G_CPU PASS`**: mechanically correct, substantively fragile. 1T (1.135×) fails the 1.15 threshold. One size, one VM, 8 rounds.

## Ranked findings

**P0**: none.

**P1** (fix before commit, local):
1. Delete `logs/._m12_main.sh`, regen + verify manifest.
2. Report §6: replace "equally" FMA claim; state G_CPU is 4T-only, single-size, cache-regime result; 1T = 1.135×.
3. G4: add per-seed spread, soften to "init-sensitive at 8k steps".
4. State pooled CIs exclude seed variance.

**P2**:
1. Quantify "all suffix benefit" (0.022 of 0.095 nats).
2. Flag G5 as init-only port on a model that already has conv + shift.
3. Mark dyadic speedup as not quality-matched.
4. Gate anchor on window diff, not 3-decimal PPL (next milestone).

## Strategic recommendation

Track 2 near diminishing returns at 4.2M params / 32M tokens. One cheap closing experiment, then stop:

- **Do**: L1 vs A1 vs FPGDN-minus-headnorm, 3 seeds, at ≥4× scale. Answers "does a free delay register replace the conv, and is headnorm the FPGDN handicap". Both feed the ASIC directly.
- **Skip unless Track 1 needs it**: INT16 CPU line. Needs quality-matched state quantization inside a trained LM plus FMA-on/off × 3 sizes. Until then the 1.89× is a cache anecdote.
- **Then**: effort to Track 1 (Sky130HD flagship + idle-skipping). L1 result already hands it the useful thing: K-lag as wiring.

Not checked: `m4.FPGDN` / `m8b.Conv4` / `conv_init` internals, per-doc suffix arrays beyond anchor, M11b A1 s0 rows outside the window list, binary content of the AppleDouble; nothing executed (no `--verify-manifest`, no recompute). Risk: FMA and cache apportioning are reasoned from timings, not measured.
