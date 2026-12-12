# T1-A Forensic Audit (read-only)

## 1. Verdict

**CONDITIONAL ACCEPT KILL (local fixes only)** — **Track 1 score: 8.0 / 10** (unchanged from M10b-route-v2).

No P0. Kill of "DN4 + idle skip wins J/correct on MIT-BIH" is sound and survives every repricing I tried. Fixes are wording, gate labels, and one extra sensitivity row.

## 2. Executive Summary

- **Kill is robust.** DN4 retention + decision reads alone (0.217 + 0.146 = 0.363 J) are 4× the whole GRU-ED32 budget (0.091 J). Passing the ≥2.0× gate would need GRU-ED32 underpriced ~20×; my worst case is ~4×.
- **GRU pricing is optimistic, not apples-to-apples.** Placed (not routed) MAC anchor and zero MAC-tile leakage. Corrected range is 0.10× → ~0.42×: still FAIL. The ED128 "equal energy" and ED64 0.284× rows are not robust.
- **19.1× skip-on/off is overstated as a headline.** Skip-off charges a full 1,188 nJ head-step for a tick whose only semantics is `λ −= 128`, and it holds only at the grid-max δ = 64. At δ = 5 the ceiling is 3.09×.
- **Oracle is real but software-only.** Zero mismatches are genuine and not circular. But routed RTL returns 0 for `di = 17`, so the idle entry does not exist in the routed tile.
- **All pricing constants match M10b-route-v2 sources exactly.** Report numbers match the JSONs, bar three doc errors.

`★ Insight ─────────────────────────────────────`
- J/correct here is nearly accuracy-independent: correct beats differ ≤7% across DN4 and GRU-ED. So the kill rests on per-wake cost and retention, not on the weak DN4 training recipe.
- A closed-form idle skip only saves what the dense baseline would spend. If a dense silent tick is one λ decrement, the honest claim is "enables root clock gating", not "19×".
`─────────────────────────────────────────────────`

## 3. Ranked Findings

**P0:** none.

**P1**

1. **GRU energy misses tile leakage and uses a pre-route anchor.** [tools/bench_t1a_continuous_idle_skip.py:1347-1352](tools/bench_t1a_continuous_idle_skip.py#L1347): `p_ret = h × RET_W_PER_BYTE` only (4.9 nW for h=32). The source tile for the 30.68 pJ MAC has `P_leak_W` 1.294 µW at 16 lanes ([rtl_xrac/rpt_i8/system_i8.json:90](rtl_xrac/rpt_i8/system_i8.json#L90)); step time assumes 64 lanes. DN4 is charged 0.417 µW tile leak plus a routed clock tree (42% of DN power). Fix: add a sensitivity row to the ledger and report (L16 leak → 0.155×; 2× dynamic → ~0.20×; both at 64 lanes → ~0.42×). Verdict unchanged; drop the "equal energy" wording for ED128.
2. **Skip-off baseline is a full head-step per silent tick.** [tools/bench_t1a_continuous_idle_skip.py:1341](tools/bench_t1a_continuous_idle_skip.py#L1341) sets `e_tick_silent = DN_STEP_J`; a no-write `bj=5` step was never characterized. Fix: relabel as "vs naive full-step re-execution" and add a row with the silent tick priced at wake cost (ratio ≈ 1×). Quote the δ range 3.1×–21×, not 19.1× alone.
3. **Idle entry absent from routed RTL.** The tool appends `LOG2A[17] = −128` in memory ([L979-981](tools/bench_t1a_continuous_idle_skip.py#L979)). RTL `log2a()` defines 0–16 and `default: return 0` ([rtl_xrac/dn_v2/dn_v2_consts.svh:196-216](rtl_xrac/dn_v2/dn_v2_consts.svh#L196)). `di` is 5-bit and `bj=5` is native (`act = bj < 5`), so the encoding fits, but it needs one ROM entry and a re-synth. Report §3's "same golden model the M10b RTL replays use" should say "patched copy; no RTL replay of the idle entry".
4. **Step 1 "PASS" is narrower than Astra's spec.** [docs/plans/astra-road-to-10-2026-12-05.md:24](docs/plans/astra-road-to-10-2026-12-05.md#L24) requires a synthesized-path audit, sampled RTL traces and timer wrap. None were done (disclosed in §3 and §6, but the gate table says plain PASS). Fix: label "PASS (software oracle only)".
5. **Executed protocol deviates from Astra's T1-A.** That plan froze CASAS Aruba as primary, with diagonal-SSM and last-event classifier controls ([L19-26](docs/plans/astra-road-to-10-2026-12-05.md#L19)). The run used MIT-BIH as primary and omitted both controls. Omitted controls can only strengthen the kill. Fix: state the deviation in report §1. I did not find a separate MIT-BIH pre-registration document.

**P2**

6. **DS1-val list is wrong in docs.** `DS1[1::4]` is 106, 114, 119, 203, 209, 230 (confirmed in `stage0_pregate.json`). The tool docstring ([L10](tools/bench_t1a_continuous_idle_skip.py#L10)) and report §1 say 106, 115, 119, 205, 215, 230. No leakage: all are DS1.
7. **Report says "30 runs" of training; there are 24** (6 families × 4). The 54-file total is correct.
8. **CASAS machine verdict is `PASS` with the raw cross-check `unverified`.** `rawchk` never enters `reasons` ([L476-487](tools/bench_t1a_continuous_idle_skip.py#L476)), and the tool has no CASAS training path at all. Stopping is honest and matches Astra's rule, but it rests on one HTTP 500 attempt at 13:09 UTC with no retry logged. Fix: emit `PASS_INTERNAL_UNVERIFIED`.
9. **`--verify-manifest` loopholes** ([L1648-1691](tools/bench_t1a_continuous_idle_skip.py#L1648)):
   - The glob skips dotfiles, so AppleDouble files and `.DS_Store` are invisible to it.
   - The `tool_sha256` stamp is checked for presence, not equality with the manifest hash.
   - `.pkl` is forbidden only in `--self-test-report`.
   - `.py` provenance copies are not leak-scanned.
10. **`--self-test-report` has a tautological negative test.** `ecg_low_silence_kills` evaluates `0.5 < 0.65` ([L1551](tools/bench_t1a_continuous_idle_skip.py#L1551)) and never calls gate code.
11. **"INT8 GRU" is only partly integer.** Gate pre-activations, biases and sigmoid/tanh are float ([L1276-1284](tools/bench_t1a_continuous_idle_skip.py#L1276)), with post-training quantization and no bit-exact path. Slightly optimistic for GRU accuracy; DN4 is fully integer.
12. **GDN baseline is weak.** Best epoch is 1–2 at the chosen lr (training diverges), so "DN4 beats GDN on accuracy" carries no weight.
13. **Best comparator is picked on DS2** ([L1415](tools/bench_t1a_continuous_idle_skip.py#L1415)). Immaterial: every GRU beats DN4 by ≥7.5 pp.
14. **Bit-read tag inflated.** Report §5 calls 0.360 pJ/bit "characterized"; the source row is tagged `modeled` ([results/m10b_route_v2/report_tables.md:116](results/m10b_route_v2/report_tables.md#L116)).
15. **ALWAYS_ON double-counts tile leakage.** `p_on` is the idle-report total and `p_ret` adds the leak again. Effect ~1e-5, ignorable.
16. **Checkpoints are gone with the VM.** Oracle and evals cannot be re-run; only `lut_sha256` and `ckpt_sha256` remain.
17. **Longest gap differs:** 2,029 ticks in report §2 vs 2,020 in §3. Unexplained.

**Checks that passed**

- **Split:** de Chazal DS1/DS2 lists and AAMI map are correct; paced records excluded. DS2 is used only for Stage-0 silence and final eval. Calibration uses DS1-fit.
- **Confusion and headline numbers:** DN4 seed 0 recomputes to F1 0.3496. DS2 class totals are 44,251 / 1,837 / 3,221 / 388.
- **Float twin:** 0.350/0.349, 0.303/0.303, 0.367/0.368.
- **Ratios:** 19.12, 507.2, 19.95, 0.099, 0.284, 0.948 and 1.0025 all recompute from ledger totals.
- **Deadline:** 74.5 µs and 751 µs vs a 2,778 µs tick (analytic, trivially true).
- **Hygiene:** 0 `.pt`, 0 home-path strings, 0 AppleDouble found. All 52 JSONs carry the same tool hash.
- **Oracle independence:** control flow differs (vectorised array vs banked two-pass with valid bits). Shared primitives (`CFG.ef`, `scale`, `rsg`, `dead_rule`, `h8`) are not what the skip claim tests.
- **Oracle coverage:** real DS2 had 0 deaths and ~6.4k rescales per seed. The directed test had 3 idle deaths and 19 rescales. The saturation path is vacuous, because state dies long before `INT32_MIN`.
- **δ* = 64:** disclosure is fair and does not bias the negative. Finer δ means more events at +1,001 nJ each for DN4; coarser δ hits DN4's 0.363 J floor. No δ flips the energy result.
- **CASAS:** by my arithmetic DN4 would lose there by ≥50× (5.47 µW retention vs nW), so skipping it costs nothing.

## 4. Pricing & Methodology Cross-Check

| Item | DN4 | GDN-40 | GRU-ED32 / 64 / 128 |
|---|---|---|---|
| Per-wake energy | 1,188.1 nJ + 0.76 nJ LUT ✓ | 28,029.9 nJ ✓ | 187 / 581 / 1,986 nJ |
| Anchor | Routed SPEF+SAIF, 620.8 cyc ✓ | Routed, phase-weighted, 6,259 cyc ✓ | 30.68 pJ/MAC, placed VCD, ungated ✓ source |
| Retention | 5.049 + 0.417 = 5.465 µW ✓ | 5.049 + 0.808 µW ✓ | 4.9 / 9.9 / 19.7 nW, **no tile leak** |
| ALWAYS_ON idle | 37.07 mW ✓ | 72.68 mW ✓ | not modeled |
| Decision cost | 2 × 1,188 + 558 nJ readout | 2 × 28,030 + 558 nJ | 94 / 163 / 301 nJ readout only |
| Weight/LUT storage leak | not charged (66 KiB LUT) | not charged | not charged (~10 KiB), symmetric |
| ICG, timer, wake, encoder | 52.8 fJ ✓; 100/400/400 cells × 14.91 fJ, modeled | same | same |
| Accuracy path | bit-exact integer | FP32 | fake-quant, float gates |
| DS2 VEB F1 | 0.340 | 0.276 | 0.415 / 0.483 / 0.464 |
| J/h (CG_RET) | 0.0823 | 36.6 always / 1.44 event | 0.00823 / 0.0249 / 0.0839 |
| µJ/correct | 22.8 | 11,540 / 454 | 2.25 / 6.46 / 21.6 |
| Bias direction | conservative (reads at full step) | favoured on accuracy, weak training | **optimistic 1.5–4×**; verdict holds for ED32 only |

✓ = matches [results/m10b_route_v2/report_tables.md](results/m10b_route_v2/report_tables.md), [results/m10b_route_v2/summary.json](results/m10b_route_v2/summary.json), or `results/m10b_route_v2/power/{dn,gdn40}_idle.rpt` to the printed digits.

Sanity on the MAC anchor: GDN-40 routed works out to ~600–850 pJ per 40-bit MAC-equivalent, and 30.68 pJ × (40/8)² ≈ 767 pJ. So the INT8 figure is plausible, not a 10× error (my estimate).

## 5. Strategic Implication for Track 1 Paper

- **Drop the real-stream application claim.** Do not reframe it around ECG or CASAS. Fable gap #4 stays open.
- **Keep `n·Δλ` as a scheduler property.** Suggested wording: "idle time is applied in closed form (shift, subtract, compare), bit-exact against the tick-by-tick software model on 42.9M ticks; this permits root clock gating between events. Without gating the saving is 1.0025×." No "19×" in abstract or intro.
- **Placement.** Give MIT-BIH one honest-limit box in the main text: a 32 KiB associative state is the wrong tool for sparse beat classification, and an h=32 event GRU is ≥2.4× cheaper under worst-case repricing and more accurate. Tables go to the appendix. CASAS is an appendix footnote (Stage-0 only, untrained).
- **Center the paper on associative memory (MQAR).** That is where the 23.6× head-step and ≥4.1× whole-model results live.
- **Needed from T1-B:**
  - Routed body, control and clock energy on MQAR.
  - A routed small INT8 recurrent tile, so GRU-class baselines stop being modeled.
  - A wake controller with the idle ROM entry and a gate-level replay including the longest gap. This converts finding 3 into an implemented result.
- **Needed from T1-C:** as planned (banked memory, implemented gating, independent replication). Add one task where a small GRU provably fails on memory capacity and DN4 wins J/correct. Without it the ceiling is ~9.0.

**Not checked:** I had no shell, so SHA-256 hashes were not recomputed (in-file consistency only), and git status of `results/m10b_route_v2/`, `results/m12_branch_a/`, `results/t2a_pretrained_screen/` and `rtl_xrac/dn_v2/` was not run. By code inspection the tool writes only under its own results directory and VM-local paths. `whole_model_mqar_ledger.json` does not exist in `results/m10b_route_v2/` (only [rtl_xrac/dn_v2/whole_model_mqar_ledger.py](rtl_xrac/dn_v2/whole_model_mqar_ledger.py)), and the sky130 report lives at [docs/plans/m10b-route-v2-sky130-report.md](docs/plans/m10b-route-v2-sky130-report.md); I did not read it in full.
