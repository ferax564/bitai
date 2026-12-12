# Fable 5.2 Review — Milestone 5A (`xrac_tile_i8` & `bitnet.cpp`)

Review from numbers in message only; plan doc not opened.

## 1. `xrac_tile_i8`

**Result solid, headline ratios not.** Bit-exactness (`0 / 29.2M`, gate-level `0 / 6,336`, `0 $mul`) is clean. Ratios have four holes:

- **1.3× gate not passed on matched basis.** `1.44× / 1.40×` compares int8-input tile against int32-input `m1_tile`. Matched arithmetic gives `1.36× / 1.24×`: measured passes, gated fails.
- **`1.36× / 1.24×` is upper bound.** It assumes M1 logic stays `32.18 µJ` with int8 inputs. Narrower multiplier operands cut M1 logic too, so true ratio is lower. Unbuilt = unclaimable.
- **i8 gain over M2 is memory model, not logic.** Of `4.00 µJ` saved, `2.80` is `E_act+state`; logic saved only `1.20` (`22.04 → 20.84`, about 5%).
- **INT8 ratio is mostly weight bytes.** `35.5` of `74.82 µJ` is weight-memory term. Logic-only ratio is `1.81× / 2.54×`, not `2.35× / 3.06×`.

**Baselines may miss timing.** `m1_tile` at 33 MHz and `int8_tile` at 31.9 MHz are below 50 MHz if the 20 ns constraint applied to them. Then timing repair inflated their area and power, so `3.66×` area and `2.11×` `f_max` are versus unpipelined, timing-failing designs. Reviewers hit this first.

**How to report:**
- Primary row: matched-activation M1, labeled "computed, upper bound" until `m1_tile_i8` built.
- Split energy into three columns: logic (measured), act+state (model), weights (model). Give logic-only ratios beside system ratios.
- State gate verdict as: "passes unmatched; matched measured `1.36×` pass, gated `1.24×` fail."
- Keep falsified `2×` area / `80–100 MHz` prediction as a finding: fix units dominate the lane, not the adder.

**22–24-bit datapath: defer.**
- Gain small: my estimate is ~20–25% logic energy, so system `31.86 → ~27 µJ` (about −15%). Weights (`8.89`) and clock dominate, untouched.
- Certificate is empirical: one seed, 49,920 tokens, `1.22M` vs `2²¹` is 0.78 bit headroom. 22-bit needs saturation logic or analytic bound; 24-bit is safe but gains less.
- One paragraph of future work with the certificate is enough.

## 2. `bitnet.cpp` and sparse `ffn_down`

**Retire unstructured CPU column-skipping. Yes.**
- 66% zero codes should give ~3× ideal; got `1.30×` at 1T and `0.93–0.97×` at 4T. End-to-end `+2.8%` best, negative at 4T.
- Keep the sparsity measurement (`65–67%` zero `I8_S` codes, bit-exact kernel) as a negative result. It may matter for hardware without prefetcher dependence; unproven.

**Retire `roof512` tok/s as headline too.**
- Per byte we lose: `46` vs `67 GB/s` at 4T, `18.8` vs `24.9` at 1T.
- Random-weight 1.5B vs trained 2B is not a comparison.
- Honest line: "at bitnet.cpp kernel efficiency, 0.42 GB/token would give ~160 tok/s at 4T; ours gets 111."

## 3. Top adjustments

1. **Single best next step: fair multiply control.** Build pipelined/Booth `m1_tile_i8` and `int8_tile`, timing-met at same clock, post-route, int8 activations. Every hardware ratio is attackable until this exists, including M6 `dn_head_tile` vs `gdn_head_tile`.
2. **Gate hardware claims on M5B quality.** If `XRAC-I8R2` loses BPB to `BitNet-b1.58` at iso-params, report energy at iso-quality, not iso-size. Add 3-seed bit-exactness and width certificate; now one seed.
3. **Drop:** 22–24-bit datapath, sparse `ffn_down`, `roof512` tok/s headline, "passes ≥1.3× gate" wording.

`★ Insight ─────────────────────────────────────`
- System ratio mixing measured silicon with modeled memory energy lets model assumptions drive the headline; split columns show which part is measured.
- Baseline that misses timing gets upsized by repair, so comparison flatters the challenger twice: area and power.
`─────────────────────────────────────────────────`

Skipped: timing-miss point is inference from `f_max` vs 20 ns, not confirmed in reports; 22–24-bit gain is my estimate, not synthesis.
