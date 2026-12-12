# T1-B Forensic Audit (read-only)

## 1. Verdict

**CONDITIONAL GO (local fixes only)** for T1-B as evidence. **Track 1 Paper Readiness: 8.3 / 10** (was 8.0 after M10b-route-v2).

Evidence is clean and every headline number reproduces. The headline is confounded by unequal gating effort, heads verification is incomplete, and the T1-C plan gates are stale against T1-B results. Not launch T1-C VM until P0 items fixed.

## 2. Executive Summary

- **Numbers reproduce.** I hand-recomputed B2, B2-matched, B3, ALWAYS_ON and ideal-gating sensitivity from `measured_t1b.json`, `anchors_phase_power.json` and v2 inputs. All match report and `summary.json` to 4+ digits.
- **Hygiene clean.** Manifest lists 287 files, 172 excluded intermediates. No home paths, no `.pt`, `.spef`, `.def`, `.saif`, AppleDouble locally. v2 manifest still lists 274.
- **B2 3.54× compares blocks gated to different degrees.** dn_cg realizes 58 % of ideal saving, gdn40_cg 29 %, bodies 0 %. The report's "bracket" (2.64–2.70×) idealizes heads only, so it is one-sided.
- **B3 29× is safe.** It is driven by 10.1× cycles per head-step times 3.3× power. It passes ≥ 5× under every gating assumption.
- **B1-heads is physical PASS, verification incomplete.** No 4-state X-prop on either gated head. gdn40_cg has one partial anchor per archive and no SAIF-vs-VCD.

`★ Insight ─────────────────────────────────────`
- Body "doubling" vs M5A is the real clock tree. xrac: M5A ≈ 271 pJ/cycle with ideal clock; T1-B 576 pJ/cycle, of which routed clock network is 286 pJ/cycle. Energy is 94 % clock plus flop-internal, 6 % datapath.
- So the 4-token window barely matters: active minus idle is 6.5 % (xrac) and 13.6 % (int8) of power. P64 vs P128 windows differ 0.02 %.
- ICG cloning likely eats most of the gating win. Using v2's own 52.8 fJ/cycle per ICG: 23,733 copies ≈ 31 mW of gdn40_cg's 47.9 mW clock; 10,358 copies ≈ 14 mW of dn_cg's 19.6 mW. This is my estimate, not extracted.
`─────────────────────────────────────────────────`

## 3. Ranked Findings

### P0

**P0-1. T1-C gate C3 already contradicted by T1-B.**
- [t1c plan:87](docs/plans/t1c-associative-memory-accelerator-plan.md#L87) demands ≥ 2.5× whole-model win "both native and common-body".
- T1-B measured common-body: 2.06× (int8 body), 2.82× (xrac body); 1.53× / 1.92× with gdn40 ideally gated.
- [t1c plan:5](docs/plans/t1c-associative-memory-accelerator-plan.md#L5) assumes "~8.8–9.0 post-T1-B". Stale.
- Fix: rewrite C3 thresholds and baseline before launch. State which body and which gating policy the common-body gate uses.

**P0-2. Headline gating policy inconsistent; sensitivity one-sided.**
- [report:18-26](docs/plans/t1b-body-closure-and-head-icg-report.md#L18) and [make_summary.py:23-35](rtl_xrac/t1b_body_icg/make_summary.py#L23) scale only `state_engine_dynamic`. Bodies stay ungated (90 % of C128 energy).
- Trend from heads alone: better gating lowers B2 (ungated heads 3.79× → measured 3.54× → ideal 2.70×).
- Body gating goes the other way. Crude estimate using M5A `E_logic_cg_pJ_per_MAC_slot` (5.18 xrac / 13.13 int8): native ≈ 7.0× with heads as measured, ≈ 5.0× with heads ideal. Modeled, not evidence.
- Fix: paper reports three labelled rows:
  1. As measured: 3.54× (state gating share per block).
  2. Heads ideal, bodies as measured: 2.64–2.70×, labelled estimate.
  3. All blocks ideal: labelled modeled.
- Never quote 3.54× alone. Add row 3 to `make_summary.py`.

### P1

**P1-1. No 4-state X-prop on either gated head.**
- [report:71](docs/plans/t1b-body-closure-and-head-icg-report.md#L71): dn_cg no result, gdn40_cg not run. `xprop/dn_cg_vvp.log` holds only two `$readmemh` warnings; `xprop/gdn40_cg_iverilog.log` is empty.
- ICG enable latches are exactly what T1-B added. 2-state Verilator replays cannot see X.
- Fix: run X-prop on the pre-CTS synthesized netlists (70 / 140 ICGs, tractable in iverilog) with a true latch model.

**P1-2. Negedge ICG model is sound for function, blind elsewhere.**
- [sky130_icg_models.v:12-17](rtl_xrac/t1b_body_icg/sky130_icg_models.v#L12) is equivalent to the latch in zero-delay sim when GATE comes from posedge logic. Validated on dn_cg directed only.
- Latch-model run is not equal coverage: 12,812 unannotated pins vs 959 ([dn_cg_directed_latchmodel.rpt:11](results/t1b_body_and_icg/power/dn_cg_directed_latchmodel.rpt#L11)).
- Totals 27.62014 vs 27.62029 mW give 0.00055 %, not the 0.0004 % in [report:136](docs/plans/t1b-body-closure-and-head-icg-report.md#L136).
- Never validated on gdn40_cg. Glitch and timing safety rest on STA gating checks only (both MET).

**P1-3. gdn40_cg power basis is thin.**
- One partial anchor per archive (clear + t0 + s1); v2 had two full ones.
- v2 data shows s1 is the highest steady third (106.85 / 106.77 / 106.63 mW) and drain is lower. Bias is ≤ ~0.2 %, in the direction that raises H128.
- No SAIF-vs-VCD, no bit-exact record on anchors.
- [report:160](docs/plans/t1b-body-closure-and-head-icg-report.md#L160) row "phase-weighted 88.34 mW" lacks the "partial" label. Add it wherever 88.34 mW or 23,414 nJ appears.

**P1-4. Time-critical: gdn40_cg routed netlist and SPEF exist only on the VM.**
- [excluded_intermediates.json:510-517](results/t1b_body_and_icg/excluded_intermediates.json#L510) hashes them; they are not local.
- T1-C prerequisite ([t1c plan:95](docs/plans/t1c-associative-memory-accelerator-plan.md#L95)) is that VM gone.
- gdn40_cg SAIF-vs-VCD on a 1,000-cycle window is about 30 s of sim at 32 cycles/s plus two power runs.
- Fix: run it or archive `gdn40_cg.routed.v` + `.spef` before the VM is deleted. If already deleted, the item can only close on a new route.

**P1-5. ICG cloning is the root cause of the asymmetry.**
- [route_sky130.tcl:35](rtl_xrac/t1b_body_icg/route_sky130.tcl#L35) runs CTS with `-sink_clustering_enable`; the log shows `CTS-0233 Split 140 clock gates into 23733 copies`.
- `POST_CTS_REPAIR=1` only on gdn40_cg is a second flow asymmetry (disclosed).
- Fix belongs in T1-C (section 5).

### P2

- **Extracted fraction slightly overstated.** [whole_model_t1b_ledger.py:217](rtl_xrac/t1b_body_icg/whole_model_t1b_ledger.py#L217) tags `active_window_leakage` "extracted+characterized" and [line 316](rtl_xrac/t1b_body_icg/whole_model_t1b_ledger.py#L316) sums it as extracted. About 99 % of it is SRAM and weight-store leakage (modeled bit count). True extracted: 95.7 % C128, 93.8 % H128 (claimed 95.9 / 94.2).
- **"25.17 → 24.50 mW" unevidenced.** No file under `results/t1b_body_and_icg/` contains the pre-fix value. The xchk rows show unrescoped (24 % coverage) 24.453 mW vs pinscoped 24.525 mW: opposite sign, ten times smaller. Keep the pre-fix report or drop the number from [report:137](docs/plans/t1b-body-closure-and-head-icg-report.md#L137).
- **Provenance mismatch.** [tool_provenance.json:111-116](results/t1b_body_and_icg/tool_provenance.json#L111) says 6 threads for all; captured env shows 4 for gdn40_cg and int8.
- **Name collisions.** `power/int8_xchk_flat_saif.rpt` is 2,198 B locally and 7.6 MB in the excluded list under the same relative name. Same for `logs/glbuild_*.log` (185 kB vs 581 kB). Rename local ones `.trim.*` or add a `trimmed_of` field.
- **`make_manifest.py --verify` loopholes** ([make_manifest.py:22-24](rtl_xrac/t1b_body_icg/make_manifest.py#L22), [:63-73](rtl_xrac/t1b_body_icg/make_manifest.py#L63)):
  - `GIANT` has no `.pt`, `.npz`, `.bin`; no generic size cap.
  - `HOME_PAT` misses `/root/`.
  - The embedded excluded list is never compared with `excluded_intermediates.json`; `manifest.json` itself is unhashed.
  - No report-vs-summary number check.
  - Excluded hashes are unverifiable once the VM is gone.
- **Frozen top-level RTL not in any manifest.** `rtl_xrac/xrac_tile_i8.sv` and `rtl_xrac/int8_tile.sv` are hashed only as T1-B copies. I read both pairs: identical text. Add them to a manifest.
- **Body X-prop wording.** "0 X/Z over 3,008 cycles" covers one shard, 11 outputs, about 2 % of one token. `y0` is X for 259 cycles before the first write, masked by `y_valid` ([xrac_xprop.json:9](results/t1b_body_and_icg/xprop/xrac_xprop.json#L9)). Say "0 X/Z on valid outputs".
- **SAIF-vs-VCD windows are short.** 1,000 cycles (dn_cg) and 2,000 (bodies). Fine as a tool check; say so.
- **PIN_MIN_DIST 1.2 / 2.0 µm.** Disclosed, 0 DRC, env captured. Acceptable.

## 4. Independent Re-Verification Table

Method: hand arithmetic from raw JSON and reports. No scripts run (no shell in this session).

| Item | Claimed | Re-derived | Status |
|---|---|---|---|
| Manifest count | 287 files, 172 excluded | 287 path keys; 459 sha entries − 172 | ✓ count only; SHA not recomputed |
| v2 manifest | 274 | 274 path keys | ✓ count only |
| Home-path / giant leaks | none | 0 grep hits; 0 giant or AppleDouble files | ✓ |
| B1-body DRC | 0 / 0 | `pnr_summary.json` 0; 0 "violation" lines in `.drc.rpt` | ✓ |
| B1-body timing, f_max | +21.661/+0.100, 62.12; +1.107/+0.044, 25.71 | `sta_summary.json` same | ✓ |
| `$mul`, non-sky130 cells | 0 vs 101; 0 | `synth_summary.json`, `pnr_summary.json` | ✓ |
| Body replay | 4 × 537, 0 mismatch (RTL + GL) | both summaries | ✓ |
| Body power, pJ/MAC | 14.399 mW, 36.61; 24.498 mW, 62.29 | E_total / useful_macs | ✓ |
| Coverage, SAIF-vs-VCD | 99.80 / 99.87 %; +0.065 / +0.127 % | xchk summary | ✓ |
| B1-heads DRC, timing, ICG checks | 0; +2.289/+0.108; +0.891/+0.073; gating +24.044/+0.703 | STA summary plus gating-check paths in `gdn40_cg_timing.rpt` | ✓ |
| ICG cloning | 70 → 10,358; 140 → 23,733 | synth, pnr, STA counts; CTS-0233 log line | ✓ |
| Latch vs negedge power | 0.0004 % | 0.00055 %, unequal coverage | ≈ (P1-2) |
| gdn40_cg P_unbiased P64 | 88.34 mW | 88.336 mW from phase cycles × phase W | ✓ |
| B3 head-step | 786 nJ, 23,414 nJ; 29.78× / 29.08× | 786.26, 23,413.9; 29.78 / 29.08 | ✓ |
| B2 native, 10 ms CG_RET | 3.54× | C 99.725 µJ, H 352.85 µJ → 3.538 | ✓ |
| B2 macro worst | 3.29× | taken from table; not recomputed | not re-derived |
| B2-matched | 2.06× / 2.82× | ≈ 2.057 / ≈ 2.817 | ✓ |
| ALWAYS_ON 10 ms | 1.94× vs 1.83× | idle 640.5 / 1082.1 µJ → 1.938; ungated not recomputed | ✓ gated only |
| Ideal sensitivity | shares 58 % / 29 %; 2.64 / 2.70; 1.53 / 1.55; 1.92 / 1.96 | 0.5788 / 0.2915; 2.638 / 2.701; matched_int8 1.534 | ✓ (matched_xrac not redone) |
| Extracted fraction | 95.9 % / 94.2 % | 95.7 % / 93.8 % with leakage retagged | ≈ (P2) |
| Frozen RTL untouched | yes | two top files identical by reading; dirs by count only | partial |

## 5. T1-C Scope Check

**Fold in before VM launch (plan edits, local):**
1. Rewrite C3 and the readiness baseline (P0-1).
2. Add an explicit ICG-cloning work item in a new directory, since `rtl_xrac/t1b_body_icg/` is frozen. T1-C routes dn_cg plus banks on Sky130 and paired heads on ASAP7; both inherit the cloning. Add an equal-effort acceptance metric: share of ideal saving reported for both heads, within a stated gap.
3. Define a feasible X-prop method up front. C1 demands "0 X/Z cycles" ([t1c plan:85](docs/plans/t1c-associative-memory-accelerator-plan.md#L85)), and T1-B proved post-route iverilog is intractable on cloned-ICG heads. Use pre-CTS netlist X-prop with the latch model.
4. gdn40_cg SAIF-vs-VCD as a first-hour task on whichever gdn40 route T1-C produces (or now, per P1-4).
5. Add all-blocks gating row to the systems figure spec. ALWAYS_ON idle is 640 µJ vs 98 µJ active on C128, so body idle dominates the low-arrival-rate end.

**Recommended in, bounded:** gated body tiles as new `*_cg` RTL. It is the largest lever on C128 absolute energy and on every matched ratio. If budget is tight, ship as-measured with the three-row table.

**Keep out:**
- gdn40_cg full-trace anchors (14–21 h sim, bias ≤ ~0.2 %). Revisit only if the ICG fix speeds the gate-level model.
- Post-route iverilog X-prop on dn_cg.
- Any edit to frozen T1-B directories.

---

Skipped: SHA-256 recompute and `make_manifest.py --verify` (no shell), macro and ungated-variant ratios, lane sub-modules (`tern_lane_i8.sv`, `int8_lane.sv`, `m1_post.sv`) vs originals, full `phase.log` read.
Risk: ICG-overhead (31 / 14 mW) and all-ideal (5–7×) figures are my estimates from v2 and M5A constants, not extracted. Check P1-4 before the T1-B VM is deleted.
