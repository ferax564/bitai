# Independent Read-Only Forensic Audit: Track 1 `T1-B` (`M10b-route-v2` → `T1-B`)

## 1. Verdict & Updated Track 1 Paper Readiness Score

- **Verdict:** **`CONDITIONAL GO (local fixes only)`** for archiving `T1-B` and freezing **`B1-body`** — **DO NOT promote `B1-heads` (`dn_cg` / `gdn40_cg`) to paper-final status until the `T1-C` head-closure items below are executed.**
  - On disk right now, `make_manifest.py --verify` **exits 1** (4 post-manifest file changes) and `make_summary.py` **crashes with `KeyError`**. Both are local P0 fixes (no EDA compute) required before any commit/push.
  - **`B1-body` (`xrac_tile_i8`, `int8_tile`) is publication-grade and closed.**
  - **`B1-heads` (`dn_cg`, `gdn40_cg`) is provisional:** `dn_cg` carries an undisclosed **`31.283 ns` slew / `3.235 pF` cap / fanout-356** electrical DRC violation (`POST_CTS_REPAIR` asymmetry), CTS shattered both heads into ~1.4–1.6 flops per ICG (`10,358` / `23,733` copies), `gdn40_cg` realized only `29.1%` of ideal gating savings vs `57.9%` on `dn_cg`, and 4 verification clauses remain open.
- **Updated Track 1 Paper Readiness Score:** **`8.4 / 10` after local P0 fixes** (**`8.1 / 10` as-is on disk** before manifest/`make_summary.py` repair), up from **`8.0 / 10`** after `M10b-route-v2` + `T1-A`/`T1-A2` — **below** the `~8.8–9.0 / 10` baseline assumed in [t1c-associative-memory-accelerator-plan.md](docs/plans/t1c-associative-memory-accelerator-plan.md#L5).
  - *Lift (`+0.4`):* `B1-body` closes `M10b-route-v2`'s biggest modeling gap (`93.8–95.7%` strictly extracted active energy; `94.2–95.9%` ledger-bucketed) and honestly surfaces the `~2×` post-route body-energy jump (`41.2 → 88.9 µJ/tok` C128; `74.5 → 151.3 µJ/tok` H128).
  - *Ceiling (`8.4`, not `8.9`):* `dn_cg` unbuffered slew violation, asymmetric CTS-0233 head gating, `B2-matched` missing target (`2.06×` measured; `1.84×` equal-`58%`; `1.53–1.55×` ideal), 4 open head verification items, plus `T1-C`'s remaining gaps (banked SRAM vs `108 mm²` latch array, ASAP7, synthesized `di=17` wake, single TT corner).

---

## 2. Executive Summary

- **Manifest broken & `make_summary.py` crashes on disk (P0 local blockers):** Four files were modified at `2026-12-07 01:40:20` after `manifest.json` (`2026-12-06 22:29:02`), breaking `make_manifest.py --verify` (`3` SHA-256 mismatches + `1` unlisted `icg_blackbox.v`). The patched [make_summary.py](rtl_xrac/t1b_body_icg/make_summary.py#L65-L92) was never run: it throws `KeyError` on non-existent `t_state_s` / `t_body_s` / `t_active_s` and `windows["idle"]` keys, leaving [summary.json](results/t1b_body_and_icg/summary.json) stale. Hygiene is otherwise clean: `0` home-path leaks, `0` AppleDouble/symlinks, `0` `.pt`/`.spef`/`.def`/`.saif`/`.vcd` pulled, and all frozen milestones are untouched (`M10b-route-v2` manifest `274/274` verified; all 9 copied body `.sv`/`.svh` files byte-identical).
- **`B1-body` is fully verified; the `~2×` jump vs M5A is physically real:** Both `xrac_tile_i8` (`62.12 MHz`, `0 $mul`) and `int8_tile` (`25.71 MHz`, `101 $mul`) close with `0` DRC, healthy slews (`1.59 / 1.71 ns`), `4 × 537` bit-exact MQAR outputs (`0` mismatches), `0` X/Z over `3,008` cycles, `99.80% / 99.87%` SAIF coverage (`100%` of active pins; only dummy `clkload*` unannotated), and `+0.065% / +0.127%` equal-coverage SAIF-vs-VCD (with fixed `saif_pinscope.py` matching hierarchical SAIF to all 11 digits). Energy/token doubled vs M5A (`88.93 vs 41.19 µJ` C128; `151.30 vs 74.53 µJ` H128) because M5A was pre-route ideal-clock (`0` CTS power), whereas post-route adds `1,533 / 2,370` `clkbuf` cells (`49.7% / 50.5%` Clock share) plus OpenRCX wire cap (`4.64 / 13.15 m`) across ungated multi-op tiles (`93.5% / 86.4%` idle-to-active power).
- **Undisclosed `31.283 ns` slew violation on `dn_cg` (P0 physical caveat):** Omitting `POST_CTS_REPAIR=1` on `dn_cg` while enabling it on `gdn40_cg` (`4,628` buffers added, `+75,365 µm²`, `+2.87 mW` comb) left a `sky130_fd_sc_hd__nand3_1` in `dn_cg` driving **`356` `dlclkp` loads (`3.235 pF`) with `31.283 ns` slew** (`~21×` above Sky130HD's `1.5 ns` `max_transition`, extrapolating Liberty setup time to `-6.572 ns`). All top-5 `dn_cg` setup paths terminate on `splitgate_icg_root_*/GATE`.
- **Whole-model ledger math is exact to machine precision (`≤ 2.2 × 10⁻¹⁹ J`), but measured `3.54×` / `29.08×` headlines are inflated by asymmetric CTS splitting:** Real RTL ICG cut flop power cleanly on *both* heads (`−91.7%` `dn_cg`, `−87.5%` `gdn40_cg`), but OpenROAD `CTS-0233` (`-sink_clustering_enable`) split `70 → 10,358` ICGs on `dn_cg` (`1.61` flops/ICG) and `140 → 23,733` on `gdn40_cg` (`1.36` flops/ICG), growing `gdn40_cg` clock power `+31.8%` (`36.33 → 47.89 mW`, `29.1%` of ideal saving vs `57.9%` on `dn_cg`). At **equal `58%` gating efficiency** (`gdn40` `70.16 / 70.47 mW`), native B2 still passes at **`3.17×`**, `matched_xrac` is **`2.45×`**, **`matched_int8` drops below the `2.0×` floor (`1.84×`)**, and B3 is **`23.99× / 23.43×`**.
- **Latch-vs-negedge ICG check and `gdn40_cg` open items limit head claims:** The `dn_cg` latch-vs-negedge power diff is **`+0.00055%`** (not `0.0004%`), measured at **unequal coverage** (`97.17%` / `12,812` unannotated pins incl. ICG `GATE`/`GCLK` vs `99.79%` / `959`), with no committed latch-model replay `.out` log. Meanwhile `gdn40_cg` lacks full-trace anchors (`s2/s3/drain` + end-of-run hash), SAIF-vs-VCD, and X-prop, `dn_cg` X-prop yielded no result after 5 h, and `gdn40_cg` gate-level shards log `+1` spurious startup `R_beat` per shard during reset.

---

## 3. Ranked Findings

### `P0` — Blockers (Must Fix Before Commit / Before Quoting Head Numbers)

1. **`P0-1` — Manifest verification fails (`exit 1`) from un-stamped post-manifest edits**
   - *Evidence:* Running `python3 rtl_xrac/t1b_body_icg/make_manifest.py --verify` fails against [manifest.json](results/t1b_body_and_icg/manifest.json) (`287` files, written `2026-12-06 22:29:02`):
     - SHA-256 mismatch: [tool_provenance.json](results/t1b_body_and_icg/tool_provenance.json) (`4150 B` on disk, hand-edited `pnr_threads` from `6,6,6,6` to `6,4,6,4` at `2026-12-07 01:40:20`).
     - SHA-256 + size mismatch: [make_manifest.py](rtl_xrac/t1b_body_icg/make_manifest.py) (`3831 → 6012 B`).
     - SHA-256 + size mismatch: [make_summary.py](rtl_xrac/t1b_body_icg/make_summary.py) (`3435 → 6750 B`).
     - Unlisted file: [icg_blackbox.v](rtl_xrac/t1b_body_icg/icg_blackbox.v) (`676 B`, added `2026-12-07 01:40:20`; also never passed to `read_slang` in [t1b.sh](rtl_xrac/t1b_body_icg/t1b.sh#L33-L34) or [dn_cg.ys](results/t1b_body_and_icg/synth/dn_cg.ys#L10), where `read_liberty -lib` supplies the blackbox).
   - *Local fix:* Fix `P0-2` below, update [tool_provenance.py](rtl_xrac/t1b_body_icg/tool_provenance.py#L47) (`gdn40_cg`/`int8` threads or parse from `pnr_env_captured`), remove `icg_blackbox.v` (or note it is documentation-only), regenerate `summary.json`, and re-run `python3 rtl_xrac/t1b_body_icg/make_manifest.py && python3 rtl_xrac/t1b_body_icg/make_manifest.py --verify`.

2. **`P0-2` — `make_summary.py` crashes with `KeyError` (never executed); `summary.json` is stale**
   - *Evidence:* [make_summary.py](rtl_xrac/t1b_body_icg/make_summary.py#L69-L74) and [make_summary.py](rtl_xrac/t1b_body_icg/make_summary.py#L85-L86) reference:
     - `c["t_state_s"]`, `c["t_body_s"]`, `h["t_state_s"]`, `h["t_body_s"]`, `w["t_active_s"]` — actual keys written by [whole_model_t1b_ledger.py](rtl_xrac/t1b_body_icg/whole_model_t1b_ledger.py#L225) are `t_state_ms`, `t_body_ms`, `t_active_ms` (in ms).
     - `meas[tile]["windows"]["idle"]["power_W"]` — `"idle"` is not under `windows`; actual key written by [t1b_collect.py](rtl_xrac/t1b_body_icg/t1b_collect.py#L235) / [t1b_collect.py](rtl_xrac/t1b_body_icg/t1b_collect.py#L263) is `meas[tile]["idle_power_W"]` (and dynamic-only `meas[tile]["idle_W"]`). Also `as_routed` line 76 should use dynamic `idle_W` (since active-window leakage is already included in `E_active_J`).
     - Consequently, [summary.json](results/t1b_body_and_icg/summary.json) lacks `gdn40_prefix_power_sensitivity_10ms_CG_RET`, `as_routed_no_root_gate_10ms`, and `strict_extracted_active_share`.
   - *Local fix:* Replace `t_*_s` with `t_*_ms * 1e-3`, replace `meas[tile]["windows"]["idle"]["power_W"]["total"]` with `meas[tile]["idle_W"]` (avoiding double-counting leakage in `as_routed`) and `["leakage"]` with `meas[tile]["idle_power_W"]["leakage"]` (or `w["P_logic_leak_W"]`), run `make_summary.py`, and re-stamp `manifest.json`.

3. **`P0-3` — Undisclosed `31.283 ns` slew / `3.235 pF` cap / fanout-356 electrical violation on `dn_cg` (`POST_CTS_REPAIR` asymmetry)**
   - *Evidence:* [dn_cg_timing.rpt](results/t1b_body_and_icg/sta/dn_cg_timing.rpt#L12-L40) shows `_146508_/Y (sky130_fd_sc_hd__nand3_1)` driving **fanout `356`, `3.235 pF`, output slew `30.828 ns` (`21.244 ns` delay), arrival slew `31.283 ns`** at `splitgate_icg_root_6286/GATE`, extrapolating library setup time to **`-6.572 ns`** (`~21×` past Sky130HD `1.5 ns` `max_transition`). All top-5 `clk` setup endpoints ([dn_cg_timing.rpt](results/t1b_body_and_icg/sta/dn_cg_timing.rpt#L153-L157)) are `splitgate_icg_root_*/GATE` (`+2.29` to `+2.33 ns`). By contrast, `gdn40_cg` ran `POST_CTS_REPAIR=1` ([route_sky130.tcl](rtl_xrac/t1b_body_icg/route_sky130.tcl#L43-L46)), adding **`4,628` buffers** (`14,379 → 19,007`, `+75,365 µm²` cell area) in [pnr_gdn40_cg.log](results/t1b_body_and_icg/logs/pnr_gdn40_cg.log), bringing max slew down from `35.792 ns` ([gdn40_cg_timing_noPostCtsRepair.rpt](results/t1b_body_and_icg/sta/gdn40_cg_timing_noPostCtsRepair.rpt)) to `1.604 ns` ([gdn40_cg_timing.rpt](results/t1b_body_and_icg/sta/gdn40_cg_timing.rpt)) and raising comb power `+9.5%` (`30.40 → 33.27 mW`). [sta_power.tcl](rtl_xrac/t1b_body_icg/sta_power.tcl#L33-L73) omits `report_check_types -max_slew -max_capacitance -max_fanout -violators`, so this escaped the timing gate. Thus `dn_cg` is **not** electrically clean and avoids buffer power/area charged to `gdn40_cg`.
   - *Local fix (report):* Disclose this explicitly in [t1b-body-closure-and-head-icg-report.md](docs/plans/t1b-body-closure-and-head-icg-report.md#L12) and `#L134`, downgrading `B1-heads` from unqualified `PASS` to **`PROVISIONAL (0 DRC, setup/hold ≥ 0; dn_cg max_slew violated, 4 verification clauses open)`**. *VM fix (in `T1-C`):* Re-route both heads symmetrically with `POST_CTS_REPAIR=1` (and CTS ICG grouping) plus `-max_slew/-max_capacitance/-max_fanout` checks in `sta_power.tcl`.

---

### `P1` — Major Methodological & Verification Issues

4. **`P1-1` — Asymmetric CTS-0233 ICG shattering (`57.9%` vs `29.1%` efficiency) inflates `B2` (`3.54×`) and `B3` (`29.08×`)**
   - *Evidence:* [route_sky130.tcl](rtl_xrac/t1b_body_icg/route_sky130.tcl#L35) passes `-sink_clustering_enable`, triggering `CTS-0233` splitting: `dn_cg` `70 → 10,358` `dlclkp` (`16,663` flops = **`1.61` flops/ICG**, `184,398 µm²` = `13.4%` design area) and `gdn40_cg` `140 → 23,733` `dlclkp` (`32,264` flops = **`1.36` flops/ICG**, `419,751 µm²` = `14.2%` design area). Flop sequential power fell sharply on *both* (`dn` `19.31 → 1.61 mW`, `−91.7%`; `gdn40` `38.08 → 4.76 mW`, `−87.5%`), yet clock + comb overhead consumed `43.3%` of `gdn40_cg`'s sequential saving (`+11.56 mW` clock `+31.8%`, `+2.87 mW` comb `+9.5%`) vs only `8.6%` on `dn_cg` (`+1.32 mW` clock `+7.2%`, `+0.20 mW` comb `+3.6%`, unbuffered).
   - *Defensibility:* Quoting `3.54×` native B2 or `29.08×` B3 *alone* is **not** reviewer-proof because `gdn40_cg` was poorly gated compared to `dn_cg`. The paper must co-report the bracket:
     - **Measured:** `3.54×` native / `2.06×` `matched_int8` / `2.82×` `matched_xrac` / `29.08×` B3 (`P128`, `29.78×` `P64`).
     - **Equal-efficiency (`57.9%` on both):** `3.17×` native / **`1.84×` `matched_int8`** (below `2.0×` floor) / `2.45×` `matched_xrac` / `23.43×` B3 (`P128`, `23.99×` `P64`).
     - **Ideal-gating bound (both ideal / `gdn40` ideal only):** `2.70× / 2.64×` native / `1.55× / 1.53×` `matched_int8` / `1.96× / 1.92×` `matched_xrac` / `24.17× / 15.18×` B3 (`P128`).
   - *Local fix:* Add the **equal-`58%`-gating** column to the table in [t1b-body-closure-and-head-icg-report.md](docs/plans/t1b-body-closure-and-head-icg-report.md#L20-L24) and add a note clarifying that `v2`'s ideal `dn` flop bound (`3.754 mW`, [clock_gating_bound.json](results/m10b_route_v2/power/clock_gating_bound.json#L21)) was actually beaten by real `dn_cg` (`1.609 mW`) because `cmin`/`cmax` `edfxtp` `DE` duty was `~0.54` in `v2` vs tight `cm_we && t2_b == B` gating in RTL.

5. **`P1-2` — Four open `B1-heads` verification items severely constrain gated-head promotion**
   - *Evidence:* [t1b-body-closure-and-head-icg-report.md](docs/plans/t1b-body-closure-and-head-icg-report.md#L172-L178), [anchors_phase_power.json](results/t1b_body_and_icg/power/anchors_phase_power.json#L170-L183), [dn_cg_vvp.log](results/t1b_body_and_icg/xprop/dn_cg_vvp.log):
     - *(a) `gdn40_cg` partial anchors (`clear/t0/s1` only; `j=0` P64, `j=9` P128):* Low power-bias risk (`s1` is `530,655` / `792,861` cycles; `32×8` prefix power shifts native B2 only `3.54× → 3.49×` and B3 `29.08× → 28.27×`), **but** zero `s2`/`s3`/`drain` coverage, only 1 anchor per `P` (vs 2 in `v2`), and `0`-byte `.out` logs ([gdn40_cg_H128_s0_P64_j0.out](results/t1b_body_and_icg/logs/gl/anchors/gdn40_cg_H128_s0_P64_j0.out)), so **no end-of-run bit-exactness** beyond `tmax=8` (`256` steps) + `240` directed steps.
     - *(b) `gdn40_cg` SAIF-vs-VCD not run:* Moderate risk. `opt_clean` was skipped in [flatten_dn_cg.log](results/t1b_body_and_icg/logs/flatten_dn_cg.log#L826-L827) (and `flatten_gdn40_cg.log`) due to un-`proc`'d ICG processes, preserving routed net names so `gdn40_cg_P64.rpt` reaches `99.804%` (`1,773` unannotated = `100%` dummy `clkload*`). Still, without hierarchical VCD cross-check on `gdn40_cg`, an `icg` toggle discrepancy is inferred from `dn_cg` (`+0.154%`), not directly proven.
     - *(c) `gdn40_cg` 4-state X-prop not run* (80-min compile killed) & *(d) `dn_cg` 4-state X-prop killed after 5 h with empty output* ([dn_cg_vvp.log](results/t1b_body_and_icg/xprop/dn_cg_vvp.log)): **High severity for RTL-ICG signoff.** RTL inspection confirms all flops feeding `root_en` in both [dn_head_tile_cg.sv](rtl_xrac/t1b_body_icg/dn_head_tile_cg.sv#L414-L428) and [gdn_head_tile_cg.sv](rtl_xrac/t1b_body_icg/gdn_head_tile_cg.sv#L517-L526) are asynchronously reset on `negedge rst_n`, yet 4-state `X` propagation through the `dlclkp` enable latch (`en` initializes to `1'bx` in [sky130_icg_models.v](rtl_xrac/t1b_body_icg/sky130_icg_models.v#L14-L16)) is **unverified on both gated heads** (note `vvp` output buffering also prevents distinguishing slow progress from a `done === 1'bx` timeout hang in [tb_xprop_4state.sv](rtl_xrac/t1b_body_icg/tb_xprop_4state.sv#L95)).
   - *Local fix:* State plainly in the report that `M10b-route-v2` ungated heads (`3.79×` / `2.23×` matched_int8 with T1-B bodies) remain the fully X-prop/VCD/full-anchor-verified baseline until (a)–(d) close.

6. **`P1-3` — Negedge ICG model validation is inaccurate (`0.00055%`, not `0.0004%`), unequal-coverage, and missing output log**
   - *Evidence:* [t1b-body-closure-and-head-icg-report.md](docs/plans/t1b-body-closure-and-head-icg-report.md#L136) reports `0.0004 %` power diff and "identical outputs" between latch and negedge models on `dn_cg` directed. Checking the actual reports:
     - [dn_cg_directed_latchmodel.rpt](results/t1b_body_and_icg/power/dn_cg_directed_latchmodel.rpt#L10-L75): `27.62014046 mW`, **`440,027` SAIF / `12,812` unannotated (`97.171%`)** — missing `11,853` ICG `GATE`/`GCLK` pins (`g_beat[*].icg_*/{GATE,GCLK}`).
     - [dn_cg_directed_negedgemodel.rpt](results/t1b_body_and_icg/power/dn_cg_directed_negedgemodel.rpt#L10-L15): `27.62029134 mW`, **`451,880` SAIF / `959` unannotated (`99.788%`)**.
     - Relative difference is **`+0.000546%` (`0.00055%`)**, not `0.0004%` (Sequential `+0.0049%`, Clock `+0.00031%`).
     - No `.out` replay summary for the latch-model directed run is committed (`glob *latch*` finds only the `.rpt`), so "identical outputs" cannot be audited from repo artifacts.
     - Note also: [t1b-body-closure-and-head-icg-report.md](docs/plans/t1b-body-closure-and-head-icg-report.md#L136) cites `~9×` slowdown vs `~20×` in [sky130_icg_models.v](rtl_xrac/t1b_body_icg/sky130_icg_models.v#L10).
   - *Local fix:* Correct `0.0004 %` → `0.00055 %`, disclose the unequal annotation coverage (`97.17%` vs `99.79%`, unannotated ICG pins) and un-archived latch `.out` hash log, and reconcile `~9×` vs `~20×`. (Zero-delay cycle equivalence of negedge capture for posedge-launched `GATE` *is* sound given positive STA ICG setup/hold slack, except for `X`-init behavior in 4-state sim.)

7. **`P1-4` — Multi-op ungated M5A body tiles & `CG_RET` free-root-gate assumption**
   - *Evidence:* Both frozen body tiles carry large unused multi-op M5A post-processing hardware (`xrac_tile_i8`: `5,555` flops, `5,159` gateable; `int8_tile`: `7,885` flops, `7,361` gateable, `239,451` cells, `6.85 mm²`, `65` synthesized ROM LUTs = `263,168` bits, and `85` wide 32–54b post-op `$mul` in [m1_post.sv](rtl_xrac/t1b_body_icg/m1_post.sv#L31-L160) — idle during `MV_CLR/MV_ACC/MV_OUT`). Consequently `int8_tile` is `1.70×` costlier per MAC (`62.29` vs `36.61 pJ`), which drives the gap between `native` (`3.54×`) and `matched_int8` (`2.06×`). Meanwhile, `CG_RET` ([whole_model_t1b_ledger.py](rtl_xrac/t1b_body_icg/whole_model_t1b_ledger.py#L231)) assumes zero dynamic idle for the 4 *ungated* body tiles during `t_state` (`0.20 ms` C128, `2.00 ms` H128) and the head tile during `t_body` (`1.56 ms`), i.e., an un-routed top-level root clock gate. Without that root gate (charging serial active-window idle only), C128 rises to `139.90 / 140.34 µJ` and H128 to `593.69 / 594.00 µJ` (`4.24× / 4.23×`).
   - *Local fix:* Report the `int8_tile` `85` post-op `$mul` breakdown honestly (not "the rest requantization" in [t1b-body-closure-and-head-icg-report.md](docs/plans/t1b-body-closure-and-head-icg-report.md#L41)) and disclose the assumed top-level root clock gate for `CG_RET` alongside the as-routed active-window row.

8. **`P1-5` — `make_manifest.py` verification loopholes**
   - *Evidence:* [make_manifest.py](rtl_xrac/t1b_body_icg/make_manifest.py):
     - `FROZEN_COPY_PAIRS` ([L33-L36](rtl_xrac/t1b_body_icg/make_manifest.py#L33-L36)) checks only `xrac_tile_i8.sv` and `int8_tile.sv`, omitting 7 other copied body RTL/header files (`tern_lane_i8.sv`, `int8_lane.sv`, `m1_post.sv`, `tile_common.svh`, `xrac_funcs.svh`, `gen/xrac_consts.svh`, `gen/m1_luts.svh`) — all 7 verified byte-identical in this audit.
     - `FROZEN_INPUTS` ([L22-L32](rtl_xrac/t1b_body_icg/make_manifest.py#L22-L32)) omits `results/m10b_route_v2/manifest.json` and `rtl_xrac/dn_v2/{dn,gdn}_head_tile_v2.sv`.
     - Size cap `> 5_000_000` ([L68](rtl_xrac/t1b_body_icg/make_manifest.py#L68)) only inspects `.rpt` files (not `.log`/`.json`/`.v`), and `GIANT` ([L39](rtl_xrac/t1b_body_icg/make_manifest.py#L39)) omits `.bin` / `.gold`.
     - Write path ([L108](rtl_xrac/t1b_body_icg/make_manifest.py#L108)) does not refuse `leaks` (only `giant`/`big_rpt`), `HOME_PAT` ([L38](rtl_xrac/t1b_body_icg/make_manifest.py#L38)) requires a trailing slash, `except OSError: pass` ([L73](rtl_xrac/t1b_body_icg/make_manifest.py#L73)) silently skips unreadable files, and symlinks are not rejected.
   - *Local fix:* Expand `FROZEN_COPY_PAIRS` to all 9 files, add `results/m10b_route_v2/manifest.json` to `FROZEN_INPUTS`, apply the `5 MB` cap globally (add `.bin`/`.gold`), reject symlinks, and block manifest writes if `leaks` is non-empty.

---

### `P2` — Minor Discrepancies, Accounting Nuances & Documentation Hygiene

9. **`P2-1` — `+1` spurious startup SRAM read beat per `gdn40_cg` gate-level shard**
   - *Evidence:* [gate_level_replay_summary.json](results/t1b_body_and_icg/gate_level_replay_summary.json#L148-L149), [#L205-L206](results/t1b_body_and_icg/gate_level_replay_summary.json#L205-L206), [#L262](results/t1b_body_and_icg/gate_level_replay_summary.json#L262) report `R_beats = 589,828` (`+4` over `W_beats = 589,824` across 4 shards) on P64/P128 and `493,570` (`+2` over RTL `493,568` in [rtl_gate_summary.json](results/t1b_body_and_icg/rtl_gate_summary.json#L190) across 2 shards; `bank_enables +8`). In `M10b-route-v2` ([gate_level_replay_summary.json](results/m10b_route_v2/gate_level_replay_summary.json)), all matched exactly (`589,824` and `493,568`). Every shard logs `+1` regardless of whether it holds 1 or 8 sequences (`beats_rw_mismatch = 0`), proving it is a single startup sample during `rst_n = 0` in [tb_gdn_v2.cpp](rtl_xrac/t1b_body_icg/tb_gdn_v2.cpp#L77-L91) under `+verilator+rand+reset+2`. Zero impact on the ledger (which reads RTL `R_beats` via [t1b_collect.py](rtl_xrac/t1b_body_icg/t1b_collect.py#L226)).
   - *Local fix:* Document in report; guard `if (cen && top->rst_n)` in `T1-C`'s testbench.

10. **`P2-2` — Minor numeric/wording inaccuracies in the T1-B report**
    - **v2 anchor spread** ([t1b-body-closure-and-head-icg-report.md](docs/plans/t1b-body-closure-and-head-icg-report.md#L147)): claims `s1/s2/s3` within `0.2 %` (`0.025 %` steady spread). Actual [anchors_phase_power.json](results/m10b_route_v2/power/anchors_phase_power.json): `P64 j=19` spread is **`0.324%`** (`P64 j=0` `0.207%`, `P128 j=9` `0.165%`, `j=28` `0.163%`); `0.025%` is between-anchor steady spread on `P128` only (`P64` is `0.176%`); and `s1` exceeds full steady mean on all 4 v2 anchors (`+0.015%` to `+0.208%`).
    - **Accounting boundary tag bucketing** ([whole_model_t1b_ledger.py](rtl_xrac/t1b_body_icg/whole_model_t1b_ledger.py#L316)): `startswith("extracted")` puts mixed `active_window_leakage` (`0.2506 µJ` C128, `1.5466 µJ` H128 — **`99.0%` / `99.1%` characterized SRAM leakage**) into `extracted`, overstating strict extracted share by `+0.25 pp` (C128: `95.92% → 95.67%`) and `+0.43 pp` (H128: `94.20% → 93.77%`).
    - **Clock share basis** ([t1b-body-closure-and-head-icg-report.md](docs/plans/t1b-body-closure-and-head-icg-report.md#L164)): `55.7 %` for `gdn40_cg` is the `32×8` prefix (`47.89 / 85.92`); the ledger uses the phase-weighted anchor (`48.00 / 88.34 = 54.33%` P64, `54.11%` P128).
    - **v2 headline** ([t1b-body-closure-and-head-icg-report.md](docs/plans/t1b-body-closure-and-head-icg-report.md#L28)): `5.67×` is v2 `P64 mem1.0` (`P128` is `5.65×`; `R4_min_robust` incl. macro is `4.10×`).
    - **Pre-fix `int8` `25.17 mW` unverified** ([t1b-body-closure-and-head-icg-report.md](docs/plans/t1b-body-closure-and-head-icg-report.md#L137)): no pre-fix `int8_P64.rpt` is archived (`xchk` `[0,2000)` moved *up* `24.45 → 24.52 mW` in [saif_vcd_xchk_summary.json](results/t1b_body_and_icg/power/saif_vcd_xchk_summary.json#L559)).
    - **Glue terms still use M5A pre-route pJ/MAC** ([whole_model_t1b_ledger.py](rtl_xrac/t1b_body_icg/whole_model_t1b_ledger.py#L119-L121)): repricing glue to post-route `36.12 / 61.46 pJ_dyn/MAC_slot` raises C128 glue `0.465 → 0.990 µJ` and H128 `0.872 → 1.747 µJ`, shifting native B2 minimally (`3.538× → 3.528×`).
    - **Minor code/provenance cosmetics:** `oss-cad-suite` bumped 1 day vs `v2` (`20261204 → 20261205`) and `opensta 3.2.0` commit `c332bedee → e21158212` (`orfs_image` digest & all 9 PDK SHA-256s match `v2` exactly); `pnr_env_captured` in [tool_provenance.json](results/t1b_body_and_icg/tool_provenance.json#L67) retains raw `[` / escaped quotes from `docker inspect`; [body_vectors.py](rtl_xrac/t1b_body_icg/body_vectors.py#L11) docstring says "first value token (`t = 2P - 1`)" vs "last value token" at [L67](rtl_xrac/t1b_body_icg/body_vectors.py#L67).
    - **Body X-prop & 4-token window scope:** [tb_body_xprop.sv](rtl_xrac/t1b_body_icg/tb_body_xprop.sv#L25-L30) tests `3,000 / 154,393` cycles (`11 / 537` outputs, shard `t255` only) and `y0` only (`y0_x_before_first_write_cycles = 259` is benign — unreset output flop before `MV_OUT` #1). Body streams cover `2` tokens per `P` (seq 0, `va=0` bias omitted, `H128` symmetric absmax PTQ with median-`s_w` `MV_OUT` scale). Tight for *ungated* tiles (`P64` vs `P128` power differs by `0.023%` `xrac` / `0.068%` `int8`), but insufficient if body tiles are clock-gated later.
    - *Local fix:* Patch the wording/table footnotes in [t1b-body-closure-and-head-icg-report.md](docs/plans/t1b-body-closure-and-head-icg-report.md) and fix [body_vectors.py](rtl_xrac/t1b_body_icg/body_vectors.py#L11).

---

## 4. Independent Re-Verification Table

All power/energy numbers below were recomputed directly from raw OpenSTA `.rpt` files (`results/t1b_body_and_icg/power/*.rpt`), `M10b-route-v2` frozen JSONs, and [system_i8.json](rtl_xrac/rpt_i8/system_i8.json).

### 4A. Physical Closure & Verification (`B1-body` & `B1-heads`, Sky130HD TT 1.8 V / 25 °C, 25 MHz)

| Metric | `xrac_tile_i8` | `int8_tile` | `dn_cg` | `gdn40_cg` | Status |
|---|---:|---:|---:|---:|---|
| Coarse `$mul/$macc/$div/$mod` | `0` | `101` (`16` MAC + `85` `m1_post`) | `0` | `40` | Verified (`synth/*_coarse_stat.txt`) |
| Synth → routed cells (non-sky130) | `67,048 → 71,460` (`0`) | `226,092 → 239,451` (`0`) | `105,664 → 124,134` (`0`) | `210,698 → 257,443` (`0`) | Verified (`pnr_summary.json`) |
| RTL → routed `dlclkp` (flops/ICG) | `0 → 0` | `0 → 0` | `70 → 10,358` (`1.61`) | `140 → 23,733` (`1.36`) | Severe `CTS-0233` split |
| Die area (µm²) / wirelength (µm) | `2,182,829` / `4,641,533` | `6,854,893` / `13,154,469` | `4,055,632` / `7,803,746` | `8,143,033` / `16,791,542` | Exact match to report |
| `PIN_MIN_DIST` / `POST_CTS_REPAIR` | `1.2 µm` (`3,559` pins) / `0` | `2.0 µm` (`3,655` pins) / `0` | `4.0 µm` / **`0` (unset)** | `4.0 µm` / **`1` (`+4,628` bufs)** | Flow asymmetry (`P0-3`) |
| DRC (`*.drc.rpt` bytes) | `0` (`0 B`) | `0` (`0 B`) | `0` (`0 B`) | `0` (`0 B`) | Verified |
| Setup / hold WNS (ns) @ 25 MHz | `+21.6605` / `+0.0996` | `+1.1071` / `+0.0435` | `+2.2886` / `+0.1083` | `+0.8906` / `+0.0726` | Exact match |
| ICG gating setup / hold (ns) | n/a | n/a | `+2.2886` / `+1.8806` | `+24.0444` / `+0.7031` | `-6.94 ns` without repair |
| Worst reported slew / cap / fanout | `1.593 ns` / `0.350 pF` / `50` | `1.710 ns` / `0.332 pF` / `44` | **`31.283 ns` / `3.235 pF` / `356`** | `1.604 ns` / `0.437 pF` / `50` | **`dn_cg` FAIL (`P0-3`)** |
| Post-route `f_max` (MHz) | `62.118` | `25.711` | `26.926` | `25.569` | Exact match |
| Active P64 power / idle (mW) | `14.3986` / `13.4572` (`93.5%`) | `24.4978` / `21.1587` (`86.4%`) | `26.9384` / `18.8821` (`70.1%`) | `85.9190` prefix · `88.3358` anc / `45.6710` | Exact match |
| Energy/useful MAC P64 / P128 (pJ) | `36.6084` / `36.5999` | `62.2857` / `62.2431` | n/a | n/a | `2.16×` / `2.03×` vs M5A |
| SAIF coverage (unannotated pins) | `99.796%` (`533` `clkload*`) | `99.872%` (`1,054` `clkload*`) | `99.788%` (`958` `clkload*` + `1` tie) | `99.804%` (`1,773` `clkload*`) | `100%` active pins covered |
| Hier SAIF vs Hier VCD (`≤ 1%`) | `+0.0651%` | `+0.1270%` | `+0.1542%` | **Not run** | Open on `gdn40_cg` |
| Bit-exact replay mismatches | `0` (`4×537` out) | `0` (`4×537` out) | `0` (`8,192+12,288+192`) | `0` (`256+256+240`; `+1` R/shard) | Partial anchors unchecked |
| 4-state X-prop (`iverilog`/`vvp`) | `0` X/Z (`3,008` cyc) | `0` X/Z (`3,008` cyc) | **No result (5 h kill)** | **Not run (80 m kill)** | Open on both heads |

### 4B. Head-Step (`B3`), Whole-Model (`B2` / `B2-matched`), `ALWAYS_ON` & Sensitivities

| Quantity | Reported | Recomputed (`P64` / `P128`) | Δ vs Report | Gate / Note |
|---|---:|---:|---:|---|
| **`B3`** `dn_cg` head-step (nJ) | `786` (P64) | `786.2595` / `807.6951` | `0.000` | `−33.82%` / `−33.85%` vs v2 (`1,188.1 / 1,221.0 nJ`) |
| **`B3`** `gdn40_cg` head-step (nJ, partial anc) | `23,414` (P64) | `23,413.8601` / `23,484.1973` | `0.000` | `−16.47%` / `−16.40%` vs v2 (`28,029.9 / 28,090.3 nJ`) |
| **`B3`** gated ratio (`gdn40_cg / dn_cg`) | `29.78×` / `29.08×` | `29.7788×` / `29.0756×` | `0.000` | PASS (`≥ 5.0×`); prefix-only: `29.01× / 28.27×` |
| `B3` equal-`58%` gating / both ideal | *(not in report)* / `24.69× / 24.17×` | `23.99× / 23.43×` · `24.69× / 24.17×` | `0.000` | `gdn40` ideal / `dn` meas: `15.51× / 15.18×` |
| `E_active` C128 (µJ/tok) | `98.551` / `98.703` | `98.5513` / `98.7030` | `0.00e+00 J` | `body_matmul` = `88.9271 / 88.9066 µJ` (`90.2% / 90.1%`) |
| `E_active` H128 (µJ/tok) | `350.057` / `350.516` | `350.0574` / `350.5159` | `5.42e-20 J` | `body_matmul` = `151.2995 / 151.1959 µJ` (`43.2% / 43.1%`) |
| `E/tok` @ 10 ms `CG_RET` C128 / H128 (µJ) | `99.725 / 352.849` (P64) | `99.7248 / 352.8494` (P64) · `99.8758 / 353.3086` (P128) | `5.42e-20 J` | `E/correct query` exact (`399.019 / 1411.821` P64) |
| **`B2` native** (`10 ms CG_RET`, `mem1.0`) | `3.54×` | `3.5382×` / `3.5375×` | `0.000` | PASS (`≥ 3.0×`), **caveat: asymmetric gating** |
| **`B2` macro worst case** (`10 ms CG_RET`) | `3.29×` | `3.2948×` / `3.2948×` | `0.000` | `mem0.5`: `3.51×`; `mem2.0`: `3.59×` |
| **`B2-matched`** `int8` body (`10 ms CG_RET`) | `2.06×` | `2.0568×` / `2.0586×` | `0.000` | **BELOW `2.5×` target**, above `2.0×` floor |
| **`B2-matched`** `xrac` body (`10 ms CG_RET`) | `2.82×` | `2.8178×` / `2.8190×` | `0.000` | Above `2.5×` target |
| `ungated_v2_heads` native / `matched_int8` | `3.79× / 2.23×` | `3.7865× (3.7813×)` / `2.2302× (2.2304×)` | `0.000` | Fully X-prop/VCD-verified heads + T1-B body |
| **`ALWAYS_ON` 10 ms** gated vs ungated | `1.94×` vs `1.83×` | `1.9380× / 1.9386×` vs `1.8307× / 1.8311×` | `0.000` | Does not reach `2.0×` |
| Share of v2 ideal saving realized (`dn` / `gdn40`) | `58%` / `29%` | `57.88% / 57.91%` · `29.15% / 29.10%` | `0.000` | `2×` efficiency asymmetry |
| Ideal-gating sens.: **native** (`gdn` ideal / both) | `2.64×` / `2.70×` | `2.6380× / 2.7014×` (P64) · `2.6384× / 2.7035×` (P128) | `0.000` | Below `3.0×` target |
| Ideal-gating sens.: **`matched_int8`** (`gdn` / both) | `1.53×` / `1.55×` | `1.5334× / 1.5547×` (P64) · `1.5354× / 1.5572×` (P128) | `0.000` | **Below `2.0×` floor** |
| Ideal-gating sens.: **`matched_xrac`** (`gdn` / both) | `1.92×` / `1.96×` | `1.9175× / 1.9636×` (P64) · `1.9199× / 1.9673×` (P128) | `0.000` | **Below `2.0×` floor** |
| Equal-`58%` sens. (`native` / `m_int8` / `m_xrac`) | *(not in report)* | `3.173× / 1.845× / 2.453×` (P64) · `3.172× / 1.846× / 2.454×` (P128) | new | `m_int8` below `2.0×` floor |
| `gdn40_cg` `32×8` prefix sens. (`nat` / `m_i8` / `m_xr`) | *(broken in `make_summary.py`)* | `3.490× / 2.029× / 2.769×` (P64) · `3.485× / 2.028× / 2.767×` (P128) | new | `−1.4%` vs partial anchor |
| As-routed serial active idle (no free root gate) | *(broken in `make_summary.py`)* | `4.2438×` (`139.90 / 593.69 µJ`) · `4.2325×` (`140.34 / 594.00 µJ`) | new | Charging idle only during active window |
| Repriced glue (post-route pJ/MAC_slot, native) | *(not in report)* | `3.5284×` / `3.5277×` | new | `−0.28%` vs M5A glue |

### 4C. Active-Energy Accounting Boundary (`P64` / `P128`, `mem1.0`, µJ/token)

| Architecture (`P`) | `E_active` | Ledger `extracted` | **Strict `extracted`** *(dyn + logic leak)* | **Strict `characterized`** *(mem R/W + SRAM leak)* | `characterized+modeled` *(upstream ICG)* | `modeled` *(glue + weights + act + ctx)* |
|---|---:|---:|---:|---:|---:|---:|
| C128 (`P64`) | `98.5513` | `94.5293` (`95.92%`) | **`94.2812` (`95.67%`)** | `1.1499` (`1.17%`) | `0.0357` (`0.04%`) | `3.0846` (`3.13%`) |
| C128 (`P128`) | `98.7030` | `94.6649` (`95.91%`) | **`94.4160` (`95.66%`)** | `1.1658` (`1.18%`) | `0.0366` (`0.04%`) | `3.0846` (`3.13%`) |
| H128 (`P64`) | `350.0574` | `329.7702` (`94.20%`) | **`328.2369` (`93.77%`)** | `11.5482` (`3.30%`) | `0.3595` (`0.10%`) | `9.9129` (`2.83%`) |
| H128 (`P128`) | `350.5159` | `330.2419` (`94.22%`) | **`328.7093` (`93.78%`)** | `11.5344` (`3.29%`) | `0.3592` (`0.10%`) | `9.9129` (`2.83%`) |

---

## 5. Concrete `T1-C` Scope Check

Before launching the `T1-C` VM ([t1c-associative-memory-accelerator-plan.md](docs/plans/t1c-associative-memory-accelerator-plan.md)), update the plan's baseline readiness (`8.4/10`, not `8.8–9.0/10`) and **fold the first 3 items below into `T1-C`** (leaving `rtl_xrac/t1b_body_icg/` and `results/t1b_body_and_icg/` strictly frozen):

| Item | Action | Why / Time Cost |
|---|---|---|
| **1. Symmetric `POST_CTS_REPAIR=1` + CTS ICG-grouping + electrical DRC gate (`dn_cg` & `gdn40_cg`)** | **FOLD INTO `T1-C` Stage 0 / Pillar 1 & 2 (Mandatory)** | Fixes `dn_cg`'s `31.283 ns` slew violation (`P0-3`) and tests CTS without aggressive `-sink_clustering_enable` / with coarser cluster sizing (or root/bank-level ICG placement via `-dont_touch` / `-sink_clustering_size`) on **both** Sky130HD and ASAP7. Otherwise Pillar 2 ASAP7 will repeat the exact `23,733`-ICG leaf-splitting pathology, slow Verilator `5×`, and invalidate `C3` (`≥ 2.5×` common-body gate in [t1c-associative-memory-accelerator-plan.md](docs/plans/t1c-associative-memory-accelerator-plan.md#L87)). Add `report_check_types -max_slew -max_capacitance -max_fanout -violators` to `sta_power.tcl` and `if (cen && top->rst_n)` to `tb_gdn_v2.cpp`. |
| **2. `gdn40_cg` SAIF-vs-VCD & both heads' 4-state X-prop** | **FOLD INTO `T1-C` (Mandatory for `C1`)** | Once ICG count drops from `10k/24k` to `~70/140–500`, `iverilog` compile and `vvp` X-prop + `gdn40_cg` hierarchical VCD cross-check become **fast** (same speed order as `M10b-route-v2`). Also flush stdout (`$fflush`) in `tb_xprop_4state.sv` and initialize/verify `dlclkp` reset behavior with a real transparent-low latch model on directed X-prop so `X` lockups cannot masquerade as slowness. |
| **3. `gdn40_cg` full-trace anchor (`s2/s3/drain` + hash)** | **FOLD INTO `T1-C` ONLY IF CTS grouping accelerates `gdn40_cg` (`≥ 100 cyc/s`)** | At `32 cyc/s`, two full traces cost `~35 core-h` (poor ROI for `< 0.2%` power shift). If non-split ICGs restore `≥ 100–150 cyc/s`, run `≥ 1` full trace per `P` (`~3–5 h` each) to close end-of-run bit-exactness. Otherwise run a **late-trace checkpoint** or keep `M10b-route-v2` ungated full-trace anchors as cross-reference. |
| **4. Dedicated / clock-gated body tiles (`xrac_tile_i8`, `int8_tile`)** | **KEEP OUT of `T1-C` primary path** *(optional stretch only if `> 12 h` spare)* | `B1-body` is already cleanly closed. Note, however, that **with ungated `int8_tile` (`151.3 µJ`), `T1-C` Gate `C3`'s `≥ 2.5×` common-body requirement is unreachable** (`2.06×` measured today; `1.84×` at equal `58%` head gating; `1.55×` ideal head gating). Either **(a)** lower `C3`'s `matched_int8` target to reflect the frozen ungated body (`≥ 1.8×` or `≥ 1.5×` floor) while keeping native `≥ 2.5×`, **or** **(b)** add a lightweight root/post-op ICG wrapper on `xrac`/`int8` (at `50%` body dynamic reduction, `matched_int8` lifts to `2.89×` measured / `2.00×` ideal heads, and native lifts to `5.02×`). Decide explicitly in the `T1-C` plan *before* launch so `C3` is not a guaranteed gate miss. |
| **5. `T1-B` `dn_cg` latch-vs-negedge rerun** | **KEEP OUT** *(re-run only on the new `T1-C` low-ICG netlist, `~5 min`, equal coverage + `.out` archived)* | Not worth re-spinning `T1-B`'s 10,358-ICG netlist; trivial to run cleanly once `T1-C` reduces split ICGs. |
