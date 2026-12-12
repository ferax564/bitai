# T1-C Associative Memory Accelerator Closure Report

**Date:** 2026-12-10  
**Overall Verdict:** **`NO_MEMORY_ARM_MEETS_BOTH_ENERGY_AND_AREA_SIMULTANEOUSLY`**  
- **Logic & Clock-Gating Closure:** **`PASS (TT-only: tt_025C_1v80)`** — both `dn_cg` (`70 → 70` ICGs, `34.468 MHz`) and `gdn40_cg` (`140 → 140` ICGs, `27.716 MHz`) plus `dn_wake_ctrl` (`di=17`, `97.905 MHz`) closed Sky130HD PnR with **`0` DRC** (`[INFO DRT-0199] Number of violations = 0.` in `dn_cg_pnr_summary.txt` and `gdn40_cg_pnr_summary.txt`), **`0` SPEF electrical violations**, **`0` gate-level mismatches**, **`0` 4-state X-prop X/Z cycles**, and **`0.000%` latch-vs-negedge delta** across `100.0%` of activity pins (`tt_025C_1v80` timing only; no FF hold or SS setup STA was run).
- **Memory & Area Gate (`1.5×` FF Kill Rule at `25 °C` FF):** **NO off-the-shelf Sky130 memory arm passes both energy and area.**
  - **Latch arm (`108 mm²` for 8 heads):** Passes energy cleanly (`30.18×` TT / `25.44×` FF at `100 tok/s`; `31.55×` TT / `28.11×` FF at `160 tok/s` under `CG_RET`), but **fails the `≤ 25 mm²` area gate by `4.3×`**.
  - **Off-the-shelf `SRAM22` arm (`4 × 512×128m4w8` per `32 KiB` head):** Passes at TT (`7.72×` @ `100 tok/s`, `10.66×` @ `160 tok/s`), **TRIPS the `1.5×` FF kill rule at `100 tok/s` (`1.36×` both-SRAM22; `0.394×` vs `GDN-40 + Latch`)** and against `GDN-40 + Latch` at `160 tok/s` (`0.625×`). Note that `25 °C` FF is NOT the hottest/leakiest corner; hot FF (`85–100 °C`) was not simulated and would degrade leakage further (including at `160` and `500 tok/s`). Additionally, the `24.62 mm²` core (`24.84 mm²` die) 8-head floorplan (`h8`) ended with **`16` overlapping cells out of `266,381` (`DPL-0033`, NOT legal, area gate unresolved)**.
- **Periphery Supply Branch Isolated (`sram22_diag`):** **`99.10%`** (`928.85 µW` of `937.30 µW/macro` in `25 °C` FF) of `SRAM22` standby current enters through the periphery `vdd` branch (`Vper`), whereas the 6T bitcell array branch (`Varr`) draws only **`0.238 µW/macro` (`0.03%`)**.
- **VM Shutdown:** `bx_zjjx29pg` (`t1c-accel-closure`, `--type large`) was stopped at **`2026-12-10T01:39:19Z`** (`02:39 CET`, 21 min before the `02:00Z` hard cutoff) and confirmed absent from `boat list`.
- **Reproducible Ledger & Manifest:** [`rtl_xrac/t1c_banked_wake/build_t1c_ledger.py`](../../rtl_xrac/t1c_banked_wake/build_t1c_ledger.py) → [`results/t1c_accel/summary.json`](../../results/t1c_accel/summary.json), [`results/t1c_accel/mqar_operating_point.csv`](../../results/t1c_accel/mqar_operating_point.csv), [`results/t1c_accel/mqar_operating_point.svg`](../../results/t1c_accel/mqar_operating_point.svg), and [`results/t1c_accel/manifest.json`](../../results/t1c_accel/manifest.json) (**`173/173` hashed files verified, `0` path leaks, `0` files >5 MB**).
- **External Routed Archives (outside git, SHA256 recorded in manifest):**
  - `t1c_routed_archive.tar.gz` (`263 MB`: `dn_cg` & `gdn40_cg` `.routed.v`, `.routed.def`, `.spef`) — `sha256: f5bb4f235f7ad96f48aeb889f45123def06bc29117187cbebc9dbdf0935b57c5`
  - `t1c_wake_routed.tar.gz` (`3.6 MB`: `dn_wake_ctrl` `.routed.v`, `.routed.def`, `.spef`) — `sha256: 5918f97b0a6b8d3a7a07002d545d049ba06cb30a0f8eb798e42b69f488286cf7`

---

## 1. Sky130HD Post-Route Logic & Clock-Gating Closure (`25 MHz`, `TT-only` Timing, `0` DRC)

Dropping `-sink_clustering_enable`, setting `set_max_transition 1.0`, enabling `POST_CTS_REPAIR=1`, and running a post-global-route repair loop eliminated the `T1-B` `CTS-0233` clock-gate explosion (`10,358 → 70` ICGs on `dn_cg`, `23,733 → 140` ICGs on `gdn40_cg`) and cleared all electrical violations (`0` max_slew / max_cap / max_fanout). Final detailed-route logs (`results/t1c_accel/p2/pnr/{dn_cg,gdn40_cg}_pnr_summary.txt`) record `[INFO DRT-0199] Number of violations = 0.` and `ROUTE_DONE` / `DROUTE_DONE` on both tiles.

| Block (`Sky130HD @ 25 MHz`) | ICGs (Pre→Post) | `DRT-0199` DRC | Setup / Hold (`25 MHz` **TT-only**) | `f_max` (TT) | 4-State X-Prop (Pre / Routed) | `latchchk` Δ% (`100%` SAIF Pins) | GL Mismatches |
|---|---|---:|---|---:|---|---:|---:|
| **`dn_cg`** (`dn_head_tile_cg`, `0 $mul`) | `70 → 70` | `0` | `+10.988 / +0.133 ns` | `34.468 MHz` | `886` / `420` cyc, `0` X/Z, `0` err | **`0.000%`** (`434,159` pins) | **`0`** (`20,672` steps) |
| **`gdn40_cg`** (`gdn_head_tile_cg`, `40 $mul`) | `140 → 140` | `0` | `+3.920 / +0.048 ns`* | `27.716 MHz` | `29,083` / `16,595` cyc, `0` X/Z, `0` err | **`0.000%`** (`852,267` pins) | **`0`** (`512` steps) |
| **`dn_wake_ctrl`** (`di=17`, `0 $mul`) | — | `0` | MET (TT-only, `0` violators) | `97.905 MHz` | `107,400` cyc, `0` X/Z, `0` idle pulses | — | **`0`** (`1,008` checks) |

*\*Timing closure is **TT-only (`tt_025C_1v80`)**: `gdn40_cg` hold slack is `+0.048 ns` at TT; FF hold STA and SS setup STA were not run. OpenSTA SPEF reports note `916` (`dn_cg`) and `2,008` (`gdn40_cg`) unannotated drivers (standard tie/const/filler cells) with `0` partially unannotated drivers and `0` unannotated SAIF activity pins.*

- **SAIF-vs-VCD cross-check on `dn_cg`:** `10.7019 mW` (`hier_saif`) vs `10.6555 mW` (`hier_vcd`) = **`+0.435%`** (`results/t1c_accel/p2/power/dn_cg_xchk_hier_{saif,vcd}.rpt`).
- **`dn_wake_ctrl` (`di=17`) OpenSTA power (TT):** event `501.66 µW`, tick `83.07 µW`, idle `57.70 µW` (`0` engine clock pulses while idle over `107,400` cycles).

### Matched TT (`tt_025C_1v80`) & FF (`ff_n40C_1v95`) Routed Head Power (`100.0%` SAIF Pins Annotated)

| Block | TT `P64` | TT `P128` | TT `idle` | Idle Cut (TT) | **FF `P64`** (`-40 °C, 1.95 V`) | **FF `P128`** (`-40 °C, 1.95 V`) | **FF `idle`** (`-40 °C, 1.95 V`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`dn_cg`** | `10.3012 mW` | `10.3345 mW` | `305.8 µW` | **`33.7×`** | `11.9543 mW` | `11.9931 mW` | `357.2 µW` |
| **`gdn40_cg`** | `45.6710 mW` | `45.8476 mW` | `644.8 µW` | **`70.8×`** | `53.0331 mW` | `53.2378 mW` | `750.1 µW` |
| **Ratio (`gdn40_cg / dn_cg`)** | `4.43×` | `4.44×` | `2.11×` | — | `4.44×` | `4.44×` | `2.10×` |

*Compared to `T1-B` (before the `CTS-0233` fix), `gdn40_cg` active power dropped `47%` (`85.9 → 45.67 mW`, approaching the `M10b` ideal clock-gating bound of `41.4 mW`), and `dn_cg` active power dropped `~2×` (`4.2×` lower than `M10b` ungated `43.1 mW`).*

### Active Energy per `32 KiB` Head-Step (`P64` / `P128`, `25 MHz`)

| Window / Family | Cycles/Step | `R` / `W` Beats (`128b`) | Tile TT (`nJ`) | Tile FF (`nJ`) | Active + Latch TT / FF (`nJ`) | Active + SRAM22 TT / FF (`nJ`) |
|---|---:|---:|---:|---:|---:|---:|
| `P64` **`dn_cg`** | `620.83` | `345.2 / 175.0` | `255.81` | `296.86` | `372.98 / 432.88` | `326.41 / 385.05` |
| `P64` **`gdn40_cg`** | `6,259.02` | `2,056.0 / 2,056.0` | `11,434.21` | `13,277.41` | `12,731.01 / 14,782.78` | `12,017.55 / 13,999.71` |
| `P128` **`dn_cg`** | `638.08` | `358.7 / 177.3` | `263.77` | `306.10` | `382.96 / 444.46` | `336.41 / 396.87` |
| `P128` **`gdn40_cg`** | `6,253.68` | `2,053.3 / 2,053.3` | `11,468.63` | `13,317.27` | `12,763.77 / 14,820.72` | `12,051.21 / 14,038.63` |
| **Tile-Only Ratio (`gdn40 / dn`)** | `10.08×` (`P64`) | — | **`44.70×`** (`P64`) | **`44.73×`** (`P64`) | **`34.13× / 34.15×`** (`P64`) | **`36.82× / 36.36×`** (`P64`) |

---

## 2. `SRAM22` 5 ms SPICE & Periphery Supply-Branch Isolation (`25 °C, 1.8 V`)

Unlike `OpenRAM 512×32` (which drifted into mW static current when deselected at `1.8 V` in Stage-0), `SRAM22 512×128m4w8` (`4` macros per `32 KiB` head) passed all `7/7` read checks across `5 ms` standby with completely flat standby current in both TT (`35.35 µW/macro` = `141.41 µW/head`) and `25 °C` FF (`937.32 µW/macro` = `3,749.27 µW/head`), plus `6×` deselected bus-isolation savings (`35.1 → 5.8 pJ/cyc` TT).

Splitting `vdd` into three `0 V` probe rails (`Varr` bitcell devices, `Vpc` bitline-connected devices, `Vper` remaining periphery devices) in [`results/t1c_accel/sram22_diag/diag_{tt,ff}.json`](../../results/t1c_accel/sram22_diag/diag_ff.json) isolates where standby current enters the macro:

| Supply Branch (`25 °C, 1.8 V`, per macro) | `vdd`-Connected Netlist Lines (`diag_*.json`) | TT (`µW`) | Share of TT | FF (`25 °C`, `µW`) | Share of FF |
|---|---:|---:|---:|---:|---:|
| **6T Bitcell Array (`Varr`)** (`special_pfet/nfet`) | `1,294` | `0.017` | `0.05%` | `0.238` | `0.03%` |
| **Bitline Precharge (`Vpc`)** (`bl_/br_/rbl`) | `44` | `0.125` | `0.35%` | `8.214` | `0.88%` |
| **Periphery (`Vper`)** (standard `pfet/nfet`) | `1,790` | **`35.233`** | **`99.60%`** | **`928.846`** | **`99.10%`** |
| **Total per Macro (`4×` per `32 KiB` head)** | `3,128` | **`35.375`** | `100.0%` | **`937.298`** (`26.5×`) | `100.0%` |

**Scope of this diagnosis:** The branch split proves that `99.1%` (FF) / `99.6%` (TT) of standby current enters through the periphery supply branch (`Vper`), while the 6T bitcell array (`Varr`) draws only `0.238 µW/macro` (`0.95 µW/head`) even in `25 °C` FF. Because a supply-branch split measures where current enters (not whether NMOS vs PMOS leakage or static contention inside `Vper` limits the current), this locates the offending subsystem rather than proving the exact internal periphery mechanism. Off-the-shelf `SRAM22` shares a single `vdd` rail and cannot power-gate `Vper` independently of `Varr`.

---

## 3. Matched-Corner Operating-Point Ledger & `1.5×` FF Kill Rule (`P64`, `CG_RET`)

Full sweep (`1–1,000 tok/s`) in [`results/t1c_accel/mqar_operating_point.csv`](../../results/t1c_accel/mqar_operating_point.csv) and [`results/t1c_accel/mqar_operating_point.svg`](../../results/t1c_accel/mqar_operating_point.svg).

*Assumptions & corner provenance:*
1. **Policy (`CG_RET`):** Assumes root clock gating of the head engine between tokens (`0` dynamic engine idle power between tokens; only state memory retention power is charged between tokens). **Idle-power sensitivity (`100 tok/s`, TT, Latch arm):** adding `dn_wake_ctrl` idle shared across 8 heads (`57.7 µW / 8 = 7.21 µW/head` = `0.072 µJ/head-tok`) shifts the latch ratio from `30.18× → ~26×`; omitting root clock gating altogether (`305.8 µW` `dn_cg` idle, `644.8 µW` `gdn40_cg` idle) shifts it to `~5.5×`. The `SRAM22` kill verdict is unaffected either way.
2. **Temperature/voltage corners:** TT head/latch = `tt_025C_1v80` (`25 °C, 1.80 V`), TT SRAM22 = SPICE `tt 25 °C 1.80 V`; FF head = `ff_n40C_1v95` (`-40 °C, 1.95 V`), FF latch retention (`15.42 µW/head`) scaled from TT (`5.05 µW/head`) by the measured Sky130HD FF/TT logic leakage ratio (`3.055×`), FF SRAM22 = SPICE `ff 25 °C 1.80 V` (`3,749.27 µW/head`). **Hot FF (`85–100 °C`) was NOT simulated** — elevated temperature will worsen both leakage arms further (including at `160` and `500 tok/s`). The cross-arm FF column compares `-40 °C` latch with `25 °C` SRAM (conservative direction for the kill check).

| Rate (`tok/s`) | `DN4+Latch` TT / FF (`µJ`) | `GDN40+Latch` TT / FF (`µJ`) | Latch Ratio TT / FF | `DN4+SRAM22` TT / `25 °C` FF (`µJ`) | `GDN40+SRAM22` TT / `25 °C` FF (`µJ`) | Both-SRAM22 Ratio TT / `25 °C` FF | `GDN40+Latch / DN4+SRAM22` (FF) | `1.5×` FF Kill Rule (`25 °C` FF, NOT hot FF) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`10`** (`100 ms`) | `0.88 / 1.98` | `13.24 / 16.33` | `15.08× / 8.27×` | `14.47 / 375.31` | `26.16 / 388.93` | `1.81× / 1.04×` | `0.043×` | **SRAM22 TRIPS**; Latch fails area |
| **`100`** (`10 ms`, primary) | `0.42 / 0.59` | `12.78 / 14.94` | `30.18× / 25.44×` | `1.74 / 37.88` | `13.43 / 51.49` | `7.72× / 1.36×` | **`0.394×`** | **SRAM22 TRIPS (`1.36× < 1.5×`)**; Latch fails area |
| **`160`** (`6.25 ms`) | `0.40 / 0.53` | `12.76 / 14.88` | `31.55× / 28.11×` | `1.21 / 23.82` | `12.90 / 37.43` | `10.66× / 1.57×` | **`0.625×`** | **TRIPS vs Latch (`0.625×`)**; Both-SRAM22 `1.57×` holds at `25 °C` FF only (not hot FF) |
| **`500`** (`2 ms`) | `0.38 / 0.46` | `12.74 / 14.81` | `33.26× / 31.95×` | `0.61 / 7.88` | `12.30 / 21.50` | `20.19× / 2.73×` | `1.879×` | Passes at `25 °C` FF only (hot FF untested; `h8` area still unresolved) |

---

## 4. Honest List of Dropped / Unclosed Items

1. **8-head `256 KiB` `SRAM22` floorplan (`h8`):** Placed in `24.62 mm²` core area (`81.2%` util), ended with **`16` overlapping cells out of `266,381` (`DPL-0033`)** in [`results/t1c_accel/p2/h32/h8_floorplan_dpl_summary.txt`](../../results/t1c_accel/p2/h32/h8_floorplan_dpl_summary.txt). Stopped per closure plan — reported honestly as **not legal, area gate unresolved**.
2. **Single-head `32 KiB` macro PnR (`h1`):** Not routed within the `23:00Z` cutoff; not required for the kill verdict.
3. **ASAP7 7 nm pair:** Stopped after Stage-0/global-route (`5_1_grt.odb`) at the `23:00Z` cutoff. **No 7 nm logic or memory claim is made.**
4. **`OpenRAM 512×32` retention claim:** Dropped in Stage-0 after 5 ms SPICE showed idle bitline drift into mW static current at `1.8 V`.
5. **`gdn40_cg` full-trace anchors & SAIF-vs-VCD `xchk`:** Skipped to protect the `01:00Z` pull / `02:00Z` stop deadline. Covered by `32 × 8`-step GL `P64`/`P128` (`0` mismatches), `latchchk` (`0.000%` delta on `852,267` pins), and pre/routed 4-state X-prop (`29,083` / `16,595` cycles, `0` X/Z, `0` mismatches); `M10b-route-v2` full-trace anchors bounded prefix power bias at `+1.88%..+2.05%`.
6. **Hot FF (`85–100 °C`) & multi-corner STA:** Not run; timing closure is TT-only (`tt_025C_1v80`) and SRAM22 FF is `25 °C` FF.
7. **Pre-existing manifests untouched:** `results/t1b_body_and_icg/manifest.json` verified `0` path leaks and `0` files >5 MB.
