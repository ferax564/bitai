# T1-C Scope & Execution Plan — Associative-Memory Accelerator for Sequence Models

**Date:** 2026-12-07 *(updated after `T1-B` Fable 5.2 + AGY `gemini-4-neon-xhigh` audits)* · **Status:** **APPROVED — READY FOR STAGE-0 LAUNCH AFTER WAVE 1 PUSH**
**Target Paper Framing:** **Multiplier-Free, Bit-Exact `O(1)`-State Associative-Memory Accelerator for Sequence Models** *(NOT an edge-sensing / IoT / ECG application paper)*.
**Expected Readiness Lift:** **`8.3–8.4 / 10`** (audited post-`T1-B` baseline: Fable `8.3`, AGY Neon-XHigh `8.4`) → **`9.2–9.5 / 10`** with credible SPICE-characterized banked SRAM + symmetric low-ICG head closure + ASAP7 replication (**`~9.0`** if advanced-node SRAM stays proxy/logic-portability only; `10/10` requires measured shuttle silicon).

---

## 1. Strategic Positioning (Why Sequence Models, Not Edge Sensing)

Four empirical edge-sensing screens (`T1-A` MIT-BIH ECG + CASAS Stage-0; `T1-A2` ORNL ROAD CAN-Bus, AMI Wearable Slot-Memory, Intel Lab 54-Mote IoT) — all independently audited by Astra and Fable 5.2 — established the exact two-axis operating boundary of `DN4`:

1. **Retention knee (`4.60 events/s`):** At `M10b-route-v2`'s Sky130HD 1-head anchors (`E_step = 1,188.1 nJ`, `P_ret = 5.465 µW`), active step power equals retention at `5.465 µW ÷ 1,188.1 nJ = 4.60 events/s`. Below ~5 Hz (Wearable `0.26/s`, IoT `0.40/s`), 32 KiB latch retention is `89–94%` of total energy and collapses DN4 toward parity with event-driven GDN-40.
2. **Non-tabular / open-vocabulary key space:** Above the retention knee, single-channel waveforms (ECG `11.5/s`) are won by a tiny event-driven GRU (`GRU-ED32/64`), and fixed enumerable ID sets (CAN `106 arb_id`s → `848 B` register file at `0.177 µW`, `~29,600×` cheaper) are trivially solved by an explicit table.

**Conclusion:** `DN4`'s genuine, reviewer-proof advantage is as a **content-addressed / open-vocabulary associative-memory accelerator for sequence models** (represented by quality-matched `MQAR` `P64/P128` at `99.97% / 95.41%`, where neither a small GRU nor a fixed-ID register file works, and where `DN4` beats `GDN-40` by `23.6×` head-step / `4.10–5.67×` whole-model in `M10b-route-v2`). `T1-C` closes the remaining physical-implementation gaps identified by both auditors — without wasting VM hours chasing edge-sensor datasets.

---

## 2. Four Execution Pillars (Strictly Isolated under `rtl_xrac/t1c_banked_wake/` & `results/t1c_accel/`)

Frozen directories (`rtl_xrac/dn_v2/`, `rtl_xrac/t1b_body_icg/`, `results/m10b_route_v2/`, `results/t1a_*`, `results/t1a2_*`) will **never** be modified.

### Pillar 1 — Full Banked 32 KiB SRAM Hierarchy on Sky130HD (Area + Retention Closure)
Addresses Astra/Fable Gap #5 (`~108 mm²` extrapolated standard-cell latch array for 8 heads = `256 KiB`, plus unmodeled upstream bus toggling of `8.04 pJ/cycle` on deselected slices).
- **Macro characterization (real SPICE, no uncharacterized analytical Liberty):**
  - Run OpenRAM's `ngspice` characterizer on a port- and width-correct Sky130HD 6T SRAM bank (target organization: `2 KiB` or `4 KiB` banks, `8–16` banks per `32 KiB` head, matching the 32-bit/128-bit beat width without bank conflicts).
  - Verify PVT provenance, units, read/write/deselect/leakage tables, and cross-check against a published Sky130 / 130 nm 6T SRAM macro of similar organization.
  - Evaluate retention both at nominal `1.8 V` and (if supported by PDK characterization) low-voltage data-retention standby (`V_ret` sensitivity row, clearly labeled).
- **Routed 1-head banked controller + 8-head floorplan:**
  - Route one complete **full-capacity `32 KiB` head** (`dn_cg` + real SRAM banks or 32-slice bank hierarchy + address decode + **operand isolation** clamping deselected bank inputs + root/bank ICGs + readout mux) on Sky130HD (`0` DRC, `≥ 25 MHz` setup/hold, OpenRCX SPEF).
  - Place/floorplan the complete **8-head (`256 KiB`) compute + resident-state subsystem** to verify top-level area, routing congestion, and clock/wake fanout.
  - Drive four gate-level SAIF traces: **selected active**, **deselected-but-bus-toggling** (directly measuring isolation effectiveness), **all-idle (`CG_RET` & `ALWAYS_ON`)**, and **wake**.

### Pillar 2 — `ASAP7` 7 nm Second-Node Replication (FinFET Leakage & Portability)
Addresses Gap #6 (single 130 nm PDK where logic leakage is negligible).
- Pin exact ORFS container digest and ASAP7 views; **audit FakeRAM views in the first 2 hours** (treat FakeRAM strictly as a floorplanning/congestion proxy, never as real 7 nm retention leakage; skip uncalibrated CACTI models).
- Route paired **`dn_cg` vs `gdn40_cg`** (and `xrac_tile_i8` / `int8_tile` body tiles if within the 72 h budget) on ASAP7 at matched voltage, corner(s), and service deadline, with **2 placement seeds**.
- Require `0` DRC, nonnegative setup/hold at declared target frequency (report achievable `f_max` separately), `0` gate-level/X-prop mismatches, `≥ 95%` SAIF coverage, and `≤ 1%` equal-coverage SAIF-vs-VCD discrepancy.
- Explicitly separate **logic-portability claims** (FinFET active + logic leakage ranking) from **quantitative SRAM retention claims** (if no real 7 nm transistor-characterized SRAM macro is available, label ASAP7 memory as sensitivity only).

### Pillar 3 — Synthesized `di = 17` Wake & `n·Δλ` Controller Path (Closing the Software-Only Caveat)
Addresses the P1 finding across `T1-A` and `T1-A2` (`di = 17` existed only in the patched Python tile, not in routed RTL).
- In the isolated `rtl_xrac/t1c_banked_wake/` copy, add the `di = 17` (`Δλ = −128`) ROM entry plus the multiplier-free elapsed-tick wake controller:
  - shift-subtract `λ ← max(λ − (n << 7), INT32_MIN)`,
  - `dead_rule` valid-bit clear,
  - explicit gap-counter width + timer-wrap handling,
  - root ICG enable handshake + wake latency cycles.
- Synthesize and route the wake controller on Sky130HD (`0` DRC, `≥ 25 MHz`, zero `$mul`/`$div` audit).
- Run gate-level + 4-state `iverilog`/`vvp` X-prop replay exercising: dense bursts, multi-thousand-tick silent gaps, exponent rescales, idle state death, and timer wrap (`0` mismatches vs software golden model, `0` X/Z cycles).
- Measure real extracted wake/timer/ICG energy and latency (replacing T1-A's modeled 100/400-cell estimates).

### Pillar 4 — Sequence-Model MQAR Operating-Point Figure & Regime Analysis
Produces the centerpiece systems figure combining `T1-B` (routed bodies + real RTL head ICG) and `T1-C` (banked SRAM + ASAP7 + wake controller):
- **Primary positive region:** Quality-matched `MQAR` (`P64` & `P128`, `C128` vs `H128`, native and common-body, `CG_RET` and `ALWAYS_ON`) plotted across **token/event arrival rate (`0.1` to `10,000 tok/s`)**, **query rate**, and **retention/memory corner (`min / typ / max`)**, showing:
  1. Whole-model energy ratio (`GDN-40 / DN4`),
  2. Retention share of DN4 energy & exact measured retention knee `f_knee = P_ret / E_step`,
  3. Real-time latency / deadline feasibility boundaries.
- **Empirical boundary points placed directly on the plot:** All 4 audited screens (`T1-A` ECG `11.5/s`, `T1-A2` Wearable `0.26/s`, `T1-A2` IoT `0.40/s`, `T1-A2` CAN `2,391/s`) explicitly annotated with *why* each falls outside the win zone (single-channel RNN, retention floor, or fixed-ID register file), with any untested open-vocabulary streaming region clearly labeled as a **model prediction**.

---

## 3. Quantitative Go / No-Go Criteria (Including Exact Retention-Floor Threshold)

### Stage 0 — Fast Kill / Pivot Gate (First `≤ 4 h` on 1 `--type large` VM, before any long routes)
| Check | Time Cap | PASS | FAIL Action |
|---|---|---|---|
| **S0.1 OpenRAM `ngspice` single-arc check** | `≤ 2 h` | 1 bank read/write/leakage arc converges cleanly with physical PVT units & matches published 130 nm 6T SRAM order-of-magnitude | Macro characterization too slow or unphysical → **Pivot:** keep Sky130HD latch-banked controller + sensitivity bounds; do not claim characterized SRAM |
| **S0.2 ASAP7 view, CTS ICG-grouping & DN synth/place check** | `≤ 2 h` | Pinned ORFS ASAP7 views verified; `dn_cg` synthesizes and places cleanly (`≤ 2 h`); FakeRAM status documented; **CTS ICG-grouping recipe** (testing `-sink_clustering_enable` off / coarser `-sink_clustering_size` / `-dont_touch` so ICGs stay `~70–500`, NOT `10k/24k`!) + symmetric `POST_CTS_REPAIR=1` + `report_check_types -max_slew -max_capacitance -max_fanout -violators` verified | ASAP7 broken or views invalid → **Abort ASAP7**; cap at single-node Sky130HD (`≤ 8.7/10`) |

### Retention-Floor Go / No-Go Criterion — *How Far Must the Retention Floor Drop to Matter?*

From `M10b-route-v2` (and `T1-B` `dn_cg` active step `786 nJ` vs `1,188.1 nJ` ungated), 1 head (`32 KiB`) currently costs **`P_ret = 5.465 µW`** retained (`43.72 µW` across 8 heads), setting the retention knee at **`f_knee = 4.60 tok/s`** (ungated) / **`6.95 tok/s`** (`dn_cg` `786 nJ`). At interactive/paused sequence-model rates (`1 tok/s`), retention currently consumes **`82–87%`** of DN4 head energy; at `10 tok/s`, **`31.5–41.0%`**.

| Tier | 1-Head (`32 KiB`) Retention Target | Drop vs Current `5.465 µW` | Resulting Knee `f_knee` | Retention Share @ `10 tok/s` / `1 tok/s` | Paper Claim Authorized |
|---|---|---|---|---|---|
| **GO (Retention-Floor Win)** | **`≤ 1.19 µW / head`** (`≤ 9.5 µW` / 8 heads; `≤ 0.037 nW/B`) | **`≥ 4.6×` drop** | **`≤ 1.0–1.5 tok/s`** | `< 11–13%` @ `10 tok/s` · `≤ 50–60%` @ `1 tok/s` | **Claim BOTH area closure AND low-duty/interactive sequence persistence** (`≥ 2.5×` win down to `1 tok/s` pauses) |
| **STRETCH (Sub-Hz Persistence)** | **`≤ 0.30 µW / head`** (`≤ 2.4 µW` / 8 heads; e.g., `V_ret` sleep rail) | **`≥ 18×` drop** | **`≤ 0.25–0.38 tok/s`** | `< 3–4%` @ `10 tok/s` · `< 20–28%` @ `1 tok/s` | **Claim multi-second bursty pause persistence** without retention penalty |
| **PIVOT (Area-Only Closure — Honest Retention Limit)** | **`> 1.19 µW / head`** (likely at full `1.8 V` Sky130 6T SRAM or ASAP7 7 nm FinFET) | `< 4.6×` drop (or higher than latches) | `> 1.5 tok/s` | Measured directly on plot | **DROP the retention-floor reduction claim.** Frame `T1-C` honestly as **area closure (`≤ 25 mm²`) + high-rate sequence-model accelerator (`f ≥ 10–100+ tok/s`)** where active `23–29×` step efficiency dominates |
| **NO-GO / KILL** | Retention degrades active MQAR (`P64`/`P128`) native whole-model win below **`1.5×`** at worst credible corner, OR 8-head area exceeds **`25 mm²`** | Fails viability | — | — | **KILL the banked-SRAM subsystem claim**; publish honest negative + retain `T1-B` routed core result |

### Final Milestone Pass Gates (`C1–C4`, Updated Against `T1-B` Audits)
| Gate | Quantitative Requirement | Fallback / Kill Rule |
|---|---|---|
| **C1 — Physical Closure & Electrical/X-Prop Cleanliness** | `0` DRC, nonnegative setup/hold AND **zero `max_slew`/`max_capacitance`/`max_fanout` electrical DRC violations** (fixing `T1-B`'s `dn_cg` `31.283 ns` slew gap via symmetric `POST_CTS_REPAIR=1` + CTS ICG-grouping on **both** `dn_cg` and `gdn40_cg` on Sky130HD & ASAP7, 2 ASAP7 seeds), OpenRCX SPEF, `≥ 95%` SAIF coverage, **`≤ 1%` equal-coverage SAIF-vs-VCD on BOTH heads (closing `gdn40_cg` gap)**, **`0` X/Z cycles on pre-CTS netlists with true transparent-low latch model (`$fflush` enabled)**, and `if (cen && top->rst_n)` in `tb_gdn_v2.cpp`. Report realized share of ideal gating savings on both heads (target: equal-effort parity within `15 pp`). | Any DRC/timing/electrical-DRC failure blocks promotion of that block |
| **C2 — Area & Bank Isolation** | Complete 8-head (`256 KiB`) Sky130HD compute + resident-state subsystem **`≤ 25 mm²`** (vs `108 mm²` latch extrapolation); deselected-bank toggling power verified under operand isolation + ICG | `> 25 mm²` → report exact floorplan area honestly, drop compact-footprint claim |
| **C3 — Whole-Model MQAR Energy (`P64` & `P128`, Aligned with `T1-B` Bodies)** | Using `T1-B` frozen ungated bodies + `T1-C` banked memory + symmetric low-ICG heads: **native `CG_RET` `≥ 2.5×`** nominal / **`≥ 1.5×`** worst credible corner; **common-body `matched_xrac ≥ 2.0×`** and **`matched_int8 ≥ 1.8×` (floor `1.5×`)** with frozen ungated bodies (or **`≥ 2.5×`** if optional gated-body stretch runs); **`≥ 5×`** ASAP7 head-step win & **`≥ 2.5×`** ASAP7 native whole-model win. Co-report all 3 gating rows (measured, equal-efficiency/ideal-heads, all-blocks-ideal) + `ALWAYS_ON`. | ASAP7 `< 2.0×` → single-node Sky130HD claim (`~8.7/10`); Sky130HD native `< 2.0×` → head-only claim (`~8.3/10`) |
| **C4 — Synthesized Wake Exactness & Hygiene** | `0` gate-level & X-prop mismatches on synthesized `di=17` wake controller across bursts/gaps/death/wrap; full manifest verification (all JSONs stamped, `0` `.pt`/`.spef`/`.def`/home-path leaks) | Any mismatch or leak is a P0 blocker |

---

## 4. Execution Schedule, Dependencies & VM Discipline

- **Prerequisites (must finish first):**
  1. `T1-B` finishes on `bx_tqy25527` and VM is stopped & absent from `boat list`.
  2. Parallel read-only **Fable 5.2 + Astra** forensic audits of `T1-B` pass and local fixes are applied.
  3. Wave 1 (`T1-A2` + `T1-B` + this `T1-C` plan) is merged & pushed cleanly to `origin/main`.
  4. **Explicit project approval** to launch `T1-C`.
- **Compute Budget:** 1 `--type large` boat VM (`8 vCPU / 16 GB`, never `xlarge`; total active fleet strictly `≤ 3` VMs).
  - Stage 0 kill/pivot checks: `≤ 4 h`.
  - Full run (Pillar 1 + Pillar 2 + Pillar 3 + Pillar 4): target `36–48 h`, hard stop `72 h` (run heavy OpenROAD routes strictly solo, 4 threads, with swap headroom, to prevent OOM kills).
- **Post-Run Audit:** Stop `T1-C` VM, confirm absence via `boat list`, verify manifest locally, then run independent parallel read-only **Fable 5.2 + Astra** forensic audits before any commit/push.
