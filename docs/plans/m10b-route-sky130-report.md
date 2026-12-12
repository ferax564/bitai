# M10b-route: Sky130HD post-route closure of the DN4 vs GDN head engines, plus a whole-model MQAR energy ledger

**Date:** 2026-12-02 → 2026-12-04 · **VM:** one boat.dev `large` (8 vCPU / 16 GB), `m10b-route-sky130`. `leonsim-orch` was not touched. **No local EDA or simulation:** every Verilator, Yosys, OpenROAD and OpenSTA run happened on the VM. Code is in `rtl_xrac/dn_v2/`; evidence is in `results/m10b_route/`: `summary.json`, `report_tables.md`, `power/*.json`, `pnr/`, `sta/`, `synth/`, `logs/`, `manifest.json`.

## 0. Verdicts (pre-registered gates, evaluated verbatim)

| gate | criterion | measured | verdict |
|---|---|---|---|
| **R1** bit-exactness | 0 mismatches on all 6 `.npz` archives, in Verilator RTL **and** on the post-route gate-level netlist; DN has 0 `$mul/$macc/$div` | **RTL:** 9 runs (3 tiles × 3 archives), **0 mismatches** on every field: y, logical state, physical state, pending regs, beats, read/write address digests, bank enables, drain, flushed state, and the dense-vs-sparse control. The width-audit assertion never fired. **Gate-level:** DN full windows P64 + P128 + directed, **0 mismatches**. GDN-40 and GDN-8 full `directed_gdn_edge` (identity window, up-shift, drain), **0 mismatches**. GDN trained archives: **32 traces × the first 8 steps** each (256 of 8,192 / 12,288 head-steps per archive per tile), **0 mismatches** on replayed steps (drain/flush comparisons are **skipped**, i.e., 0 comparisons performed, on truncated traces). **v1 provenance defect:** `logs/gl_gdn8_P64.log` ended in `StopIteration` during shard merge; `gdn8\|H128_s0_P64` lacks a logged merge transcript and will be cleanly regenerated in v2. DN: 0 `$mul/$macc/$div/$mod` in the coarse stat and 0 generic arithmetic cells in the routed netlist. | **PARTIAL** (`R1.pass = false` in `summary.json`). Everything replayed is exact, but the frozen "full trained GDN windows at gate level" clause was **not met** (§5) |
| **R2** physical closure | 0 DRC; setup and hold ≥ 0 at 25 MHz on all three tiles; SPEF; SAIF >95 % annotated, 0 X mismatches | **DN:** DRC 0, setup **−0.82 ns** (f_max **24.50 MHz**), hold +0.100 ns. **GDN-40:** setup +1.30 ns (f_max 25.84 MHz), hold +0.098 ns, but **DRC 2**. **GDN-8:** setup **−1.56 ns** (f_max **24.06 MHz**), hold +0.107 ns, **DRC 4**. OpenRCX SPEF exists for all three. SAIF annotation is 99.71–99.80 % of pins. All gate-level replays ran in 2-state Verilator with random initial state (`+verilator+rand+reset+2`); **4-state X-propagation is untested**. | **FAIL** at the 25 MHz primary. All three tiles close **timing** at 20 MHz (setup +8.4 to +11.3 ns), but GDN-40/8 retain 2/4 pin-edge DRC violations until re-routed. |
| **R3** head-step energy | ≥ 2.5× lower DN head-step energy (logic + clock + characterized state memory) at 25 MHz | DN **1.188 / 1.221 µJ**, GDN-40 **27.23 / 27.25 µJ** per head-step (P64 / P128). Ratio: **22.9× / 22.3×** (GDN-8: 47.4× / 46.1×), using sampled GDN SAIF watts × full RTL cycles. | **PASS** (deviated GDN sampling protocol) |
| **R4** whole-model MQAR energy at 10 ms/token | ≥ 2.0× robust across memory sensitivity → headline | H128 / C128 E/token at 10 ms, CG_RET: **5.55×** (P64) / **5.53×** (P128) at 1× memory. **Minimum over declared memory 0.5× / 1× / 2× + analytical macro scenarios: 4.05×** | **HEADLINE PASS** (conditional on `CG_RET` + modeled body). Read alongside §6: ALWAYS_ON gives **1.98×** (fails 2.0×), and matched H128 / C128 bodies give **3.13× / 4.78×** |

**One-line summary.** In the post-route head energy (R3 PASS, 22–23×) and in the estimated whole-model energy (R4 HEADLINE PASS, 4.05× declared-scenario minimum, 3.13× matched H128 body), DN beats the deployed lookahead GDN by a wide margin under `CG_RET`. The physical gate R2 **fails at 25 MHz**: DN and GDN-8 miss setup by 0.8 and 1.6 ns; GDN-40 has 2 and GDN-8 has 4 pin-adjacent DRC violations. Gate-level replay of the trained GDN windows was **sampled**, not full, and `gdn8|H128_s0_P64` has an unlogged shard-merge recovery. All gaps are audited in `docs/plans/{astra,fable}-review-m10b-route-2026-12-04.md` and targeted in a bounded `M10b-route-v2` closure pass.

## 1. Step 0: toolchain and the SRAM Liberty audit

- **Tools:** oss-cad-suite (Verilator 5.055 with native `--trace-saif`, Yosys 0.71 with the yosys-slang frontend). OpenROAD came from the `openroad/orfs` image; its sky130hd Liberty and tech LEF are SHA-256 identical to the ORFS-master files used for synthesis. Standalone OpenSTA 3.2.0 was used because OpenROAD's embedded STA lacks `read_saif` and `read_vcd`, the same setup as M2/M6. The litex-hub OpenROAD (`f12e2f47`) used in M2/M6 was OOM-killed in TritonRoute (>12.6 GB RSS), so every block was placed and routed with the ORFS-image build.
- **SAIF toy smoke test** (`saif_smoke.sh`, logs in `logs/saif_smoke_*`): a Sky130 counter netlist, simulated gate-level in Verilator with `--trace-underscore`, then read by OpenSTA with `read_saif -scope TOP/toy`. Result: 0 unannotated pins, and SAIF vs VCD total power 7.4349 vs 7.4341 µW.
- **SRAM macro audit** (`sram_liberty_audit.json`, with SHA-256 of every Liberty, LEF, GDS, Verilog and log file): **both** VLSIDA macros (`sky130_sram_2kbyte_1rw1r_32x512_8` and `1kbyte_32x256_8`) were written by OpenRAM with *"Characterization is disabled (using analytical delay models)"*.
  - `clk0` `internal_power` is **one identical scalar** for read, write and **deselected** (13.8084 for the 2 KiB macro, 9.5895 for the 1 KiB).
  - Leakage (17.7 µW / 9.5 µW) is an analytical estimate.
  - The clock-to-output delays (0.38–0.53 ns) are analytical Elmore values.
  - **Decision under the pre-registered rule:** this is not credible as primary memory. The macro appears **only as a labelled sensitivity** (§6).
- **Primary state memory:** `latch_bank_slice.sv`, a 32-bit × 64-word sub-array built from per-word ICGs (integrated clock-gating cells) and D-latches, with slice-level write and read clock gating and a registered read (the same 1-cycle contract the testbenches model).
  - Routed in the same flow: 0 DRC, 0.105 mm² core.
  - Characterized with gate-level SAIF while replaying **real recorded SRAM streams** from the DN and GDN-40 RTL runs (400k cycles each). 18,555 of 18,555 pins were annotated and there were 0 read mismatches.
  - Per 32-bit access: **read 10.8 pJ (DN traffic) / 11.0 pJ (GDN traffic)**, **write 142 / 144 pJ**. Idle cycle 8.0 pJ. Leakage 40.3 nW per 2 Kbit sub-array.
  - Organization: a 2048×32 bank is 32 operand-isolated sub-arrays, a beat touches 4 banks, one head is 128 sub-arrays (32 KiB), and the 8 resident heads total 1024 sub-arrays (256 KiB, **41 µW** retention).
  - A 256-word slice was tried first. Its global route did not converge with generic placement, which is a known problem for latch arrays. The 64-word sub-array is the honest substitute, and a monolithic bank would have longer bitlines, so treat the per-access energy as a lower bound. The 0.5× / 2× sensitivity covers this.

## 2. Step 1: frozen finite-width RTL (`rtl_xrac/dn_v2/`)

- **`dn_head_tile_v2.sv`** follows the exact `dn_unbuf_b16` operation order (Astra P1):
  - B_h==0 → CANON; otherwise a sat32 decay; the dead rule uses an 18-bit compare of 4·B_h against 1<<−e, clamped at 17. On death: B_h=0, CANON, and the 128-bit valid register is cleared.
  - Invalid rows are never read and always mask to 0. The testbench fills the SRAM with stale garbage, including −32768, before every sequence.
  - Pass 1 builds per-column extrema `cmin/cmax` (2 × 128 × 16 b = 512 B).
  - Wide arithmetic: 52-bit CSD scaling, 40-bit δ′, 48-bit candidate.
  - If cand ≤ 16384, pass 2 updates the K rows and then reads q\k. Otherwise it does one fused whole-head pass with rs(·, nbits_over+6) and λ += sh<<16.
  - Pipelines: a 5-stage ERR stage, a 2-stage YOUT, and registered RMW write data (R at 2b, W at 2b+5).
  - **0 multipliers / dividers**, confirmed in the coarse stat and the routed netlist.
  - Reset clears valid, B_h and λ; there is no SRAM clear on DN.
- **`gdn_head_tile_v2.sv`** implements `gdn_la_i16`. One RTL serves both variants through the parameter `NMUL_PER_LANE`:
  - **5 → 40 multipliers** (coarse: 8 × {32, 33, 34, 50, 52}-bit `$mul`) and **1 → 8 shared 18×34 multipliers** (`gdn_head_tile_v2_m8`, 8 × `$mul_52`).
  - Frozen signed widths: r 16, α/β 18, products 35 / 52, acck/accq/corr **44**, err 34, β·err **52**, u 34, x = rs(ku, 14+E) 34, bound 41, y 48. This covers the synthetic 39-bit β·err and 36-bit ku, and a simulation audit flags any truncation (0 hits on every trace).
  - The beat engine uses offset schedules with operand prefetch. Every op runs one cycle after its counter, and the 128:1 and 16:1 operand muxes are registered. The |u| and |md| maxima are pairwise trees over registered magnitudes.
  - Zero-init: an explicit **CLEAR pass of 2048 write beats once per head-sequence**, charged in the ledger. The testbench pre-fills the SRAM with garbage to prove it.
  - `beats_rw[t=0] = (2048, 0)` stays bit-exact. Drain is (2048, 2048) iff a pending update remains, else (0, 0).
  - A quasi-static debug port reads the pending registers. It shares the KU operand mux and has a timing false path, since it is read only while idle.

## 3. Step 2: Verilator RTL co-simulation (`verilator_rtl_summary.json`)

| tile | archive | head-steps | RTL cycles | cycles / head-step | mismatches (all fields) |
|---|---|---|---|---|---|
| DN | C128 P64 / P128 / directed | 8,192 / 12,288 / 192 | 5,085,810 / 7,840,767 / 91,437 | **620.8 / 638.1** | 0 / 0 / 0 |
| GDN-40 | H128 P64 / P128 / directed | 8,192 / 12,288 / 240 | 51,273,864 / 76,845,192 / 1,001,983 | **6,259 / 6,254** | 0 / 0 / 0 |
| GDN-8 | H128 P64 / P128 / directed | 8,192 / 12,288 / 240 | 118,505,512 / 177,627,176 / 2,470,233 | **14,466 / 14,455** | 0 / 0 / 0 |

The GDN figures include the CLEAR pass (65,536 write beats per archive) and the drain (65,536 R + 65,536 W). The dense-vs-sparse control (`dn_dense_b16` digests vs the RTL) showed 0 mismatches. These **actual RTL cycle counts replace M10b-pre's provisional model**: GDN-40 / DN = **10.1×** cycles per head-step, where the model had 12.3×.

## 4. Step 3: Sky130HD post-route closure (matched flow, `pnr/`, `sta/`)

Settings: same Yosys recipe (slang; Booth `$mul`; ORFS dont_use), TT 1.8 V / 25 °C, 40 ns clock, 0.25 ns uncertainty, I/O delay 0.2 T, `buf_2` driver, 0.01 pF load, utilization 25 % (all three tiles), density 0.4, met1–met5 with clocks on met3–met5, ORFS PDN and tracks. The flow ran CTS (propagated clock) → setup + hold repair → global route → repair → TritonRoute → OpenRCX → OpenSTA.

| tile | synth cells / area | routed cells | die mm² | CTS buffers | wire (m) | DRC | setup @10 / 20 / 25 MHz (ns) | hold (ns) | f_max |
|---|---|---|---|---|---|---|---|---|---|
| DN | 103,381 / 1.00 mm² | 115,030 | 4.08 | 4,515 | 6.98 | **0** | +55.4 / +9.2 / **−0.82** | +0.100 | **24.50 MHz** |
| GDN-40 | 186,972 / 1.96 mm² | 211,568 | 7.93 | 9,649 | 13.80 | **2** | +49.4 / +11.3 / **+1.30** | +0.098 | **25.84 MHz** |
| GDN-8 | 146,697 / 1.67 mm² | 169,347 | 6.78 | 9,184 | 12.28 | **4** | +49.6 / +8.4 / **−1.56** | +0.107 | **24.06 MHz** |
| latch slice | 3,367 / 0.042 mm² | 5,315 | 0.12 | 169 | 0.28 | 0 | latch borrowing, ≥ 0 | +0.188 | n/a |

Macro-inclusive area (latch memory at the routed 0.105 mm² per 64×32 sub-array):
- one head (32 KiB) = **13.5 mm²**
- 8 heads (256 KiB) = **108 mm²**

The state memory dominates either engine's area.

**Why R2 fails, and the fixes, which were not run because of the 16 GB / time budget:**
- **DN, −0.82 ns:** the candidate reduction is still a *serial* 8-lane 48-bit compare chain (`cand_r → candmax`). Fix: the same pairwise tree plus a register stage already applied to `bmax`, `mu` and `mxd`.
- **GDN-8, −1.56 ns:** `nb_d` → the shared-multiplier operand select → 18×34 multiply → round-shift (14+pE) → `ku_r`. Fix: register the shared product before the shift.
- **2 + 4 DRC:** met3 spacing between the `clk` pin and neighbouring I/O pins at the die edge, from a 0.5 µm pin pitch. The slice showed the same 4 violations and went to 0 with `PIN_MIN_DIST=4`.

Each fix costs a full re-synthesis, re-route, and fresh gate-level replay + SAIF power measurement (`M10b-route-v2`). That is roughly 6 h per GDN route, and only two TritonRoute jobs fit in 16 GB: three OOM kills and one VM hang happened during this milestone.

## 5. Step 4: post-route gate-level replay and SAIF power

- **Simulation model:** the routed netlist is flattened against the Liberty cell functions (`flatten_gl.ys`; ICGs from `sky130_icg_models.v`), giving one module in which every routed net keeps its name. It is built in Verilator `-O3` with `--trace-saif --trace-underscore` and run with `+verilator+rand+reset+2`. The SAIF is then rewritten (`saif_pinscope.py`) so that flattened `cell.PIN` aliases resolve as instance pins.
- **Annotation coverage:** DN 418,280 / 419,368 (99.74 %), GDN-40 99.80 %, GDN-8 99.71 %. Only the outputs of CTS `clkload*` dummy loads are unannotated.
- **SAIF writer vs pin-scoping cross-check:** on the first 1,000 cycles of DN P64, the **unrescoped** flat SAIF (`power/xchk_saif.rpt`) gives 43.867 mW and the unrescoped flat VCD (`power/xchk_vcd.rpt`) gives 43.814 mW (**0.12 %** difference), but **both leave 221,524 / 419,368 pins unannotated (47.2 % coverage)** — this validates the Verilator SAIF writer, **not** the production pin-scoping pass. Applying `saif_pinscope.py` (`power/xchk_saif_pin.rpt`, 418,280 / 419,368 = **99.74 %** coverage) yields **42.920 mW** (**−2.16 %** total, **−14.8 %** combinational, clock unchanged at 18.205 mW). An equal-coverage pin-level SAIF-vs-VCD check is scheduled for `M10b-route-v2`.
- **Speed:** the flat gate-level model runs at about **100–470 cycles/s**. A full GDN window is 51–178 M cycles, which works out to **≈ 240–700 core-hours per window per tile**. That is infeasible on this VM.
  - DN full windows were replayed in 3 independent head-trace shards with the SAIFs merged (`gl_shards.sh`, `merge_saif.py`); **nothing was truncated**.
  - For GDN, the full `directed_gdn_edge` archive ran. The trained archives ran as **all 32 head-traces × the first 8 steps** from reset: 256 head-steps per archive, covering every layer, head and sequence, with per-step bit-exact checks. Drain and flush comparisons are **skipped** (0 comparisons performed) on truncated traces; they are covered by the full directed run and by RTL. **v1 provenance defect:** `logs/gl_gdn8_P64.log` crashed with `StopIteration` during shard-JSON merge, so `gdn8|H128_s0_P64` lacks a logged merge transcript and will be regenerated cleanly in v2.
  - GDN energy = sample-window power × the exact full-window RTL duration (energy per cycle). The sample is 2.2–3.4 % of the cycles, and CLEAR + drain represent **11.38 % (GDN-40) / 9.94 % (GDN-8)** of sampled P64 cycles versus **0.38 % / 0.33 %** in the full window (plus t=0 is weighted 1/8 vs 1/256–1/384). Both auditors note this likely *understates* steady-state GDN watts (conservative for DN; idle-floor reweighting nudges GDN-40 from 103.7 to ~107.5 mW and R3 from 22.9× to ~23.7×), but measuring steady-state anchors separately is deferred to `M10b-route-v2`.
  - **This deviates from the frozen "no truncation" instruction.** It is declared here as the R1 PARTIAL verdict (`R1.pass = false`), and it is the first threat to validity.

| tile | window | power @25 MHz (W) | sequential / combinational / clock (W) | leakage | idle, clock running (W) |
|---|---|---|---|---|---|
| DN | P64 full / P128 full | **0.04325 / 0.04330** | 0.0193 / 0.0057 / 0.0182 | 0.42 µW | **0.0370** |
| GDN-40 | P64 / P128 sample | **0.1037 / 0.1038** | 0.0380 / 0.0292 / 0.0365 | 0.81 µW | **0.0728** |
| GDN-8 | P64 / P128 sample | **0.0952 / 0.0952** | 0.0376 / 0.0226 / 0.0351 | 0.71 µW | **0.0714** |

Both engines are clock-dominated: ungated scratch registers (DN ~16.6k flops, GDN ~30k) plus a ~4.5k–9.6k-buffer clock tree. Idle power with the clock running is 70–86 % of active power. Neither design has internal clock gating, so the flow is matched.

**Head-step energy ledger.** Tile energy is extracted from SPEF + SAIF; memory is the characterized slice × 4 banks per beat.

| design | P | tile nJ | state memory nJ | 32 KiB leakage nJ | **total nJ / head-step** |
|---|---|---|---|---|---|
| DN | 64 / 128 | 1,074 / 1,105 | 114.3 / 116.2 | 0.13 | **1,188 / 1,221** |
| GDN-40 | 64 / 128 | 25,962 / 25,976 | 1,271 / 1,269 | 1.29 | **27,234 / 27,247** |
| GDN-8 | 64 / 128 | 55,105 / 55,063 | 1,271 / 1,269 | 2.98 | **56,379 / 56,335** |

40-mul vs 8-mul trade-off, measured rather than tuned:
- 8 multipliers save **0.29 mm² of synthesized logic** (−14.7 %).
- They cost **2.31× the cycles** and **2.07× the head-step energy**, because the ungated clock runs 2.3× longer.
- And they **miss the 5 ms/token deadline** (§6).

## 6. Step 5: whole-model batch-1 MQAR ledger (`whole_model_mqar_ledger.py`, `power/whole_model_ledger.json`)

**Scope.** The model is d=256, L=4, H=2, d_k=128 with 2.51M parameters; both arms have identical matrix shapes. 8 head-steps per token run on one time-multiplexed engine.

**Tags.** State engine = **extracted**; state memory = **characterized** (charged once, including GDN's CLEAR and drain beats). The surrounding layers are **modeled**:
- Per-MAC energies come from the M5A sky130hd post-placement VCD power: `xrac_tile_i8` 16.96 pJ for the ternary C128 body, `int8_tile` 30.68 pJ for H128.
- The body runs on 4 × L16 tiles (64 lanes) for both arms.
- Weight fetch and activation buffers are bits × characterized per-bit slice energy, at 2 b/param (C128) vs 8 b/param (H128).
- Weight retention leakage is bits × characterized per-bit leakage.
- Context switching is 175 bits/head-step (DN) vs 6,440 (GDN pending k, u and scalars), stored in latch memory.

**Pre-declared idle policies** (frozen before any power was read):
- **CG_RET** (primary): logic leakage plus all SRAM retention.
- **ALWAYS_ON:** the extracted idle (clock-running) power plus the M5A ungated clock overhead plus leakage.
- **PG_RET:** SRAM retention only.

| arch | P | t_active (state + body) | E_active µJ | **E/token @10 ms (CG_RET)** | E/sequence | E/correct query | deadline @5 ms |
|---|---|---|---|---|---|---|---|
| C128 (DN) | 64 / 128 | 1.73 ms (0.20 + 1.54) | 53.97 / 54.24 | **55.18 / 55.44 µJ** | 14.1 / 21.3 mJ | **221 / 174 µJ** | met |
| H128 (GDN-40) | 64 / 128 | 3.54 ms (2.00 + 1.54) | 303.6 / 303.7 | **306.5 / 306.6 µJ** | 78.5 / 117.7 mJ | **1,226 / 967 µJ** | met |
| H128 (GDN-8) | 64 / 128 | 6.17 ms (4.63 + 1.54) | 537.9 / 537.6 | 539.6 / 539.3 µJ | 138 / 207 mJ | 2,159 / 1,701 µJ | **MISSED** |

Deployed recall is 99.97 / 95.41 % (C128) vs 99.97 / 95.09 % (H128), with P queries per sequence.

Where the energy goes, per token at P64, 10 ms, CG_RET:
- **C128:** body MACs 41.2 µJ, state engine 8.59, weights 1.76, state memory 0.91, activation buffers 0.79, idle 1.20.
- **H128:** state engine **207.7 µJ**, body MACs 74.5, state memory 10.2, weights 6.79, activation buffers 1.74, idle 2.88.

**The state recurrence (engine + state memory) is ~71 % of H128's token energy and ~17 % of C128's.**

R4 ratio H128 / C128 (E/token), shown as CG_RET / ALWAYS_ON / PG_RET (`report_tables.md` has every cell):

| variant | 5 ms | **10 ms** | 20 ms |
|---|---|---|---|
| memory 1× (P64) | 5.59 / 2.11 / 5.59 | **5.55 / 1.98 / 5.56** | 5.49 / 1.91 / 5.49 |
| memory 0.5× / 2× (P64) | 5.61 / 5.55 (CG) | **5.59 / 5.49** | 5.56 / 5.38 |
| macro (analytical OpenRAM, not credible) | 4.49 | **4.05** | 3.68 |
| matched body = C128 (P64) | 4.83 | **4.78** | 4.68 |
| matched body = H128 (P64) | 3.18 | **3.13** | 3.04 |
| body clock-gated (M5A gated per-MAC) | 10.24 | **10.04** | 9.67 |
| C128 at 1.6 b/param | 5.63 | **5.61** | 5.56 |

**R4: HEADLINE PASS (conditional on `CG_RET`).** The declared-scenario minimum at 10 ms, CG_RET, over memory 0.5× / 1× / 2× and the analytical macro variant is **4.05×** (or **3.13×** when holding both arms on a matched H128 body). Bottlenecks published honestly:
1. Under **ALWAYS_ON** (charging ungated clocks during both post-active idle and serial head/body wait), the ungated clock trees dominate and compress the ratio to **1.91–1.98×** at 10–20 ms (**fails the 2.0× gate**; matched-body ALWAYS_ON is 1.62–1.76×). A design that cannot clock-gate between tokens loses most of the advantage.
2. With identical surrounding layers (**matched body**), the state-tile difference alone yields **3.13–4.78×** (`CG_RET`).
3. Deselected `latch_bank_slice` sub-arrays require **upstream bank/head clock gating and operand isolation** (`slice_idle.rpt` measures `8.04 pJ/cycle` / `201 µW` per slice if `clk` toggles continuously; that unbilled term is explicitly assumed gated upstream in the ledger).
4. The GDN-8 point misses 5 ms/token at 25 MHz (and at 20 MHz), so that combination's energy claim is blocked.

## 7. Threats and caveats

1. **GDN gate-level is sampled** (32 traces × 8 steps, 2.2–3.4 % of cycles). Every RTL window is full and exact. The DN gate-level windows are full. The GDN energy is per-cycle scaled.
2. **R2 fails at 25 MHz** for DN (−0.82 ns) and GDN-8 (−1.56 ns), and GDN-40 / GDN-8 carry 2 / 4 pin DRC violations. The fixes are identified (§4), not executed.
3. **Memory is a characterized latch array**, not a foundry SRAM. The 64-word sub-array is a lower-bound read energy for monolithic banks, and writes (142 pJ per 32 b) dominate memory energy. A real low-power SRAM would shrink the memory terms, which are already small next to the engines.
4. **No internal clock gating in either engine.** Clock and sequential power dominate (§5). Clock-gating the scratch registers would lower both engines, and GDN more, since it holds more flops for longer. The "body clock-gated" sensitivity (10×) shows the direction, but the head tiles were not re-characterized gated.
5. **The surrounding layers are modeled.** They use M5A per-MAC energies from 16-lane tiles at post-placement, with no SPEF, and H128 is taken as an INT8 MAC body rather than FP16. Weight and activation traffic uses latch-slice per-bit energy.
6. The **8-head context-switch storage** is modeled: 175 b vs 6,440 b per head. It is small in both arms.
7. **sky130 TT leakage is tiny** (sub-µW logic, 41 µW for 256 KiB of latches), so idle-leakage compression under CG_RET / PG_RET is ≤ 2 %. That would not hold at advanced nodes or hot corners.
8. **Process deviations from the plan, all disclosed:**
   - the litex OpenROAD was replaced by the ORFS-image OpenROAD (identical PDK files);
   - the 256-word slice was replaced by a 64-word slice;
   - Yosys synthesis used the slang frontend with Booth multipliers and the ORFS dont_use list;
   - DN's second synthesis was verified to give an identical cell histogram;
   - the GDN-40 and slice post-route finishing steps were re-run from the saved odb after a `report_clock_skew` segfault and a clobbered log;
   - the VM was force-stopped and resumed from a snapshot once (routed artifacts were preserved).

## 8. Reproduce (VM only)

```bash
bash rtl_xrac/dn_v2/vm_setup.sh                                  # toolchains + PDK + SRAM macros
python3 rtl_xrac/dn_v2/gen_consts.py; python3 rtl_xrac/dn_v2/npz2bin.py results/m10b_preroute/rtl_vectors $W/vec
python3 rtl_xrac/dn_v2/golden_ref.py ...                          # golden address + dense-control digests (6 archives)
rtl_xrac/dn_v2/build_rtl.sh                                       # RTL co-sim builds; run Vtb per archive
rtl_xrac/dn_v2/run_m10b_route.sh synth pnr sta                    # matched Sky130HD flow (UTIL=25 DENS=0.4; slice UTIL=40 PIN_MIN_DIST=4)
rtl_xrac/dn_v2/gl_shards.sh dn C128_s0_P64 3; rtl_xrac/dn_v2/gdn_gl_job.sh gdn40 8   # gate-level replays + SAIF
rtl_xrac/dn_v2/run_m10b_route.sh power; python3 rtl_xrac/dn_v2/collect_m10b.py
python3 rtl_xrac/dn_v2/whole_model_mqar_ledger.py; python3 rtl_xrac/dn_v2/summarize.py
python3 rtl_xrac/dn_v2/make_manifest.py && python3 rtl_xrac/dn_v2/make_manifest.py --verify
```
