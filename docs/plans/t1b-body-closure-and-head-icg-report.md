# T1-B: post-route body closure and real RTL ICG on the head tiles (M10b-route-v2 → T1-B)

Date: 2026-12-06. Compute: one boat.dev `--type large` VM (`t1b-body-and-head-icg`, 8 vCPU / 16 GB, user cgroup swap 0). Zero local EDA.
Evidence: `results/t1b_body_and_icg/` (`manifest.json`, `tool_provenance.json`, `summary.json`, `power/`); RTL, testbenches and scripts: `rtl_xrac/t1b_body_icg/`.
v2 inputs are read-only: `rtl_xrac/dn_v2/`, `results/m10b_route_v2/` (manifest still 274/274, see Verification), `rtl_xrac/xrac_tile_i8.sv`, `rtl_xrac/int8_tile.sv`.

## Verdicts

| Gate | Requirement | Result |
|---|---|---|
| **B1-body** | 0 DRC, setup/hold ≥ 0 at 25 MHz, extracted power, bit-exact replay | **PASS** on both tiles (publication-grade & closed) |
| **B1-heads** | 0 DRC, setup/hold ≥ 0 including ICG gating checks | **PROVISIONAL** (0 DRC, setup/hold & ICG checks ≥ 0; **undisclosed `31.283 ns` slew / `3.235 pF` / fanout-356 electrical violation on `dn_cg`** due to asymmetric `POST_CTS_REPAIR`, plus 4 verification clauses open; see Open items). Fully verified head baseline remains `M10b-route-v2` ungated heads (`3.79×` native / `2.23×` `matched_int8` with T1-B bodies). |
| **B2** native | ≥ 3.0× (floor 2.0×), 10 ms CG_RET | **3.54× PASS** as measured (`3.29×` macro worst-case; **`3.17×`** at equal-58% head gating; **`2.64–2.70×`** heads ideal / bodies ungated; **`6.82×`** all-blocks ideal modeled) |
| **B2-matched** | ≥ 2.5× (floor 2.0×) | **2.06×: BELOW TARGET, above floor** (`int8` body; `1.84×` equal-58%, `1.53–1.55×` ideal heads, `2.88×` all-blocks ideal modeled). **2.82×** with `xrac` body (`2.45×` equal-58%, `1.92–1.96×` ideal heads, `5.46×` all-blocks ideal modeled) |
| **B3** gated head-step | ≥ 5.0× | **29.08× PASS** (`P64` `29.78×`, `P128` `29.08×`; `23.99× / 23.43×` at equal-58% gating; `24.69× / 24.17×` both ideal; `v2` ungated `23.59× / 23.01×`) |
| ALWAYS_ON, 10 ms | gated vs ungated | `1.94×` vs `1.83×`: gating does not lift it to `2.0×` |

**B2 depends on asymmetric gating effort (never quote `3.54×` alone).** Against v2's ideal clock-gating bound, real ICGs realize **57.9%** of the available tile saving on `dn_cg` (`1.609 mW` flop power actually beats v2's `3.754 mW` `DE`-based ideal flop bound due to tighter RTL `cm_we && t2_b == B` gating) but only **29.1%** on `gdn40_cg`, while both body tiles remain 0% gated. Co-reported gating bracket (`summary.json`, 10 ms `CG_RET`, minimum over `P`):

| comparison | as measured (`58%` dn / `29%` gdn40, ungated bodies) | equal `58%` head gating (estimate) | `gdn40` ideal / `dn` measured (estimate) | both heads ideal, ungated bodies (estimate) | all blocks ideal (modeled, M5A gated MACs) |
|---|---:|---:|---:|---:|---:|
| native | **3.54×** | **3.17×** | 2.64× | 2.70× | 6.82× |
| matched, `int8` body | **2.06×** | **1.84×** | 1.53× | 1.55× | 2.88× |
| matched, `xrac` body | **2.82×** | **2.45×** | 1.92× | 1.96× | 5.46× |

With `gdn40_cg` `32×8` prefix power instead of the partial `s1` anchor, measured ratios shift `−1.4%` (`3.49×` native / `2.03×` `matched_int8` / `2.77×` `matched_xrac`). Without the assumed top-level root clock gate during serial active-window execution (`as_routed_no_root_gate_10ms`), C128 rises to `139.9 / 140.3 µJ` and H128 to `593.7 / 594.0 µJ` (`4.24× / 4.23×`).

**The headline fell from v2's `5.67×` (`P64 mem1.0`; `5.65× P128`; `4.10×` macro robust min) to `3.54×` mainly because of the body.** Extracted body energy is about twice v2's pre-route ideal-clock model: `88.9 vs 41.2 µJ/token` on C128, `151.3 vs 74.5` on H128 (`90.2%` of C128 active energy). Strict extracted active share (excluding characterized SRAM leakage inside mixed `active_window_leakage`) is **`95.67%` C128** (`95.92%` ledger-bucketed) and **`93.77%` H128** (`94.20%` ledger-bucketed).

## B1-body: routed body tiles (Sky130HD TT 1.8 V / 25 °C, 25 MHz, OpenRCX SPEF, propagated clock)

| tile | top | synth cells | routed cells | die area (µm²) | DRC | setup / hold WNS (ns) | f_max (MHz) | wirelength (µm) | PIN_MIN_DIST |
|---|---|---|---|---|---|---|---|---|---|
| xrac | `xrac_tile_i8` | 67,048 | 71,460 | 2,182,829 | 0 | +21.661 / +0.100 | 62.12 | 4,641,533 | 1.2 µm |
| int8 | `int8_tile` | 226,092 | 239,451 | 6,854,893 | 0 | +1.107 / +0.044 | 25.71 | 13,154,469 | 2.0 µm |

The placement seed is OpenROAD's deterministic default: `global_placement` and `detailed_placement` take no random seed in the pinned flow, so re-running the same netlist and environment gives the same placement. Both tiles use the same flow as v2: `UTIL=25 DENS=0.4`, with the pinned ORFS digest.

| check | xrac (C128) | int8 (H128) |
|---|---|---|
| Coarse `$mul/$macc/$div/$mod` | 0 | 101 `$mul`: 16 INT8 lane MACs + 85 wide post-op multipliers in `m1_post.sv` (idle during matvec) |
| Routed cells outside sky130 | 0 | 0 |
| RTL and gate-level replay, real MQAR activations | 4 × 537 outputs, 0 mismatches | 4 × 537 outputs, 0 mismatches |
| Power, P64 | 14.399 mW | 24.498 mW |
| Energy per useful MAC, P64 | 36.61 pJ | 62.29 pJ |
| Idle, clock running | 13.457 mW | 21.159 mW |
| Leakage | 0.225 µW | 0.649 µW |
| Activity coverage | 99.80 % | 99.87 % |
| SAIF vs VCD, total power (2,000-cycle tool check) | +0.065 % | +0.127 % |
| 4-state X-prop, 3,008 cycles (shard `t255`, 11 outputs) | 0 X/Z on valid outputs (`y0` X for 259 cycles before first write, masked by `y_valid`) | 0 X/Z on valid outputs |

Both tiles idle at more than 85 % of active power because neither has clock gating. The power windows cover four tokens per model.

## B1-heads: real RTL ICG on dn / gdn40 (`dn_cg`, `gdn40_cg`)

| tile | RTL → routed ICGs | routed cells | die area (µm²) | wirelength (µm) | DRC | setup / hold WNS (ns) | ICG gating setup / hold (ns) | f_max (MHz) |
|---|---|---|---|---|---|---|---|---|
| dn_cg | 70 → 10,358 | 124,134 | 4,055,632 | 7,803,746 | 0 | +2.289 / +0.108 | +2.289 / +1.881 | 26.93 |
| gdn40_cg | 140 → 23,733 | 257,443 | 8,143,033 | 16,791,542 | 0 | +0.891 / +0.073 | +24.044 / +0.703 | 25.57 |

dn_cg has 0 `$mul`; gdn40_cg has 40.

| check | dn_cg | gdn40_cg |
|---|---|---|
| RTL bit-exact gate (3 runs each) | 0 mismatches | 0 mismatches |
| Gate-level directed, full | 192 steps, 0 mismatches | 240 steps, 0 mismatches |
| Gate-level P64 | full, 8,192 steps, 0 mismatches | 32×8, 256 steps, 0 mismatches |
| Gate-level P128 | full, 12,288 steps, 0 mismatches | 32×8, 256 steps, 0 mismatches |
| Full-trace anchors | not required | **not met**: partial only |
| SAIF vs VCD, total power | +0.154 % | **not run** |
| 4-state X-prop | **no result** | **not run** |
| Activity coverage | 99.79 % | 99.80 % |

## B2 / B3: whole-model and head-step ledger (`whole_model_t1b_ledger.py`)

Energy ratios are H128 / C128. Glue logic, weight fetch and activation buffers remain **modeled**; state memory is **characterized** (v2); tile power and body matmul are **extracted**.

| arch | P | t_active ms (state + body) | E_active uJ | extracted uJ | characterized uJ | modeled uJ | E/token @5 ms CG_RET | @10 ms | @20 ms | E/correct query @10 ms uJ |
|---|---|---|---|---|---|---|---|---|---|---|
| C128 | P64 | 1.760 (0.199 + 1.561) | 98.551 | 94.529 | 0.937 | 3.085 | 99.013 | 99.725 | 101.149 | 399.019 |
| C128 | P128 | 1.765 (0.204 + 1.561) | 98.703 | 94.665 | 0.954 | 3.085 | 99.164 | 99.876 | 101.300 | 314.042 |
| H128 | P64 | 3.565 (2.003 + 1.562) | 350.057 | 329.770 | 10.374 | 9.913 | 350.680 | 352.849 | 357.188 | 1411.821 |
| H128 | P128 | 3.563 (2.001 + 1.562) | 350.516 | 330.242 | 10.361 | 9.913 | 351.139 | 353.309 | 357.647 | 1114.655 |

Ratios by deadline and policy (CG_RET / ALWAYS_ON / PG_RET):

| P | variant | 5 ms CG/AON/PG | 10 ms CG/AON/PG | 20 ms CG/AON/PG |
|---|---|---|---|---|
| P64 | mem1.0 | 3.54x/2.08x/3.54x | 3.54x/1.94x/3.54x | 3.53x/1.87x/3.53x |
| P64 | mem0.5 | 3.51x/2.06x/3.51x | 3.51x/1.93x/3.51x | 3.50x/1.86x/3.50x |
| P64 | mem2.0 | 3.60x/2.11x/3.60x | 3.59x/1.96x/3.59x | 3.58x/1.88x/3.58x |
| P64 | macro | 3.37x/2.15x/3.37x | 3.29x/2.04x/3.29x | 3.22x/1.98x/3.22x |
| P64 | matched_int8 | 2.07x/1.41x/2.07x | 2.06x/1.34x/2.06x | 2.03x/1.30x/2.03x |
| P64 | matched_xrac | 2.83x/1.61x/2.83x | 2.82x/1.49x/2.82x | 2.79x/1.43x/2.79x |
| P64 | ungated_v2_heads | 3.79x/1.93x/3.79x | 3.79x/1.83x/3.79x | 3.78x/1.78x/3.78x |
| P64 | ungated_v2_heads_matched_int8 | 2.25x/1.40x/2.25x | 2.23x/1.35x/2.23x | 2.20x/1.32x/2.20x |
| P128 | mem1.0 | 3.54x/2.08x/3.54x | 3.54x/1.94x/3.54x | 3.53x/1.87x/3.53x |
| P128 | mem0.5 | 3.51x/2.06x/3.51x | 3.51x/1.93x/3.51x | 3.50x/1.86x/3.50x |
| P128 | mem2.0 | 3.60x/2.11x/3.60x | 3.59x/1.96x/3.59x | 3.58x/1.88x/3.58x |
| P128 | macro | 3.37x/2.15x/3.37x | 3.29x/2.04x/3.29x | 3.22x/1.98x/3.22x |
| P128 | matched_int8 | 2.07x/1.41x/2.07x | 2.06x/1.34x/2.06x | 2.03x/1.30x/2.03x |
| P128 | matched_xrac | 2.83x/1.61x/2.83x | 2.82x/1.49x/2.82x | 2.79x/1.43x/2.79x |
| P128 | ungated_v2_heads | 3.79x/1.93x/3.79x | 3.78x/1.83x/3.78x | 3.77x/1.78x/3.77x |
| P128 | ungated_v2_heads_matched_int8 | 2.25x/1.40x/2.25x | 2.23x/1.35x/2.23x | 2.20x/1.32x/2.20x |

Terms, P64, 10 ms, 1× memory (µJ/token):

| term | tag | C128 | H128 |
|---|---|---|---|
| state_engine_dynamic | extracted | 5.3516 | 176.9241 |
| state_memory_RW | characterized | 0.9017 | 10.0149 |
| state_memory_upstream_icg | characterized+modeled | 0.0357 | 0.3595 |
| body_matmul | extracted | 88.9271 | 151.2995 |
| glue_conv4 | modeled | 0.2084 | 0.3770 |
| glue_norms_n1_n2_nf | modeled | 0.0781 | 0.1414 |
| glue_output_gating | modeled | 0.0347 | 0.0628 |
| glue_ffn_relu | modeled | 0.0347 | 0.0628 |
| glue_argmax_257 | modeled | 0.0044 | 0.0079 |
| glue_l2norm_q_k | modeled | 0.0000 | 0.1414 |
| glue_mixer_rmsnorm | modeled | 0.0000 | 0.0628 |
| glue_gate_nonlin_exp_softplus | modeled | 0.0000 | 0.0157 |
| context_switch_8_heads | modeled | 0.0067 | 0.2451 |
| weight_fetch | modeled | 1.8340 | 7.0814 |
| activation_buffers | modeled | 0.7794 | 1.7146 |
| active_window_leakage | extracted+characterized | 0.2506 | 1.5466 |
| glue_topk_q_k_K8 | modeled | 0.1042 | 0.0000 |
| idle to 10 ms (CG_RET) | mixed | 1.1736 | 2.7920 |
| idle to 10 ms (ALWAYS_ON) | mixed | 640.4820 | 1082.1619 |
| idle to 10 ms (PG_RET) | mixed | 1.1619 | 2.7680 |

## Deviations and caveats (read before quoting numbers)

1. **PIN_MIN_DIST on the body tiles.** The brief asks for 4.0 µm, the v2 value. xrac_tile_i8 has 3,559 IO pins. At 4.0 µm and 2.0 µm `place_pins` failed with PPL-0024, offering 1,438 and 2,730 slots, so the tile was routed at **1.2 µm**. int8_tile placed its pins at **2.0 µm**. Both tiles have 0 DRC, so the v2 pin-edge spacing DRCs that motivated 4.0 µm did not recur. The heads (dn_cg, gdn40_cg) use 4.0 µm as specified.
2. **POST_CTS_REPAIR asymmetry & undisclosed `dn_cg` `31.283 ns` slew violation (P0 audit finding).** OpenROAD CTS splits every RTL ICG into one copy per sink cluster (`CTS-0233`): `dn_cg` `70 → 10,358` (`1.61` flops/ICG) and `gdn40_cg` `140 → 23,733` (`1.36` flops/ICG). Each ICG enable (`GATE`) net then fans out to hundreds of latches, invisible to pre-CTS `repair_design`. The first `gdn40_cg` route had a `25.6 ns` `clkinv_1` (`−6.94 ns` setup WNS, kept as `*_noPostCtsRepair`); enabling `POST_CTS_REPAIR=1` on `gdn40_cg` added `4,628` buffers (`+75,365 µm²`, `+2.87 mW` comb) and brought max slew to `1.604 ns`. Because `POST_CTS_REPAIR=1` was **not** run on `dn_cg` and `sta_power.tcl` omitted `report_check_types -max_slew -max_capacitance -max_fanout`, `dn_cg` retains an unbuffered `nand3_1` driving **`356` `dlclkp` loads (`3.235 pF`) with `31.283 ns` slew** (`~21×` past Sky130HD's `1.5 ns` `max_transition`, extrapolating Liberty setup to `−6.572 ns`). `dn_cg` is therefore **not electrically clean**; both heads will be re-routed symmetrically with `POST_CTS_REPAIR=1`, CTS ICG grouping, and electrical DRC gates in `T1-C`.
3. **The split ICG copies are real hardware.** Each copy has its own enable latch, so their clock and latch power is charged in every extracted number. Nothing is scaled back to the RTL ICG count.
4. **Gate-level ICG simulation model.** Yosys' `read_liberty` skips the statetable-defined `dlclkp` cells. `sky130_icg_models.v` models them by capturing the enable on the falling clock edge instead of with a transparent-low latch (avoiding a `~9–20×` Verilator `UNOPTFLAT` settle-loop slowdown). On `dn_cg` directed, latch vs negedge models differed by **`+0.00055 %`** (`27.62014` vs `27.62029 mW`), **caveat:** measured at unequal annotation coverage (`97.17%` / `12,812` unannotated pins incl. ICG `GATE`/`GCLK` on latch vs `99.79%` / `959` on negedge), with no archived latch-model `.out` replay hash log and no `gdn40_cg` latch check. Every bit-exact gate-level replay uses the negedge model.
5. **SAIF pin re-scoping bug, found and fixed.** The netlist-aware `saif_pinscope.py` matched no instances until 21:20 UTC on 6 December, leaving `int8_tile` at 24 % coverage; after fixing the parser and re-running, coverage is `99.87 %` (and `int8` hierarchical SAIF vs VCD agrees to `+0.127 %`; note no pre-fix full-window `int8_P64.rpt` is archived). `xrac` used an earlier working version; `dn_cg` and `gdn40_cg` reach `99.8 %` without re-scoping (`dn_cg` confirmed by 1,000-cycle hierarchical SAIF vs VCD at `+0.154 %`; `gdn40_cg` not cross-checked). Note also that `gdn40_cg` gate-level shards log `+1` spurious startup SRAM read beat per shard during `rst_n = 0` under `+verilator+rand+reset+2` (`beats_rw_mismatch = 0`; zero ledger impact because the ledger uses RTL `R_beats`).
6. **RTL gate log history.** `logs/phase.log` contains two earlier RTL-gate lines:
   - 13:25, before the per-beat bank-register fix that removed 5 unmapped multi-clock `$mem_v2` cells;
   - 13:34, which failed on a script bug (`rtlgate_summary` called as a function).
   The binding gate is the **13:36:41** run on the final RTL: 6 runs, 0 mismatch fields, `M10B_OVF=0`.
7. **Threads, memory and OOM.** int8_tile and gdn40_cg detailed routing peaks at 13.3–14.3 GB. Earlier route attempts were OOM-killed; the final int8 and gdn40_cg routes used 4 threads (matching `pnr_env_captured` and `tool_provenance.json`). Several Verilator builds were also OOM-killed when they overlapped simulations, and were re-run from the same sources. The job order was rewritten several times as a result; `logs/phase.log` and `t1b_phase.sh` keep the history.
8. **gdn40_cg phase anchors are partial-trace, so the brief's "≥ 2 full-trace phase anchors" is NOT met.**
   - **Why.** The gated gdn40_cg gate-level model runs at about **32 cycles/s** on a full core, against about 170 cycles/s for dn_cg. It has 23,733 split ICGs, each a separate gated-clock domain in Verilator. A full P64 j0 trace (1.60M cycles) would need about 14 h, and a full P128 j9 trace (2.40M cycles) about 21 h. Neither fits the 36 h VM TTL after routing.
   - **What was measured.** Both anchors (P64 j0, P128 j9) ran from reset until their `s1` window closed. The `clear`, `t0` and `s1` phase SAIFs were window-corrected exactly (`saif_window_fix.py`; each phase's start is the previous phase file's DURATION) and power-analysed on the routed SPEF.
   - **What was not simulated.** `s2`, `s3` and `drain`. Steady-state power is taken as `s1` (the first third of the trace's steady state), and drain cycles are charged at steady-state power.
   - **Expected bias.** In v2's four full `gdn40` anchors, intra-trace `s1/s2/s3` spread reached `0.324 %` (`P64 j=19`; `0.207 %` `j=0`, `0.165 %` `P128 j=9`; between-anchor steady spread `0.176 %` `P64` / `0.025 %` `P128`), and `s1` exceeded the full steady mean by `+0.015 %` to `+0.208 %` (slightly favoring C128), while drain is `0.26 %` of RTL cycles at `~0.89×` steady power. Expected bias is `≤ ~0.2 %` (inferred from v2, not measured in T1-B).
   - **Bit-exactness.** It is not checked on the anchors, because there is no end-of-run record. Bit-exactness for gdn40_cg comes from the full directed replay and the 32×8 P64/P128 shards.
   - `anchors_phase_power.json` labels each archive's `anchor_kind`.
9. **No ICG wrapper on the body tiles & `CG_RET` root-gate assumption.** The body tiles are routed exactly as the frozen RTL (`xrac_tile_i8.sv`, `int8_tile.sv`, untouched). Their power is the honest un-gated number; `CG_RET` assumes a top-level root clock gate suppresses body/head idle during the other engine's phase (without that root gate during active execution, `as_routed_no_root_gate_10ms` gives `139.9 / 593.7 µJ` = `4.24×`).

## v2 → T1-B on the heads

| tile | quantity | v2 ungated | T1-B gated | change |
|---|---|---|---|---|
| dn | P64 power | 43.12 mW | 26.94 mW | −37.5 % |
| dn | idle, clock running | 37.07 mW | 18.88 mW | −49.1 % |
| dn | head-step energy, P64 | 1,188 nJ | 786 nJ | −33.8 % |
| gdn40 | P64 power, 32×8 prefix | 104.80 mW | 85.92 mW | −18.0 % |
| gdn40 | P64 power, **partial-anchor** phase-weighted (`clear/t0/s1`) | 106.77 mW | **88.34 mW (partial)** | −17.3 % |
| gdn40 | idle, clock running | 72.68 mW | 45.67 mW | −37.2 % |
| gdn40 | head-step energy, P64 (**partial-anchor** basis) | 28,030 nJ | **23,414 nJ (partial)** | −16.5 % |

The clock network is `72.7 %` of `dn_cg`'s P64 power and `54.3 %` of `gdn40_cg`'s partial-anchor P64 power (`55.7 %` on the `32×8` prefix), and grew in absolute terms over v2 (`dn 18.3 → 19.6 mW`, `gdn40 36.3 → 47.9 mW`). CTS pushes the ICG copies to the leaves, so most of the tree keeps toggling. Idle power is almost entirely clock.

## Verification

- T1-B evidence: `python3 rtl_xrac/t1b_body_icg/make_manifest.py --verify` (verifies all files, all 9 frozen body RTL copy pairs, `M10b-route-v2` frozen inputs, `excluded_intermediates.json`, global 5 MB cap, zero symlinks/home-path leaks).
- v2 evidence unchanged: `python3 rtl_xrac/dn_v2/make_manifest.py --out results/m10b_route_v2 --verify` (274 files).
- All timing and power are for one corner (TT, 1.8 V, 25 °C). No SS/FF, OCV, or signoff LVS/antenna.

## Open items (tracked for `T1-C` closure)

1. **`dn_cg` `31.283 ns` slew / `3.235 pF` cap / fanout-356 electrical violation** (`POST_CTS_REPAIR=1` asymmetry — deviation 2).
2. **`gdn40_cg` full-trace anchors**: not met; partial anchors (`clear/t0/s1`) used (deviation 8).
3. **`gdn40_cg` SAIF-vs-VCD**: not run (other 3 tiles agree within `0.16 %`).
4. **`gdn40_cg` 4-state X-prop**: not run (iverilog compile stopped after 80 min).
5. **`dn_cg` 4-state X-prop**: stopped after 5 h with no result (slow or hung undetermined).
6. **CTS-0233 ICG leaf splitting**: fix CTS ICG grouping + symmetric `POST_CTS_REPAIR=1` on both heads in `T1-C` to restore equal gating efficiency and tractable gate-level/X-prop speed.
