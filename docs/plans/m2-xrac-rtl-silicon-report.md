# Milestone 2: XRAC zero-multiply silicon (RTL, bit-exact co-sim, sky130hd synthesis + placement, real-text power)

Date: 2026-11-30. Compute: one `boat.dev` `default` VM (`m2-xrac-rtl`, 4 vCPU / 8 GB, Ubuntu 24.04), now **stopped**. Nothing ran on the laptop except file editing.
Code: `rtl_xrac/`. Raw evidence: `rtl_xrac/rpt/` (every number below is in one of those files).

## 0. Verdicts

| Gate (Fable) | Criterion | Measured | Verdict |
|---|---|---|---|
| **Bit-exactness** | 0 mismatches, ≥ 100k tile/token ops, real `text8` weights | **0 / 25,034,752 ints** compared: all **49,920** text8 val tokens through the full 4-layer d=192 model (**34,944,000 tile invocations**, 3.96 G cycles). Every intermediate checked on 1,024 tokens, and every logit on all 49,920 tokens. RTL-logit BPB **2.13774** = reference int BPB **2.13774** | **PASS** |
| **Zero-multiply RTL** | `yosys stat`: 0 `$mul` in `xrac_tile`, > 0 in the controls | `xrac_tile` **0 `$mul`, 0 `$macc`**; `m1_tile` 85 `$mul`; `int8_tile` 101 `$mul` | **PASS** |
| **Timing** | `xrac_tile` ≥ 50 MHz on sky130hd | **68.6 MHz** post-placement (worst slack +5.41 ns @ 20 ns). The M1 and INT8 controls reach only 33.0 / 31.9 MHz | **PASS** (post-placement, *not* post-route; see §7) |
| **Silicon advantage, STRONG** | (≥ 1.5× logic area AND ≥ 1.3× energy/tok vs M1) OR ≥ 4× energy/tok vs INT8, SRAM model included | Area vs M1: **3.68×** ✓. System energy/tok vs M1: **1.28×** measured, **1.18×** with ideal clock gating ✗. Vs INT8: **2.09× / 2.58×** ✗ | **NOT MET** |
| **REFRAME flag** | < 1.2× vs M1 on *both* area and energy | Area 3.68× (not < 1.2), energy 1.18–1.28× | Formally not triggered; **energy half of the reframe applies** |

**What this means.** In silicon, the XRAC "fix" units (fixA / fixR / fixC + pow2 gate) are a large **area win (3.7× logic)** and a **timing win (2.1× f_max)** over the M1 multiplier / RMSNorm / sigmoid hardware. They are **not** a big energy win. Per token, the d² ternary matvec dominates, and XRAC and M1 share that matvec bit-for-bit. That leaves a **1.2–1.3× system energy** edge over M1 (1.5× on logic alone). The win over INT8 (**2.1–2.6×**) comes mainly from ternary weights (4× fewer SRAM bytes) plus the cheaper datapath. XRAC streams 32-bit activations, which keeps that win under the 4× gate. Headline to use: *"ternary + O(1)-state, multiplier-free LM tile: 3.7× smaller, 2× faster clock, 1.2–1.3× less energy than the same ternary model with conventional nonlinear hardware, and 2–2.6× less than INT8."* Do not claim an order-of-magnitude energy win from "zero-multiply". This matches the Round 7 prior (`fable-review-round7-2026-11-30.md` §3).

## 1. What was built (`rtl_xrac/`)

| File | Role |
|---|---|
| `xrac_tile.sv` (+ `tern_lane.sv`, `xrac_funcs.svh`, `tile_common.svh`, `gen/xrac_consts.svh`) | **XRAC tile**, L = 16 lanes, Q16 int32, 4-stage pipeline. Ternary add/sub lanes (2-bit codes `01=+1, 10=−1`). One shared **fixC/fixA 2-term CSD unit** per lane (2 bidirectional barrel shifters; the round-half-up is folded into a carry-in). **fixA** L1 stat (`Σ|x| >> 8`, priority-encoder `floor_log2`, `3s ≥ 4·2^fl` half-step test, `y − y>>>2`). **fixR**: 15 Q16 `REC_THR` comparators → (k1,k2) LUT → `h + (u−h)>>>k1 [+ (u−h)>>>k2]`. **pow2 gate**: 4 comparators → `h>>>j` or 0. `clip(±2)`, ReLU, residual add. No `*` anywhere. |
| `m1_tile.sv` + `m1_post.sv` | **M1 control**: *the same* `tern_lane` array, plus the hardware M1 needs. A 32×17 projection-scale multiplier per lane. RMSNorm: scalar 16×16 squarer, 40-bit accumulator, 1/d constant multiply, and a 64-entry rsqrt seed with one Newton-Raphson step (3 multipliers); per lane `x·inv·gain` (2 multiplies). Three sigmoid LUTs per lane, `h = a·h + (1−a)·silu(c)` and `o = σ(g)·h`, and SiLU MLP activation. Multipliers are explicitly shared, 5 per lane. LAT = 4. |
| `int8_tile.sv` + `int8_lane.sv` | **INT8 control**: dense `int8×int8→int32` MAC lanes, the same `m1_post` datapath, and per-lane int8 requantizers (`OP_QUANT`). |
| `gen_vectors.py` | Loads the **real trained `XRAC_lm_s1.pt`** into `tools/bench_r5_m3_ablation.py` (imported read-only) and exports int weights. Emits the SV constants and LUTs plus golden logits for every val token and all 54 tap tensors for 4 windows. Asserts that a tapped re-implementation equals the reference `int_forward` bit-for-bit on all 49,920 tokens. Also **certifies every RTL register width** (max \|int32 value\| = 22,739,305 at `head.acc`; max L1 sum 38.7 M < 2^40; max \|shift amount\| 9). |
| `tb_xrac_cosim.cpp` | Verilator host. Sequences the full model token by token through the RTL tile; the host only moves data, and every arithmetic op is done in RTL. Compares every intermediate against golden, computes the RTL-logit BPB, and captures per-cycle port traffic ("stim") for all three tiles. |
| `tb_stim.cpp`, `tb_common.h` | Generic stim runner (Verilator, RTL). Includes a **bit-exact C++ model of the M1 / INT8 datapath**. |
| `tb_gl.v`, `gl_compare.py` | Icarus gate-level testbench for the placed netlists (VCD dump) and the netlist == RTL output check. |
| `synth.ys`, `pnr.tcl`, `sta.tcl`, `power_split.tcl` | Yosys (coarse `stat`, then sky130hd ABC mapping), OpenROAD (floorplan, place, `repair_design`, `repair_timing`), OpenSTA (VCD power, per-flop power split). |
| `system_model.py` | Transparent system projection: measured inputs plus explicitly labeled modeled constants → `rpt/system_tables.md`. |
| `run_all.sh` | End-to-end flow, stages `gen cosim synth pnr stim power`. |

**Toolchain (VM):** Verilator 5.020, Yosys 0.33 + ABC, OpenSTA 3.2.0 (built from source with CUDD), OpenROAD (litex-hub conda build `f12e2f47`), Icarus Verilog 12.0. PDK: `sky130_fd_sc_hd__tt_025C_1v80.lib` plus the ORFS sky130hd tech/merged LEF and `setRC.tcl` (real fabricated 130 nm standard cells).

## 2. Bit-exact co-simulation (real trained model, real text)

- Model: `XRAC_lm_s1.pt` (Round 6 Step 0; d = 192, 4 layers, hid = 384, 1,280,448 params). It was synced to the VM, and `gen_vectors.py` re-measured the reference int BPB at **2.13774** (recorded value: 2.1377).
- Data: text8[90,000,000 : 90,050,000], exactly the reference val set: 195 windows × 256 tokens = **49,920 tokens**, with recurrent state reset per window as in the reference.
- One tile invocation is one L = 16-lane vector op (MV_OUT, NORM_OUT, REC, ACT, ADD). There are 700 per token, plus 79,363 cycles per token at L = 16.

| Run (final 4-stage RTL) | Tokens | Tile invocations | Ints compared | Mismatches | RTL BPB |
|---|---|---|---|---|---|
| shard 0 (win 0–64; first 4 windows = all 54 taps/token) | 16,640 | 11,648,000 | 16,515,072 | **0** | 2.00093 |
| shard 1 (win 65–129, all logits) | 16,640 | 11,648,000 | 4,259,840 | **0** | — |
| shard 2 (win 130–194, all logits) | 16,640 | 11,648,000 | 4,259,840 | **0** | — |
| **total** | **49,920** | **34,944,000** | **25,034,752** | **0** | **2.13774** |

The taps compared per token per layer are: xn1, f, c, g, h-state, o, wo, h1, xn2, w1, relu, w2, h2. Then the final norm and the logits (11,968 ints/token). Every int32 state update, norm output and logit matched. The pre-sharing 3-stage RTL also passed the full val set with 0 mismatches (`rpt/presharing/`). The RTL was changed twice after first measurement (shared CSD unit, then a 4-stage pipeline), and each version was re-verified on the full val set.

**Netlist == RTL on real text.** The *post-placement, buffer-repaired* netlists of all three tiles were simulated gate-level on the captured real-text8 port traffic: one full layer of token 100 in window 0, 19,024–19,092 cycles. Outputs matched the RTL: XRAC 4,608, M1 4,608, INT8 6,336 lane values, **0 mismatches each** (`rpt/gl_compare_*.json`). The M1 / INT8 RTL also matches their bit-exact C++ models, with 0 mismatches over 168 / 228 vector outputs (`rpt/stim_rtl_*.json`).

**Real-text VCDs.** `rpt/rtl_xrac_real_text8.vcd.gz` is 2,000 RTL cycles of real activations. The power VCDs are gate-level, 19 k cycles per tile, 270–400 MB, and stayed on the VM.

## 3. Zero-multiply proof (Yosys coarse RTL cells, before `alumacc`)

| L = 16 | `$mul` | `$macc` | `$add` | `$sub` | `$sshr` + `$sshl` + `$shl` | `$ge/$gt/$le/$lt` | `$mux` | `$dff` + `$adff` |
|---|---|---|---|---|---|---|---|---|
| `xrac_tile` | **0** | **0** | 483 | 113 | 129 | 480 | 725 | 282 |
| `m1_tile` | **85** (16 lanes × 5 + 5 scalar) | 0 | 161 | 39 | 51 | 146 | 464 | 318 |
| `int8_tile` | **101** (+16 MAC) | 0 | 161 | 39 | 51 | 178 | 448 | 318 |

The `$mul` count holds at L = 1 / 4 / 16: xrac 0 / 0 / 0, m1 10 / 25 / 85, int8 11 / 29 / 101 (`rpt/*_coarse_stat.txt`).

## 4. Same-PDK tile comparison (sky130_fd_sc_hd, tt 25 °C 1.8 V, L = 16)

| Tile | Mapped cells | **Logic area, Yosys-mapped (µm²)** | Post-placement area incl. repair buffers (µm²) | Post-placement worst slack @ 20 ns | **f_max (MHz)** | P_dyn @ 50 MHz, real-text VCD (mW) | P_leak (µW) | E_logic / token, measured (µJ) | Cycles / token |
|---|---|---|---|---|---|---|---|---|---|
| `xrac_tile` | 80,921 | **540,850** | 835,040 | **+5.41 ns** | **68.6** | **13.88** | 0.30 | **22.04** | 79,363 |
| `m1_tile` | 289,542 | 1,988,483 | 3,786,174 | −10.33 ns | 33.0 | 20.27 | 1.26 | 32.18 | 79,396 |
| `int8_tile` | 296,696 | 2,027,831 | 3,869,751 | −11.31 ns | 31.9 | 23.67 | 1.29 | 37.70 | 79,647 |

- **XRAC vs M1:** 3.68× smaller logic (mapped), 4.53× post-placement, 2.08× f_max, 1.46× lower measured logic energy per token. **Vs INT8:** 3.75× / 4.63× / 2.15× / 1.71×.
- **Critical paths.** XRAC: `x_in` broadcast → ternary accumulate (14.5 ns). M1 and INT8: flop → 33×17 multiplier stage (30–31 ns). At 4 stages the controls need more pipelining to reach 50 MHz. That would add flops and area, so it would widen XRAC's lead. Their energy here is per-cycle energy at the 20 ns-clock activity.
- **Lane scaling (Yosys-mapped, linear, measured at L = 1 / 4 / 16):**

| Tile | L = 1 | L = 4 | L = 16 | Per lane | Fixed | Linear L = 256 |
|---|---|---|---|---|---|---|
| `xrac_tile` | 39,847 | 140,616 | 540,850 µm² | **33,353 µm²** | 7,205 | **8.55 mm²** |
| `m1_tile` | 170,522 | 526,441 | 1,988,483 | 121,837 | 39,094 | 31.23 mm² |
| `int8_tile` | 172,631 | 534,787 | 2,027,831 | 124,420 | 37,105 | 31.89 mm² |

  The L = 256 values are a linear extrapolation, not synthesized. The INT8 lane is only about 2% larger than the M1 lane: the 5 post-MAC multipliers dominate both, and an 8×8 MAC is small next to them. **INT8's real cost is the 4× weight memory, not the MAC.**

- **Power method.** The post-placement, repaired netlist is simulated zero-delay gate-level in Icarus (Liberty-derived cell models) on real text8 port traffic. The VCD feeds OpenSTA `read_vcd` (305,752 / 1,040,227 / 1,064,877 pins annotated). The Liberty "Small" wire-load is used, the clock is ideal (no clock-tree power), and there are no glitches.
- **Clock-gating projection.** Sequential power dominates: 82.9% (XRAC), 77.7% (M1), 66.5% (INT8). None of the tiles is clock-gated. During MV_ACC, which is 96.5% of cycles, only the 512 accumulator flops do useful work, yet 5,122 (XRAC) or 7,361 (M1/INT8) pipeline, norm and rsqrt flops still clock. `power_split.tcl` measures per-flop power, and from it I project **ideal clock gating** (MODELED; enable duty = 2× the fraction of cycles that load those registers):

| Tile | Always-active flops (mW) | Gateable flops (mW) | Duty | P_dyn measured → clock-gated (mW) | E_logic / token, gated (µJ) |
|---|---|---|---|---|---|
| `xrac_tile` | 524 (1.32) | 5,122 (10.19) | 0.058 | 13.88 → **4.29** | **6.81** |
| `m1_tile` | 524 (1.29) | 7,361 (14.46) | 0.058 | 20.27 → 6.65 | 10.56 |
| `int8_tile` | 524 (1.27) | 7,361 (14.47) | 0.064 | 23.67 → 10.13 | 16.14 |

  With clock gating, the logic-energy ratio is **M1/XRAC = 1.55×** and **INT8/XRAC = 2.37×**.

## 5. Full-system edge projection (measured logic + MODELED SRAM)

**Measured inputs:** the logic energy per MAC slot (from §4, both variants) and cycles per token. **Modeled inputs** (all in `system_model.py`):
- SRAM read energy: Horowitz ISSCC'14 at 45 nm / 0.9 V (32 KB bank 20 pJ / 64 b for weights, 8 KB 10 pJ / 64 b for the activation / state RF), first-order CV² scaled to 130 nm / 1.8 V (×11.6) and 7 nm / 0.75 V (×0.108).
- SRAM area: OpenRAM sky130 1RW1R bitcell 6.162 µm² ÷ 0.7 array efficiency at 130 nm; N7 HD bitcell 0.027 µm² ÷ 0.6 at 7 nm.
- SRAM leakage, **assumed**: 5 pW/bit at 130 nm LP and 20 pW/bit at 7 nm HD.
- 7 nm logic = measured 130 nm × 0.0093 (CV² scaling). ASAP7 was not run.
- Weights are 2.0 bpw (as built); INT8 is 8 bpw. Activations are 4 B (XRAC/M1) vs 1 B (INT8) per MAC / 16 lanes.
- Model family: 1.3M = the trained d = 192 × 4 layers; "10M" = d 384 × 8 layers (9.6M params); "50M" = d 704 × 12 layers (48M params).

| Model | Node | Tile | Weight SRAM (KB / mm²) | O(1) state (B) | E_weights (µJ) | E_act+state (µJ) | E_logic meas. / gated (µJ) | **E/token meas. / gated (µJ)** | tok/s @ L16 (min(50 MHz, f_max)) | ≈tok/s @ L256 | P @ 20 tok/s, gated + SRAM leak (µW) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.3M | 130 nm | **XRAC** | 300 / 28.6 | 3,072 | 8.89 | 4.94 | 22.04 / 6.81 | **35.9 / 20.6** | 630 | 10,080 | 429 |
| 1.3M | 130 nm | M1 | 300 / 28.6 | 3,072 | 8.89 | 4.94 | 32.18 / 10.56 | 46.0 / 24.4 | 415 | 6,644 | 504 |
| 1.3M | 130 nm | INT8 | 1,200 / 93.5 | 3,072 | 35.51 | 1.61 | 37.70 / 16.14 | 74.8 / 53.3 | 401 | 6,417 | 1,118 |
| 1.3M | 7 nm | **XRAC** | 300 / 0.15 | 3,072 | 0.083 | 0.046 | 0.206 / 0.064 | **0.335 / 0.193** | 630 | 10,080 | **69** |
| 1.3M | 7 nm | M1 | 300 / 0.15 | 3,072 | 0.083 | 0.046 | 0.301 / 0.099 | 0.430 / 0.228 | 415 | 6,644 | 69 |
| 1.3M | 7 nm | INT8 | 1,200 / 0.48 | 3,072 | 0.332 | 0.015 | 0.352 / 0.151 | 0.699 / 0.498 | 401 | 6,417 | 222 |
| 10M | 7 nm | **XRAC** | 2,329 / 0.93 | 12,288 | 0.644 | 0.340 | 1.599 / 0.494 | **2.58 / 1.48** | 81 | 1,299 | 442 |
| 10M | 7 nm | M1 | 2,329 / 0.93 | 12,288 | 0.644 | 0.340 | 2.333 / 0.764 | 3.32 / 1.75 | 54 | 856 | 448 |
| 10M | 7 nm | INT8 | 9,313 / 3.50 | 12,288 | 2.575 | 0.099 | 2.733 / 1.170 | 5.41 / 3.84 | 52 | 827 | 1,634 |
| 50M | 7 nm | **XRAC** | 11,661 / 4.43 | 33,792 | 3.225 | 1.663 | 8.007 / 2.473 | **12.9 / 7.36** | 16 | 259 | 2,115 |
| 50M | 7 nm | M1 | 11,661 / 4.43 | 33,792 | 3.225 | 1.663 | 11.686 / 3.829 | 16.6 / 8.72 | 11 | 171 | 2,142 |
| 50M | 7 nm | INT8 | 46,641 / 17.3 | 33,792 | 12.898 | 0.453 | 13.691 / 5.861 | 27.0 / 19.2 | 10 | 165 | 8,083 |

The 10M / 50M rows at 130 nm are in `rpt/system_tables.md`. At 130 nm, 50M ternary weights need 866 mm² of SRAM, which is not a realistic on-chip design.

**System energy ratios** (they are identical at both nodes because SRAM and logic use the same CV² factor): **M1/XRAC = 1.28× measured, 1.18× clock-gated; INT8/XRAC = 2.09× measured, 2.58× clock-gated** (1.3M through 50M).

**Sensitivity.** If large-array SRAM energy is 3× / 10× the Horowitz-scaled value (wire-dominated banks at 7 nm, 1.3M clock-gated case), INT8/XRAC rises to **3.2× / 3.7×** and M1/XRAC falls to 1.10× / 1.03×. The 4× INT8 gate cannot be reached at all as built: the weight-bit asymptote is 4×, and XRAC streams 4-byte activations against INT8's 1 byte.

**Notes:**
- Recurrent state is O(1): 4 × 192 × 4 B = 3 KB for the trained model, with **zero KV cache** at any context length.
- Throughput is matvec-bound: about f / (MACs / L). The L256 column is approximate because fixed per-op overheads don't divide by 16.

## 6. Industry context (honest)

| Tier | Representative (vendor-reported or estimated, not measured here) | Where XRAC stands |
|---|---|---|
| **Always-on edge co-processor** (keyboard, intent, wake-word, sensor) | Syntiant NDP-class and Arm Ethos-U-class: sub-mW to low-mW always-on budgets | **This is where XRAC fits.** A 1.3M XRAC at 7 nm (modeled) costs ≈ 0.19–0.34 µJ/token: at 20 tok/s that is ≈ 4–7 µW dynamic, ≈ 70 µW with the assumed SRAM retention leakage. Weight SRAM is 0.15 mm²; logic was measured only at 130 nm (0.54 mm² at L = 16), so 7 nm logic area is not measured. A 10M model still fits about 0.45 mW. There is no multiplier, no FP, no rsqrt/exp LUT, and no KV cache, so the logic is 3.7× smaller than a ternary model with conventional nonlinear hardware. |
| **Phone NPU** (A18/A19 Pro class) running a 3B LLM | ≈ 0.1–0.5 J/token (estimate), DRAM-bandwidth-bound | XRAC uses about 10⁶× less energy per token, but for a model about 2,000× smaller at 2.14 BPB on text8 characters, which is a different quality class. It **complements** the always-on tier: it does not replace the 3B NPU path, whose cost is DRAM traffic, not multipliers. |
| **Datacenter GPU** (Blackwell B200, FP4) | ≈ 1 kW-class TDP, HBM3e, throughput from large-batch amortization (vendor-reported) | **No honest comparison.** A batch-1, 1.3M-param RNN on a B200 is launch- and latency-bound. GPU efficiency comes from batching and HBM bandwidth, not from avoiding multipliers, and an RNN cannot parallelize training over sequence. Report only as context; no J/token headline. |

## 7. Caveats and what was not done (read before quoting)

1. **Post-placement, not post-route.** Timing uses OpenROAD global and detailed placement, `repair_design`, `repair_timing`, estimated wire RC (ORFS `setRC.tcl`), an ideal clock (no CTS) and the tt corner. The XRAC +5.41 ns slack (27% of the period) is margin for CTS and routing, but post-route closure is **unverified**. Full routing of the 300K-cell controls was too slow for a 4-vCPU VM.
2. **Power:** zero-delay gate-level activity, so no glitch power. The Liberty wire-load model is used for power (no placement parasitics), and there is no clock-tree power. Flop clock-pin power *is* included. The clock-gating column is a **projection** from measured per-flop power with a 2× duty margin, not a gated netlist.
3. **Activity window:** one full layer (19 k cycles: norm, f/c/g, REC, wo, norm, MLP) of token 100 on real text. Energy per token = P × measured cycles per token. The head layer was not simulated gate-level; it is matvec-like.
4. **The M1 / INT8 controls are not bit-exact against a trained M1 or INT8 model** (no integer M1 model exists). They are verified bit-exact against their own C++ fixed-point models on real-text operand traffic. Their numerics (Q15 sigmoid LUT, 1-NR rsqrt, 5 shared multipliers per lane) are a plausible minimal design, not an optimized commercial NPU. INT8 stimulus uses int8-quantized *trained XRAC latent* weights and Q4 activations, for activity realism only.
5. **Design iterations on XRAC after the first measurement:**
   - Sharing the CSD unit cut XRAC from 623,490 to 535,119 µm². M1 had its multipliers shared from the start, so this made the comparison fair.
   - A 4-stage pipeline was needed after the 3-stage version placed at 41.6 MHz (`rpt/pnr_xrac_tile_L16_3stage_superseded.log`). It is the same depth as M1.
   - Both changes were re-verified bit-exact on all 49,920 tokens.
6. **Area metric:** the primary area is Yosys-mapped (same mapper, same library, unbuffered). Placed areas are inflated by slew-repair upsizing at 35% utilization (M1/INT8 ×1.9, XRAC ×1.54). Yosys 0.33's ABC does no fanout buffering, so a raw post-synthesis STA is meaningless (−953 ns on M1 from a `nor3_1` driving 3 pF); hence the OpenROAD step.
7. **Not done:** ASAP7 mapping (7 nm numbers are CV²-scaled), the 256-lane synthesis (linear extrapolation from L = 1 / 4 / 16), and a real SRAM compiler (all memory is modeled). Verilator could not flatten the 300K-cell gate-level netlists in 8 GB (killed at 4.7 GB RSS), so all three gate-level runs used Icarus.
8. `run_all.sh` stages `stim` and `power` were re-run end-to-end as committed and reproduced the numbers (XRAC / INT8 identical, M1 within 0.06%). The `gen`, `cosim`, `synth` and `pnr` stages were executed with the same commands, step by step and sequentially because of OOM limits, not as a single `run_all.sh` invocation.

## 8. Reproduce (on a boat VM, never the laptop)

```bash
# deps: verilator yosys iverilog g++; OpenSTA (with CUDD); OpenROAD (micromamba -c litex-hub openroad);
# ~/pdk/sky130_fd_sc_hd__tt_025C_1v80.lib + ~/pdk/lef/{sky130_fd_sc_hd.tlef,sky130_fd_sc_hd_merged.lef,setRC.tcl} (ORFS);
# ~/venv with torch+numpy; text8 at /tmp/t8/text8; ~/XRAC_lm_s1.pt; ~/bench_r5_m3_ablation.py (copy of tools/)
cd rtl_xrac && ./run_all.sh gen cosim synth pnr stim power   # run stages one at a time on 8 GB
```
