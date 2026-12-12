# Milestone 5A: 8-bit `xrac_tile_i8` on Sky130HD + real `bitnet.cpp` 2B4T benchmark and sparse `ReLU²` `ffn_down`

Date: 2026-12-01. Compute: one `boat.dev` `default` VM (`m5a-i8-rtl-bitnet`, 4 vCPU AMD EPYC family 26 (Zen 5), AVX-512 + VNNI, 8 GB, Ubuntu 24.04), now **stopped**. The laptop only edited files.
Evidence: `rtl_xrac/rpt_i8/` (Part 1) and `results/m5a_hygiene/` (Part 2 + the I8 training run). Every number below is in one of those files.

## 0. Verdicts

| Question | Prediction (Fable, `fable-review-joint-m1-m2-m35-2026-11-30.md` §3) | Measured | Verdict |
|---|---|---|---|
| Bit-exact int8 tile on real text | 0 mismatches | **0 / 29,163,520 ints**, all 49,920 text8 val tokens; RTL BPB **2.14323** = reference | **PASS** |
| Zero multipliers | 0 `$mul` | **0 `$mul`, 0 `$macc`** at L = 1 / 4 / 16 | **PASS** |
| Placed netlist = RTL | 0 mismatches | **0 / 6,336** lane values (one full layer of real traffic) | **PASS** |
| Logic area vs M2 `xrac_tile` | about 2× smaller | **543,549 vs 540,850 µm² (+0.5%)**: no change | **FAIL** |
| f_max | 80–100 MHz | **69.5 MHz** (M2 68.6; same VM: 67.9) | **FAIL** (+1%) |
| INT8 / XRAC system energy | 2.1–2.6× → about 3–4× | **2.35× measured, 3.06× clock-gated** (M2: 2.09× / 2.58×) | **Partial**: ≥ 3× only with projected clock gating; 4× gate not met |
| M1 / XRAC system energy | crosses 1.3× | **1.44× / 1.40×** (M2: 1.28× / 1.18×) | **PASS** |
| `ReLU²` sparsity at the input of `ffn_down`, BitNet-2B4T | (not predicted) | exact float zeros **26–28%**; zero I8_S codes **65–67%** (layer means 49–83%) | measured |
| Sparse `ffn_down` kernel vs bitnet.cpp dense I2_S | — | **1.30× at 1 thread; 0.93–0.97× at 4 threads (slower)**; bit-exact | weak |
| End-to-end gain if this were a bitnet.cpp PR | — | **+2.8% (1T, d=128) down to +1.0% (1T, d=4096); −0.2 to −0.5% at 4T** | **Not worth a PR** |

**Bottom line.** Int8 activations are a real *memory* win. Activation + state traffic drops from 4.94 to 2.14 µJ/token at 130 nm. That moves XRAC past the M1 gate and to 3.06× vs INT8 with projected clock gating. They are **not** a logic win: area and clock are unchanged, and logic energy improves only 6%. In XRAC the area is in the fix units (CSD shifters, 15 REC comparators, stage registers), not in the ternary adders, and those still run on the Q16 int32 state. On the CPU side, BitNet-2B4T's `ReLU²` gives 65% zero int8 codes at the input of `ffn_down`. But `ffn_down` is only 11% of the bytes streamed per decoded token, and a column-skipping kernel only beats bitnet.cpp's dense GEMV single-threaded. The measured end-to-end ceiling is under 3%. The biggest lever in bitnet.cpp decode is the **tied F16 `token_embd` / lm_head: 657 MB, 55% of every decoded token's bytes**.

---

## PART 1: `xrac_tile_i8` (`rtl_xrac/`)

### 1.1 What was built

| File | Role |
|---|---|
| `xrac_tile_i8.sv`, `tern_lane_i8.sv` | **New tile**, L = 16. `xrac_tile.sv` (M2) is untouched. Matvec input bus is **int8** (lanes read `x_in[7:0]`). Ternary lane accumulator is **24-bit** (`tern_lane_i8`). New **q8 pow2 quantizer** with 0 multipliers: `Q8_CLR/Q8_ACC` builds `qmax = max\|x\|` and reuses the fixA norm unit's existing `\|x_in\|` negator; `Q8_FIN` computes `qsh = #{i : qmax > 127·2^i}` (25 constant compares); `Q8_OUT` computes `clip(rsh(va, qsh), ±127)` on all 16 lanes and **reuses the shared fixC/fixA CSD barrel shifter** (`bshq(x, −qsh)`, with the round-half-up as a carry-in); only the ±127 clip is new per lane. `MV_OUT` folds the pow2 scale into fixC as `(e1+qsh, e2+qsh)` with one 9-bit add each. fixA, fixR (16-level shift leak on Q16 `h`), the pow2 gate, ReLU, the residual add and the 4-stage pipeline / LAT = 4 are bit-for-bit M2. The port list is identical to the M2 tiles, so `tb_gl.v`, `tb_stim.cpp`, `gl_compare.py`, `synth.ys`, `pnr.tcl`, `sta.tcl` and `power_split.tcl` are reused unchanged. |
| `gen_vectors_i8.py` | Loads the real trained `lm_I8_s1.pt` into `tools/bench_m4_int8_shift_deltanet.py` (read-only) and emits model, tokens, golden logits for all 49,920 tokens and 17 taps per layer. It **certifies every RTL width** on all tokens: max \|acc\| **7,561** (< 2²³); max qsh **13** (≤ 25); max CSD term **1,133,440** (< 2³²); max \|h\| **131,072**; max \|any Q16 value\| **1,219,705** (< 2²¹). It also asserts that the tapped re-implementation equals `int_forward_v2` bit-for-bit. |
| `tb_xrac_i8_cosim.cpp` | Verilator host: the full 4-layer model runs token by token, and every op (norm, quantizer, matvec, scale, recurrence, gate, ReLU, residual) is done in RTL. |
| `run_i8.sh`, `system_model_i8.py` | Flow stages `gen cosim synth pnr stim power calib system`, writing to `rpt_i8/`. The system model imports `system_model.py` (the same MODELED constants) and reads the M2 measurements from `rpt/system.json`. |
| `tb_stim.cpp` | One-line change: prints all 16 opcode counts (it printed 12). M2 parsing is unaffected. |

**Checkpoint.** Arm `I8`, seed 1, exact M4 recipe (1,200 steps × 32×256 tokens, text8[0:2M]), trained on the VM in 1,116 s: **val BPB 2.1430, int BPB 2.1432**, argmax agreement 0.969. M4 recorded 2.1526 for s1 on a different torch build (2.15.0 here), so this is a fresh checkpoint, committed as `results/m5a_hygiene/i8_train/lm_I8_s1.pt` (SHA-256 in `rpt_i8/sha256.txt`).

**Design iteration (reported, not hidden).** **v1** reduced `max|va|` over the 16 lanes in one cycle: a 32-bit negate followed by a 4-level comparator tree. That tree became the critical path, at **+0.21 ns slack → 50.5 MHz**, with 565,103 µm² mapped (`rpt_i8/v1_lanetree/`). v1 passed window 0 bit-exact. **v2** (final) does the amax pass on scalar `x_in` and shares the norm negator. It costs d instead of d/L cycles per quantized vector (**83,715 vs 79,935 cycles/token**, +4.7%), but area falls 21.6k µm² and f_max returns to 69.5 MHz. Every number below is for v2, and v2 was re-verified from scratch.

**Toolchain (identical versions to M2):** Verilator 5.020, Yosys 0.33 + ABC, OpenROAD `f12e2f47`, OpenSTA 3.2.0 (built with CUDD), Icarus 12, `sky130_fd_sc_hd__tt_025C_1v80` + ORFS LEF/`setRC.tcl`. **Calibration:** the unchanged M2 `xrac_tile` was re-run through this VM's flow. It gives **538,386 µm² mapped (M2: 540,850, −0.46%), +5.18 ns slack / 67.9 MHz (M2: +5.41 / 68.6), 832,493 µm² placed (M2: 835,040)**, so tool-to-tool noise is about 0.5% area and 1% f_max (`rpt_i8/calib/`). Every ratio below is beyond that noise, except the area and f_max deltas, which are inside it.

### 1.2 Bit-exactness (real trained model, real text)

| Run | Tokens | Tile invocations | Ints compared | Mismatches | RTL BPB |
|---|---|---|---|---|---|
| shard 0 (win 0–48; first 4 windows = all 17 taps / layer) | 12,544 | 11,941,888 | 19,595,264 | **0** | 1.99073 |
| shard 1 (win 49–97, all logits) | 12,544 | 11,941,888 | 3,211,264 | **0** | 2.20212 |
| shard 2 (win 98–146) | 12,544 | 11,941,888 | 3,211,264 | **0** | 2.15981 |
| shard 3 (win 147–194) | 12,288 | 11,698,176 | 3,145,728 | **0** | 2.22186 |
| **total** | **49,920** | **47,523,840** | **29,163,520** | **0** | **2.14323** (= reference int BPB 2.14323) |

Taps compared per layer: xn1, **q(xn1)**, f, c, g, h, o, **q(o)**, wo, h1, xn2, **q(xn2)**, w1, relu, **q(relu)**, w2, h2. Then the final norm, **q(nf)** and the logits. That is 16,000 ints per token for the tap windows. **Gate level:** the post-placement repaired netlist (Icarus + Liberty cell models) ran one full layer of token 100 on real traffic: **0 / 6,336** lane values mismatched (`rpt_i8/gl_compare_xrac_i8.json`).

### 1.3 The 4-tile comparison (sky130_fd_sc_hd tt 25 °C 1.8 V, L = 16, 20 ns clock, same methodology)

| Tile | `$mul` | mapped cells | **Logic area, Yosys (µm²)** | Post-placement (µm²) | Slack @ 20 ns | **f_max (MHz)** | P_dyn @ 50 MHz, real-text VCD (mW) | **E_logic/tok measured / clock-gated (µJ)** | cycles/tok |
|---|---|---|---|---|---|---|---|---|---|
| **`xrac_tile_i8` (M5A)** | **0** | 82,120 | **543,549** | 845,822 | +5.62 | **69.5** | **12.45** | **20.84 / 6.36** | 83,715 |
| `xrac_tile` (M2, Q16) | 0 | 80,921 | 540,850 | 835,040 | +5.41 | 68.6 | 13.88 | 22.04 / 6.81 | 79,363 |
| `m1_tile` | 85 | 289,542 | 1,988,483 | 3,786,174 | −10.33 | 33.0 | 20.27 | 32.18 / 10.56 | 79,396 |
| `int8_tile` | 101 | 296,696 | 2,027,831 | 3,869,751 | −11.31 | 31.9 | 23.67 | 37.70 / 16.14 | 79,647 |

- **i8 vs M2 xrac:** area 1.00×, f_max 1.01×, logic energy/token **1.06× lower measured, 1.07× gated**. The i8 tile has fewer always-active flops (396 vs 524: a 24-bit acc instead of 32-bit), so P_dyn falls 10%. It also runs 5.5% more cycles per token, which eats most of that.
- **i8 vs M1 / INT8:** area 3.66× / 3.73× smaller, f_max 2.11× / 2.18×, logic energy 1.54× / 1.81× lower measured, 1.66× / 2.54× gated.
- **Lane scaling (mapped):** L = 1 / 4 / 16 = 42,119 / 143,295 / 543,549 µm². The **per-lane slope is 33,354 µm², identical to M2's 33,353**: the smaller 24-bit adder and flops are exactly paid for by the Q8_OUT clip and the wider exponent mux. The fixed part grows 7,205 → 9,877 µm² (the q8 unit).
- **Power split** (`power_split.tcl`, same methodology as M2): always-active flops 396 (0.89 mW), gateable 5,159 (10.26 mW). The modeled enable duty is **0.157**, vs M2's 0.058, because the M2 duty rule counts every Q8_ACC cycle as busy. That is conservative and penalizes i8. Clock-gated P_dyn: 12.45 → 3.80 mW.

### 1.4 Full system (measured logic + MODELED SRAM; `system_model_i8.py`, constants identical to M2)

Only one memory-model change: `xrac_tile_i8` reads **1-byte** activations per matvec cycle (xrac and m1 read 4 B, int8 reads 1 B). It also pays the explicit q8 traffic, 2 Q16 reads + 1 int8 write per quantized element: 5d per layer + d for the head.

| Model | Node | Tile | E_weights (µJ) | **E_act+state (µJ)** | E_logic meas / gated (µJ) | **E/token meas / gated (µJ)** | tok/s L16 @ 50 MHz |
|---|---|---|---|---|---|---|---|
| 1.3M | 130 nm | **xrac_i8** | 8.886 | **2.136** | 20.838 / 6.363 | **31.86 / 17.39** | 597 |
| 1.3M | 130 nm | xrac (M2) | 8.886 | 4.940 | 22.038 / 6.807 | 35.86 / 20.63 | 630 |
| 1.3M | 130 nm | m1 | 8.886 | 4.940 | 32.181 / 10.558 | 46.01 / 24.38 | 415 |
| 1.3M | 130 nm | int8 | 35.510 | 1.612 | 37.700 / 16.138 | 74.82 / 53.26 | 401 |
| 1.3M | 7 nm | **xrac_i8** | 0.083 | 0.020 | 0.195 / 0.059 | **0.298 / 0.163** | 597 |
| 1.3M | 7 nm | xrac (M2) | 0.083 | 0.046 | 0.206 / 0.064 | 0.335 / 0.193 | 630 |
| 1.3M | 7 nm | m1 | 0.083 | 0.046 | 0.301 / 0.099 | 0.430 / 0.228 | 415 |
| 1.3M | 7 nm | int8 | 0.332 | 0.015 | 0.352 / 0.151 | 0.699 / 0.498 | 401 |
| 10M | 7 nm | **xrac_i8** | 0.644 | 0.118 | 1.512 / 0.462 | **2.27 / 1.22** | 77 |
| 10M | 7 nm | xrac (M2) | 0.644 | 0.340 | 1.599 / 0.494 | 2.58 / 1.48 | 81 |
| 10M | 7 nm | m1 | 0.644 | 0.340 | 2.335 / 0.766 | 3.32 / 1.75 | 54 |
| 10M | 7 nm | int8 | 2.575 | 0.099 | 2.735 / 1.171 | 5.41 / 3.85 | 52 |
| 50M | 7 nm | **xrac_i8** | 3.225 | 0.506 | 7.571 / 2.312 | **11.30 / 6.04** | 15 |
| 50M | 7 nm | xrac (M2) | 3.225 | 1.663 | 8.007 / 2.473 | 12.90 / 7.36 | 16 |
| 50M | 7 nm | m1 | 3.225 | 1.663 | 11.693 / 3.836 | 16.58 / 8.72 | 11 |
| 50M | 7 nm | int8 | 12.898 | 0.453 | 13.698 / 5.864 | 27.05 / 19.22 | 10 |

The 10M / 50M rows at 130 nm are in `rpt_i8/system_tables_i8.md`.

**System energy ratios vs `xrac_tile_i8` (measured / clock-gated). They are the same at both nodes, because SRAM and logic use the same CV² factor:**

| Model | INT8 / i8 | M1 / i8 | M2 xrac / i8 |
|---|---|---|---|
| 1.3M | **2.35× / 3.06×** | **1.44× / 1.40×** | 1.13× / 1.19× |
| 10M | 2.38× / 3.14× | 1.46× / 1.43× | 1.14× / 1.21× |
| 50M | 2.39× / 3.18× | 1.47× / 1.44× | 1.14× / 1.22× |

### 1.5 Why int8 did not shrink the silicon (honest analysis)

1. **The matvec adder was never the XRAC area.** My *estimate* (not a per-module measurement): a 32-bit ternary lane is about 32 flops + a 32-bit adder + a mux, roughly 1.5–2k of the 33.4k µm² per lane. The rest of each lane is the post-matvec fix datapath, all still Q16 int32 here: the shared 2-term CSD unit (2 × 34-bit bidirectional barrel shifters), 15 + 4 32-bit threshold comparators, the 3 × 34-bit pipeline stages and the REC adders. The measured slopes agree: narrowing the lane to 24 bits changed the per-lane area by +1 µm². The prediction assumed a MAC-dominated tile. That is true for `m1_tile` / `int8_tile`, where multipliers dominate, but not for XRAC.
2. **The int8 contract is narrow only at the matvec.** The certificate shows the *whole* model now fits far below int32: max \|value\| is 1,219,705 < 2²¹, and the CSD terms are < 2²¹. The as-specified design keeps the M2 Q16-in-int32 state datapath. **The clear next step is a 22–24-bit vector datapath**, certified on 49,920 tokens with 1.7× / 6.9× headroom. It would shrink the CSD shifters, comparators, stage registers and the state RF (4 B → 3 B). I did *not* build it: it is a second variant with its own co-sim, and it is unmeasured here.
3. **f_max** is set by the same path as M2: the `x_in` broadcast through 16-lane fanout buffering into the accumulator. An 8-bit operand only shortens the carry chain (+0.2 ns).
4. **The energy gain is real but comes from memory:** E_act+state is 4.94 → 2.14 µJ at 130 nm (2.3×). The logic gain is 6%.

---

## PART 2: real `microsoft/BitNet` (bitnet.cpp) vs XRAC on the same VM

**Setup.** bitnet.cpp at `0b341e58` (llama.cpp fork `390c3077`), clang 18.1.3. Model: the official `microsoft/bitnet-b1.58-2B-4T-gguf` `ggml-model-i2_s.gguf`, 1,187,801,280 B (SHA-256 in `results/m5a_hygiene/bitnet/versions.txt`). Kernel: **I2_S** via `setup_env.py`'s default x86 build (`-DBITNET_X86_TL2=OFF`). The decode path is `repack.cpp`, which hands each thread a row range of `ggml_gemv_i2_i8_s` → `ggml_vec_dot_i2_i8_s` (AVX2 `maddubs`). **TL2 was not run**: there is no TL2 GGUF for 2B4T, the converter needs the bf16 checkpoint, and `setup_env.py` generates TL2 kernels for 3B shapes (BM 160/320). The VM's measured STREAM-style read bandwidth (`roof512 bw`) is **41–43 GB/s at 1 thread and 144.9 GB/s at 4 threads**.

### 2.1 bitnet.cpp BitNet-b1.58-2B-4T (`llama-bench -p 128 -n 64 -d …`, 2 reps; tok/s ± sd)

| Threads | Depth | **Prefill pp128 (tok/s)** | **Decode tg64 (tok/s)** | ms / decoded token |
|---|---|---|---|---|
| 1 | 128 | 92.25 ± 1.68 | **20.87 ± 0.01** | 47.9 |
| 1 | 1024 | 73.02 ± 1.33 | 15.74 ± 0.46 | 63.5 |
| 1 | 2048 | 54.55 ± 0.74 | 12.54 ± 0.15 | 79.7 |
| 1 | 4096 | 35.40 ± 1.91 | 7.44 ± 0.09 | 134.4 |
| 4 | 128 | 312.92 ± 1.86 | **56.52 ± 0.99** | 17.7 |
| 4 | 1024 | 227.44 ± 4.62 | 42.69 ± 0.20 | 23.4 |
| 4 | 2048 | 175.63 ± 3.54 | 35.82 ± 1.47 | 27.9 |
| 4 | 4096 | 116.31 ± 4.98 | 26.10 ± 0.71 | 38.3 |

**Peak RSS** (`/usr/bin/time -v` over each whole sweep, up to 4096 + 192 context): **2.09 GB** at both 1T and 4T. At d = 128, decode streams about 1.19 GB per token: **24.8 GB/s effective at 1T (58% of STREAM) and 67 GB/s at 4T (46%)**.

**Where the bytes are** (GGUF, `gguf_info.json`). `token_embd` is **F16, 656.7 MB, tied as lm_head, so it is read on every token: 55.3%**. Other ternary matmuls are 388.3 MB (32.7%). **`ffn_down` is 132.7 MB, 11.2% of the file; it is 25.5% of the ternary weights (530.8M of 2.08B), not the ~31% assumed in the brief.**

### 2.2 Our XRAC-v2 1.5B roofline on the same VM (`roof512`, M4 tool unchanged; tok/s)

| Variant | Weight MB/token | 1T tok/s | 4T tok/s |
|---|---|---|---|
| XRAC-v2 1.5B dense (LUT-4, int8 head) | 417.9 | 44.67 | 110.90 |
| XRAC-v2 1.5B sparse w2 (p = 0.20) | 417.9 | 47.87 | 79.01 |
| HYB (7 Shift-DeltaNet layers), sparse | 425.4 | 41.71 | 82.28 |
| Q4_0 1.5B reference (ctx 1024, fp16 KV) | 825.2 | 17.51 | 48.92 |

**Honest comparison.** XRAC-v2 decodes 2.1× (1T) to 2.0× (4T) faster than bitnet.cpp 2B4T. That is **entirely bytes**: 0.42 vs 1.19 GB per token (an int8 32k-vocab head vs an F16 128k-vocab tied head, and no KV cache). Per byte, **bitnet.cpp is the more bandwidth-efficient kernel**: 24.8 / 67 GB/s vs our 18.7 / 46.3 GB/s effective. And XRAC-v2 1.5B uses **random weights**: it is a speed roofline, not a trained model, so there is no quality comparison. Our sparse-w2 path is also *slower* than dense at 4T (79 vs 111 tok/s), the same pattern as 2.3 below.

### 2.3 Real `ReLU²` sparsity entering `ffn_down` (probe: `tools/m5a_bitnet_sparsity_probe.cpp`)

The probe replaces llama.cpp's `eval-callback` example. The graph callback asks only for `ffn_sub_norm-<il>`, the exact f32 input of `ffn_down` in `src/models/bitnet.cpp`. Outputs are requested for **every** token, because otherwise the last layer computes only the final row. For each row it counts exact `0.0f` and zero **I8_S codes**, using `quantize_row_i8_s`'s exact rule `round(x·127/amax)`: these are the activations bitnet.cpp's kernel actually multiplies by 0. Prompts: text8 val (494 tokens), WikiText-2 test (707), C source (1,214). That is 2,415 tokens × 30 layers.

| Prompt | Tokens | **% exact zeros** (mean) | **% zero I8_S codes** (mean) | Layer-mean range, zero codes | Layer-mean range, exact zeros |
|---|---|---|---|---|---|
| text8 | 494 | 26.4% | **65.1%** | 49.1% (L0) – 82.6% (L2) | 12.6% (L29) – 44.6% (L1) |
| WikiText-2 | 707 | 26.6% | **66.3%** | 53.4% – 82.2% | 13.3% – 44.5% |
| C code | 1,214 | 27.6% | **67.0%** | 53.1% – 82.9% | 14.5% – 44.7% |

Per layer, text8. "Zero codes" is the I8_S zero fraction; min and max are over tokens. Full data for all prompts is in `sparsity_summary.json`; raw per-row counts are in `sp_*.jsonl`.

| L | exact | zero codes min / mean / max | L | exact | zero codes min / mean / max | L | exact | zero codes min / mean / max |
|---|---|---|---|---|---|---|---|---|
| 0 | .205 | .176 / .491 / .911 | 10 | .195 | .518 / .611 / .718 | 20 | .317 | .594 / .683 / .820 |
| 1 | .446 | .684 / .785 / .861 | 11 | .174 | .485 / .552 / .623 | 21 | .363 | .621 / .710 / .854 |
| 2 | .369 | .509 / .826 / .905 | 12 | .162 | .478 / .549 / .720 | 22 | .324 | .593 / .671 / .824 |
| 3 | .305 | .306 / .758 / .878 | 13 | .148 | .468 / .531 / .652 | 23 | .336 | .595 / .686 / .834 |
| 4 | .300 | .348 / .743 / .863 | 14 | .160 | .475 / .544 / .658 | 24 | .319 | .594 / .676 / .807 |
| 5 | .313 | .261 / .726 / .799 | 15 | .165 | .449 / .536 / .718 | 25 | .285 | .598 / .657 / .770 |
| 6 | .363 | .258 / .762 / .832 | 16 | .216 | .508 / .588 / .723 | 26 | .257 | .581 / .647 / .803 |
| 7 | .348 | .489 / .745 / .812 | 17 | .247 | .529 / .625 / .774 | 27 | .246 | .574 / .635 / .810 |
| 8 | .298 | .330 / .704 / .766 | 18 | .261 | .553 / .647 / .802 | 28 | .189 | .527 / .614 / .735 |
| 9 | .226 | .449 / .638 / .713 | 19 | .268 | .556 / .636 / .792 | 29 | .126 | .447 / .558 / .667 |

The sparsity is mostly *quantization* sparsity: `ReLU²` makes a heavy tail, so the per-row absmax is large and about 2/3 of the entries round to 0 in int8. Only about 1/4 are true `ReLU` zeros. Skipping zero codes is exact relative to bitnet.cpp, because those entries contribute 0 to both the `code·x` sum and the `−Σx` correction.

### 2.4 Sparse column-skipping `ffn_down` microkernel (`tools/bench_m5a_bitnet_sparsity.c`)

The benchmark runs the 30 real `blk.*.ffn_down.weight` I2_S tensors on 64 real text8 tokens × 30 layers of real I8_S rows from the probe dump. It is cold-RAM: each token streams all 133 MB before the next token starts. **Dense = bitnet.cpp's own `ggml_gemv_i2_i8_s`**, loaded with `dlsym` from its built `libggml-cpu.so` and called on the original bytes with the same per-thread row split. **Sparse** = column-major ternary codes, 640-output tiles, 20 zmm int16 accumulators, and only the nonzero int8 columns are visited. **Every (token, layer) is checked: sparse == colfull == dense − Σx, 0 / 9,830,400 mismatches in every run.** The nonzero column fraction is 0.3388, so sparse reads 44.96 of 132.71 MB per token.

| Variant (ms per token, all 30 `ffn_down`) | 1T dense | 1T sparse | **1T speedup** | 4T dense | 4T sparse | **4T speedup** |
|---|---|---|---|---|---|---|
| k-mask bit-planes (`kmovd k,m32`), prefetch 8 | 5.53 | 6.53 | 0.85× | 1.59 | 2.22 | 0.72× |
| k-mask, **cache-hot** weights (diagnostic) | 5.83 | 4.49 | 1.30× | 1.83 | 1.80 | 1.02× |
| `MULW` (`vpsrlvw`+`and`+`vpmullw`, no k-regs), prefetch 8 | 5.77 | 6.38 | 0.90× | 1.74 | 1.96 | 0.89× |
| `MULW`, **cache-hot** (diagnostic) | 5.23 | 3.26 | 1.60× | 2.93* | 1.44 | — |
| **`MULW`, prefetch 24 (final; 2 runs × 10 reps)** | **5.51 / 5.64** | **4.21 / 4.35** | **1.30×** | **1.57 / 1.64** | **1.70 / 1.69** | **0.93–0.97×** |
| same, prefetch 64 | 5.63 | 4.48 | 1.26× | 2.25* | 1.69 | — |

\* Dense 4T timings vary 1.57–2.93 ms between runs on this VM (shared-host noise). Only the paired final runs are used for the speedups.

**Why it is weak:**
- Cold sparse is 2.0× slower than cache-hot at prefetch distance 8, and still 1.3× slower at 24. So it is bound by DRAM latency on scattered 160 B column records, not by bandwidth: 45 MB per 4.2 ms = 11 GB/s.
- At 4T, dense streams 85 GB/s (58% of STREAM) with perfect hardware prefetch. The sparse version gets less parallel slack: 4 tiles of 640 rows and one barrier per layer.
- At 65% zeros, the bytes saved are less than 3×, which is not enough to beat a streaming, prefetcher-perfect dense GEMV.

### 2.5 End-to-end (Amdahl, measured kernel + measured llama-bench; `amdahl_final.json`)

f = dense `ffn_down` ms/token ÷ bitnet.cpp decode ms/token; s = the measured kernel speedup.

| Threads | Depth | Decode (tok/s) | f (`ffn_down` share) | s | **E2E speedup** | ceiling (s → ∞) |
|---|---|---|---|---|---|---|
| 1 | 128 | 20.87 | 11.6% | 1.30 | **1.028×** | 1.13× |
| 1 | 1024 | 15.74 | 8.8% | 1.30 | 1.021× | 1.10× |
| 1 | 2048 | 12.54 | 7.0% | 1.30 | 1.017× | 1.08× |
| 1 | 4096 | 7.44 | 4.2% | 1.30 | 1.010× | 1.04× |
| 4 | 128 | 56.52 | 9.1% | 0.95 | **0.995×** | 1.10× |
| 4 | 4096 | 26.10 | 4.2% | 0.95 | 0.998× | 1.04× |

**Verdict on a zero-retraining PR to bitnet.cpp: not worth it as-is.** The best case is +2.8% single-threaded at short context, and it is a slight loss on 4 threads. Even a perfect sparse `ffn_down` (s → ∞) caps at +4–13%. The prefill share was not measured.

### 2.6 What *would* make bitnet.cpp faster (from these measurements; projections are labeled)

1. **The tied F16 lm_head is 55% of every decoded token's bytes** (656.7 MB). Decode at d = 128 is bandwidth-bound: 58% of STREAM at 1T. A separate int8 / Q6_K output matrix would cut 1.19 → 0.88 / 0.80 GB per token. **PROJECTION** (bandwidth-proportional, not measured): about 1.35× / 1.48× decode at short context. It also needs a perplexity check. I tried `llama-quantize --allow-requantize --token-embedding-type q8_0|q6_k … I2_S`, but this fork's `llama-quantize` rejects `I2_S` as a target ftype (`rq_*.log`), so this stays unmeasured. M4's XRAC-v2 made the same choice (an int8 head), and that choice is most of its speed lead in 2.2.
2. **Sparse `ffn_down`:** only with a better memory pattern, e.g. structured, block-sparse or column-grouped sparsity (that needs training), or fusing the skip into the `ffn_sub_norm` + quantize step so that runtime nonzero lists cost nothing. The unstructured, zero-retraining version measured here is +1–3% at 1T.

---

## 3. Caveats (read before quoting)

1. **Post-placement, not post-route**, ideal clock, tt corner: the same as M2. Power uses zero-delay gate-level activity on one full layer (20,060 cycles) of token 100 on real text. The clock-gated column is a **projection** from measured per-flop power (no ICG netlist). For i8, the M2 duty rule (2 × busy fraction) gives 0.157 because Q8_ACC cycles count as busy, which is conservative.
2. **SRAM energy, area and leakage, and the 7 nm values, are MODELED** with exactly the M2 constants (Horowitz 45 nm, CV² scaling). The `xrac_i8` memory model adds 1-byte matvec reads and the explicit q8 traffic; everything else matches M2.
3. M2 rows come from `rpt/system.json` (the M2 VM). The same VM's calibration of the unchanged M2 tile differs from it by −0.46% area and −1% f_max. The i8 vs M2 area/f_max deltas (+0.5% / +1%) are **inside tool noise**: treat them as equal.
4. The `I8` checkpoint is a fresh seed-1 training run (val 2.1430). It is not M4's s1 file (2.1526), which was never committed.
5. bitnet.cpp: I2_S only (no TL2), 2 reps per point. Peak RSS is per whole sweep. llama-bench's `-d` uses a synthetic context, which is standard. The microkernel is standalone: in the real graph, `ffn_down` is interleaved with other weight streams, which makes it even colder. The cache-hot variants are diagnostics only. The probe forces outputs for all tokens, which changes only *which* rows of the last layer are computed, not their values.
6. XRAC-v2 1.5B roofline = random weights (M4 4C), so there is no quality claim. bitnet.cpp is a real trained 2.4B model.

## 4. Files

- RTL / flow: `rtl_xrac/{xrac_tile_i8.sv, tern_lane_i8.sv, gen_vectors_i8.py, tb_xrac_i8_cosim.cpp, run_i8.sh, system_model_i8.py}`. Evidence: `rtl_xrac/rpt_i8/`:
  - `cosim_shard*.json`, `cosim_trace_run.json`: co-simulation
  - `gl_compare_xrac_i8.json`, `stim_rtl_xrac_i8.json`, `iv_xrac_i8_run.log`: gate-level check
  - `xrac_tile_i8_L{1,4,16}_{coarse,generic,mapped}_stat.txt`: synthesis
  - `pnr_xrac_tile_i8_L16.log`: placement and timing
  - `sta_xrac_tile_i8_L16.txt`, `psplit_xrac_i8.*`: power
  - `system_i8.json`, `system_tables_i8.md`: system model
  - `vec_meta.json`: width certificate
  - `calib/`: toolchain calibration
  - `v1_lanetree/`: the superseded v1
  - `rtl_xrac_i8_real_text8.vcd.gz`, `stim_xrac_i8_excerpt.stim.gz`, `sha256.txt`
- Part 2: `tools/{m5a_bitnet_sparsity_probe.cpp, bench_m5a_bitnet_sparsity.c, bench_m5a_bitnet_sparsity.py, run_m5a_bitnet.sh}`. Raw logs: `results/m5a_hygiene/bitnet/`:
  - `llama_bench_t{1,4}.jsonl` + `.time`
  - `sp_*.jsonl`, `sparsity_summary.json`, `probe_*.log`, `prompts/`
  - `kernel*.jsonl`, `amdahl*.json`
  - `roof.jsonl`, `gguf_info.json`, `cpu.txt`, `versions.txt`
  - Training run: `results/m5a_hygiene/i8_train/`. Tool versions: `results/m5a_hygiene/toolchain_versions.txt`.

## 5. Reproduce (on a boat VM, never the laptop)

```bash
# Part 1 (deps as M2 report §8, + ~/venv torch/numpy, text8 at /tmp/t8/text8)
python tools/bench_m4_int8_shift_deltanet.py --run --arm I8 --task lm --seed 1 --steps 1200 --outdir ~/m5a/ckpt
cd rtl_xrac && EXPECT_BPB=2.1432 ./run_i8.sh gen cosim synth pnr stim power calib system
# Part 2: build microsoft/BitNet (setup_env.py's cmake line, I2_S), fetch ggml-model-i2_s.gguf, copy
# tools/m5a_bitnet_sparsity_probe.cpp over 3rdparty/llama.cpp/examples/eval-callback/eval-callback.cpp,
# build llama-eval-callback, run it with M5A_STATS / M5A_DUMP on each prompt, then
python3 tools/bench_m5a_bitnet_sparsity.py --extract $GGUF ffn_down_i2s.bin
python3 tools/bench_m5a_bitnet_sparsity.py --reorg sp_text8.jsonl dump_text8.bin acts_text8.bin 64
tools/run_m5a_bitnet.sh      # roofline, kernels, llama-bench; final kernel: clang -DMULW -DPFD=24
```
