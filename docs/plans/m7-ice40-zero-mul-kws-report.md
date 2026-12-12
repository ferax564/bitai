# M7 — Zero-Multiply KWS on iCE40UP5K: $0 Cloud Verification Report

**Date:** 2026-12-02 · **Compute:** one Boat `large` VM (8 vCPU / 16 GB), stopped after the run · **Code:** `fpga_kws/` · **Logs:** `results/m7_ice40_kws/`

## TL;DR

- **Hardware gates: all pass.** The full design routes on a real `iCE40UP5K-SG48` with **0 / 8 `SB_MAC16`**. It is PDM → CIC → shift-add FFT front-end → XRAC-I8 core, with the weights loaded from SPI flash into SPRAM. Usage is 5,079 / 5,280 LCs (96 %), 27 / 30 EBR and 4 / 4 SPRAM. Timing closes at 14.6 MHz (icetime) against the 12 MHz target. The flashable bitstream is `fpga_kws/build/kws_top_up5k.bin`.
- **The bit-exact hash passes.** All five targets give one 64-bit FNV hash, **`f911ab07d533187b`**: the Python integer reference, x86-64, bare-metal `rv32ic` (QEMU, `m=false`), `wasm32` (Node) and the **Verilator RTL of the routed design**. This covers 20 real spoken test clips fed as raw 1-bit PDM, with **0 mismatches**.
- **12-class accuracy passes.** The hero gets **95.24 %** in exact integer arithmetic on the official 4,890-clip test set. INT8 DS-CNN gets 94.29 % (C=64) and 95.19 % (C=144, the same weight budget). End-to-end through PDM → CIC it gets 94.79 %.
- **Equal false-accept rate fails.** Against the same-weight-budget INT8 DS-CNN-144, the hero's true-accept rate is **14–24 pp lower** at 0.1, 0.5 and 1 false accepts per hour (FA/hr). Against DS-CNN-64 it is +3.6 / −1.2 / −4.3 pp.
- **Grok's falsification test triggers.** A time-shared single-multiplier INT8 core is **smaller** than the XRAC core on the same chip. With 1 `SB_MAC16` it uses 1,768 LCs; bit-serial with 0 DSP it uses 2,070; the XRAC core alone uses 2,753.
- **The original front-end spec was falsified.** The FWHT front-end lost 4–7 pp in the sanity check, so the shipped front-end is a **shift-add FFT**. Its twiddles are 3-term CSD constants, so it still has 0 multipliers and 0 DSP.
- **Recommendation: conditional GO on the $30 board, but not as the "zero-multiply beats INT8" demo.** Details are in the last section.

## 1. Front-end: sanity check and the FWHT → shift-add FFT change

The same tiny float GRU was trained on 8k clips for 5 epochs on each front-end (`sanity_frontend.json`). The result decided the design.

| front-end (int8, 0-mul unless noted) | val acc |
|---|---|
| FWHT, 24 sequency bands, pre-emphasis / none | 78.5 % / 79.0 % |
| FWHT, 32 bands / + 2-term CSD Hann window | 81.2 % / 80.6 % |
| **FFT, \|re\|+\|im\| L1, rectangular mel L1 pools, log2q, int8** | **85.2 %** |
| float log-Mel (reference) | 84.8 % |

The L1-pool → integer log2 → int8 pipeline loses nothing against float log-Mel. **All of the loss comes from the Walsh basis.** Walsh functions are square waves: a single sinusoid spreads over odd harmonic sequencies, and the WHT magnitude changes with time shift. Pre-emphasis had no measurable effect (±0.5 pp), but it is cheap and it was kept.

**Shipped front-end** (`shift_frontend.py`, `c/kws_fe.h`, `rtl/fft_frontend.sv`, all bit-exact with each other):

- PDM → 3rd-order CIC (R=64, 20-bit wrapping registers) → `sat16(c3 >> 2)`.
- Pre-emphasis `x − x₁ + (x₁>>4)`.
- 512-point radix-2 DIT FFT with hop 256 (T=64 frames per 1 s). Each twiddle product is the sum of 3 signed round-half-up right shifts; the best 3-term CSD gives a maximum twiddle error of 1.5 %.
- `(|re|+|im|)>>4`, then 24 mel-spaced bin sums, then `8·floor_log2 + 3 mantissa bits − 96`, then int8 values plus a delta.

The CIC vs clean PCM gives only 5.3 dB "SNR" sample by sample. That figure is dominated by the CIC's ~1.5-sample fractional group delay and its droop. Only 37.6 % of the int8 features are identical. Even so, predictions agree on 97.6 % of clips and accuracy drops just −0.45 pp (see §2).

## 2. KWS head-to-head

Data and protocol:

- Google Speech Commands v0.02 with the standard 12-class split. Train is everything outside the validation/testing lists. Validation is TF-style (10 % unknown, 10 % silence).
- **Test is the official `speech_commands_test_set_v0.02` (4,890 clips).**
- Augmentation: ±100 ms shift plus background noise.
- The FAR stream is **3.78 h**: 13,209 never-trained non-keyword utterances from the testing and validation lists, plus the official test silence clips. It is scored in 1 s windows every 128 ms (106,376 windows). Each arm gets an identical detector: runs of windows with p_k ≥ θ, merged when less than 1 s apart.

| arm | weights | test acc | macro-F1 | TAR @0.1 / 0.5 / 1.0 FA/hr |
|---|---|---|---|---|
| **XRAC-I8-KWS, 0-mul FFT front-end, exact integer** | 270k ternary = 66 KB | **95.24 %** | **95.27 %** | **16.9 / 17.7 / 22.9 %** |
| same, end-to-end raw PDM → CIC → … (integer, full test set) | | 94.79 % | 94.82 % | — |
| same, float simulation of the integer model | | 95.17 % | 95.22 % | 16.0 / 17.0 / 22.4 % |
| XRAC-I8, float log-Mel front-end (ablation, 12 epochs) | 66 KB | 95.87 % | 95.87 % | 19.1 / 24.1 / 30.0 % |
| XRAC-I8, 0-mul FWHT (spec front-end, 32 bands, 12 epochs) | 66 KB | 92.94 % | 92.95 % | 7.5 / 9.9 / 19.1 % |
| INT8 DS-CNN C=64 (MLPerf-Tiny recipe, QAT) | 21.5 KB int8 | 94.29 % | 94.30 % | 13.3 / 18.9 / 27.2 % |
| INT8 DS-CNN C=144 (same weight budget, QAT) | 93.4 KB int8 | 95.19 % | 95.24 % | **31.3 / 34.8 / 46.5 %** |

The integer path matches the float simulation on 99.84 % of predictions (maximum frame-logit gap 13.5). Every intermediate is certified below 2³⁰; the largest is 2.65 M, and the norm sum is 115 M, below 2³¹.

**Gate verdicts (honest):**

- **Accuracy (≥ 88–90 %, within 2–3 pp of INT8): PASS.** The hero is +0.05 pp vs DS-CNN-144 and +0.95 pp vs DS-CNN-64.
- **Equal-FAR (within 2–3 pp): FAIL against DS-CNN-144**, at −14.4 / −17.1 / −23.6 pp. Against DS-CNN-64 it is mixed: +3.6 / −1.2 / **−4.3** pp.
- **The 0-mul front-end costs about 0.6 pp of accuracy and 2–7 pp of TAR** against float log-Mel on the same backbone. The Mel arm got this with less than half the epochs.

Caveats:

- **Low TAR for every arm.** At this FAR, thresholds sit at p ≥ 0.99999 against 3.78 h of hard negatives (real words). The FA/hr resolution is 0.26/hr, so "0.1 FA/hr" means **0 false accepts**: a bound, not a measurement. Reaching 0.1 FA/hr properly needs a stream of 10 h or more.
- **The window protocol resets the XRAC recurrent state for every window.** The hardware actually streams continuously, and continuous-mode accuracy and FAR were **not measured**.
- **Unequal epoch budgets.** The ablations ran 12 epochs because XRAC CPU training is slow; the hero and DS-CNNs ran 30.

## 3. iCE40UP5K hardware

The flow is `yosys synth_ice40` (no `-dsp`) → `nextpnr-ice40 --up5k --package sg48` → `icetime` → `icepack` (oss-cad-suite 2026-11-30). Pins are in `rtl/upduino_v31.pcf`.

| | XRAC full system (`kws_top_up5k`) | XRAC core alone | INT8 1-MAC, 1× SB_MAC16 | INT8 1-MAC, soft multiplier | INT8 1-MAC, bit-serial |
|---|---|---|---|---|---|
| `$mul` before techmap / **SB_MAC16** | 0 / **0** | 0 / 0 | — / 1 | — / 0 | — / 0 |
| ICESTORM_LC (of 5,280) | **5,079 (96 %)** | 2,753 | **1,768** | 2,501 | **2,070** |
| EBR (of 30) / SPRAM (of 4) | 27 / 4 | 9 / 4 | 2 / 4 | 2 / 4 | 2 / 4 |
| f_max (nextpnr; icetime) | 15.2 MHz; **14.6 MHz** | 14.9 MHz | 23.1 MHz | 23.7 MHz | 24.1 MHz |
| work | 96.0k cycles per 16 ms frame (core); 42.8k (front-end) | same | 3.75 M cycles per DS-CNN-64 inference (1.41 cycles/MAC) | same | 23.2 M (8.7 cycles/MAC) |
| at 12 MHz | **8.0 ms per 16 ms hop = 50 % duty**, streaming at 62.5 decisions/s | | 312 ms per inference: 31 % duty at 1 decision/s; needs ≥ 29 MHz at a 128 ms hop | | 1.93 s per inference: not real-time |

All gates pass for the system: 0 / 8 SB_MAC16, LC ≤ 5,280, SPRAM 4 / 4, EBR 27 / 30, f_max ≥ 12 MHz. The INT8 control core was checked bit-exact against an exact Python reference on a small net and on the full DS-CNN-64 shape, for both multiplier variants.

**Grok's criterion ("does a time-shared single-MAC INT8 core match our LUT count?"): yes, it beats it.** It uses 1,768 LCs plus one of the 8 idle DSPs, or 2,070 LCs with 0 DSP, against 2,753 for the XRAC core alone. On this FPGA, "0 multipliers" is **not** an area win.

What the XRAC design does win:

- **Streaming throughput per cycle.** About 2.8 ternary MACs per cycle at 62.5 decisions/s, against 0.71 MAC per cycle.
- **Weight capacity.** 270k parameters (72 KB image) fit in SPRAM. The same-budget DS-CNN-144 does **not** fit: 93 KB of weights plus about 36 KB of ping-pong activations exceeds 128 KB.

The INT8 core also needs its own MFCC front-end (FFT, mel and DCT, i.e. more multiplies or LUTs), which is not included above.

Other hardware notes:

- **Area work done to close the fit.** The first P&R needed 7,280 LCs (137 %). It fits after five changes:
  - one shared shifter-plus-adder ALU with round-half-up done through the adder's carry-in;
  - the microprogram moved into SPRAM;
  - 4 ternary lanes;
  - `floor_log2` comparator chains (more than 1,000 `SB_CARRY`) replaced with MSB bit-scans;
  - registered shift amounts for timing.

  At 96 % LC usage there is little room left for extras such as a UART or VAD.
- **The bitstream is model-independent.** The program, weights, biases and gains live in SPI flash at 0x100000 (`kws_flash.bin`, 72,496 B). The bitstream SHA (`93e2197b…`) is identical for the random-weight debug build and the trained build.
- **Board clocking.** The 12 MHz clock comes from SB_HFOSC. The PDM clock is 12 MHz / 12 = 1.0 MHz, not 1.024, which gives 15.625 kHz PCM — a 2.3 % frequency scale not covered by the simulations. Each 1 s window is cleared after 64 frames.

## 4. Four-target single-hash audit

The 20 clips are spread evenly over the 12 classes of the official test set and fed as raw 1-bit PDM: 1,064,960 bits per clip. Per clip the hash is FNV-1a 64 over [front-end words: (f_b, d_b) × 64 frames] followed by [core words: the hs of each layer, then (logit, pooled)].

| target | FINAL_HASH | audit |
|---|---|---|
| Python pure-integer reference (structural numpy) | `f911ab07d533187b` | ranges certified |
| x86-64 (gcc -O2) | `f911ab07d533187b` | |
| bare-metal `rv32ic` (QEMU `m=false,zmmul=false`) | `f911ab07d533187b` | objdump: 0 mul/div/rem/float, 0 helper calls, 0 undefined symbols; 4 s |
| `wasm32` (`clang --target=wasm32 -nostdlib`, Node) | `f911ab07d533187b` | wasm-objdump: 0 mul/div/rem, 0 float ops, 0 imports |
| **Verilator RTL of `kws_system`** (PDM strobe every 12 clocks, flash loaded over a bit-level SPI model) | `f911ab07d533187b` | 1,280 frames, 0 overrun or missed frames |

Result: **0 mismatches**, and 17 / 20 clips are classified correctly on every target.

One wasm finding: LLVM folds shift-add chains back into `i64.mul`/`i32.mul`, while GCC for rv32 does not. The fix was shift amounts read from a `volatile` table, so the audit counts real multiplies, not source text.

## 5. Power and coin-cell projection — DATASHEET ESTIMATE, no board measured

Inputs and assumptions:

- **Anchors:** iCE40UP5K static current 75 µA (Lattice), MP34DT01 at 0.6 mA (ST).
- **Assumed:** dynamic current of 40 / 100 / 200 µA/MHz, and about 100 µA for HFOSC.
- **Activity:** derived from the measured duty cycles (core 50 %, front-end 22 %).
- **Not included:** UPduino LDO quiescent current.

| dynamic assumption | FPGA current | + MP34DT01 (0.6 mA) | + low-power mic (~150 µA) | which dominates |
|---|---|---|---|---|
| 40 µA/MHz | 0.48 mA | 1.08 mA → CR2032 ≈ 209 h, 2×AAA ≈ 930 h | 0.63 mA → 360 h / 1,600 h | mic (MP34DT01); otherwise the FPGA |
| 100 µA/MHz | 0.93 mA | 1.53 mA → 148 h / 656 h | 1.08 mA → 209 h / 930 h | FPGA |
| 200 µA/MHz | 1.68 mA | 2.28 mA → 99 h / 440 h | 1.83 mA → 123 h / 548 h | FPGA |

**This is milliwatt-class (0.8–3 mW), not µW-class.** The clock is always on and the core runs at 50 % duty. A CR2032 cannot sustain about 1 mA well, so its hours above are optimistic.

## 6. GO / NO-GO on the $25 UPduino v3.1 + $5 PDM mic

**GO, but scoped honestly.** The board is worth $30 because:

- the bitstream already routes and closes timing with 0 DSP;
- the RTL is bit-exact to three software targets on real speech;
- the remaining unknowns can only be measured on hardware: the 1.0 MHz PDM clock, real mic noise, true mW, and continuous-stream behaviour.

**Do not pitch it** as "zero-multiply beats INT8." On this chip:

- a single-MAC INT8 core is 36 % smaller in LCs;
- the same-budget INT8 DS-CNN has 2× the TAR at equal FAR;
- the power is DSP-irrelevant milliwatts.

What the demo honestly shows:

- a complete multiplier-free (0 DSP) audio KWS pipeline from raw PDM;
- DS-CNN-level 12-class accuracy;
- streaming decisions every 16 ms;
- one hash across FPGA, RV32 and WASM.

Before claiming more, the next steps (in order):

1. Measure continuous-mode FAR.
2. Close the FAR gap with confidence-calibrated training and more unknown/negative data. Re-test at ≥ 10 h of negatives.
3. Measure current on the board.
4. Shrink the core to fewer lanes, or add clock gating at 50 % duty.

## Artifacts

- `fpga_kws/`: `shift_frontend.py`, `data_sc.py`, `train_kws.py`, `xrac_kws_int.py`, `power_m7.py`, `run_*.sh`
- `fpga_kws/c/`: C front-end and core, the 4-target driver, and the wasm runner
- `fpga_kws/rtl/`: CIC, FFT front-end, XRAC core, SPI loader, top level and PCF, the INT8 control core with its reference and testbench, and both Verilator testbenches
- `fpga_kws/build/kws_top_up5k.bin` and `kws_flash.bin`: what to flash
- `results/m7_ice40_kws/hw/`: logs and JSON for every gate above

Sources for the datasheet anchors: [Lattice iCE40 UltraPlus product page (static current 75 µA)](https://www.latticesemi.com/Products/FPGAandCPLD/iCE40UltraPlus), [iCE40 UltraPlus Family Data Sheet FPGA-DS-02008](https://pages.hmc.edu/brake/class/e155/fa23/assets/doc/FPGA-DS-02008-2-0-iCE40-UltraPlus-Family-Data-Sheet.pdf), [ST MP34DT01-M (0.6 mA)](https://www.st.com/en/audio-ics/mp34dt01-m.html), [DigiKey MP34DT01 listing](https://www.digikey.com/en/products/detail/stmicroelectronics/MP34DT01/3087727).
