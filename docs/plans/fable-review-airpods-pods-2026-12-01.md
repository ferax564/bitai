# Fable 5.2 Review — AirPods / `superultrainc/pods` Innovation Reality Check

**Fable verdict: razor correct. AirPods ideas are glue, not innovation. Real edge lives only where no host exists.** (Grok not reachable from this session; this is Fable only.)

## 1. AirPods / `pods` ideas

**(a) Product novelty: low.**
- ANC→Transparency on doorbell/name is a nice feature, but Apple already ships its cousins (Conversation Awareness, Adaptive Audio, iPhone Sound Recognition). Sony has Speak-to-Chat.
- On Linux I know of nothing integrated, so it is new there. But the audience is Linux + AirPods Pro owners: tiny.
- Users care about false-flip rate, not which net runs. One wrong ANC drop per hour and feature gets disabled.

**(b) XRAC novelty on host: none.**
- Host wake-word already costs <1% of one core. Mic and BT radio dominate energy. Saving multiplies on a CPU with free SIMD multipliers saves nothing.
- Only edge is small static binary. Porcupine and tract/TFLite-Micro are already small, so not a moat.
- Bigger hole: XRAC is verified as a `text8` char LM, not an audio model. No KWS accuracy number exists. A standard mel/FFT front-end needs multiplies, so the "zero-multiply" claim dies at the front-end unless you build a shift-add filterbank.
- WASM/Swift IMU demo: browser has multipliers. 134 KB is cute; it proves portability only.

`★ Insight ─────────────────────────────────────`
- Zero-multiply matters only where a multiplier costs something: area, leakage, or it does not exist. On a host it is free.
- In always-on audio chips, front-end, ADC and SRAM leakage often dominate, not MAC logic. `3.66×` logic area ≠ `3.66×` chip.
`─────────────────────────────────────────────────`

## 2. Where edge is real (ranked)

1. **FPGA / ASIC co-processor.** Strongest: you already have the RTL. No DSP blocks needed (iCE40-class); smaller die.
2. **Gate-starved silicon.** Flexible/printed ICs, rad-hard, energy-harvesting, in-sensor compute. Here a multiplier is a big share of the gate budget.
3. **Inside earbud / hearing-aid always-on domain.** Real, but Syntiant and in-house teams are there. Apple/Qualcomm will not license; second-tier audio SoC or hearing-aid vendors might. Needs iso-accuracy energy vs MLPerf Tiny KWS, not vs your own `int8_tile`.
4. **MCUs with no multiplier** (RV32I/E without M, 8-bit, ~$0.10 class). Caveat: most $0.50–$2 MCUs (M0+/M4) have hardware multiply and int8 CMSIS-NN works fine, so the window is narrower than pitched. Also 149 KB total does not fit the cheapest parts.
5. **Safety-critical / deterministic.** Weakest as pitched: any integer-only net is bit-exact. Your real asset is `O(1)` state, which gives fixed memory and a hard WCET bound. Market slow and small.

Evidence gaps to fix first:
- **Parity ≠ quality:** `0/29.2M` proves RTL matches the model, not that the model is good. Publish bpc vs a float baseline.
- **Capacity gap:** DN4 `71.8%` vs `95.5%` at `P=64` is real.
- **Thin BitNet result:** 6.14M tokens of "early" training is not conclusive.
- **Unmeasured energy:** the `3.06×` figure is projected.

## 3. Verdict

- **AirPods demo as flagship: distraction.** It invites exactly the question you asked. Build it only as a ≤2-day side toy.
- **One killer demo:** always-on keyword spotting on an iCE40-class FPGA using **zero DSP blocks, including a multiplier-free front-end**, on coin cell or solar, with a live µW meter.
  - Beside it: an int8 baseline at the same accuracy that does not fit or burns ~3×.
  - Plus the same input stream giving hash-identical output on FPGA, RV32 and WASM.
  - Then tape out on TinyTapeout/Sky130 for a measured silicon number.
- The multiplier-free audio front-end is the real research contribution. Without it the claim does not survive the audio domain.

Not checked: `superultrainc/pods` capabilities (64 kHz mic, D-Bus ANC), current Apple feature list and competitor power figures; all from memory, no search run. Risk: if KWS accuracy at iso-energy loses to DS-CNN int8, silicon pitch collapses, so measure that before anything else.
