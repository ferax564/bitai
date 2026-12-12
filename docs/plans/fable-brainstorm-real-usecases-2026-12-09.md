**Verdict: 0 clean survivors. Three least-bad bets, none above Medium-Low. Best one is deterministic telemetry compression, where bit-exactness is mathematically mandatory, not just nice.**

Read-only session, nothing run, no web check. Market facts below are from memory.

`★ Insight ─────────────────────────────────────`
- Razor filter that matters: property must be *mandatory*, not *better*. Any INT8 net is already bit-exact integer, so "deterministic" alone is no moat.
- 0-mul only pays where a multiply is truly expensive: SAT solvers, printed electronics, multiplier-less 8-bit MCUs. On every chip with a multiplier it buys nothing (ESP8266 win was 3.04× flash bytes, not ALU).
- DN4 write rule is sign-LMS in a learned feature space. So incumbents are LMS, kNN and hyperdimensional computing, not hash maps.
`─────────────────────────────────────────────────`

## Candidates

**A. Learned lossless compressor for ultra-expensive links** (primitives 1 + 3)
1. Problem: mud-pulse drilling telemetry (1–40 bps), Iridium SBD (~$1/KB), underwater acoustic modems. Buyer: oilfield service firms, sat-IoT tracker makers. Every bit has a price.
2. Razor: encoder and decoder must compute identical probabilities or decode diverges. Float neural compressors fail across hardware. Adaptive context mixers (lpaq-class) need MBs of RAM; encoder has <64 KB. Cloud can't help: link is the bottleneck.
3. Edge: static prior in XIP flash + tiny state (primitive 1), bit-exact online adaptation both ends (DN4), hashes already match Python/x86/RV32/WASM.
4. Killer: delta+Rice / LPC already near entropy; your own text8 result (Witten–Bell beat neural by 14%). Odds: **Medium-Low technical, Low commercial**.
5. Test: bits/sample on 2 public telemetry sets (Equinor Volve drilling, NASA SMAP/MSL) vs xz, zstd-dict, delta+Rice, LMS+Rice, frozen iso-flash Witten–Bell (`rust_bitai` has it). Gate: ≥15% smaller than best baseline fitting 512 KB flash / 64 KB RAM, on both sets.

**B. EMG per-user drift adaptation** (primitive 3)
1. Problem: myoelectric prosthesis control degrades daily with electrode shift and sweat. Buyers: Coapt, Ottobock; small volume. Consumer sEMG wristbands are bigger but in-house.
2. Razor: keys are continuous, per-user, drifting, so no hash. But LDA recalibration, kNN prototypes and hyperdimensional computing already do this, multiplier-free in HDC's case.
3. Edge: meta-learned in-context adaptation without backprop. Only real-data regime matching the T1-A statement.
4. Killer: HDC ties or wins; MCU has a multiplier anyway. Odds: **Low business, Medium-Low as paper's missing real-data win**.
5. Test: Ninapro DB6 (multi-day), DN4 in-context after 1 rep per gesture vs LDA-recal, kNN, online HDC. Gate: ≥3 pp inter-day accuracy at equal RAM.

**C. Model-checkable sequence model** (primitive 2)
1. Problem: certification (DO-178C, IEC 61508, IEC 62304) wants proofs, not test coverage. No buyer today; regulators still forming rules.
2. Razor: variable×variable multiplies (GRU gates) blow up bit-vector SAT. XRAC has none; C99 source goes straight into CBMC.
3. Edge: 0-mul + 0-float finally matters, to the solver, not the chip.
4. Killer: SAT blows up anyway at d=128; INT8 weight×activation is constant-multiply, so gap may be small. Odds: **Low commercial, Medium-Low paper**.
5. Test: CBMC on `xrac_infer.h` at d=16–32, prove "any single-char typo keeps output class"; same on INT8-GRU. Gate: XRAC proves in hours where GRU times out.

**D. Printed/flexible ICs (PragmatIC-class)** (primitive 2): only domain where 0-mul is physically mandatory (~10–20k gate budgets). But needed ML there is static classifiers; hardwired decision trees win. Odds: **Low**. Test: count NAND2-equivalents in existing `xrac_tile_i8` netlist vs that budget. One hour, no compute.

**E. Rad-hard / flash FPGAs without DSP blocks (RT ProASIC3, RTAX)** (primitive 2): real constraint, but FINN/hls4ml ternary nets exist since 2017, newer rad-tolerant parts have DSPs, and spacecraft fault detection is limit-checking. Odds: **Low**. Test: resource fit of KWS RTL on ProASIC3 via vendor tool.

**F. Multiplier-less 8-bit MCUs (PIC16, ATtiny, Padauk)** (primitive 1 kernel): billions of units, software multiply ~100 cycles. But flash is ≤14 KB, and decision trees are also multiplier-free. Odds: **Dead-Low**. Test: sequence task where tree on windowed features fails; I know none.

**G. FHE / zkML / MPC** (primitives 1 + 2): 
- **ZK: red herring.** Constant-weight multiply is free (linear constraint); shifts and compares cost bit-decomposition. XRAC's shift-heavy design is neutral or worse.
- **MPC: red herring.** Same reason.
- **TFHE: partly real.** Ternary weights cut noise growth, LUT fits programmable bootstrapping. Already known (FHE-DiNN, Concrete ML). No unfair edge.
- Odds: **Low**. Test: count bootstraps per token on paper.

**H. OTA feature for deployed XIP Wi-Fi fleets (ESP8285, BK7231)** (primitive 1): hundreds of millions installed, flash-bound. But installed sensors are 1 Hz power meters; speed irrelevant, thresholds work. Odds: **Dead**. Real residue: upstream 4-trit packing to ESP-DL/TFLM as a tooling contribution.

## Ranking

1. **A, compression.** Only candidate where bit-exactness, RAM-starved encoder and online adaptation are all required by the problem itself.
2. **B, EMG drift.** Unlikely product; best shot at one real-data DN4 win for the paper.
3. **C, model-checking.** Turns 0-mul into value where multiplies truly hurt.

Chance any becomes commercial: roughly 10%. Run A first; B and C only if A's gate passes or paper needs them.

`★ Insight ─────────────────────────────────────`
- I said "no more use-case screens" two reviews ago. A differs from the four killed screens: there the property was optional and tables won; here mismatch means decode failure.
- A's fair baseline is a frozen n-gram in the same flash, not zstd. Same trap as before: compare against the trivial exact structure first.
`─────────────────────────────────────────────────`

Skipped: web verification of Volve/Ninapro DB6 details, FlexIC gate budgets, lpaq RAM floor, and buyer volumes; no plan file (session has no write tool). The brainstorm file `fable-brainstorm-real-usecases-2026-12-09.md` holds only a tool warning, not content.
Risk: A's training must run on a cloud VM per repo rule 1, and its prior is your own text8 loss, so expect a kill.
