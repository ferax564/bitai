# Fable 5.2 Joint Publishability Review — Milestones 1, 2 & 3.5

Caveat first: verdict from your summary only. Did not re-open the three reports or `rtl_xrac/`.

## 1. Score: 7/10 now

As blog + GitHub + demo: **7**. As MLSys / IEEE silicon paper: **5.5–6**.

Conditional 8 not earned:
- **"M1 scales cleanly": half met.** Trend clean (FP gap flat `+0.021 → +0.023`), but 400 steps at `~2.19` BPB is not a scaling result. Only shows early-training curves don't diverge.
- **"≥2× energy vs INT8": met by hair.** `2.09×` measured, on modeled SRAM, post-placement. STRONG gate failed on both arms (`1.28×` < `1.3×` vs M1, `2.09–2.58×` < `4×` vs INT8).
- **BPE G2 fail is real.** My gate was incoherent: at ~4 bytes/token, `+0.0394` BPB is `+11.4%` PPL, same quantity. `0.10` BPB would allow ~`+31%` PPL. PPL arm binds. Report as fail.

What holds score up: bit-exact chain (PyTorch → RTL → gate netlist → RV32 → WASM, `0 / 25M`). Rare, and reviewers can't argue with it. Area `3.68×` also robust.

Weak spots reviewers hit first:
- **INT8 GRU baseline undertrained.** Loss `0.03–0.04` vs XRAC `0.0002`. "99.2% vs 53.2%" is training-budget artifact until fixed.
- **instr/weight is flattering metric.** At equal bytes INT8 uses fewer instr/token (`600K` vs `903K`). Honest win is iso-width: `903K` at 99.2% vs `1.58M` at 91.2%, in 2.3× less flash.
- **`f_max` 2.08× is partly baseline choice.** Unpipelined `$mul` through Yosys/ABC is weak multiplier. Pipelined or Booth baseline closes much of gap.

## 2. Headline claim

> XRAC is a ternary-weight, multiplier-free recurrent language model whose inference is bit-exact from PyTorch to SystemVerilog to placed Sky130 gate netlist (0 mismatches over 25M integers on 49,920 text8 tokens) and to RV32IC and WebAssembly binaries containing zero multiply instructions. At d=192 its datapath takes 3.7× less standard-cell area than multiplier-based ternary and INT8 tiles and uses about 2× less modeled system energy per token than INT8, at a 0.02–0.05 BPB gap to its full-precision counterpart in short-budget (1.6M-token) training.

Must NOT claim:
1. **Quality parity or scaling.** No "matches FP", no "competitive with Transformers", no "scales to large models". 400 steps, `d ≤ 512`, untuned Transformer, BPE PPL gate failed.
2. **Silicon energy as measured silicon.** No "4×", no "69 µW language model", no "beats M1 on energy". 7 nm numbers are CV² projection. SRAM is modeled. Timing is post-placement. Appendix only, labeled projection.
3. **MCU win over INT8.** No "99% vs 53%", no "faster than INT8", no "runs on ESP32-C3". Baseline undertrained, task synthetic, no board, no wall-clock, no joules.

## 3. M4 int8 activations: likely `2.1–2.6×` → `~3–4×` vs INT8

Reasoning, not measurement:
- **Activation SRAM:** `4.94 µJ` → about `1.3–2.0 µJ`. Not full 4× cut: recurrent state and accumulators stay ~16–20 bit. Reaches rough parity with INT8's `1.61 µJ`.
- **What remains:** logic (`1.7–2.4×`) and weight SRAM (~4–5× by bits). System ratio lands between them.
- **Cross-check:** your own 7 nm projection at 10M–50M, where weight SRAM dominates, already gives `3.7–3.9×` (`1.63 mW / 442 µW`, `8.1 / 2.1`). Int8 activations pull small model toward same asymptote.
- **4× gate:** coin flip. Do not pre-announce.
- **Logic:** adder tree narrows from 32-bit to ~16–18-bit. Expect ~2× smaller area (not 4×), ~1.5–2.5× lower logic energy, `f_max` maybe 80–100 MHz.
- **vs M1:** SRAM share shrinks, so system ratio drifts from `1.28×` toward logic-only `1.46–1.55×`. Probably crosses `1.3×`, if M1 gets same int8 treatment.

Costs:
- `+0.02` BPB doubles FP gap (`+0.023` → `~+0.043`). Still inside `0.10` gate.
- Whole bit-exact chain and G3 must be re-run. Inter-layer requantization is new place for mismatches.

## 4. Closing checklist, by ROI

1. **Converge training, fix baselines (cloud only, cheap).**
   - Train XRAC, M1, FP-MLGRU at `d=384/512` to plateau, 3 seeds.
   - LR-sweep Transformer, or drop it.
   - Train INT8 GRUs to same loss plateau as XRAC.
   - Kills three biggest attacks at once.
2. **Physical ESP32-C3 plus one real dataset.**
   - Measure ms/token and mJ/token on board, LUT81 vs converged INT8 GRU.
   - Use SNIPS or MASSIVE intent.
   - Click WASM page in real Chrome, Safari, Firefox.
   - ~$5 and a day. Turns "QEMU instruction count" into "runs on chip".
3. **M2 post-route with fair baseline, M4 folded in if it passes.**
   - Full OpenROAD route + SPEF.
   - Pipelined/Booth multiplier baselines at iso-50 MHz.
   - OpenRAM Sky130 macro numbers replace Horowitz model, or stay loudly labeled as modeled.

Items 1 + 2 → **8–8.5**. Item 3 with M4 clearing `≥3.5×` post-route → **9**. Without item 1, nothing above 7.

`★ Insight ─────────────────────────────────────`
- Bit-exactness is the moat, energy is not. Lead with the chain, quote energy as bounded range.
- Iso-byte and iso-width baselines answer different questions. Publish both; hiding iso-byte instr/token (INT8 wins) gets found.
- Ternary's energy win lives in weight memory, not arithmetic. That is why advantage grows with model size and why int32 activations capped it at d=192.
`─────────────────────────────────────────────────`

Skipped: reading reports and RTL; all Q3 numbers are estimates, not runs. Risk: if converged FP gap widens past `0.05` BPB, headline sentence 2 needs rewrite.
