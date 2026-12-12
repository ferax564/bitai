Warning: Code Mode (experimental) isn't available: claude -p and Agent SDK apps get it only when CLAUDE_CODE_EXPERIMENTAL_CODE_MODE is in the env block of --settings (the SDK's settings option). Starting with the ordinary tools.
Warning: this sign-in ends between 2026-12-04 and 2026-12-07 (in 4 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
# Round 7 review + XRAC publish / silicon audit

## 1. Round 7 post-mortem

Close track. Scope kill precisely: **fixed-P, reset-local byte patching at ≤6M params / 20 MB is dead.** Do not write "byte patching dead"; BLT-style results exist at far larger scale.

Subtleties:
- **`P16-old` ≈ `D`** (2.1786 vs 2.1707). R6 "patch model" was a local-only model carrying 5M dead params.
- **Shuffle-Δ measures reliance, not benefit.** `P4-fix` leans on `g` by 2.62 BPB and still loses to `D`. Reset destroys more than `g` returns.
- **Untested variant:** stateful local (no reset) + `g` injected, or word-boundary patches. It can't lose to `D` by construction, but it must close 0.376 BPB to `A`. Low prior, so I'd not run it.
- **`D` dominates Pareto:** 5.6× speed at +0.376 BPB. No patch arm beats it on either axis.

## 2. What is publishable

Strongest artifact is XRAC, but three claims must go first:
- **"First":** MatMul-free LM (the `M1` lineage), ShiftAddLLM, DeepShift and AdderNet all exist. Defensible delta: multiplies removed from gating, norm and scaling too, with bit-exact `int32` forward.
- **"Synthesized RTL proof":** does not exist yet. Don't write it until Milestone 2 passes.
- **"Parity":** 2 seeds with 0.015–0.021 spread cannot resolve +0.003. Say "indistinguishable at n=2".

Biggest hole: your own 0-`mul` CM gets 1.68 BPB and XRAC gets 2.13. Any reader asks why a neural net at all. Paper must answer with scale.

**One must-run experiment: scaling curve against a real FP baseline.**
- Arms: FP16 MLGRU, small FP transformer, `M1`, XRAC, matched params.
- Widths: d = 192 / 384 / 512, 3 seeds each.
- Data: full text8 to convergence, plus one subword task (reuse the SmolLM2 distill setup).
- Question: does the zero-mul tax stay flat as d grows?
- Lag-1024 recall is a cheap add-on, not the main event.

T128 (1.16–1.20× over MLX 4-bit) is a solid separate engineering post, not a breakthrough.

## 3. Chip blueprint

**Doable on `boat.dev` CPU:**
- **RTL + co-sim:** SystemVerilog tile, Verilator against golden vectors from the `int32` checkpoint. Easy because the forward is already integer. Gate is 0 mismatches, not 99.9%.
- **Synthesis:** Yosys `stat` showing zero `$mul` cells is the RTL twin of your asm proof.
- **PnR:** OpenROAD-flow-scripts on `sky130hd` (real PDK) and `asap7` (predictive, relative numbers only).
- **Power:** OpenSTA with VCD from real text. Default toggle rates give fiction.

**Limit:** open SRAM is weak (OpenRAM on sky130 is sparse, ASAP7 uses fake-RAM abstracts). Memory area and energy must come from a labeled model, not the flow. This is simulation, not silicon.

`★ Insight ─────────────────────────────────────`
- Ternary weights already make the d² matvec add/sub-only in *both* XRAC and `M1`. XRAC removes only the O(d) elementwise multiplies, so its energy edge over `M1` shrinks as d grows.
- Per token, every weight is read once. With your Horowitz figures, SRAM fetch costs more than the adds, so the multiplier is not the energy bottleneck.
- The real levers are ternary weights (8–10× fewer bits than FP16), O(1) state (no KV cache), and no FP/rsqrt/SiLU hardware. "Zero-multiply" buys area and simplicity, not an order of magnitude in energy.
`─────────────────────────────────────────────────`

**Same-PDK tile comparison** (my priors, unmeasured; Milestone 2 replaces them):

| vs XRAC tile | Logic area | Weight memory | Energy/token |
|---|---|---|---|
| `M1` tile (ternary matvec + mult/rsqrt/SiLU gating) | 1.3–2.5× bigger | same | 1.1–1.5× worse, shrinking with d |
| INT8 dense MAC GRU | 3–6× per lane | 4–5× bigger | 4–8× worse |

**Order-of-magnitude XRAC numbers** (estimates from published bitcell sizes and your pJ figures):
- **Speed:** tok/s ≈ lanes × f / params. 256 lanes at 100 MHz gives ~20k tok/s at 1.3M params, ~500 tok/s at 50M.
- **Energy:** 1.3M params ≈ 0.5–2 µJ/tok at 45 nm-class. 50M params at 7 nm-class ≈ 2–10 µJ/tok, so 20 tok/s lands at 40–200 µW dynamic.
- **Area at 7 nm:** 10–50M params = 2.5–12 MB SRAM ≈ 1–5 mm². 100M ≈ 9–10 mm², roughly 10% of an A18-class die. 500M on-die is unrealistic, and leakage breaks the always-on budget.

**Nvidia Blackwell:** XRAC does not win, and there is no honest headline.
- No XRAC model exists at a quality anyone serves, so iso-quality J/token is undefined.
- GPUs amortize through batching, and their limit is memory bandwidth, not multipliers.
- An RNN cannot parallelize training over sequence.
- Only fair number: the same XRAC model on tile vs phone CPU vs GPU at batch 1, reported as context.

**iPhone:** XRAC does not replace the Neural Engine running a 3B LLM (order 0.1–0.5 J/tok, DRAM-bound). Its niche is the always-on tier: keyboard, intent, wake-word, sensor co-processor at sub-mW. Real competitors there are Syntiant-class chips and Ethos-U, not Apple or Nvidia.

## 4. Milestones

**M1: ML credibility gate** (the scaling curve above)
- PASS, all of:
  - XRAC − `M1` ≤ max(0.01 BPB, 1 seed-σ) at every width.
  - Gap to FP16 MLGRU does not widen with d and is ≤ ~0.10 BPB / ≤10% PPL.
  - `int32` parity |Δ| < 0.002 at d=512 with max|int| < 25% of 2³¹. Accumulators grow with d, so recheck.
  - Lag-1024 recall ≥ 95%.
- KILL: gap to `M1` > 0.03 at d=512, or gap to FP grows monotonically, or `int64` needed.

**M2: RTL + synthesis** (only if M1 passes)
- Build three tiles through the same flow: XRAC, `M1`, INT8.
- PASS, all of:
  - Bit-exact over ≥100k tokens.
  - Zero `$mul` cells.
  - Timing closes ≥50 MHz on sky130 post-PnR.
  - With the memory model included: ≥1.5× logic area and ≥1.3× energy/tok vs `M1` tile, or ≥4× energy/tok vs INT8.
- If XRAC is under 1.2× vs `M1` tile on both: zero-multiply is hardware-irrelevant. Reframe headline to "ternary + O(1)-state, FP-free LM" and demote fixR/fixA/fixC to an implementation detail.

Skipped: docs not updated (review only was asked here), and I did not open `r7-patch-repair-report.md`; I reviewed the pasted numbers. Risk: every silicon figure above is a back-of-envelope prior, so publish none until M2 measures them.
