Warning: Code Mode (experimental) isn't available: claude -p and Agent SDK apps get it only when CLAUDE_CODE_EXPERIMENTAL_CODE_MODE is in the env block of --settings (the SDK's settings option). Starting with the ordinary tools.
Warning: this sign-in ends between 2026-12-04 and 2026-12-07 (in 5 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
# Round 6 verdict

No files read or runs done. Verdict rests on numbers in your report only.

## Deflate the two "breakthroughs" first

- **XRAC "beats M1" = parity, not win.** Gap `−0.0045`. Your own XRABC seed spread = `0.0153` (2.1157 vs 2.1310). Gap is 3× inside noise at 2 seeds. Honest claim: "zero-multiply tax gone, within noise".
- **All of it at ~2.12 BPB on text8.** Small transformers reach ~1.1–1.2 there. Ranking in underfit regime can flip at convergence.
- **Zero-multiply buys nothing on existing hardware.** Multipliers are free on CPU/GPU. Win is ASIC only, and the 30–100× energy number has no RTL or synthesis behind it.
- **Patch-8 failed own gate, and Local-Only beat both arms.** That means the global backbone contributed nothing in 10 minutes. Equal-wall win is "more tokens seen while everything underfits", not proof patching works. Decode 6–9× is real but quality-uncontrolled.

## 1. BitAi v1: fatal flaw

**Your two winners are substitutes at the global level, not complements.**

- Patching already cut KV attention to `8.9%` of decode. Replacing it with recurrence saves at most that 9%.
- Price for that 9%: B2 showed the vector state costs `3.07×` teacher PPL. Matrix state is untested, and outer-product updates are not zero-multiply as proven (XRAC proof covers vector EMA only).
- Bad trade. Flip it:

| Part | Use | Why |
|---|---|---|
| Global (1 step / 16–32 bytes) | **Attention**, 2-bit weights | Cheap after patching. Quality lives here. |
| Local byte decoder (`V=256`) | **XRAC recurrence** | Runs every byte, so it is the new Amdahl wall. Needs ≤32-byte memory; XRA has 100% lag-32 recall. Vector state enough. |

Remaining holes:

- **Amdahl moves, not dies.** Bytes are ~3.5× more steps than BPE tokens. With global near free, speed = local decoder byte rate. 10× needs the local decoder at ~1/35 of dense per-token cost while holding quality. BLT got parity at 4.5–8 byte patches with ~2× FLOP savings, not 10×.
- **Training 3–5×: unlikely.** Ternary QAT with shadow weights is not faster than FP. All speedup comes from patching, measured `2.5–3.5×` step speed with crossing at `2.3–2.7×`. Expect ~2–3×.
- **Odds, my guess:** 5–10× batch-1 decode at ≤+0.03 BPB ≈ 35%. 3× training at matched quality ≈ 15%. ASIC claim: unknowable until RTL.

`★ Insight ─────────────────────────────────────`
- Amdahl applies to architecture choice: optimise the component that dominates *after* the previous fix. Post-patching, that is the per-byte decoder, not global mixing.
- A seed-spread check is the cheapest audit: an effect smaller than the gap between two seeds of one config is not an effect.
`─────────────────────────────────────────────────`

## 2. Hardware

**Local M3 Pro GPU.** 15–30M models fit; no rental needed for a 1-day run.

- If B1/D code is PyTorch, run it on MPS as is. No MLX port; a port means new bugs.
- Time the dense baseline first. If it has not plateaued in ~2 h, move that one arm to your existing Colab. Unconverged dense = invalid run, same as Round 5.

## 3. One experiment

**Step 0 (minutes):** XRAC lag-32/128/256 recall, 2 seeds. Lag-32 < 95% → use XRA as local decoder.

**Main:** byte-level text8, ~20M params, 2 seeds each, train to plateau (val gain < 0.005 BPB per +10% steps).

| Arm | Config |
|---|---|
| A | Dense-1 BPE-4096 transformer |
| B | Byte Patch-16, global attention, FP local decoder |
| C | Same as B, XRAC local decoder |
| D | Local-Only (no global) control |

**Validity:** A reaches ≤ ~1.4 BPB. Else run void, not a result.

**Pass (all):**
- B ≤ A + 0.03 BPB at plateau.
- C ≤ B + 0.02 BPB, and gap > 2× seed spread before calling any "win".
- B/C ≥ 5× bytes/s vs A: batch-1, KV-cached, 16 KB context, 1T CPU, measured not projected.
- Time to reach A's plateau BPB ≤ ½ of A's time.

**Kill:**
- D within 0.02 BPB of B → global does nothing on text8. Switch to enwik8 with longer context before any more architecture work.
- B > A + 0.08 → patching dead at this scale.
- C > B + 0.05 → XRAC stays ASIC-only side project.

Skipped: matrix-state/hybrid global, entropy patches, Patch-32, T128 stack. All wait on B passing.
Risk: text8 sanity bar (~1.4) and BLT numbers are from memory, not looked up; odds are judgment, not computed.
