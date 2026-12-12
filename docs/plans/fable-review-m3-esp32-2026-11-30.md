# Fable 5.2 Review — Milestone 3 (ESP32-C3 `rv32ic` Zero-Multiply Demo)

**Verdict: solid engineering, not yet a result.** M3 proves the engine is correct and tiny. It does not yet prove the engine is fast, or that the model is good. Judged from the pasted numbers only; I did not open the repo or report.

## 1. Strong vs weak

**Strong, rare:**
- Bit-exactness: 0/131,072 and 0/5.34M logits, train-side integer forward equals bare-metal binary. Most quantization papers never show this.
- No-multiply proof by construction: link error on `__mulsi3`, trap on `mul`, objdump audit. Hard to argue with.
- 1.9 KB `.text`, 184 B stack, 1.5–3 KB state, constant work per token.

**Weak:**
- No silicon. Every tok/s number is a CPI guess.
- 6 instr/trit is slow. An int8 MAC on rv32imc is ~4–5 instr/weight, so you are currently slower per parameter than what you claim to replace.
- 2.14 BPB at 1.28M params is poor. Small float LSTMs on text8 land around 1.6–1.8 (from memory, verify). The sample is word salad.
- Demo B is a template inverter.

## 2. Top HN attacks

1. **"C3 has a multiplier. You turned it off."** Zero-multiply buys nothing on this chip. It only matters for silicon (M2) or truly mul-less cores.
2. **"No board, no ESP32."** QEMU instruction counts plus an untested Wokwi sketch do not carry an "ESP32" title.
3. **"Regex does Demo B in 5 KB and microseconds."** Yours takes 2–3 s per command. 99.2% on generator-held-out data is in-distribution, and 10 hand prompts is anecdote.
4. **"Where is the equal-byte INT8 GRU?"** No baseline means no claim. The float STE of the same architecture is an upper bound, not a competitor.
5. **"Ternary RNNs, T-MAC, AdderNet, llama2.c-on-ESP32 exist."** The novelty must be stated narrowly: shift-only norm and recurrence, plus bit-exact train-to-deploy.

## 3. Scores

| Option | Score | Note |
|---|---|---|
| (a) M3 as-is | 4/10 | Fine as an engineering note; the comments will be the attacks above |
| (b) M3 upgraded | 6.5–7/10 | Needs LUT kernel, physical board, real benchmark, INT8 baseline |
| (c) M1+M2+M3 | 8/10 | Only if M1's curve keeps improving with `d` and M2 shows a real energy win at iso-accuracy; else 6 |

## 4. Upgrades

**Kernel: do it, expect about 2.5–3.7×, not 5×.** Re-encode 4 trits as one base-3 byte (0..80), and build an 81-entry sum table per 4 activations once per layer.
- Inner loop: `lbu, slli, add, lw, add`, roughly 1.1–2.0 instr/trit by itself.
- Table build is not free: at d=128 it is ~10k instr against ~20k for the matvec. Honest total is ~1.6–2.0 instr/trit.
- SRAM cost: +10.4 KB at d=128, +15.5 KB at d=192. This dents the "6 KB SRAM" headline.
- Low-SRAM alternative: two 16-entry bitplane tables (positive and negative nibble), ~2.3–2.5 instr/trit, +2–3 KB.
- Skip the 9-entry LUT, SWAR (no popcount on rv32ic) and row tiling; none gives a meaningful gain.
- Demo B lands at ~0.7–1.0M instr/token, so 80–190 tok/s on a C3. 100+ is credible; 250 needs S3 dual-core.
- Side benefit: straight-line code, so CPI becomes predictable instead of branch-dependent.

`★ Insight ─────────────────────────────────────`
- The LUT rewrite stays bit-exact for free: `acc` is `uint32` wrapping, and wrapping adds are associative, so any regrouping gives identical bits. The existing hash harness verifies it unchanged.
- Base-3 packing at 5 trits/byte (243 entries) would also cut flash 20%, but costs ~25 KB of tables at d=128.
`─────────────────────────────────────────────────`

**Task and baseline:**
- Replace synthetic Demo B with SNIPS plus MASSIVE-en, reporting intent accuracy and slot F1.
- Baseline: an equal-byte INT8 GRU on rv32imc, same `rdinstret` harness, with accuracy, instructions and bytes side by side.
- Keep the synthetic demo only as a toy, and concede the regex point up front.
- TinyStories in 300 KB is the best crowd demo, but only if M1's BPE numbers show coherent output.

**Hardware:**
- A physical C3 run is mandatory: measured tok/s and mJ/token. It needs a real board; VMs cannot do it.
- A WASM build of the header is about an hour and gives a one-click demo. It drives engagement but proves nothing about the MCU.
- Wokwi is not cycle-accurate, so it is a demo, never a timing source.

## 5. Plan

1. **Now, on VMs:** LUT-81 kernel, re-verified bit-exact, old and new instr/trit reported. WASM demo the same day.
2. **Next:** physical C3/S3 timing and energy; SNIPS/MASSIVE with the INT8 GRU baseline.
3. **Publish once, as (c).** Set kill criteria first:
   - M1 curve flat: ship only as an embedded engineering note.
   - M2 under 2× energy against an INT8 MAC at iso-accuracy: drop the silicon claim.

Do not post M3 alone, because the first comment will be "the chip has a multiplier".

Not checked: the report, the code beyond the pasted `xr_lin`, the text8 baseline figures, and C3 pipeline/CPI behaviour. LUT instruction counts are hand estimates, not compiled.
