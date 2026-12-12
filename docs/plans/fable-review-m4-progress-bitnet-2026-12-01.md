# Fable 5.2 Review — M4 Progress, `bitnet.cpp` Comparison & Breakthrough Path

Verdict: **7 → 7.5/10.** Progress is real, but none of it is on the axis that separates you from `bitnet.cpp`, which is trained quality at scale. I have no record of the earlier 7/10 session, so I take your summary of it as given, and the `bitnet.cpp` facts below are from memory, not re-checked today.

## 1. Progress

**Proven by M4:**
- **`int8` pow2 activations cost nothing measurable.** `+0.0045` BPB sits inside your seed spread (Q16 seeds differ by `0.014`, I8 by `0.019`).
- **Overflow risk at `d=4096` is dead, by proof.** Worst case is `127 × 16384 = 2.08M`, about 22 bits. Accumulators can be 24-bit and activation buses 8-bit.
- **Integer delta rule does not blow up.** `max|S|` stays ≤0.034% of `2³¹` and `int − sim` ≤ 0.0025 BPB.
- **Bit-exact across ISA, thread count and dense/sparse.** This is your most underrated result.
- **`Shift-DeltaNet` is nearly free on CPU** (`0.58%` of decode).

**Not proven:**
- **"`I8R2` beats `Q16`."** One seed at `2.1273` against Q16 seeds of `2.1315`/`2.1455` is a tie. It needs 3+ seeds.
- **`Shift-DeltaNet` helps quality.** On text8, `HYB` ties with 6% more params and `DN4` is `+0.077` BPB worse. Its whole case rests on recall, which is MQAR, which is unfinished.
- **M2 at 3–4× vs INT8.** 4A removed the blocker, but nobody re-synthesized `xrac_tile` at 8-bit, so it is still a prediction.
- **`p=15%` sparsity at 1.5B.** It was measured at `d=192` and synthetic in 4C. It matters little: sparse only buys `1.27×` over dense.
- **Using 128K context.** 4C measured the cost of a 128K stream, not the capability. The state is `7 × 32 × 64 × 64` int32 = 3.67 MB, roughly 2K key slots per layer.
- **Ternary tax vs float.** No float same-arch ceiling appears in the table.

`★ Insight ─────────────────────────────────────`
- 4C is a memory-bandwidth result, not an arithmetic one. `39.49 GB/s ÷ 418 MB ≈ 94 tok/s` is the roofline; dense XRAC hits 79% of it and `Q4_0` hits 82% of its own (`47.9`). The `1.9×` at 1K is simply `825/418` bytes.
- So zero-multiply buys nothing on CPU. It pays only on silicon and MCUs.
- The 17–24× at 128K is a property of any O(1)-state model (RWKV, Mamba), not of ternary. The honest baseline there is a quantized RWKV-7 or Mamba, not a `Q4_0` transformer.
`─────────────────────────────────────────────────`

## 2. vs `bitnet.cpp` (BitNet b1.58 2B4T)

| Axis | `bitnet.cpp` | BitAi / XRAC-v2 | Winner |
|---|---|---|---|
| Trained model | 2B params, 4T tokens, MMLU ~53, public on HF | 1.28M params, 9.8M chars, text8 | **Them, by about 6 orders of magnitude** |
| Ecosystem | Microsoft, GGUF, large community | none | **Them** |
| Recipe novelty | already ships ternary weights, 8-bit activations and `ReLU²` | same ingredients, plus pow2 scales and a LUT square | Tie; `int8 + ReLU²` is catch-up |
| Arithmetic | float norms, softmax and absmax scaling | 0 mul, 0 float end to end | **You** |
| Short-context CPU speed | ~2 bits/weight, bandwidth-bound | 2.23 bits/weight, bandwidth-bound | **Expect parity (~1.0–1.3×), not 1.9×**; unmeasured |
| 32K–128K | trained at 4K context; KV cache grows | flat 477 MB, ~97 tok/s | **You on cost; capability unproven** |
| Determinism | not bit-exact across ISAs | identical hash on 6 configs | **You** |
| MCU / ASIC | needs FPU or multipliers, plus KV RAM | no multiplier, 8-bit buses, fixed state | **You, if the 8-bit tile is re-measured** |

They win everything a user can download today. You win everything that needs a multiplier-free, fixed-memory, bit-reproducible machine, and no trained model yet shows that machine is worth running.

## 3. Breakthrough path

**Thesis:** one bit-exact integer program, with no multiplies and constant memory per token, that runs identically from MCU to ASIC to AVX-512 at BitNet-class quality per parameter. Don't lead with "faster than `bitnet.cpp` on CPU": at short context you will tie, and at long context the reply is "so does RWKV".

**MQAR warning before you celebrate:** `DN4` at `0.18` while the float transformer sits at `2.35` means the baselines are broken or handicapped. A float transformer solves MQAR trivially. The result counts only if `FPTF` also reaches ~0 and `DN4` gets the same token-shift and curriculum as the other arms.

**#1 next experiment: matched-budget quality at non-toy scale.**
- **Setup:** 30–100M params, BPE, 0.3–1B real tokens (whatever one Colab run fits), same tokens and params for every arm.
- **Arms:** float transformer, BitNet-b1.58-recipe transformer, `I8R2`, `HYB`.
- **Evals:** perplexity, plus recall at distances beyond the transformer's training window.
- **Pass (8.5+):** `HYB` within 5% perplexity of the BitNet-recipe arm, `int − sim` ≤ 0.002, and recall holding past the window.
- **Kill:** more than 10% worse perplexity, or recall collapsing beyond ~2K associations. Then the thesis shrinks to an MCU/ASIC niche and you should stop the CPU-scale pitch.

**Cheap hygiene in parallel (about an hour each):**
- Run the `bitnet.cpp` 2B4T binary on the same EPYC.
- Re-synthesize `xrac_tile` at 8-bit to turn the 3–4× prediction into a measurement.
- Run `I8R2` on 3 seeds.

Skipped: I ran no tools, read no repo files, and did not check the `bitnet.cpp` figures against current sources.
Risk: the parity prediction against `bitnet.cpp` is a roofline argument, not a measurement.
