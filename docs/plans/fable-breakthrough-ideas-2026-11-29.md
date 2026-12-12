Fable review only. Nothing run; literature numbers from memory.

## Corrections first

- **PAQ not multiply-free.** Mixer = integer dot product `Σ w·stretch(p)`, update `w += err·st·lr`. cmix use floats + LSTM + backprop. "Zero floats, zero backprop" true only for PAQ counters.
- **`1.1–1.2` BPB = 100M regime.** At 10M train, expect lpaq-class ~`1.6–1.75`, small Transformer ~`1.5+`. Measure, no assume.
- **MatMul-free LM (Zhu 2024) not match Transformer.** Gap narrow with scale, crossing extrapolated.
- **DWN real** (ICML 2024, I think), proven only on tabular/MNIST scale. Cannot confirm any "LUT-LM".
- **Multiplies not bottleneck on M3.** Integer mul ~3 cycles, cache miss ~100+. Your T128 win came from bytes moved, not missing multipliers. Multiply-free pay only on FPGA/ASIC. Real currency here: memory bandwidth + cache misses.

## Ranking

| # | Breakthrough if works | Plausibility | Main trap |
|---|---|---|---|
| C1 | Low-med | High | Classical mixing deliver the whole gain, ternary features add ~0. Result = lpaq 2007 rebuilt. |
| C2 | Low | Med-high | Ternary matvec already adds. Remaining multiplies O(d) vs O(d²) adds, so removing them change <1% compute. Prior art: DeepShift, ShiftAddNet. |
| C3 | Highest | Lowest | No sequence-scale evidence. 1-day fail uninformative (optimization or capacity?). Big LUT nets = one cache miss per lookup. |
| C4 | Low as stated | High on code, ~0 on text8 | PAQ match model already do exact multiply-free copy. Fixed Hadamard keys on raw bytes = fuzzy string match, no semantics. `≥0.15` on text8 will fail, synthetic copy pass trivially. |
| C5 | Med-high | Low-med | Fastfood/ACDC/Monarch: structured lose to dense at equal width. Sign-diagonal hold ~3N bits per layer. Capacity bound: fewer bits = less knowledge. Fair metric = BPB at equal total bytes. |

By expected value: C1 > C5 > C4 > C2 > C3.

`★ Insight ─────────────────────────────────────`
- Witten–Bell won because count = exact sufficient statistic, calibrated free. Perceptron lacked both.
- n-gram table already is weightless LUT layer: context bits = address. C1 and C3 same family. Open question is where addresses come from.
- Value of retrieval live in keys. Random keys give string match, learned keys give induction.
`─────────────────────────────────────────────────`

## My two ideas

**A. Representation = address (count-trained weightless net).**
- Learn binary codes for words/contexts by counting only: Brown-style clustering, merge contexts with similar next-symbol histograms.
- Use code prefixes as LUT addresses for more count tables. Stack: layer-1 cluster ids become layer-2 symbol stream at word stride.
- Mix all tables in log-odds with shift-only update (err quantized to power of 2).
- Distributed + generalizing, zero gradients, zero multiplies. This is C3 trained WiSARD way, no STE. Relative: class-based Model M, strongest n-gram family in its day.

**B. XNOR prefilter attention on real LLM.**
- Keys stored 1 bit/dim after Hadamard rotation. Score = popcount. Take top-k by Hamming, exact rerank, read V only for top-k.
- Keys learned by model already, so C4's trap gone. Cut KV bandwidth ~16× at long context.
- Adjacent work: Reformer, MagicPIG (warn: top-k biased when attention diffuse).

## Bet #1: C1 staged, with A as the breakthrough arm

Run on CPU VM, same text8 10M split as the `1.961` number.

1. **Zero new code:** run stock `lpaq1` and `paq8l`. Held-out bits = size(train+test) − size(train). This is classical ceiling.
2. Build shift-only mixer: orders 1–6 + word-hash context + match model, ≤10 MB.
3. Add idea A: Brown-bit contexts.

- **PASS (stage 2):** ≤`1.70` BPB, and within `0.02` of same mixer with real multiplies.
- **PASS (stage 3, breakthrough claim):** ≥`0.05` BPB better than stage 2 at equal bytes, and beat `lpaq1`.
- **KILL:** stage 2 >`1.80`, or stage 3 gain <`0.02`. Then learned addresses add nothing, line done.

## Bet #2: idea B, offline, no training

M3 Pro, Qwen3-4B or SmolLM2, 8K-token contexts.

0. **Gate:** profile attention share of decode time at your real context length. <15% → kill before start.
1. Dump q/k per head. Measure attention mass captured by Hamming top-64.
2. Run sparse attention end-to-end, compare PPL.

- **PASS:** ≥`0.98` mass on ≥90% heads, PPL delta ≤1%.
- **KILL:** <`0.90` mass on >25% heads, or PPL >+3%.

C5 cheap pre-check if wanted: fit depth-2..4 butterfly to trained `up/gate` matrix, report rel L2. Expect bad. Kills post-hoc route only, from-scratch stay open.

Skipped: Astra side of review, any measurement, citation check. Risk: `1.70` bar at 10M is my estimate from 100M benchmarks; stage 1 lpaq run settles it in minutes, do that before writing code.
