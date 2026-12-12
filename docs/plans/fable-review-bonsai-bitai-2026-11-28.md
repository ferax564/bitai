Review from pasted text only, nothing run. `escha-w2-mlx-port.md` was not in the paste and I have no local file reader this session, so Track B judgment rests on the bridge doc's table alone.

## Solid

- **WHT codec math is exact.** The round trip checks out in all three modes (`>>4` / `>>7` / `>>8` plus sign unflip), and one inverse WHT after accumulation is valid by linearity.
- **Rotation rescues ternary PTQ.** Raw to `WHT_128` is +8.85 pp Top-1 on identical weights, a paired and large effect. Mechanism: a one-spike column becomes ±c on every coefficient, which ternary plus one scale encodes exactly. That is why Top-1 survives while the tails (BPB) do not.
- **Sampled conjunction features plus a perceptron readout beat linear.** The 39.82 → 41.43 and 48.15 (skip) gains are large enough to trust on one seed.
- **The freeze-then-reset-averager settle phase** is a correct design.

## Overclaimed / Confounded

**1. "9.14×" is measured against a padded baseline.**
- Only 65 byte values occur, so about 75% of the i16 matrix is dead rows.
- Against a vocab-compacted i16 (130 B/feature), 56 B/feature is **2.3×**.
- The "17.5× faster" is layout: the i16 path strides row-major and computes `sc*w - cached` per weight, while the ternary path is column-contiguous and pre-averaged. It is not a ternary win.

**2. `Rand-WHT_256` over `WHT_128` is 2× trits, not a better rotation.**
- In `WHT_128`, block 1 (classes 128..255) is all zero, so it becomes a `ZERO` block: 28 B stored, zero information.
- The sparsity numbers confirm it: 74.7% = 50% + 0.5 × 49.4%, and Rand256 is 49.0%. Trit density in live blocks is identical.
- Rand256 spends 256 trits and 2 scales on the same 65 live weights. Relative distortion is the same, but half the noise energy lands on classes that are never targets, so live-class noise drops about 3 dB. That explains the BPB and Top-5 gains.
- The Top-1 dip (−0.13 pp) is inside noise: unpaired SE is about 0.2 pp at n=107k, with overlapping contexts and one seed. It needs McNemar.

**3. `bpb_from_scores` does bias the comparison, but against Rand256.**
- T is the std over 256 logits, of which about 191 are dead. In i16 and `WHT_128` they sit at exactly 0; in Rand256 they carry noise.
- By Jensen, E[exp(n/T)] > 1, so the noise leaks softmax mass to dead classes and inflates T. Both effects hurt Rand256, so its BPB gain is likely real, but the size is uncalibrated.
- The absolute numbers are uncalibrated too: 2.92 BPB at 50% Top-1 is roughly 0.7 bits above what a calibrated model would give.
- Top-5 uses `above < 5` (ties count as hits) while Top-1 uses first-argmax. Raw ternary has mass ties at 0, so its 72.56% Top-5 is inflated.

**4. Ternary-iDFA is not DFA and not deep learning.**
- There is no fixed random B. The feedback is the true `W_out[t,j] − W_out[p,j]`, used only to pick two neurons to inhibit.
- Positive synapses never change after recruitment (the `slot.2 <= 0` guard). L1 is 4096 random, frequency-sampled skip-bigram/trigram indicators, 75% drawn from the last 4 bytes.
- "Zero hand-coded n-grams" is false: the n-gram template is hard-coded in `recruit_from_active`; only the instances are sampled.
- The doc comment claims dedup; the code has none.
- `use_hadamard` is stored and never read.
- MTP trains a separate `mtp_weights` that touches neither the hidden layers nor `out_weights`. So "depth=2 + skip + MTP" is exactly "depth=2 + skip".

**5. The Layer 2 claim is unsupported.**
- Standalone: +0.51 pp at 2× params.
- With skip: +0.20 pp Top-1, Top-5 down (80.48 → 80.44), BPB worse (3.5867 → 3.6121), at +1.05M params. That is a null result.
- L2 recruitment draws from L1 outputs and raw position bits with no guarantee of an L1 input, so some L2 neurons are plain bigrams, i.e. extra L1 width.
- The matched control, depth=1 with `H1=8192` (identical readout params), was never run. I expect it to match or beat depth=2.

**6. Sculpting is broken as implemented.** Final 41.43% is below the 43.84% reached before any sculpting, so the settle phase does not recover the damage. Causes:
- **One-way ratchet.** Counters only decrement; there is no potentiation when a neuron helps.
- **Self-kill.** The inhibitor is a random active input, and char-class bits of the neuron's own positions are always active when it fires. That is roughly 1 in 5 draws; once such a bit reaches −1, pre-activation is 2 − 1 < θ and the neuron is dead for good.
- **Selection on errors only.** A neuron that is right 90% of the time has the largest |W| and so ranks "most harmful" on its 10% of exceptions. Sculpting attacks the best features first.
- **Vacuous threshold.** `err ≤ −4` is reached almost immediately, giving about 146k nudges per epoch over 4096 neurons with 8 slots each.
- **Stale readout.** The 31% / 27% validation dips are partly an artifact: validation uses weights averaged since step 0 while the features shift underneath. The real damage is the final gap.
- **No diagnostics.** `fire_count` is never incremented, so dead neurons are invisible.
- The depth=2 comparison inherits this: L2 is recruited in epoch 2 on top of L1 neurons that are being killed.

**7. iDFA quantization drop (48.35 → 41.94), three hypotheses to test.**
- The skip model has about 30 always-on position and char-class columns acting as dense bias terms. Their ternary error is a systematic per-class bias on every token.
- Hidden and skip features are redundant, so logits are differences of large cancelling terms while quantization noise adds in quadrature.
- Possible silent scale clamp: the unnormalised WHT coefficient RMS equals the column L2 norm, and `s_raw.clamp(1, i16::MAX)` saturates on high-norm columns. Unverified; add a counter.
- The doc's "2-epoch averaging noise" explanation is the weakest of the candidates.

**8. Biggest missed Bonsai lesson: training through the quantizer.** Bonsai 2 and 2.5 have the same 5.93 GB footprint; SWE-bench went 60.8 → 75.6 from QAT and post-training, not the codec. BitAi ported the codec and did PTQ. On Track B, MTP heads are dropped at load, which leaves a 1.5–1.8× decode speedup unused.

## Do Not

- Do not scale to `H1/H2 = 8192/16384` or run the 4x `ngram-pcp` config before the sculpt and width controls.
- Do not publish "DFA", "deep", "breaks collapse" or "9.14×" as they stand.
- Do not ternary-PTQ real Escha experts at 1.75 bpw without QAT; expect collapse. The Metal kernel is also untested (MLX test skipped) and does `%3` per trit.
- Do not tune sculpt rate. Remove sculpting or redesign it.

## Top 3 next steps (1–2 h)

**1. Sculpt-off plus matched-width matrix (about 25 min compute).**
- Add `--dfa-sculpt 0|1`, and a `HashSet<[u32;3]>` dedup in `recruit_from_active`.
- Runs, 3 seeds each, standalone and with skip: d1/4096, d1/8192, d2/4096+4096. Use paired McNemar.
- Pass (sculpting removed): d1/4096 with sculpt off reaches ≥ 43.5% test.
- Pass (depth is real): d2 beats d1/8192 by ≥ 0.5 pp at p < 0.01 on all 3 seeds.
- Kill: otherwise rename to "conjunction mining" and drop L2.

**2. Fix the metric and baseline in `stats.rs` and `int_wht.rs`.**
- BPB: mask to seen classes, fit one scalar T on validation per variant.
- Tie-consistent Top-k, McNemar, and a scale-clamp counter.
- Compact the vocab to 65 → 128, giving one block (28 B/feature).
- Matched 56 B control: compact `WHT_128` with two-pass residual ternary, against Rand256.
- Pass: the single compact block reaches ≥ 47.5% Top-1 with calibrated BPB within 0.05 of Rand256. The headline then becomes 28 B/feature (4.6× over honest i16).
- Kill "randomised rotation wins" if residual ternary at 56 B matches or beats Rand256.
- iDFA split: quantize hidden columns only, then skip columns only. If skip columns carry more than 4 of the 6.4 pp, keep the ~2.1k skip columns in i16 (+1 MB).

**3. QAT in the loop on `ngram-pcp`.**
- For the last 2 epochs, predict with the ternary scorer, update the latent i16 weights, and lazily requantize dirty columns every 16 touches.
- Pass: ≥ 49.2% Top-1 at 56 B/feature (half the PTQ gap closed).
- Kill: less than +0.5 pp over 47.94. The gap is then codec-limited; go to residual or mixed precision.

`★ Insight ─────────────────────────────────────`
- Rotation gains must be compared at equal information, not equal file size. A `ZERO` block is stored bytes carrying no bits, which is what made Rand256 look like a rotation win.
- Error-only credit assignment is biased by construction: a mistake-driven perceptron gives no signal on correct firings, so any hidden-unit rule conditioned on mistakes punishes precision. It needs firing statistics on both outcomes.
`─────────────────────────────────────────────────`

Skipped: no code was run, and every predicted number (sculpt-off ≥ 43.5%, d1/8192 ≥ d2, the clamp) is a hypothesis from reading. Risk: `dead_zone`, `top_k` and `n_positions` defaults live in a `main.rs` I have not seen; if `dead_zone=0`, the self-kill happens on the first hit and is worse than described.
