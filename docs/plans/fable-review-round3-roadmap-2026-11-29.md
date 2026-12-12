# BitAi roadmap review: Fable 5.2 + Astra (`gpt-6.2-astra`)

Both reviews done independently, same brief. Neither reviewer read BitAi repo — verdicts rest on numbers in brief plus priors. Astra got brief with paths stripped.

## Verdicts (both reviewers agree on all five)

| Path | Verdict | Why |
|---|---|---|
| 1 | **Keep, baseline first** | Result uninterpretable until real classical baseline exists. |
| 2 | **Freeze** | Done primitive. Reopen only if real workload shows table access dominates. |
| 3A | **Freeze** | Amdahl kills it; no trained weights, speed-only proof. |
| 3B | **Freeze, no cloud spend** | 71 PPL vs 25 PPL gives no basis to buy 100M–1B tokens. |
| 4 | **Keep, profile before port** | Only path with trained weights. Premise behind port likely wrong (below). |

## Three premises in brief that look wrong

**1. "Every Escha projection is large enough to be bandwidth-bound" — likely false.**
- A3B MoE experts are small. From memory, Qwen3-30B-A3B is hidden 2048, expert width 768, 128 experts, 8 active; Astra assumed 512. Check actual config.
- Either way, about 1–1.6M weights per expert projection.
- Your own data: T128 loses to MLX 4-bit by 1.8× at 12.6M weights (6144×2048), wins only at ≥25M.
- Expert mat-vecs sit 10× below loss regime. K-tiling wins will not transfer as-is.
- Likely bottleneck is routing, gather, and per-expert kernel launches. Fix there is one batched launch over 8 experts.

**2. Wrong comparator for Path 4.**
- 35B at 4-bit is 17.5 GB before scales and cache. Does not fit in 18 GB.
- So Escha-W2 value on M3 Pro is capability, not speed vs MLX 4-bit.
- Right comparator: best 4-bit model that fits (14B class), on quality and tok/s.
- Escha quality itself needs measuring; "frontier quality" is asserted, not shown.

**3. Path 1 pattern ceiling and "pure-integer, no backprop" claim.**
- Two exact-byte literals at distinct positions among 8 give C(8,2)·27² = 20,412 patterns, not ~28K. Both reviewers got same number. Something else explains gap; find it.
- 32K neurons already exceed 2-literal pattern space. Width cannot help; only 3-literals can (C(8,3)·27³ ≈ 1.1M).
- PPM and count-based KN are also pure-integer, no backprop. If they win at same size, novelty claim collapses.

## Specific questions

**Cap suppression: how much BPB on table?**
- Astra: 0 to 0.05, regression plausible. Me: under 0.10 at best. Need 0.205 to hit 2.00. Cap alone will not get there.
- 90% of matches dropped is not 90% of information dropped; conjunctions share literals and are heavily correlated.
- Real damage is scan order: same low-index neurons always win, rest never learn. That explains 22% dead and weak 16K→32K gain (0.03).
- Risks of uncapping:
  - 6.5× (16K) to 10.4× (32K) more updates per token.
  - Correlated votes swamp rare evidence, giving overconfident probabilities.
  - Integer accumulator saturation.
  - Calibration scale shifts; refit on validation only.
- Prefer ranked top-K (256/512) over uncapped.

**Classical baseline: where it lands.**
- Astra prior: order-5/6 KN or PPM on same 10M lands 1.8–2.1 BPB. Mine: about 2.0–2.1. Both are priors, not measurements.
- Implication: DFA at 2.205 is probably behind today. Beating tiny 18K-bit hashed reference proves little.

**3B vs 4.**
- Path 4 is clearly higher leverage, but for capability, not for kernel port.
- 3A arithmetic (Astra): 4B MLP is 0.343 ms on MLX4 vs 0.325 ms on T128. That is 5.5% on MLP, about 1.04× end-to-end at best.
- 3B hybrid (T128 MLP + 4-bit attention) is still untested hypothesis. Only reopen if Path 4 shows sub-2-bit runtime is worth owning.

## Next sprint, ordered

1. **Profile Escha-W2, then port at most one kernel.**
   - Read config for real expert shapes.
   - Per-op breakdown of warm batch-1 decode at 512 and 4,096 context; prefill separately; peak memory; swap growth.
   - Stop if target kernel is under 20% of decode time.
   - Keep port only for ≥10% median end-to-end gain over 5 runs, with reference agreement and no swap growth.
2. **Path 1 baseline.**
   - One order-5/6 KN or PPM in Rust, same split, frozen test state.
   - Report unrestricted and ≤10 MB results, serialized size, throughput.
   - Skip 4× hashed baseline until this exists.
3. **Separate cap size from scan order.**
   - At 16K and 32K: original 128, shuffled-order 128, ranked 512.
   - Uncapped at 32K only if 512 improves validation BPB within 3× train time.
   - Advance for ≥0.02 paired BPB gain with CI excluding zero; else close cap tuning.
   - 3-literals and 16-position context get one ≤10 MB trial only if best DFA is within 0.10 BPB of size-matched classical baseline. Otherwise freeze Path 1.

One disagreement on order: I would run step 2 before step 1. It is one day of work and decides whether Path 1 is science or hobby. Astra puts Escha first for practical upside.

Not checked: BitAi repo, Escha-W2 config, any number in brief. Expert shapes and baseline BPB are priors. Risk: if Escha experts turn out large, premise 1 flips and kernel port becomes worth doing.
