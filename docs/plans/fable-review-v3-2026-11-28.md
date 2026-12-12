Spec below written from your numbers only: BitAi tree not read (no file access to it this session), so existing-file ownership is by rule, new files by name. Cannot dispatch Opus agents from here; spec is for you to launch.

## 1. Audit verdict

- **Held: sculpt-off.** 50.12 ± 0.07 over 3 seeds, 0 dead neurons. But A/B changed sculpt and dedup together, so attribution not split.
- **Held: depth kill.** Matched params, all 3 seeds, both metrics. Kills *this* L2 recruitment rule, not depth in general. Rename correct.
- **Held: CompactRes128 > RandWHT256 at equal bytes.** Two models, z > 20. Residual pass beats wider random transform.
- **Hidden-vs-skip finding is mostly byte share.** Hidden = 0.54 MB, skip = 0.27 MB. Drop per MB saved: 0.63/0.29 ≈ 2.2 pp vs 0.32/0.15 ≈ 2.1 pp. Same per-byte sensitivity; drops are additive (−0.63 − 0.32 ≈ −0.98). Hypothesis #7 dead, but "hidden more fragile" also not shown.
- **QAT Compact128 "pass" is marginal.** 49.24 vs 49.2 bar, one seed, seed SD 0.07–0.17. McNemar z covers sample noise, not seed noise. QAT latencies ("~") are copied, not measured.
- **QAT CompactRes dip is a budget confound.** QAT arm had 2 averaged epochs vs 5, and PTQ gap was only 0.41 pp. Fair test: 5 warm + 2 QAT vs 7-epoch PTQ, averager not reset.
- **+2.77 pp over `ngram-pcp` is a weak-baseline claim.** Likely cause: mined conjunctions cover skip-grams and class wildcards over 8 positions; pcp is contiguous ≤5-gram, 1 seed. Missing: count-based baseline (backoff n-gram/PPM). Small char transformers reach roughly 2.1 BPB on this corpus, so 2.34 is not state of the art.
- **Ternary is memory-only today.** 1.3–3.3× slower than i16. At |V|=65 the whole table sits in cache, so NEON unlikely to flip it. Speed claim only testable at big table (64K × 256). Also Compact128 28B loses 5.73 pp on conjunction model: not portable without QAT.

`★ Insight ─────────────────────────────────────`
- WHT linear: accumulate ternary columns in transform domain, one inverse WHT per token. Per-column WHT would explain slow path.
- Speculative drafting needs whole-token match. Byte LM at 53% top-1 gives ~0.53⁴ ≈ 8% on 4-byte tokens. Measure greedy run length before building anything.
`─────────────────────────────────────────────────`

## 2. Strategic decision

- **Go: Track 1, narrowed.** Width scaling on enwik8 only. Arity 3/4, recycling, QAT deferred: one variable per round.
- **Go: NEON kernels**, benchmarked at 64K × 256 where cache pressure is real.
- **Go: Track 2 slice.** MLX venv + PTQ perplexity + kernel microbench on SmolLM2-135M. Qwen3 QAT distillation not a 2-hour job.
- **No-go: Track 3 build.** Gate it with run-length metric from Agent A.

## 3. Opus workplan

Shared rules: one git worktree and `CARGO_TARGET_DIR` per agent. Existing file has exactly one owner. All µs numbers provisional until re-run solo (3 agents on 12 cores corrupt timing).

**Agent A: enwik8 scale-up**
- Owns: new `rust_bitai/src/bin/bench_enwik8.rs`, new corpus loader module, existing miner/trainer files. No quant files.
- Build:
  - Byte-level loader, split 90M/5M/5M, |V| = seen bytes.
  - `d1 + skip` at 8K/16K/32K/64K on first 10 MB, 1 seed.
  - Best width: 1 epoch on full 90M.
  - Rerun `ngram-pcp` on same data.
  - Eval adds greedy consecutive-correct run-length histogram.
- Pass: test CalBPB ≤ 2.3 and beats `ngram-pcp` by ≥ 0.05 BPB. Stretch ≤ 2.0.
- Kill: 64K gains < 0.03 BPB over 32K, or BPB > 2.6.
- Track 3 gate: P(run ≥ 4 bytes) ≥ 40%, else Track 3 dead.

**Agent B: NEON ternary kernels**
- Owns: new `rust_bitai/src/neon_kernels.rs`, new `rust_bitai/src/bin/bench_kernels.rs`, existing ternary/WHT files. No trainer files.
- Build:
  - `std::arch::aarch64` accumulate for Compact128 and CompactRes128.
  - Transform-domain accumulation, single inverse WHT per token.
  - NEON i16 baseline.
  - Optional 2-bitplane variant (32 B) if LUT unpack blocks SIMD.
  - Scalar fallback kept.
- Verify: NEON output bit-exact vs scalar on 10⁶ random cases.
- Pass: Compact128 ≤ 1.0× NEON-i16 time at 64K × 256, random column access, solo run.
- Kill: > 1.5× means drop speed claims, ternary stays memory-only.

**Agent C: MLX PTQ pilot**
- Owns: `tools/` only, new `.venv-mlx`, new `tools/bonsai_ptq_pilot.py`.
- Build:
  - Venv with `mlx`, `mlx-lm`; existing 4 tests green under it.
  - T128 and CompactRes128 PTQ on all linear layers of `HuggingFaceTB/SmolLM2-135M`.
  - WikiText-2 test perplexity vs FP16.
  - Fused Metal T128 matvec vs `mx.matmul` at model shapes.
  - Only if time remains: 300-step logit-KL distillation.
- Pass: CompactRes128 PTQ ppl ≤ 2× FP16; fused kernel ≥ 1.0× FP16 matmul.
- Kill: both PTQ ppl > 10× FP16 and KL pilot recovers < 30% means no Qwen3 scale-up.

Skipped: reading BitAi source, equal-budget QAT rerun, sculpt/dedup split ablation. Risk: thresholds are my estimates, not measured; if training is much over ~30 µs/tok, the full-90M epoch will not fit in 2 h — fall back to the 10 MB curve.
