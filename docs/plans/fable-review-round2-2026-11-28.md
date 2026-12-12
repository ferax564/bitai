Could not read `~/code/BitAi` from this session (index rooted at `localai`, no file tool for that tree). Audit below from your numbers only; file ownership given as rules + new-file names, not verified paths.

## 1. Audit

- **NEON 1.33× is cache effect only, and maybe benchmark artifact.** 128→256 classes doubles work: expected 2.0×. i16 went 2.64×, 2-bit went 2.07×. Whole win = i16 cache-miss penalty of ~1.3×. If the 100K bench tokens pick columns uniformly, that is worst case; real text is Zipfian, hot columns stay cached, win shrinks. One config point, not yet a trend.
- **Agent 2 win is in wrong regime for Frontier 2.** text8 models are 8K–32K × 27 classes = 0.6–2 MB. That sits in L2, where `Compact2Bit128` is 0.66× (slower). Wiring it into `TernaryDfaLm` now costs speed.
- **`gate_proj` 0.99× FP16 is noise at launch floor.** 0.0163 vs 0.0165 ms; all B=1 numbers are 6–20 µs, dominated by dispatch. B=32 shows true compute: 4.4–4.6× slower. That is prefill cost. Also 10 µs per GPU op is suspiciously low: confirm timing forces `mx.eval` + sync, and measure empty-kernel launch floor.
- **32K "saturation" is data starvation.** 1M bytes cannot feed 32K conjunctions. Val→test gap widened 0.051 → 0.080, single seed, and the 0.034 test gain is inside ±0.037 CI. Needs paired block differences, not separate CIs. More data first, recycling second.
- **"79.7% recovered" flatters.** All-MLP QAT sits at 97.55 PPL = 4.8× teacher, 1.57 nats left. Residual scales ~0.05 nats/block (0.19 at 1 block, 0.46 at 4, 1.57 at 30), so roughly additive, and attention (25% of weights) not touched yet.
- **Two unfair comparisons ahead.** Res128-QAT vs MLX 4-bit-PTQ is QAT vs PTQ; 4-bit needs same distill budget. And distilling on WikiText-2 train then scoring WikiText-2 test inflates in-domain; add one off-domain eval.

`★ Insight ─────────────────────────────────────`
- Compressed table beats raw table only when raw table misses cache. Expected-scaling check (2× work → 2× time) separates real kernel gain from cache luck.
- At microsecond scale GPU timings measure launch overhead, not math. Batch scaling (B=1 → B=32) exposes real cost per element.
`─────────────────────────────────────────────────`

## 2. Priority

Run 3 agents. Order of value:

1. **QAT all-linear (Frontier 1a)** — decides whether Bonsai line lives. Highest.
2. **Metal big shapes + end-to-end decode (Frontier 1b)** — decides whether format has speed story or is memory-only.
3. **text8 10M (Frontier 2)** — scale + baseline rerun only. **Drop NEON `Compact2Bit128` wiring this round** (wrong regime, see above).

Budget reality: all-MLP ran 561 s for 262K tokens = ~470 tok/s. 5M tokens = ~3 h. In 60 min expect ~1–1.5M tokens unless step speed fixed first. `T128` all-linear ≤ 30.3 PPL in that budget is not realistic; gate set looser below.

Track 3 kill stands. Reopen only if byte Top-1 ≥ 70% (now 52%).

## 3. Round 2 workplan

**Shared rules**
- New files only. Agent 2's Rust storage/kernel module and `test_bonsai_ternary_g128.py` frozen for all.
- Each agent may edit one existing module: A = QAT/STE Python module, B = Metal kernel source, C = `TernaryDfaLm` training module.
- A and B both use GPU. All timing numbers taken in serial solo phase after training ends; under contention only correctness.

### Agent A — all-linear QAT (`r2_qat_all_linear.py`, `r2_qat_results.md`)
1. First 10 min: measure train tok/s all-linear; fix step speed; set token budget from it.
2. Arms: `CompactRes128` all-linear; `T128` all-linear; mixed (`T128` MLP + `Res128` attention, ~2.4 bpw) if time.
3. Baseline: MLX 4-bit g64 with same KL budget.
4. Cosine LR, grad clip, 2 seeds on headline arm, KL curve logged, off-domain eval slice.

| Gate | PASS | KILL |
|---|---|---|
| `Res128` all-linear | ≤ 26.42 test PPL | > 35 after ≥ 1M tokens |
| `Res128` strong | also beats 4-bit+QAT | — |
| `T128` all-linear | ≤ 45 PPL (stretch ≤ 30.3) | > 100 at ≥ 1M tokens and KL slope < 2% over last 20% |

### Agent B — Metal kernel (`r2_metal_bench.py`, `r2_metal_results.md`)
1. Prove timing sync; report empty-launch floor.
2. Shapes `2048×6144`, `4096×12288`, synthetic weights, B=1 and B=32, vs FP16 and MLX 4-bit.
3. End-to-end `SmolLM2-135M` decode tok/s through packed kernel (PTQ weights fine, speed only).
4. uint32 word loads + shared WHT across `q/k/v` and `gate/up`. 2-bitplane layout only if profile shows decode > 30% of kernel time.

| Gate | PASS | KILL |
|---|---|---|
| Big shapes B=1 | `T128` fused ≤ 0.8× MLX 4-bit time on both | ≥ 1.0× on `4096×12288` → memory-only format |
| B=32 | ≤ 2× MLX 4-bit | else label decode-only |
| E2E decode | ≥ 0.9× MLX 4-bit tok/s | informational; report per-layer overhead |

### Agent C — text8 10M (`src/bin/r2_text8_10m.rs`, `r2_text8_results.md`)
1. Streamed windows over train `0..10M`; peak RSS via `/usr/bin/time -l`.
2. Rerun `ngram-pcp` at 10M, same split. Mandatory.
3. Widths 16K / 32K / 64K, 2 seeds at 32K, paired block-bootstrap differences.
4. Recycling only if 32K dead fraction stays ≥ 10% at 10M.

| Gate | PASS | KILL |
|---|---|---|
| Memory | RSS < 50 MB + weights | — |
| Quality | test CalBPB ≤ 2.10 and ≥ 0.10 better than `ngram-pcp`@10M, paired CI excludes 0 (stretch < 2.0) | margin over n-gram < 0.05 at 10M |
| Saturation | 32K dead < 10% without recycling | — |

`★ Insight ─────────────────────────────────────`
- Kill bar for C is margin over n-gram at same data, not absolute BPB. N-grams also improve with 10× data; if gap closes, conjunction LM has no scaling edge.
- QAT baseline must get same training budget as candidate. Otherwise result measures "training helps", not "format is better".
`─────────────────────────────────────────────────`

Skipped: reading BitAi tree, so module names for the three editable files need filling in by you; no numbers re-run. Risk: MLX 4-bit+KL baseline assumes MLX quantized layers are trainable in `mlx-lm 0.32.2` — Agent A must check first, fall back to PTQ baseline and say so.
