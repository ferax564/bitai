# Round 2 Agent C — text8 1M → 10M Scale-Up at Equal Exposures, vs ngram-pcp @ 10M

Date: 2026-11-29. Every number below is copied from the run logs in `/tmp/r2_agentc_runs/*.log`.
Every arm used one frozen binary, `/tmp/r2_agentc_bin` (sha256 `2c849f66…1b138`, `RUSTFLAGS=-C target-cpu=native`).
The per-sample test CalBPB dumps are in `/tmp/r2_agentc_*.bin`.

## 0. Summary

| Gate | Result | Verdict |
|---|---|---|
| Loader parity | Byte-identical on all 999,872 / 99,872 / 99,872 pairs | **PASS** |
| Buffers < 50 MB @10M | 31.58 MB (corpus 10.2 + traversal 24 B + eval 21.4) | **PASS** |
| Scale (10M ≥ 0.05 val better than 1M, paired test CI favours 10M) | Val −0.1224; paired test −0.1037 [−0.1149, −0.0925] | **PASS** |
| Margin vs ngram-pcp @10M (≥ 0.10 BPB) | 16K: −0.1726 [−0.1814, −0.1638]; 32K: −0.2027 | **PASS** |
| Absolute (test CalBPB ≤ 2.10, stretch < 2.0) | Best is 2.2051 (32K) | **FAIL** |
| Saturation (32K dead < 10% @10M, no recycling) | 22.29% dead, plus 4,803 slots never recruited | **KILL** |
| 64K arm (needs 32K − 16K val gain ≥ 0.03) | Gain 0.0277 | **NOT RUN** |
| `cargo test --release` | 12 + 24 passed, 0 failed | **PASS** |

## 1. Implementation (files: `lm_data.rs`, `stats.rs`, `binary_ternary_dfa.rs`, `main.rs`)

### Loader (`lm_data.rs`)
- A new `Samples` trait (`len / context(i) / target(i)`) has two implementations:
  - `VecSamples`, which borrows the legacy `Vec<Vec<u8>>` data.
  - `RawSplit`, which borrows `&raw[i..i+128]` with target `raw[i+128]` and copies nothing.
- `RawCorpusDataset::load_text8(path, train_bytes, 128)` seeks to and reads only three spans:
  - train `0..train_bytes`
  - val `90M..90.1M`
  - test `95M..95.1M`
- The loader asserts that the file is exactly 100,000,000 bytes and that train does not overlap val.
- All `load_auto` v1/v2 callers are unchanged.
- The text8 file is at `/tmp/text8_dl/text8`, not `/tmp/text8`. Its sha256 matches `6e890197…dca7`.

### Traversal (`binary_ternary_dfa.rs`)
- `CoprimeOrder` visits samples in the order `idx = (start + k·stride) mod n` with `gcd(stride, n) = 1`.
- `stride` is drawn from `[n/4, 3n/4)` and bumped to the next coprime value. It is re-drawn on every pass from the seeded `Rng`.
- State is 3 × usize = 24 B. It replaces the `Vec<usize>` Fisher-Yates buffer, which would be about 80 MB at 10M.
- A unit test checks that it produces an exact permutation for n ∈ {1, 2, 3, 4, 97, 1000, 1024, 999872}.

### Exposure schedule (`TernaryDfaLm::train_exposures`)
The arms are driven by `--total-exposures 10000000 --recruit-exposures 2000000 --settle-after 6000000`.
- **L1 recruitment:** exposures `[0, 2M)`, one recruit every `2M / (2·h1)` errors. The stride is the same for every corpus size.
- **L2 recruitment** (d2 only): `[2M, min(4M, settle))`.
- **Settle at 6M:** hidden layers freeze, the output averager resets, and fire counters reset. The averaged model therefore covers exactly 4M stationary exposures. A unit test asserts `out_step == total − settle`.
- **Final model:** the final model is reported. There is no val-selected snapshot.

### Shared training step
- The per-sample step is factored into a `train_step` shared by the old epoch `train` and `train_exposures`.
- The capped forward pass now keeps scanning after the cap is reached instead of `break`ing, so that cap-suppressed fires can be counted.
- **Regression check:** the old epoch path was run before and after the change (d1/1024, 3 epochs, pilot bin). It gave identical per-epoch logs, Top-1/Top-5, CalBPB and recruitment counts.

### Streaming evaluator (`stats.rs`)
- `detailed_eval_with_scorer` is now generic over `Samples`.
- It buffers only the first `TEMP_FIT_N = 20,000` val score vectors (20.48 MB) to fit T. It then streams the rest of val and all of test.
- A unit test with more than 20k val samples matches the fully buffered reference T and val CalBPB to 1e-9.
- New helpers:
  - `paired_block_ci(a, b, 500)`: block CI on the per-sample difference.
  - `write_f64s` / `read_f64s`.
  - `streaming_eval_buffer_bytes`.

### CLI (`main.rs`)
- New flags: `--raw-text8 PATH --train-bytes N --total-exposures N --recruit-exposures N --settle-after N --dump-bpb PATH`.
- `--paired-ci A.bin B.bin` computes the offline paired 500-block CI.
- The raw path supports `--lm-arch ternary-dfa | ngram-pcp`.

### ngram-pcp streaming
- Windows are materialised 1M at a time with `RawSplit::materialize`. Each chunk gets one `train(chunk, val=[], epochs=1)` call, and each chunk has its own shuffle seed.
- `binary_ngram_perceptron.rs` was **not** edited. I checked line 1112: the restore condition is `best_epoch > 0 && best_epoch < epochs`. With epochs = 1 that is `1 < 1`, which is false. So weights, the `cached` averager and `step_counter` carry over across chunks, and the 11 calls make one online pass over 10M.
- ngram-pcp traverses chunk-contiguously (shuffled within each 1M chunk). The DFA traverses with the global coprime stride.

## 2. Memory

| Item | 1M arm | 10M arm |
|---|---|---|
| Corpus (3 raw spans) | 1,200,000 B | 10,200,000 B |
| Traversal (`CoprimeOrder`) | 24 B | 24 B |
| Eval buffers (20k T-fit scores + per-test BPB/mask) | 21,378,848 B | 21,378,848 B |
| **Total (gate < 50 MB)** | **22.58 MB** | **31.58 MB** |
| DFA model training state (16K / 32K) | 48.1 MB | 48.1 / 90.6 MB |
| **Peak RSS** (`/usr/bin/time -l`), d1/16K | 50.7 MB | 59.8 MB |
| Peak RSS, d1/32K | — | 102.7 MB |
| Peak RSS, ngram-pcp @10M (includes 1M-window chunk ≈ 153 MB) | — | 261.9 MB |

The old path would hold 10M materialised windows at about 1.4 GB. RSS stays below model plus buffers because the `best_out_*` snapshot arrays are allocated but never touched on the exposure path, so their pages are never faulted in.

## 3. Results (equal 10,000,000 exposures; val 90M..90.1M, test 95M..95.1M; declared train |V| = 27, OOV 0/0)

DFA flags: `--dfa-pos-only --dfa-layers 1 --dfa-topk 128 --dfa-dead-zone 3 --dfa-sculpt 0 --dfa-residual --ngram-adaptive`.
ngram-pcp flags: `--ngram-trigram-bits 4096 --ngram-4gram-bits 4096 --ngram-5gram-bits 2048 --ngram-adaptive` (the same reference config as Agent 1).

| Arm | Passes | Val CalBPB | Test CalBPB (block ±) | Top-1 | Top-5 | Train s | Eval µs/tok | Infer MB | Peak RSS |
|---|---|---|---|---|---|---|---|---|---|
| d1/16384 @ 1M, seed 1 | 10.00 | 2.2660 | 2.3389 (±0.0367) | 52.02% | 81.88% | 3132 (a) | 38.9 | 1.16 | 50.7 MB |
| d1/16384 @ 10M, seed 1 | 1.00 | 2.1436 | 2.2354 (±0.0357) | 53.63% | 83.48% | 3159 (a) | 39.9 | 1.16 | 59.8 MB |
| d1/16384 @ 10M, seed 2 | 1.00 | 2.1533 | 2.2389 (±0.0362) | 53.71% | 83.43% | **872** (b) | 32.2 | 1.16 | 111.7 MB (c) |
| d1/32768 @ 10M, seed 1 | 1.00 | 2.1159 | 2.2051 (±0.0368) | 54.13% | 83.79% | 3792 (a) | 63.0 | 2.17 | 102.7 MB |
| ngram-pcp @ 10M, seed 1 | 1.00 (11 chunks) | 2.3532 | 2.4081 (±0.0366) | 50.89% | 81.11% | 1880 (a) | 604.9 (d) | 113.9 (e) | 261.9 MB |

Notes:
- (a) Up to 5 arms ran at the same time on 11 cores (load average about 12), so wall-clock is inflated about 3–4×. Ratios within a batch are roughly comparable.
- (b) Seed 2 ran almost alone and shows the true cost: about 870 s for 10M exposures at 16K.
- (c) The seed-2 job ran 2 seeds in one process. Its seed 1 reproduced the seed-1 arm **bit-exactly**: the `cmp` of the per-sample dumps is identical.
- (d) `score_combined` allocates on every call and was measured under load. Do not compare this column across model families.
- (e) This is ngram-pcp's own memory report for all 256 classes.
- No 1M ngram-pcp arm was run.

### Exact paired 500-byte contiguous-block 95% CIs (test CalBPB; mean(A − B) over 199 full blocks)

| A vs B | mean(A − B) | 95% CI | Favours |
|---|---|---|---|
| 16K @10M s1 vs 16K @1M | −0.1037 | [−0.1149, −0.0925] | 10M |
| 16K @10M s2 vs 16K @1M | −0.1001 | [−0.1112, −0.0891] | 10M |
| 16K @10M s1 vs ngram-pcp @10M | −0.1726 | [−0.1814, −0.1638] | DFA |
| 16K @10M s2 vs ngram-pcp @10M | −0.1690 | [−0.1780, −0.1600] | DFA |
| 32K @10M vs ngram-pcp @10M | −0.2027 | [−0.2126, −0.1929] | DFA |
| 32K @10M vs 16K @10M s1 | −0.0301 | [−0.0354, −0.0248] | 32K |
| 16K @1M vs ngram-pcp @10M | −0.0689 | [−0.0822, −0.0556] | DFA, even on 1/10 of the data |

The 1M arm overfits: its last window train Top-1 is 47.7%, against 44.0% for the 10M arm, yet it generalises worse.

### Astra's recruitment / cap-suppression breakdown (stationary phase, 6M..10M)

| Arm | Recruited / slots | Empty | Dup skips | Dead (% of recruited) | Raw fires/tok | Cap-suppressed/tok | % suppressed |
|---|---|---|---|---|---|---|---|
| 16K @1M | 16384/16384 | 0 | 48,732 | 2,224 (13.57%) | 847.6 | 719.6 | 84.90% |
| 16K @10M s1 | 16384/16384 | 0 | 48,705 | 2,002 (12.22%) | 834.7 | 706.7 | 84.66% |
| 16K @10M s2 | 16384/16384 | 0 | 48,276 | 2,014 (12.29%) | 833.9 | 705.9 | 84.65% |
| 32K @10M | 27965/32768 | **4,803** | 131,001 | **6,234 (22.29%)** | 1328.1 | 1200.1 | **90.36%** |

- **Cap is the binding constraint.** About 834 neurons reach threshold per token at 16K and about 1,328 at 32K. The 128-cap keeps only the first 128 in input-adjacency order and drops 85–90% of the matches.
  - The neurons that do reach the output are decided by scan order, not by match quality.
  - This likely explains the heavy "dead" count. Many neurons do match, but they are always shadowed by earlier ones.
  - This is the strongest lead for the next step: a larger cap, or keeping by priority.
- **32K saturation.** Recruitment saturated at 27,965 slots, because dedup rejected 131k of the proposed conjunctions over position-only inputs.
  - This is the same ceiling as Agent 1's 27,914 at 1M and 5 epochs. The ceiling comes from the input space, not from the amount of data.

## 4. Verdicts

1. **Loader parity & < 50 MB buffers: PASS.**
   - `lm_data::tests::raw_text8_matches_legacy_pilot_bin` compares every train/val/test `(context, target)` pair from `RawCorpusDataset(1M)` against `text8_pilot_sequences.bin` and finds them byte-identical.
   - `raw_10m_corpus_memory_bounded` measures 31,578,848 B < 50 MiB.
2. **Scale gate: PASS.**
   - At equal 10M exposures and an identical 2M / 4M / 4M schedule, the val CalBPB gain is 0.1224 on seed 1 (0.1127 on seed 2), against a required 0.05.
   - The paired test CI favours 10M on both seeds and excludes 0 by a wide margin.
   - More distinct bytes help at fixed compute. The 1M arm repeats each window 10× and overfits.
3. **Margin vs ngram-pcp @10M: PASS on margin, FAIL on absolute.**
   - The margin is 0.17 at 16K and 0.20 at 32K, against ≥ 0.10 required, so it is far from the 0.05 KILL line.
   - The absolute target is missed: the best test CalBPB is 2.2051, against ≤ 2.10 (stretch < 2.0).
   - Caveat: ngram-pcp is still the small 18,496-bit reference config.
4. **Saturation gate: KILL.**
   - At 32K on 10M, 22.29% of recruited neurons are dead and 4,803 slots are empty, without recycling.
   - The paired gain of 32K over 16K is real but small: −0.030 test, −0.0277 val. That is below the 0.03 bar to run 64K, so **64K was not run**.
   - Width is exhausted under the current position-only conjunction space and the 128-cap.
5. **Tests: PASS.**
   - `CARGO_TARGET_DIR=/tmp/bitai_target_r2_agentc cargo test --release` gives 12 passed (bench bin) and 24 passed (main), 0 failed.
   - New tests: `raw_split_windows`, `raw_text8_matches_legacy_pilot_bin`, `raw_10m_corpus_memory_bounded`, `paired_ci_and_dump_roundtrip`, `streaming_eval_matches_buffered_reference`, `coprime_order_is_a_permutation`, `exposure_schedule_runs_and_recruits`.

## 5. Not done / caveats

- Each 10M arm ran 1 seed, except 16K, which has 2. The 1M arm and ngram-pcp ran 1 seed each.
- Absolute train times are contaminated by concurrency (see note b for the clean number).
- No NEON ternary codec was wired in. Eval uses `ColMajor i16`, as specified.
- No rustfmt pass was run. These files were not rustfmt-clean at HEAD, and a full reformat would bury the diff.
- The `--raw-text8` path ignores `--epochs` when `--total-exposures` is given.
