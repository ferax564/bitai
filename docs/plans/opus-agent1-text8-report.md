# Opus Agent 1 — text8 Pilot: Width Transfer + Track 3 Run-Length Gate

Date: 2026-11-28. All numbers below are copied from run logs in `/tmp/agent1_runs/*.log`.
Every run used one frozen binary (`/tmp/agent1_runs/rust_bitai_frozen`, sha256 `a3946ff6…54dd619`),
so all matrix rows ran identical code.

## 1. Dataset (verified)

| Item | Value |
|---|---|
| Source | `http://mattmahoney.net/dc/text8.zip` → `text8` |
| Length | 100,000,000 bytes (asserted) |
| sha256 | `6e890197040d37d85beb962ae1f041ff1d9a9ca8d20c7d99c85027eebf51dca7` |
| md5 | `3bea1919949baf155f99411df5fada7e` |
| Alphabet | 27 symbols (a–z + space), asserted ⊆ expected set |
| Train | offset 0..1,000,000 → 999,872 pairs |
| Val | offset 90,000,000..90,100,000 → 99,872 pairs |
| Test | offset 95,000,000..95,100,000 → 99,872 pairs |
| Output | `text8_pilot_sequences.bin`, 154,750,492 B, sha256 `58219870…4c0ad` |

- Splits are cut from raw offsets **before** windowing, so no window crosses a split boundary. Each split of N bytes gives N−128 pairs at stride 1, the same as `export_corpus.create_sequences_from_text`.
- The v2 header and layout match `lm_data.rs`. The script checks the file size, then reads back the header, the first train context, all train targets and the first test context.
- The Rust loader reports `declared train alphabet |V|=27`, with OOV targets val=0 and test=0.

Exporter: `tools/export_text8_pilot.py` (stdlib only).

## 2. Metric and alphabet fixes

1. **Declared alphabet**
   - `main.rs` builds `seen_classes` from **train targets only** and reports OOV targets for val and test (`[PARSEABLE] declared_alphabet_size=… val_oov=… test_oov=…`).
   - `stats::top1_and_top5_masked` ranks only over `seen_classes`, with the same tie-break as before: on equal scores the lower class id wins. A target outside the alphabet counts as a miss.
   - Masked CalBPB uses the same `seen_classes`.
2. **Contiguous-block 95% CI**
   - `stats::block_bootstrap_or_block_ci(vals, 500)` returns `(mean, t·sd_blocks/√n_blocks)` over 199 full blocks of 500 bytes.
   - It is applied to per-sample CalBPB and to the Top-1 indicator.
   - The t table gained a `101..=250 => 1.972` row.
3. **Track 3 run lengths**
   - `stats::run_length_stats(correct_mask)` is stored in `DetailedEval.run_len`.
   - It reports `mean_run`, `P(run≥4 | run started)` and `P(position inside a run≥4)`.
   - It also reports the speculative-decoding quantity `P(4-byte draft fully accepted)`, the fraction of positions i where i..i+3 are all correct.
4. **Shared evaluator**
   - `stats::detailed_eval_with_scorer` is used by both `TernaryDfaLm::evaluate_detailed` and the ngram-pcp `--eval-bpb` path.
   - ngram-pcp is scored through its public `score_combined`, so both models use the same protocol.
   - Temperature T is fitted on the first 20k val samples. **Val CalBPB** is reported over the full val split, and it is the quantity Astra's gate uses.
5. **API unchanged**: the `int_wht` API is untouched. `DetailedEval` moved to `stats.rs` and is re-exported from `binary_ternary_dfa.rs` through `pub use`.

Sanity check: ngram-pcp's native 256-way `evaluate` gives a mean Top-1 of 48.02%. The masked evaluator gives 47.94% and 48.10%, mean 48.02%. Masking costs nothing here because the model never ranks unseen bytes first.

## 3. Results (text8 pilot, 5 epochs)

**Seeds:** 2 seeds (1 and 2) for d1/8192, d1/16384 and ngram-pcp, and 1 seed for d1/32768. One 8192 seed took 186–200 s, over the 3-minute threshold for 3 seeds. The seeds are matched across rows. Seed 1 of 8192 reproduced bit-exactly between an aborted first run and the final run.

DFA rows use `--dfa-pos-only --dfa-layers 1 --dfa-topk 128 --dfa-dead-zone 3 --dfa-sculpt 0 --dfa-residual --ngram-adaptive`.
The ngram-pcp row uses `--ngram-trigram-bits 4096 --ngram-4gram-bits 4096 --ngram-5gram-bits 2048 --ngram-adaptive --eval-bpb`.

Test metrics:

| Model | Seeds | Test Top-1 | Test Top-5 | Test CalBPB (seed mean) | Block 95% CI ± (BPB / Top-1) |
|---|---|---|---|---|---|
| ngram-pcp (reference) | 2 | 48.02% | 78.21% | 2.6087 | ±0.038 / ±0.69pp |
| d1/8192 + skip | 2 | 50.04% | 80.69% | 2.4461 | ±0.036 / ±0.66pp |
| d1/16384 + skip | 2 | 51.50% | 81.36% | 2.3764 | ±0.037 / ±0.66pp |
| d1/32768 + skip | 1 | 52.00% | 81.84% | 2.3427 | ±0.037 / ±0.68pp |

Val, cost and size:

| Model | Val CalBPB | Train s/seed | Eval µs/tok | Infer MB | Params | Dead / recruited |
|---|---|---|---|---|---|---|
| ngram-pcp (reference) | 2.5694 | 208.6 | 179–242 (a) | 108.6 (b) | 4.73M | n/a |
| d1/8192 + skip | 2.3949 | 199.6 | 14.5 | 0.61 | 2.67M | 675 / 695 of 8192/8192 |
| d1/16384 + skip | 2.3082 | 269.3 | 31.3 | 1.11 | 4.79M | 2165 / 2211 of 16384/16384 |
| d1/32768 + skip | 2.2628 | 425.1 | 60.8 | 2.07 | 9.04M | 7180 of 27914/32768 (c) |

Greedy consecutive-correct runs on the test stream, per seed:

| Model | mean_run | P(run≥4 \| started) | P(pos in run≥4) | P(4-byte draft accepted) | max |
|---|---|---|---|---|---|
| ngram-pcp | 2.278 / 2.282 | 16.00% / 16.00% | 18.85% / 18.90% | 8.75% / 8.78% | 34 |
| d1/8192 | 2.365 / 2.350 | 18.22% / 17.80% | 21.31% / 20.97% | 9.72% / 9.62% | 34 |
| d1/16384 | 2.456 / 2.460 | 19.76% / 19.79% | 23.23% / 23.16% | 10.77% / 10.75% | 34 |
| d1/32768 | 2.476 | 20.40% | 23.96% | 11.11% | 29 |

Notes:
- (a) The ngram-pcp eval time is inflated: `score_combined` allocates buffers on every call. Its native feature-only timing is 0.2 µs/tok. Do not compare this column across model families.
- (b) 108.6 MB is ngram-pcp's own memory report for all 256 classes. A declared-alphabet i16 matrix would be about 18,496 × 27 × 2 B ≈ 0.95 MB. That figure is computed, not measured.
- (c) At 32768, recruitment saturated: only 27,914 neurons were recruited, so effective width is below nominal.
- Timing caveat: two other agents shared the machine (load average about 4.5). Train and eval times are wall-clock under that load. Runs were serial, so ratios between rows are comparable but absolute numbers are noisy.

## 4. Verdicts

**(a) Width transfer to text8 — PASS.**
- Val CalBPB improves at each width step: 2.3949 → 2.3082 → 2.2628. Test CalBPB follows: 2.4461 → 2.3764 → 2.3427.
- Astra's gate for 16384 vs 8192 needs a val gain of at least 0.03 at no more than 2.5× train time. The gain is 0.0867 at 1.35× → PASS, so the conditional 32768 run was executed.
- 32768 vs 16384: val gain 0.0455 at 1.52× train time. It would pass the same gate, but it is 1 seed, recruitment saturated (c), and eval cost doubles.
- Returns are diminishing: the per-doubling test gain fell from 0.070 to 0.034 BPB.

**(b) Beats ngram-pcp by ≥ 0.05 BPB — PASS.**
- Test CalBPB gain: 8192 by 0.163, 16384 by 0.232. Val CalBPB gain: 0.175 and 0.261.
- The block CIs (about ±0.037) do not overlap. The CIs are unpaired, so this is conservative.
- Caveat: the ngram-pcp reference is the small specified config, trained on only 1 MB. That is not the 4x/8x hash configs that reached the best Gutenberg results.

**(c) Track 3 byte-level speculative drafting gate (P(run≥4) ≥ 40%) — KILL / NO-GO.**
- Best model (32768): P(run≥4 | started) = 20.40% and P(position inside run≥4) = 23.96%. Both definitions fail by about 2×.
- Only about 11% of positions would get a fully accepted 4-byte greedy draft.
- Width raises these numbers only slowly, by about 1.5pp per doubling, so reaching 40% by width alone is not plausible.

## 5. Verification

- `CARGO_TARGET_DIR=/tmp/bitai_target_agent1 cargo test --release`: all pass (two test binaries, 12 + 17 tests, 0 failed). This includes three new stats tests: `run_lengths_basic`, `masked_topk_ignores_unseen` and `block_ci_wider_for_autocorrelated`.
- `cargo build --release` is clean apart from pre-existing warnings in files I did not touch.
- Recycling, arity-4 and QAT were not used in any run.

Files changed: `tools/export_text8_pilot.py` (new), `rust_bitai/src/stats.rs`, `rust_bitai/src/binary_ternary_dfa.rs`, `rust_bitai/src/main.rs`, and this report.
