# AGENTS.md - Project Instructions for Codex

## Project Overview (Updated 2026-12-02)

BitAi's **active research program (Nov–Dec 2026)** is **XRAC & Shift-DeltaNet (`DN4`)**: ternary-weight, `O(1)`-state (constant in sequence length) sequence models **trained with standard PyTorch float STE gradients** and executed with **0 multiplies, 0 divides, and 0 floating-point operations** in bit-exact integer arithmetic across Python, C99, bare-metal `RV32IC` (`m=false`), `wasm32`, Lattice `iCE40UP5K` FPGA (`0 / 8` DSP), and Sky130HD RTL.

Read these first for current state, rules, and active plan:
- `README.md` — Front-door summary and working verification commands
- `STATUS.md` — Live milestone dashboard (M1–M8B complete; M9 running on cloud VM)
- `CLAUDE.md` — Active directory layout, zero-local-compute rule, privacy hook, and scientific integrity standards
- `docs/plans/bonsai-2.5-review-and-bitai-bridge.md` — Full audited ledger
- `docs/plans/bitai-10-of-10-breakthrough-plan.md` — Current execution plan

The sections below document the **archived Feb 2026** zero-dependency Rust integer-only training harness (Binary ELM `93.1%` digits; N-gram Feature Perceptron `2.51` BPB on Gutenberg; on `text8`, `d1/16K` `2.2354` BPB was beaten by classical Order-5 Witten–Bell at `1.9612` BPB) and the **superseded Jul 2026** Qwen3.6-35B MLX sparse runtime (adopt upstream `escha-mlx`). Keep the Rust harness green; do not modify uncommitted PLD/ds4 files unless explicitly requested.

## Historical Snapshot (2026-07-20, Archived Eras)

- Python tools compile; M-chip sparse entrypoint is `tools/bitai_infer.py`.
- Rust `cargo check` passes; incomplete `--lm-arch bit-pcp` / `bit_level_perceptron` wiring was removed.
- Generated data files are not checked in. Regenerate `digits_256*.bin`, `text_sequences.bin`, or `corpus_sequences.bin` before running benchmarks.
- Qwen MLX Path B (exact top-8, M3 Pro 18 GB): warm decode **≥30 tok/s** (measured ~37 tok/s median) via compact expert bank + GPU id→slot map. See `docs/plans/qwen3.6-path-b-30tps.md`.
- Qwen MLX path: `python3 tools/bitai_infer.py env-check` / `self-test` / `generate --profile safe|perf`.

## Repository Structure

```text
BitAi/
  # Python implementations and data exporters
  binary_utils.py              Core binary ops: thermometer encode, XNOR+POPCOUNT, data loading
  binary_local_error.py        Binary ELM / BinaryDFANet experiment
  hebbian_net.py               Averaged Binary Perceptron experiment
  baseline_nn.py               Standard float32 NN baseline
  tsetlin_machine.py           Tsetlin Machine experiment
  perturbation_net.py          Perturbation-based binary net
  benchmark.py                 Full Python benchmark suite
  benchmark_parseable.py       Machine-readable Python benchmark
  benchmark_lm_comparison.py   LM comparison benchmark
  export_data.py               Export sklearn digits -> binary files
  export_text_data.py          Export text -> legacy binary sequences
  export_corpus.py             Download/preprocess Gutenberg corpus -> v2 binary format

  # Rust implementation (zero external dependencies)
  rust_bitai/
    Cargo.toml                 No dependencies
    .cargo/config.toml         rustflags = ["-C", "target-cpu=native"]
    src/
      main.rs                  CLI and benchmark orchestration
      bitops.rs                Packed binary utilities
      simd.rs                  ARM64 NEON intrinsics plus scalar fallbacks
      rng.rs                   xoshiro256** deterministic PRNG
      data.rs                  Digit data loading
      lm_data.rs               Text/corpus data loading
      stats.rs                 Stats, BPB evaluation, top-k sampling
      binary_elm.rs            Binary ELM for digit classification
      binary_perceptron.rs     Averaged Binary Perceptron for digit classification
      binary_lm.rs             ELM, perceptron, stacked ELM language models
      binary_esn.rs            Binary Echo State Network language model
      binary_attention.rs      Hamming attention ELM language model
      binary_hdc.rs            N-gram count, HDC, HDC+ELM variants
      binary_learned_lm.rs     Learned binary embeddings/features
      binary_bep_lm.rs         Binary Error Propagation multi-layer LM
      binary_ngram_perceptron.rs  Best current structured-feature LM
      ngram_baseline.rs        Bigram/trigram count baselines

  # Generated data files, not checked in
  digits_256.bin
  digits_256_unpacked.bin
  text_sequences.bin
  corpus_sequences.bin

  # Documentation
  README.md
  RESULTS.md
  ROADMAP.md
  PLAN_NEXT.md
  docs/plans/
  rust_bitai/docs/plans/
```

## Core Concepts

### Binary ELM

- Fixed random binary layer: XNOR + POPCOUNT + threshold.
- Train only the output layer with an averaged perceptron.
- Works well for small classification and toy memorization.
- Does not learn enough signal on full-corpus language modeling.

### Averaged Binary Perceptron

- Trainable `i16` counters, clipped to a bounded range.
- Prediction is an integer score sum over active binary features.
- Update promotes the target class and demotes the mistaken class.
- Weight averaging improves generalization.

### N-gram Feature Perceptron

- Replaces random projections with structured byte-level features.
- Uses position one-hot, hashed n-grams, skip-grams, character class bits, optional conjunctions/gates/specialists/quadratic crosses.
- Still trains with integer perceptron updates.
- Current best recorded family.

### Binary Error Propagation

- Experimental multi-layer integer training path.
- Computes binary forward activations and integer backward error signs.
- Uses stochastic counter nudging and periodic re-thresholding.
- Supports multi-head byte prediction and post-training quantization.

## Build and Run

```bash
# Python dependencies
python3 -m pip install -r requirements.txt

# Generate data files
python3 export_data.py
python3 export_corpus.py --context 128

# Build Rust
cd rust_bitai
cargo build --release
cd ..
```

```bash
# Digit classification benchmark
./rust_bitai/target/release/rust_bitai --digits --seeds 10 --epochs 30

# N-gram perceptron baseline
./rust_bitai/target/release/rust_bitai --lm --lm-arch ngram-pcp --seeds 3 --epochs 10 --eval-bpb

# Recommended recorded 4x config
./rust_bitai/target/release/rust_bitai --lm --lm-arch ngram-pcp \
  --ngram-bigram-bits 16384 \
  --ngram-skip-bits 8192 \
  --ngram-trigram-bits 16384 \
  --ngram-4gram-bits 8192 \
  --ngram-5gram-bits 4096 \
  --ngram-adaptive \
  --seeds 3 --epochs 10 --eval-bpb
```

## CLI Reference

```text
rust_bitai [OPTIONS]

Modes:
  --digits
  --lm

Common:
  --seeds N
  --epochs N
  --approach elm | perceptron | both | float32 | all
  --verbose / -v

LM options:
  --lm-hidden N
  --lm-hidden2 N
  --lm-context N
  --lm-embed-mult N
  --lm-arch elm | stacked | esn | attention | ngram | bigram | trigram | hdc | hdc-elm | learned | bep | ngram-pcp
  --corpus PATH
  --sweep-context
  --sweep-clip
  --lm-bigram
  --lm-no-precompute

Attention / ESN / HDC:
  --esn-state N
  --lm-heads N
  --lm-topk N
  --hdc-dim N
  --hdc-ngram N

Learned / BEP:
  --embed-dim N
  --learned-ngram N
  --learned-hidden
  --learned-cascade
  --interpolate-lambda N
  --no-trigram
  --margin-skip N
  --progressive
  --bep-hidden1 N
  --bep-hidden2 N
  --bep-rethreshold N
  --bep-update-rate N
  --multi-head K

N-gram perceptron:
  --ngram-positions N
  --ngram-bigram-bits N
  --ngram-skip-bits N
  --ngram-trigram-bits N
  --ngram-4gram-bits N
  --ngram-5gram-bits N
  --ngram-margin N
  --ngram-hidden N
  --ngram-specialists N
  --ngram-conjunctions N
  --ngram-gates N
  --ngram-adaptive
  --ngram-adapt-shared
  --ngram-adapt-gain-shift N
  --ngram-adapt-max-decay N
  --ngram-cascade
  --ngram-quad-bits N
  --ngram-temperature N
  --ngram-rep-penalty N

Evaluation and generation:
  --eval-bpb
  --weight-bits 1 | 4 | 8 | 16
  --train-bits 8 | 16
  --generate N
  --generate-seed TEXT
  --sample-k K
```

## Recorded Results

### Digit Classification

| Model | Accuracy | Train Time | Memory | Notes |
|---|---:|---:|---:|---|
| Binary ELM, Rust | 93.1% +/- 1.0% | 0.53s | 40 KB trainable | Best digit model |
| Binary Perceptron, Rust | 72.9% +/- 1.5% | 0.08s | 5 KB | Fast linear baseline |
| Standard float32 NN, Python | 91.1% | 0.5s | 149 KB | Backprop baseline |

### Full Gutenberg Corpus

| Model / Config | Top-1 | Top-5 | BPB | Notes |
|---|---:|---:|---:|---|
| Random baseline | 0.39% | 1.95% | 8.00 | Uniform |
| Unigram baseline | 17.15% | - | - | Space-heavy |
| Bigram count baseline | 27.39% | 66.63% | 7.73 | Count model |
| ELM, i8/clip=31 | 16.57% | 27.33% | - | Best random-feature ELM clip sweep |
| Attention stabilized | 13.60% | 30.15% | - | Better top-5/calibration than top-1 |
| `ngram-pcp` base | 51.87% | 82.67% | 2.95 | Breakthrough structured features |
| `ngram-pcp` + tri/4g/5g/adaptive | 54.31% | - | 2.73 | Better BPB |
| `ngram-pcp` 4x hash + adaptive | 56.92% | 84.15% | 2.51 | Best 3-seed recorded config |
| `ngram-pcp` 8x hash + adaptive | 57.81% | 84.52% | 2.46 | 1 seed, high memory |
| 1x + 8192 quadratic bits | 52.96% | 81.13% | - | 5 epochs, slow but promising |

## Roadmap / Current Priorities

Completed phases include:

- v2 corpus pipeline with train/val/test splits.
- 128-byte context support.
- Stacked ELM, ESN, Hamming attention.
- BPB evaluation and text generation.
- int8, int4, and binary inference experiments for BEP.
- HDC and n-gram count baselines.
- Learned binary feature experiments.
- BEP multi-layer experiments.
- N-gram Feature Perceptron with adaptive scaling, cascade, generation polish, hash scaling, and quadratic feature hashing.

Next priorities:

- Full 4x + `--ngram-quad-bits 16384` test, 3 seeds, 10 epochs.
- Validate 8x hash config with 3 seeds.
- Try 16x hash dimensions if memory allows.
- Test `--ngram-positions 16` with the best hash/adaptive settings.
- Re-check specialist perceptrons only after the above cheaper scaling experiments.

## Code Conventions

- Keep Rust zero-dependency unless the user explicitly changes the project constraint.
- Prefer existing helpers and model patterns over new abstractions.
- Keep Python and Rust data formats in sync.
- Any binary format change must update exporter scripts and Rust loaders together.
- Use deterministic seeded randomness.
- Use `count_ones()` for POPCOUNT.
- Keep `[PARSEABLE]` output lines stable when changing benchmark reporting.
- Do not claim training is integer-only if new training logic introduces floating point.
- Floating point is acceptable for metrics and reporting only.

## When Modifying

- Read `main.rs` before changing CLI behavior; it owns all flag parsing and benchmark wiring.
- For a new Rust LM architecture, add the source file, module declaration, import, CLI branch, benchmark block, and parseable outputs.
- For a new Python/Rust shared experiment, update the exporter/loader boundary if data layout changes.
- For result updates, distinguish "recorded in docs" from "rerun locally".
