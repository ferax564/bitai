# Adaptive Integer Update Sweep (N-gram PCP)

Date: 2026-02-06
Corpus: `corpus_sequences.bin` (1,124,404 train / 127,880 val / 159,541 test)
Config: `--lm-arch ngram-pcp --ngram-positions 16 --ngram-trigram-bits 8192 --ngram-conjunctions 4096 --seeds 3 --epochs 2`

## Goal

Evaluate integer-only adaptive scaling for perceptron updates in `NgramPerceptronLm`:

- Baseline perceptron update (no adaptive state)
- Adaptive per-weight state
- Adaptive shared-per-feature state (memory-optimized)

All variants keep training fully integer-only.

## Commands

Baseline:

```bash
./target/release/rust_bitai --lm --lm-arch ngram-pcp \
  --ngram-positions 16 --ngram-trigram-bits 8192 --ngram-conjunctions 4096 \
  --seeds 3 --epochs 2 --corpus ../corpus_sequences.bin
```

Adaptive per-weight (`gain=2^1`):

```bash
./target/release/rust_bitai --lm --lm-arch ngram-pcp \
  --ngram-positions 16 --ngram-trigram-bits 8192 --ngram-conjunctions 4096 \
  --ngram-adaptive --ngram-adapt-gain-shift 1 --ngram-adapt-max-decay 6 \
  --seeds 3 --epochs 2 --corpus ../corpus_sequences.bin
```

Adaptive per-weight (`gain=2^2`):

```bash
./target/release/rust_bitai --lm --lm-arch ngram-pcp \
  --ngram-positions 16 --ngram-trigram-bits 8192 --ngram-conjunctions 4096 \
  --ngram-adaptive --ngram-adapt-gain-shift 2 --ngram-adapt-max-decay 6 \
  --seeds 3 --epochs 2 --corpus ../corpus_sequences.bin
```

Adaptive shared-per-feature (`gain=2^1`):

```bash
./target/release/rust_bitai --lm --lm-arch ngram-pcp \
  --ngram-positions 16 --ngram-trigram-bits 8192 --ngram-conjunctions 4096 \
  --ngram-adaptive --ngram-adapt-shared \
  --ngram-adapt-gain-shift 1 --ngram-adapt-max-decay 6 \
  --seeds 3 --epochs 2 --corpus ../corpus_sequences.bin
```

## Results

| Variant | Top-1 | Top-5 | Train time (mean) | Memory |
|---|---:|---:|---:|---:|
| Baseline | 55.15% | 82.95% | 89.10s | 110.6 MB |
| Adaptive per-weight (gain=1) | 55.20% | 83.54% | 177.10s | 132.6 MB |
| Adaptive per-weight (gain=2) | 55.18% | 84.13% | 165.08s | 132.6 MB |
| Adaptive shared-feature (gain=1) | 55.14% | 82.85% | 79.57s | 110.6 MB |

## Interpretation

- Per-weight adaptive state improves top-5 ranking quality, but significantly increases train time and memory.
- Shared-feature adaptive state preserves baseline memory and is faster than baseline, but does not improve top-1/top-5 materially.
- Best quality in this sweep is per-weight adaptive (`gain=2`), best efficiency is shared-feature adaptive (`gain=1`).

## Next Tuning Step

Run a focused 5-epoch sweep for:

- `--ngram-adaptive --ngram-adapt-gain-shift {2,3} --ngram-adapt-max-decay {6,7}`
- `--ngram-adaptive --ngram-adapt-shared --ngram-adapt-gain-shift {1,2}`

Then choose one of two defaults:

- Quality-first default: per-weight adaptive
- Throughput/memory-first default: shared adaptive (or baseline)
