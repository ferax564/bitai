# Phase 15: Error-Correcting Cascade + Generation Polish + BPB

Date: 2026-02-06
Status: Implemented (not yet benchmarked)

## What Was Implemented

### 15a: Error-Correcting Cascade (`--ngram-cascade`)

A second-stage averaged perceptron that sees:
- Same n-gram features as the base model (output_bits)
- Top-1 prediction of model 1 encoded as one-hot (256 bits)
- Top-2 prediction of model 1 encoded as one-hot (256 bits)
- Total cascade input: output_bits + 512 bits

Training: After the base model completes, cascade trains on ALL samples
using the combined feature set. The cascade perceptron operates independently
with its own step counter and averaged weight cache.

Inference: `combined_score[c] = base_score[c] + cascade_score[c] / 2`
(half-weight blend to prevent the cascade from dominating).

Early stopping: Cascade has its own validation-based best snapshot.

### 15b: Enhanced Generation (`--ngram-temperature`, `--ngram-rep-penalty`)

Three generation quality improvements:

1. **Temperature scaling**: `score *= 100 / temperature` (integer division)
   - `temperature=100`: neutral (default)
   - `temperature<100`: more greedy (sharper distribution)
   - `temperature>100`: more random (flatter distribution)

2. **Repetition penalty**: Subtracts `rep_penalty` from scores of bytes
   generated in the last 32 tokens. Prevents degenerate loops.

3. **Word-boundary bias**: After 15+ consecutive non-space characters,
   progressively boosts space score by `(chars_since_space - 15) * 2`.

### 15c: BPB Evaluation for N-gram PCP (`--eval-bpb`)

Wired up `evaluate_bpb()` using the same temperature-calibrated log-softmax
as other models (via `stats::bpb_from_scores`). Uses `score_combined()` which
includes all model components (global + specialist + gated + cascade).

## CLI

```bash
# Baseline (no cascade)
./target/release/rust_bitai --lm --lm-arch ngram-pcp \
  --ngram-positions 16 --ngram-trigram-bits 8192 --ngram-conjunctions 4096 \
  --seeds 3 --epochs 2

# With cascade
./target/release/rust_bitai --lm --lm-arch ngram-pcp \
  --ngram-positions 16 --ngram-trigram-bits 8192 --ngram-conjunctions 4096 \
  --ngram-cascade --seeds 3 --epochs 2

# With enhanced generation
./target/release/rust_bitai --lm --lm-arch ngram-pcp \
  --ngram-positions 16 --ngram-trigram-bits 8192 --ngram-conjunctions 4096 \
  --ngram-temperature 80 --ngram-rep-penalty 5 \
  --generate 500 --generate-seed "the man walked into " --sample-k 5

# With BPB evaluation
./target/release/rust_bitai --lm --lm-arch ngram-pcp \
  --ngram-positions 16 --ngram-trigram-bits 8192 --ngram-conjunctions 4096 \
  --eval-bpb --seeds 3 --epochs 2

# Full combo
./target/release/rust_bitai --lm --lm-arch ngram-pcp \
  --ngram-positions 16 --ngram-trigram-bits 8192 --ngram-conjunctions 4096 \
  --ngram-cascade --eval-bpb --ngram-temperature 80 --ngram-rep-penalty 5 \
  --generate 300 --seeds 3 --epochs 5 -v
```

## Expected Impact

- Cascade: +2-5pp top-1 accuracy from error correction
- Temperature <100: more coherent generation text at the cost of diversity
- Repetition penalty: eliminates degenerate loops in generation
- BPB: enables standardized comparison across all architectures

## Files Modified

- `rust_bitai/src/binary_ngram_perceptron.rs`: Added cascade fields, `score_combined()`, `score_cascade()`, `train_cascade()`, `evaluate_bpb()`, `generate_sampled_enhanced()`
- `rust_bitai/src/main.rs`: Added `--ngram-cascade`, `--ngram-temperature`, `--ngram-rep-penalty` CLI flags, wired cascade training, BPB eval, and enhanced generation into ngram-pcp benchmark block
