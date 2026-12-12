# N-gram Perceptron Scaling Plan: 51% → 70%+ Top-1 Accuracy

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Scale the N-gram Feature Perceptron from 51.75% top-1 to 70%+ top-1 next-byte prediction accuracy, enabling meaningful text generation — all with integer-only training (no floating point, no gradients).

**Architecture:** Expand the feature space from 8,192 to ~32,768 bits with trigram features, more positions, and character-class features. Switch from standard perceptron to margin-based (MIRA) training. Add ensemble error correction via cascaded models. All improvements maintain the zero-FP constraint.

**Tech Stack:** Rust (zero external crates), i16 averaged perceptron, XNOR/POPCOUNT/integer-add, ARM64 NEON with scalar fallback.

---

## Current Baseline (Phase 14)

| Metric | Value |
|--------|-------|
| Top-1 accuracy | 51.75% |
| Top-5 accuracy | 82.31% |
| Feature bits | 8,192 (pos=2048, bigram=4096, skip=2048) |
| Parameters | 2.1M (256 classes × 8192 weights) |
| Memory | 40 MB |
| Training | 83s/epoch (5 epochs) |
| Inference | 0.4 µs/token |
| Bigram baseline | 27.39% (target to far exceed) |

## Targets

| Phase | Expected Top-1 | Expected Top-5 | Key Change |
|-------|---------------|----------------|------------|
| A: Richer features | 58-62% | 86-88% | Trigrams, more positions, char classes |
| B: MIRA training | 64-68% | 89-91% | Margin-based updates |
| C: Cascade ensemble | 68-74% | 91-93% | Error-correcting second model |
| D: Generation tuning | 68-74% | 91-93% | Better sampling, interpolation |

---

## Task 1: Make Feature Dimensions Configurable

Currently `N_POSITIONS`, `BIGRAM_HASH_BITS`, `SKIP_HASH_BITS` are compile-time constants. Move to struct fields so CLI flags can control them.

**Files:**
- Modify: `rust_bitai/src/binary_ngram_perceptron.rs:22-27` (remove constants)
- Modify: `rust_bitai/src/binary_ngram_perceptron.rs:58-91` (constructor takes dimensions)
- Modify: `rust_bitai/src/main.rs` (add CLI flags, pass to constructor)

**Step 1: Remove hardcoded constants, add to constructor**

Replace the constants at lines 22-27:
```rust
// REMOVE these:
// const N_POSITIONS: usize = 8;
// const BIGRAM_HASH_BITS: usize = 4096;
// const SKIP_HASH_BITS: usize = 2048;
```

Add fields to the struct:
```rust
pub struct NgramPerceptronLm {
    context_len: usize,
    vocab_size: usize,
    n_positions: usize,         // was N_POSITIONS (default 8)
    // ... rest of fields
}
```

Change `new()` signature:
```rust
pub fn new(
    context_len: usize,
    n_positions: usize,      // default 8
    bigram_hash_bits: usize,  // default 4096
    skip_hash_bits: usize,    // default 2048
    trigram_hash_bits: usize, // default 0 (disabled)
    bigram_blend: i32,
) -> Self
```

**Step 2: Add CLI flags to main.rs**

Parse in the CLI argument section:
```rust
"--ngram-positions" => { /* parse next arg as usize, default 8 */ }
"--ngram-bigram-bits" => { /* parse next arg as usize, default 4096 */ }
"--ngram-skip-bits" => { /* parse next arg as usize, default 2048 */ }
"--ngram-trigram-bits" => { /* parse next arg as usize, default 0 */ }
```

Pass to constructor in the ngram-pcp benchmark block.

**Step 3: Build and verify no regression**

Run: `cd rust_bitai && cargo build --release`
Run: `./target/release/rust_bitai --lm --lm-arch ngram-pcp --seeds 1 --epochs 3 -v`
Expected: Same accuracy as baseline (~50-52% test top-1)

**Step 4: Commit**

---

## Task 2: Add Hashed Trigram Features

Trigrams capture 3-byte patterns like "the", "and", "ing", "tion" — the most predictive features for English text. This is the single highest-impact feature addition.

**Files:**
- Modify: `rust_bitai/src/binary_ngram_perceptron.rs` (add `trigram_hash_bits` field, extract trigram features)

**Step 1: Add trigram_hash_bits field and feature computation**

In `extract_features`, after the skip-bigram section, add:
```rust
// === Feature 4: Hashed consecutive trigrams ===
if self.trigram_hash_bits > 0 {
    let trigram_offset = skip_offset + self.skip_bits;
    let n_trigram_positions = 16.min(ctx_len.saturating_sub(2));
    for p in 0..n_trigram_positions {
        let pos = ctx_len - 1 - p;
        if pos < 2 { break; }
        let b0 = context[pos - 2] as u64;
        let b1 = context[pos - 1] as u64;
        let b2 = context[pos] as u64;
        // Two hash functions for collision resistance
        let h1 = (b0.wrapping_mul(131) ^ b1.wrapping_mul(8191) ^ b2.wrapping_mul(524287))
                  .wrapping_add(p as u64 * 6271) as usize % self.trigram_hash_bits;
        let h2 = (b0.wrapping_mul(65537) ^ b1.wrapping_mul(2039) ^ b2.wrapping_mul(4099))
                  .wrapping_add(p as u64 * 12289) as usize % self.trigram_hash_bits;
        let bit1 = trigram_offset + h1;
        features[bit1 / 64] |= 1u64 << (bit1 % 64);
        let bit2 = trigram_offset + h2;
        features[bit2 / 64] |= 1u64 << (bit2 % 64);
    }
}
```

Update `total_bits` computation in `new()`:
```rust
let total_bits = pos_bits + bigram_bits + skip_bits + trigram_hash_bits;
```

**Step 2: Test with trigrams enabled**

Run: `./target/release/rust_bitai --lm --lm-arch ngram-pcp --ngram-trigram-bits 4096 --seeds 1 --epochs 5 -v`
Expected: 54-58% top-1 (3-6pp improvement from trigrams alone)

**Step 3: A/B test different trigram hash sizes**

Run three experiments (adjust seeds/epochs for speed):
- `--ngram-trigram-bits 2048` (smaller, less collision but fewer features)
- `--ngram-trigram-bits 4096` (standard)
- `--ngram-trigram-bits 8192` (larger, fewer collisions)

Record results. Pick the best trigram size.

**Step 4: Commit**

---

## Task 3: Expand Position One-Hot to 16 Positions

Currently using last 8 bytes. For a 128-byte context, most of the context is ignored by position features. Expanding to 16 captures word-length patterns (average English word = 4-5 chars).

**Files:**
- Modify: `rust_bitai/src/binary_ngram_perceptron.rs` (n_positions now a field, pass 16)

**Step 1: Test with 16 positions**

This only requires changing the CLI flag (no code change if Task 1 is done):
Run: `./target/release/rust_bitai --lm --lm-arch ngram-pcp --ngram-positions 16 --ngram-trigram-bits 4096 --seeds 1 --epochs 5 -v`
Expected: 56-60% top-1

**Step 2: A/B test position counts**

- `--ngram-positions 8`  (baseline, 2048 pos bits)
- `--ngram-positions 16` (4096 pos bits)
- `--ngram-positions 32` (8192 pos bits)

Record. Expect diminishing returns past 16.

**Step 3: Commit best configuration**

---

## Task 4: Add Character Class Features

Binary flags that encode linguistic properties: vowel/consonant, upper/lower, digit/punctuation, whitespace. These are position-independent summaries that help the perceptron learn structural patterns.

**Files:**
- Modify: `rust_bitai/src/binary_ngram_perceptron.rs` (add char class extraction)

**Step 1: Add character classification**

Add a helper function:
```rust
/// Classify a byte into 8 binary features.
/// Bit 0: vowel, Bit 1: consonant, Bit 2: uppercase, Bit 3: lowercase,
/// Bit 4: digit, Bit 5: punctuation, Bit 6: whitespace, Bit 7: alpha
fn char_class(byte: u8) -> u8 {
    let mut flags = 0u8;
    match byte {
        b'a'|b'e'|b'i'|b'o'|b'u'|b'A'|b'E'|b'I'|b'O'|b'U' => flags |= 0x01 | 0x80,
        b'a'..=b'z' => flags |= 0x02 | 0x08 | 0x80,
        b'A'..=b'Z' => flags |= 0x02 | 0x04 | 0x80,
        b'0'..=b'9' => flags |= 0x10,
        b' ' | b'\t' | b'\n' | b'\r' => flags |= 0x40,
        _ => flags |= 0x20,
    }
    // Fix: vowels also need lowercase/uppercase flags
    if matches!(byte, b'a'|b'e'|b'i'|b'o'|b'u') { flags |= 0x08; }
    if matches!(byte, b'A'|b'E'|b'I'|b'O'|b'U') { flags |= 0x04; }
    flags
}
```

**Step 2: Add char class features to extraction**

For each of the last N positions, add 8 class bits (separate from byte identity):
```rust
// === Feature 5: Character class features (last 8 positions × 8 class bits = 64 bits) ===
let char_class_offset = trigram_offset + self.trigram_hash_bits;
for p in 0..8.min(ctx_len) {
    let pos = ctx_len - 1 - p;
    let cc = char_class(context[pos]);
    let bit_base = char_class_offset + p * 8;
    for bit in 0..8 {
        if cc & (1u8 << bit) != 0 {
            let idx = bit_base + bit;
            features[idx / 64] |= 1u64 << (idx % 64);
        }
    }
}
```

Total new bits: 8 positions × 8 class bits = 64 bits. Very small addition but provides structural signal.

**Step 3: Test**

Run with all features:
```bash
./target/release/rust_bitai --lm --lm-arch ngram-pcp \
  --ngram-positions 16 --ngram-trigram-bits 4096 --seeds 1 --epochs 5 -v
```
Expected: Marginal improvement (1-2pp) from char classes.

**Step 4: Commit**

---

## Task 5: Implement MIRA (Margin-Infused Relaxed Algorithm) Training

The standard perceptron only updates on errors with step size ±1. MIRA scales the update proportional to the margin violation, giving faster convergence and better generalization. This is the single highest-impact training change.

**Files:**
- Modify: `rust_bitai/src/binary_ngram_perceptron.rs` (training loop)
- Modify: `rust_bitai/src/main.rs` (add `--ngram-margin` CLI flag)

**Step 1: Add margin field and CLI flag**

Add to struct:
```rust
margin_target: i32,  // 0 = standard perceptron, >0 = MIRA with target margin
```

Add CLI flag: `--ngram-margin N` (default 0)

**Step 2: Implement MIRA update in training loop**

Replace the current perceptron update block:
```rust
// MIRA update: scale step size by margin violation
let margin = scores[target] - scores[pred]; // negative when wrong
let loss = self.margin_target - margin;      // how far from target margin

if loss > 0 {
    // MIRA step size: tau = loss / (2 * ||features||^2)
    // ||features||^2 = number of set bits (binary features, each is 0 or 1)
    let n_active = set_bits.len() as i64;
    let tau_raw = loss as i64 / (2 * n_active + 1);
    let tau = tau_raw.clamp(1, 127) as i16;  // Clip to i16 range

    let sc = self.step_counter as i64;
    for &bit in &set_bits {
        let t_idx = target * tb + bit;
        self.cached[t_idx] += tau as i64 * sc;
        self.weights[t_idx] = (self.weights[t_idx] as i32 + tau as i32).clamp(-32767, 32767) as i16;
        let p_idx = pred * tb + bit;
        self.cached[p_idx] -= tau as i64 * sc;
        self.weights[p_idx] = (self.weights[p_idx] as i32 - tau as i32).clamp(-32767, 32767) as i16;
    }
}
self.step_counter += 1;
```

**Key insight**: With MIRA, the update step is no longer ±1 — it's ±tau where tau depends on how badly the margin was violated. This means weights grow faster (need wider clip or i32 weights). Start with i16 and clip at ±32767.

**Step 3: Test MIRA with different margin targets**

Run sweep:
```bash
for M in 0 10 50 100 500; do
  ./target/release/rust_bitai --lm --lm-arch ngram-pcp \
    --ngram-positions 16 --ngram-trigram-bits 4096 \
    --ngram-margin $M --seeds 1 --epochs 5 -v
done
```
Expected: Optimal margin around 50-200. Standard perceptron (M=0) should be ~58-62%. MIRA should reach ~64-68%.

**Step 4: Commit best configuration**

---

## Task 6: Add "Aggressive" Updates (Update on Low-Confidence Correct Predictions)

Standard perceptron skips correct predictions. Aggressive mode also updates when the prediction is correct but the margin is small — this strengthens decision boundaries.

**Files:**
- Modify: `rust_bitai/src/binary_ngram_perceptron.rs` (training loop condition)

**Step 1: Change update condition**

Currently: `if pred != target { ... }`
New: `if loss > 0 { ... }` (from MIRA task above)

This is already handled by the MIRA implementation — when `margin_target > 0`, the model updates even on correct predictions with small margins (since `loss = margin_target - margin` can be positive even when `margin > 0`).

**Step 2: Verify aggressive updates happen**

Add a counter for "aggressive updates" (correct prediction, margin < target) vs "error updates" (wrong prediction). Print in verbose mode.

**Step 3: Commit**

---

## Task 7: Hashed 4-gram Features (Optional, If Trigrams Help)

If trigrams improved accuracy by 3+pp, 4-grams should add another 2-3pp. Common 4-grams in English: "tion", "that", "this", "with", "have".

**Files:**
- Modify: `rust_bitai/src/binary_ngram_perceptron.rs` (add 4-gram feature extraction)
- Modify: `rust_bitai/src/main.rs` (add `--ngram-4gram-bits N` flag)

**Step 1: Add 4-gram extraction**

Same pattern as trigrams but with 4 bytes:
```rust
// === Feature 6: Hashed 4-grams ===
if self.fourgram_hash_bits > 0 {
    let fourgram_offset = /* ... */;
    let n_fourgram = 12.min(ctx_len.saturating_sub(3));
    for p in 0..n_fourgram {
        let pos = ctx_len - 1 - p;
        if pos < 3 { break; }
        let b0 = context[pos-3] as u64;
        let b1 = context[pos-2] as u64;
        let b2 = context[pos-1] as u64;
        let b3 = context[pos] as u64;
        let h = (b0.wrapping_mul(131) ^ b1.wrapping_mul(8191)
                 ^ b2.wrapping_mul(524287) ^ b3.wrapping_mul(6291469))
                .wrapping_add(p as u64 * 1048583) as usize % self.fourgram_hash_bits;
        let bit = fourgram_offset + h;
        features[bit / 64] |= 1u64 << (bit % 64);
    }
}
```

**Step 2: Test**

```bash
./target/release/rust_bitai --lm --lm-arch ngram-pcp \
  --ngram-positions 16 --ngram-trigram-bits 4096 --ngram-4gram-bits 4096 \
  --ngram-margin 100 --seeds 1 --epochs 5 -v
```

**Step 3: Commit if improvement > 1pp**

---

## Task 8: Error-Correcting Cascade (Second-Stage Model)

Train a second perceptron on the errors of the first. The second model sees the same features PLUS the first model's top-3 predictions encoded as features.

**Files:**
- Modify: `rust_bitai/src/binary_ngram_perceptron.rs` (add cascade logic)

**Step 1: Identify error patterns**

After training model 1, evaluate on training set. Collect indices where model 1 is wrong. Train model 2 only on those samples.

**Step 2: Add prediction features**

Model 2 gets additional features:
- Top-1 prediction of model 1 (one-hot: 256 bits)
- Top-2 prediction of model 1 (one-hot: 256 bits)
- Prediction confidence bucket (4 bits: very low/low/medium/high)

Total cascade features: original 8192 + 516 = ~8708 bits.

**Step 3: Combined scoring**

At inference:
```rust
let scores1 = model1.score(context);
let pred1 = argmax(&scores1);
let cascade_features = original_features ++ encode_prediction(pred1, scores1);
let scores2 = model2.score(cascade_features);
// Combine: scores = scores1 + alpha * scores2
for c in 0..256 {
    combined[c] = scores1[c] + scores2[c] / 2;
}
```

**Step 4: Test**

```bash
./target/release/rust_bitai --lm --lm-arch ngram-pcp --ngram-cascade --seeds 1 --epochs 5 -v
```

Expected: +3-5pp from cascade, reaching 68-74% total.

**Step 5: Commit**

---

## Task 9: Generation Quality Improvements

Even at 65-70% top-1, generation quality depends heavily on sampling strategy.

**Files:**
- Modify: `rust_bitai/src/binary_ngram_perceptron.rs` (generation method)
- Modify: `rust_bitai/src/stats.rs` (if needed)

**Step 1: Add temperature-scaled sampling**

Current `generate_sampled` uses raw integer scores for top-k. Add a temperature parameter:
```rust
// Scale scores before sampling: score_scaled[c] = score[c] * 100 / temperature
// temperature > 100: more random, temperature < 100: more greedy
```

**Step 2: Add repetition penalty**

Track last N generated bytes. Penalize repeating them:
```rust
// Reduce score of recently-generated bytes
for &recent in &last_32_bytes {
    scores[recent as usize] -= repetition_penalty;
}
```

**Step 3: Add word-boundary bias**

After generating a long run of non-space characters (>12), boost space probability:
```rust
if chars_since_space > 12 {
    scores[b' ' as usize] += word_length_penalty;
}
```

**Step 4: Test generation quality**

```bash
./target/release/rust_bitai --lm --lm-arch ngram-pcp \
  --ngram-positions 16 --ngram-trigram-bits 4096 --ngram-margin 100 \
  --generate 500 --generate-seed "the man walked into " --sample-k 5 -v
```

Evaluate: Are there recognizable English words? Short coherent phrases?

**Step 5: Commit**

---

## Task 10: Full Benchmark and Analysis

**Step 1: Run final configuration with 3 seeds, 10 epochs**

```bash
./target/release/rust_bitai --lm --lm-arch ngram-pcp \
  --ngram-positions 16 --ngram-trigram-bits 4096 --ngram-margin 100 \
  --seeds 3 --epochs 10 -v --eval-bpb \
  --generate 200 --generate-seed "the man walked into "
```

**Step 2: Compare all models**

Run comparison table:
| Model | Top-1 | Top-5 | BPB | Params | Memory | Train Time | Inference |
|-------|-------|-------|-----|--------|--------|------------|-----------|
| Unigram | 17.15% | — | — | 0 | 0 | 0 | — |
| Bigram baseline | 27.39% | 66.63% | — | 0 | 257 KB | 0.01s | — |
| BEP (4096/2048) | 17.46% | — | — | 76M | — | 50min | — |
| N-gram PCP (baseline) | 51.75% | 82.31% | — | 2.1M | 40 MB | 83s | 0.4µs |
| N-gram PCP (final) | ??% | ??% | ?? | ??M | ?? MB | ??s | ??µs |

**Step 3: Update RESULTS.md and CLAUDE.md**

**Step 4: Commit**

---

## Execution Order

Tasks 1-4 are **feature engineering** (can be batched). Tasks 5-6 are **training improvements**. Tasks 7-8 are **architecture changes**. Task 9 is **generation quality**. Task 10 is **benchmarking**.

Recommended: Tasks 1→2→3→4 (batch commit), then 5→6 (batch commit), then 7→8→9→10.

At each checkpoint, if accuracy is already >70%, skip remaining tasks and focus on Task 9 (generation quality) and Task 10 (benchmarking).

## Memory Budget

| Feature | Bits | Weight Memory (i16) |
|---------|------|-------------------|
| 16 positions × 256 | 4,096 | 2.0 MB |
| Bigram hash | 4,096 | 2.0 MB |
| Skip hash | 2,048 | 1.0 MB |
| Trigram hash | 4,096 | 2.0 MB |
| 4-gram hash | 4,096 | 2.0 MB |
| Char class (8×8) | 64 | 0.03 MB |
| **Total** | **18,496** | **9.2 MB weights** |

With cached (i64) and best snapshots: ~92 MB total. Acceptable.

## Risk Assessment

- **Main risk**: MIRA with large tau could cause weight explosion → mitigated by i16 clip
- **Hash collisions**: More features = more potential collisions → mitigated by dual hash functions
- **Training speed**: 18K features × 256 classes = 4.7M weights, ~2× slower → acceptable at ~3 min/epoch
- **Overfitting**: More features = more capacity → mitigated by averaged perceptron + early stopping
