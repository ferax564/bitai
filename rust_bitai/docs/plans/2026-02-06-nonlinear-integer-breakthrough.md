# Nonlinear Integer-Only Breakthrough Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Break through the ~55% linear perceptron ceiling by adding nonlinear capacity using only integer operations — targeting 65-75% top-1 accuracy on next-byte prediction.

**Architecture:** Three complementary techniques: (1) PAQ-style context mixing with 256 previous-byte-conditioned specialist perceptrons, (2) hashed feature conjunctions creating pairwise channel interactions, and (3) gated weight selection using context bits to index into multiple weight tables. All techniques compose — each adds nonlinear capacity without floating point.

**Tech Stack:** Rust (no external crates), integer arithmetic only (i16/i32/i64 weights, bitwise AND/XOR, compare, add/sub), ARM64 NEON SIMD via `simd.rs`.

---

## Background

### Current Best Model
- **Architecture**: `NgramPerceptronLm` in `src/binary_ngram_perceptron.rs`
- **Features**: 18,496 binary bits (position one-hot + hashed bigrams + skip-bigrams + trigrams + char classes)
- **Classifier**: Single averaged perceptron, i16 weights, 256 output classes
- **Result**: 54.50% top-1, 83.41% top-5
- **Ceiling cause**: Linear classifier over sparse binary features — can't learn feature interactions

### Why Each Previous Approach Failed
- **ELM hidden layer**: Random projection destroys structured n-gram features (54% → 25%)
- **MIRA training**: tau degenerates to 1 with sparse features (0pp gain)
- **More features**: Diminishing returns (4-grams: +0.7pp, 5-grams: +0.1pp)
- **BEP multi-layer**: Only 17.5% — binary error propagation too noisy without structured features
- **Hebbian learned embeddings**: Collapsed after epoch 2 from sparsity

### Key Principle
Every successful improvement preserved the **structured n-gram features**. The fix must add nonlinear capacity **on top of** these features, not replace them.

---

## Phase A: PAQ-Style Context Mixing (Target: +10-15pp)

The single biggest expected improvement. Instead of one global perceptron trying to learn P(next_byte | context) for ALL contexts, train 256 specialist perceptrons each conditioned on the previous byte. P(next | "t") is far simpler than P(next | anything).

### Task 1: Add `n_specialists` field and specialist weight arrays to `NgramPerceptronLm`

**Files:**
- Modify: `src/binary_ngram_perceptron.rs:40-86` (struct definition)
- Modify: `src/binary_ngram_perceptron.rs:89-174` (constructor)

**Step 1: Add specialist fields to the struct** (after line 85)

Add these fields to `NgramPerceptronLm`:

```rust
// PAQ-style context mixing: 256 specialist perceptrons, one per previous byte
// Each specialist has its own i16 weight array over the same feature space
n_specialists: usize,          // 0 = disabled (single global), 256 = one per prev byte
specialist_weights: Vec<i16>,  // [n_specialists × vocab_size × output_bits]
specialist_cached: Vec<i64>,   // [n_specialists × vocab_size × output_bits]
specialist_step_counters: Vec<u64>,  // [n_specialists] per-specialist step counter
specialist_best_weights: Vec<i16>,
specialist_best_cached: Vec<i64>,
specialist_best_step_counters: Vec<u64>,

// Mixer: combines global + specialist scores via per-context i16 weights
// mixer_weights[prev_byte][0] = weight for global, mixer_weights[prev_byte][1] = weight for specialist
mixer_weights: [[i16; 2]; 256],
mixer_step: u64,
```

**Step 2: Update constructor** to accept `n_specialists: usize` parameter.

When `n_specialists > 0`:
- Allocate `specialist_weights` as `vec![0i16; n_specialists * vocab_size * output_bits]`
- Allocate `specialist_cached` as `vec![0i64; n_specialists * vocab_size * output_bits]`
- Allocate `specialist_step_counters` as `vec![0u64; n_specialists]`
- Initialize `mixer_weights` to `[[64, 64]; 256]` (equal blend, i16 scale)
- Same for best snapshot arrays.

When `n_specialists == 0`: allocate empty vecs (zero overhead).

**Step 3: Build and verify compilation**

Run: `cd rust_bitai && cargo build --release 2>&1`
Expected: Compiles with warnings about unused fields (OK).

**Step 4: Commit**

```bash
git add src/binary_ngram_perceptron.rs
git commit -m "feat(ngram-pcp): add specialist weight arrays for PAQ-style context mixing"
```

---

### Task 2: Implement specialist scoring and training

**Files:**
- Modify: `src/binary_ngram_perceptron.rs` (add scoring + training methods, modify `train()`)

**Step 1: Add specialist scoring method**

Add after `score_current_into()` (line ~388):

```rust
/// Score using specialist weights for a specific previous byte.
fn score_specialist_current_into(&self, prev_byte: usize, set_bits: &[usize], scores: &mut [i32; 256]) {
    let ob = self.output_bits;
    let spec_base = prev_byte * self.vocab_size * ob;
    for c in 0..self.vocab_size {
        let base = spec_base + c * ob;
        let mut acc = 0i32;
        for &bit in set_bits {
            acc += self.specialist_weights[base + bit] as i32;
        }
        scores[c] = acc;
    }
}

/// Score using averaged specialist weights.
fn score_specialist_averaged_into(&self, prev_byte: usize, set_bits: &[usize], scores: &mut [i32; 256]) {
    let sc = self.specialist_step_counters[prev_byte];
    if sc == 0 {
        for s in scores.iter_mut() { *s = 0; }
        return;
    }
    let ob = self.output_bits;
    let spec_base = prev_byte * self.vocab_size * ob;
    let sc_i64 = sc as i64;
    for c in 0..self.vocab_size {
        let base = spec_base + c * ob;
        let mut acc = 0i64;
        for &bit in set_bits {
            acc += sc_i64 * self.specialist_weights[base + bit] as i64
                 - self.specialist_cached[base + bit];
        }
        scores[c] = (acc / sc_i64) as i32;
    }
}
```

**Step 2: Modify the training loop in `train()`**

In the training loop (inside `for &idx in &indices`), after computing `scores` from the global perceptron, add:

```rust
// If specialists enabled, also compute specialist score and mix
if self.n_specialists > 0 {
    let prev_byte = ctx[ctx.len() - 1] as usize;
    let mut spec_scores = [0i32; 256];
    self.score_specialist_current_into(prev_byte, &set_bits, &mut spec_scores);

    // Mix: combined[c] = mixer_w[prev][0] * global[c] + mixer_w[prev][1] * spec[c]
    // All integer: i16 × i32 fits in i64, divide by 128 (the scale factor)
    let mw = self.mixer_weights[prev_byte];
    for c in 0..256 {
        scores[c] = ((mw[0] as i64 * scores[c] as i64
                     + mw[1] as i64 * spec_scores[c] as i64) / 128) as i32;
    }
}
```

After the prediction + update section, add specialist update (only train the relevant specialist):

```rust
if self.n_specialists > 0 && pred != target {
    let prev_byte = ctx[ctx.len() - 1] as usize;
    let ob = self.output_bits;
    let spec_base = prev_byte * self.vocab_size * ob;
    let sc = self.specialist_step_counters[prev_byte] as i64;
    for &bit in &set_bits {
        let t_idx = spec_base + target * ob + bit;
        self.specialist_cached[t_idx] += sc;
        self.specialist_weights[t_idx] = self.specialist_weights[t_idx].saturating_add(1);
        let p_idx = spec_base + pred * ob + bit;
        self.specialist_cached[p_idx] -= sc;
        self.specialist_weights[p_idx] = self.specialist_weights[p_idx].saturating_sub(1);
    }
    self.specialist_step_counters[prev_byte] += 1;
}
```

**Step 3: Update `evaluate()` and `generate_sampled()`**

In `evaluate()`, after computing global scores via `score_averaged_into()`, add specialist mixing:

```rust
if self.n_specialists > 0 {
    let prev_byte = contexts[i][contexts[i].len() - 1] as usize;
    let mut spec_scores = [0i32; 256];
    self.score_specialist_averaged_into(prev_byte, &set_bits, &mut spec_scores);
    let mw = self.mixer_weights[prev_byte];
    for c in 0..256 {
        scores[c] = ((mw[0] as i64 * scores[c] as i64
                     + mw[1] as i64 * spec_scores[c] as i64) / 128) as i32;
    }
}
```

Same pattern for `generate_sampled()`.

**Step 4: Update best snapshot save/restore**

In the early stopping section, also snapshot/restore `specialist_weights`, `specialist_cached`, `specialist_step_counters`.

**Step 5: Build and verify compilation**

Run: `cd rust_bitai && cargo build --release 2>&1`
Expected: Compiles successfully.

**Step 6: Commit**

```bash
git add src/binary_ngram_perceptron.rs
git commit -m "feat(ngram-pcp): implement specialist scoring, training, and mixing"
```

---

### Task 3: Add mixer training (online weight adaptation)

**Files:**
- Modify: `src/binary_ngram_perceptron.rs` (training loop)

**Step 1: Add mixer update after each prediction**

The mixer learns per-context blending weights. After computing the mixed prediction and comparing with the target, update mixer weights:

```rust
// Mixer update: if specialist would have been right and global wrong (or vice versa),
// adjust mixer weights to favor the better predictor for this context.
if self.n_specialists > 0 {
    let prev_byte = ctx[ctx.len() - 1] as usize;

    // Recompute individual predictions (before mixing)
    let global_pred = {
        // global_scores already computed before mixing
        let mut gp = 0usize;
        let mut gs = global_scores_backup[0];
        for c in 1..256 { if global_scores_backup[c] > gs { gs = global_scores_backup[c]; gp = c; } }
        gp
    };
    let spec_pred = {
        let mut sp = 0usize;
        let mut ss = spec_scores[0];
        for c in 1..256 { if spec_scores[c] > ss { ss = spec_scores[c]; sp = c; } }
        sp
    };

    // Nudge mixer toward whichever predictor was correct
    if spec_pred == target && global_pred != target {
        // Specialist was right, global wrong — increase specialist weight
        self.mixer_weights[prev_byte][1] = self.mixer_weights[prev_byte][1].saturating_add(1);
        self.mixer_weights[prev_byte][0] = (self.mixer_weights[prev_byte][0] - 1).max(1);
    } else if global_pred == target && spec_pred != target {
        // Global was right, specialist wrong — increase global weight
        self.mixer_weights[prev_byte][0] = self.mixer_weights[prev_byte][0].saturating_add(1);
        self.mixer_weights[prev_byte][1] = (self.mixer_weights[prev_byte][1] - 1).max(1);
    }
    // If both right or both wrong: no mixer update
}
```

This requires saving `global_scores` into a backup array before mixing. Add `let mut global_scores_backup = [0i32; 256];` and copy before mixing.

**Step 2: Build and verify**

Run: `cd rust_bitai && cargo build --release 2>&1`

**Step 3: Commit**

```bash
git add src/binary_ngram_perceptron.rs
git commit -m "feat(ngram-pcp): add online mixer weight adaptation"
```

---

### Task 4: Add CLI flag `--ngram-specialists N` and wire up

**Files:**
- Modify: `src/main.rs` (CLI parsing + constructor call)
- Modify: `src/binary_ngram_perceptron.rs:89` (constructor signature)

**Step 1: Add CLI variable and parsing**

In `main.rs`, add after `ngram_hidden` declaration (~line 84):
```rust
let mut ngram_specialists = 0usize;  // --ngram-specialists N (0=disabled, 256=one per prev byte)
```

Add parsing in the CLI match block:
```rust
"--ngram-specialists" => {
    i += 1;
    ngram_specialists = args[i].parse().expect("Invalid --ngram-specialists value");
}
```

Add help text after the ngram-hidden help line:
```rust
println!("  --ngram-specialists N   Context-mixing specialists (default: 0, 256=one per prev byte)");
```

**Step 2: Update function signatures**

Add `ngram_specialists: usize` to `run_lm_benchmark()` parameter list and pass through.

Update `NgramPerceptronLm::new()` to accept `n_specialists: usize` as last parameter.

Update the constructor call in the benchmark block:
```rust
let mut model = NgramPerceptronLm::new(
    context_len,
    ngram_positions,
    ngram_bigram_bits,
    ngram_skip_bits,
    ngram_trigram_bits,
    ngram_fourgram_bits,
    ngram_fivegram_bits,
    interpolate_lambda,
    ngram_margin,
    ngram_hidden,
    ngram_specialists,  // NEW
);
```

**Step 3: Update architecture banner**

In the benchmark block, add specialist info to the banner:
```rust
if ngram_specialists > 0 {
    println!("  Context mixing: {} specialist perceptrons (one per prev byte)", ngram_specialists);
}
```

**Step 4: Update `param_count()` and `memory_bytes()`**

```rust
pub fn param_count(&self) -> usize {
    let global = self.vocab_size * self.output_bits;
    let specialist = self.n_specialists * self.vocab_size * self.output_bits;
    global + specialist
}

pub fn memory_bytes(&self) -> usize {
    // ... existing calculation ...
    let specialist_mem = self.n_specialists * self.vocab_size * self.output_bits * 2  // weights
        + self.n_specialists * self.vocab_size * self.output_bits * 8  // cached
        + self.n_specialists * self.vocab_size * self.output_bits * 2  // best_weights
        + self.n_specialists * self.vocab_size * self.output_bits * 8  // best_cached
        + self.n_specialists * 8 * 3  // step counters (current + best + spare)
        + 256 * 2 * 2;  // mixer_weights
    trainable + hidden_mem + specialist_mem
}
```

**Step 5: Build and run baseline regression test**

Build: `cd rust_bitai && cargo build --release 2>&1`

Regression (no specialists, should match ~54.5%):
```bash
./target/release/rust_bitai --lm --lm-arch ngram-pcp --ngram-positions 16 --ngram-trigram-bits 8192 --seeds 1 --epochs 3 -v
```
Expected: ~51-53% top-1 at 3 epochs (consistent with prior runs).

**Step 6: Run first specialist experiment**

```bash
./target/release/rust_bitai --lm --lm-arch ngram-pcp --ngram-positions 16 --ngram-trigram-bits 8192 --ngram-specialists 256 --seeds 1 --epochs 5 -v
```
Expected: >55% top-1 (should clearly beat the baseline).

**Step 7: Commit**

```bash
git add src/main.rs src/binary_ngram_perceptron.rs
git commit -m "feat(ngram-pcp): add --ngram-specialists CLI flag for context mixing"
```

---

## Phase B: Hashed Feature Conjunctions (Target: +5-8pp on top of Phase A)

Cross features between channels to capture pairwise interactions that a linear perceptron cannot learn.

### Task 5: Add cross-channel AND features to `extract_features()`

**Files:**
- Modify: `src/binary_ngram_perceptron.rs:40-55` (struct fields)
- Modify: `src/binary_ngram_perceptron.rs:100-111` (constructor)
- Modify: `src/binary_ngram_perceptron.rs:178-313` (extract_features)

**Step 1: Add conjunction feature dimensions to struct**

Add field:
```rust
conjunction_bits: usize,  // hashed cross-channel features (0 = disabled)
```

Update `total_bits` calculation to include `conjunction_bits`.

**Step 2: Add constructor parameter `conjunction_bits: usize`**

Default: 0 (disabled). When >0, round up to multiple of 64.

**Step 3: Add conjunction extraction to `extract_features()`**

After all existing feature channels, add:

```rust
// === Feature 8: Cross-channel conjunctions (position × bigram interaction) ===
if self.conjunction_bits > 0 {
    let conj_offset = /* cumulative offset after all previous channels */;

    // Cross 1: position × bigram — captures "byte X at position P AND bigram Y present"
    // Take the last 4 position one-hot bits and last 4 bigram hash bits, AND them pairwise
    let pos_start = 0;  // position features start at word 0
    let bigram_start = self.pos_bits / 64;  // bigram features start here
    let n_cross_words = 4.min(self.pos_bits / 64).min(self.bigram_bits / 64);

    for w in 0..n_cross_words {
        let crossed = features[pos_start + w] & features[bigram_start + w];
        if crossed != 0 {
            // Hash the crossed word into conjunction space
            let h = (crossed.wrapping_mul(0x9E3779B97F4A7C15) >> 32) as usize;
            let bit = conj_offset + (h % self.conjunction_bits);
            features[bit / 64] |= 1u64 << (bit % 64);

            // Second hash for density
            let h2 = (crossed.wrapping_mul(0x517CC1B727220A95) >> 32) as usize;
            let bit2 = conj_offset + (h2 % self.conjunction_bits);
            features[bit2 / 64] |= 1u64 << (bit2 % 64);
        }
    }

    // Cross 2: bigram × skip-bigram — captures "local pattern AND distant pattern"
    let skip_start = (self.pos_bits + self.bigram_bits) / 64;
    let n_skip_words = 4.min(self.bigram_bits / 64).min(self.skip_bits / 64);

    for w in 0..n_skip_words {
        let crossed = features[bigram_start + w] & features[skip_start + w];
        if crossed != 0 {
            let h = (crossed.wrapping_mul(0x6C62272E07BB0142) >> 32) as usize;
            let bit = conj_offset + (h % self.conjunction_bits);
            features[bit / 64] |= 1u64 << (bit % 64);
        }
    }

    // Cross 3: position × trigram (if trigrams enabled)
    if self.trigram_bits > 0 {
        let trigram_start = (self.pos_bits + self.bigram_bits + self.skip_bits) / 64;
        let n_tri_words = 4.min(self.pos_bits / 64).min(self.trigram_bits / 64);
        for w in 0..n_tri_words {
            let crossed = features[pos_start + w] & features[trigram_start + w];
            if crossed != 0 {
                let h = (crossed.wrapping_mul(0xBF58476D1CE4E5B9) >> 32) as usize;
                let bit = conj_offset + (h % self.conjunction_bits);
                features[bit / 64] |= 1u64 << (bit % 64);
            }
        }
    }
}
```

**Step 4: Update `feature_info()` to report conjunction bits**

**Step 5: Add `--ngram-conjunctions N` CLI flag**

In `main.rs`:
```rust
let mut ngram_conjunctions = 0usize;  // --ngram-conjunctions N
```
Add parsing and help text. Pass through to constructor.

**Step 6: Build and test**

Baseline (no conjunctions): verify same as before.
With conjunctions:
```bash
./target/release/rust_bitai --lm --lm-arch ngram-pcp --ngram-positions 16 --ngram-trigram-bits 8192 --ngram-conjunctions 4096 --seeds 1 --epochs 5 -v
```

**Step 7: Commit**

```bash
git add src/binary_ngram_perceptron.rs src/main.rs
git commit -m "feat(ngram-pcp): add hashed cross-channel conjunction features"
```

---

### Task 6: Tune conjunction dimensions

**Files:** None modified — this is an experiment task.

Run three configurations in parallel (or sequential):

1. `--ngram-conjunctions 2048` (small, 32 extra words)
2. `--ngram-conjunctions 4096` (medium, 64 extra words)
3. `--ngram-conjunctions 8192` (large, 128 extra words)

All with `--ngram-positions 16 --ngram-trigram-bits 8192 --seeds 1 --epochs 5 -v`.

Pick the best conjunction size based on accuracy vs speed tradeoff.

---

## Phase C: Gated Weight Selection (Target: +5-10pp on top of Phase A+B)

Use a few bits from the input context to select which weight vector each output class uses. This creates a piecewise-linear model: different input regions get different linear classifiers.

### Task 7: Add gated weight tables

**Files:**
- Modify: `src/binary_ngram_perceptron.rs` (struct, constructor, scoring, training)

**Step 1: Add gating fields to struct**

```rust
// Gated weight selection: use K context bits to select from 2^K weight tables
n_gates: usize,                  // number of gating bits (0 = disabled, 4-8 typical)
gate_tables: usize,              // 2^n_gates
gated_weights: Vec<i16>,         // [gate_tables × vocab_size × output_bits]
gated_cached: Vec<i64>,          // [gate_tables × vocab_size × output_bits]
gated_step_counters: Vec<u64>,   // [gate_tables]
gated_best_weights: Vec<i16>,
gated_best_cached: Vec<i64>,
gated_best_step_counters: Vec<u64>,
```

**Step 2: Implement gate index computation**

The gate index is derived from the most informative context bits — specifically, the character class of the last 2-3 bytes provides 8-24 bits of context. Use a subset:

```rust
/// Compute a gating index from context (K bits → 2^K tables).
#[inline]
fn compute_gate_index(&self, context: &[u8]) -> usize {
    if self.n_gates == 0 { return 0; }
    let len = context.len();

    // Use character class bits from last 2 bytes as gating signal
    // Last byte: 3 bits (vowel/consonant/space = most discriminative)
    // Second-to-last byte: 3 bits
    // This gives 6 bits = 64 tables (very manageable)
    let b0 = if len >= 1 { context[len - 1] } else { b' ' };
    let b1 = if len >= 2 { context[len - 2] } else { b' ' };

    let cc0 = char_class(b0);
    let cc1 = char_class(b1);

    // Extract most discriminative bits: vowel(0), consonant(1), whitespace(6)
    let gate0 = ((cc0 & 0x01) | ((cc0 >> 1) & 0x02) | ((cc0 >> 4) & 0x04)) as usize; // 3 bits from last byte
    let gate1 = ((cc1 & 0x01) | ((cc1 >> 1) & 0x02) | ((cc1 >> 4) & 0x04)) as usize; // 3 bits from 2nd-to-last

    let raw = gate0 | (gate1 << 3);  // 6 bits
    raw & (self.gate_tables - 1)  // mask to actual number of tables
}
```

**Step 3: Add gated scoring methods**

```rust
fn score_gated_current_into(&self, gate_idx: usize, set_bits: &[usize], scores: &mut [i32; 256]) {
    let ob = self.output_bits;
    let gate_base = gate_idx * self.vocab_size * ob;
    for c in 0..self.vocab_size {
        let base = gate_base + c * ob;
        let mut acc = 0i32;
        for &bit in set_bits {
            acc += self.gated_weights[base + bit] as i32;
        }
        scores[c] = acc;
    }
}

fn score_gated_averaged_into(&self, gate_idx: usize, set_bits: &[usize], scores: &mut [i32; 256]) {
    let sc = self.gated_step_counters[gate_idx];
    if sc == 0 { for s in scores.iter_mut() { *s = 0; } return; }
    let ob = self.output_bits;
    let gate_base = gate_idx * self.vocab_size * ob;
    let sc_i64 = sc as i64;
    for c in 0..self.vocab_size {
        let base = gate_base + c * ob;
        let mut acc = 0i64;
        for &bit in set_bits {
            acc += sc_i64 * self.gated_weights[base + bit] as i64 - self.gated_cached[base + bit];
        }
        scores[c] = (acc / sc_i64) as i32;
    }
}
```

**Step 4: Update training loop**

After global update (and specialist update if enabled), add gated update:

```rust
if self.n_gates > 0 && pred != target {
    let gate_idx = self.compute_gate_index(ctx);
    let ob = self.output_bits;
    let gate_base = gate_idx * self.vocab_size * ob;
    let sc = self.gated_step_counters[gate_idx] as i64;
    for &bit in &set_bits {
        let t_idx = gate_base + target * ob + bit;
        self.gated_cached[t_idx] += sc;
        self.gated_weights[t_idx] = self.gated_weights[t_idx].saturating_add(1);
        let p_idx = gate_base + pred * ob + bit;
        self.gated_cached[p_idx] -= sc;
        self.gated_weights[p_idx] = self.gated_weights[p_idx].saturating_sub(1);
    }
    self.gated_step_counters[gate_idx] += 1;
}
```

**Step 5: Update scoring to mix global + gated**

In the scoring path, combine global and gated scores:
```rust
if self.n_gates > 0 {
    let gate_idx = self.compute_gate_index(ctx);
    let mut gated_scores = [0i32; 256];
    self.score_gated_current_into(gate_idx, &set_bits, &mut gated_scores);
    for c in 0..256 {
        scores[c] += gated_scores[c];  // simple sum — both are calibrated i32
    }
}
```

**Step 6: Add `--ngram-gates N` CLI flag**

```rust
let mut ngram_gates = 0usize;  // --ngram-gates N (0=disabled, 6=64 tables)
```

**Step 7: Build, test, commit**

Regression test (gates=0): same accuracy as before.
Gated test:
```bash
./target/release/rust_bitai --lm --lm-arch ngram-pcp --ngram-positions 16 --ngram-trigram-bits 8192 --ngram-gates 6 --seeds 1 --epochs 5 -v
```

```bash
git add src/binary_ngram_perceptron.rs src/main.rs
git commit -m "feat(ngram-pcp): add gated weight selection for piecewise-linear capacity"
```

---

### Task 8: Memory optimization — share global weights across specialists

**Files:**
- Modify: `src/binary_ngram_perceptron.rs`

The full specialist array (256 × 256 × 18,496 × 2 bytes = ~2.3 GB) is too large. Instead of per-specialist full weight arrays, use **sparse specialist deltas**: each specialist stores only the delta from the global weights for its most-updated bits.

**Alternative approach** (simpler, more memory-efficient): Instead of 256 full specialist weight arrays, use the **specialist as a separate smaller perceptron** over a reduced feature set:
- Each specialist uses only the position features (4,096 bits) — the most position-sensitive part
- This reduces specialist memory to 256 × 256 × 4,096 × 2 = 512 MB... still too large.

**Practical approach**: Use only the top-K most frequent previous bytes as specialists (K=32-64), and fall back to global for rare contexts:

```rust
// Only create specialists for the top-K most frequent previous bytes
// K=32 covers ~80% of text, K=64 covers ~95%
n_specialist_slots: usize,           // actual number of specialist slots (e.g., 32)
specialist_byte_map: [Option<usize>; 256],  // maps byte → slot index (None = use global)
```

Memory with K=32 specialists × 256 classes × 18,496 bits × 2 bytes = ~290 MB. Still large.

**Best approach**: Reduce specialist feature width. Each specialist operates on a **small feature window** — just the position-one-hot of the last 4 bytes (1,024 bits) instead of the full 18,496 bits:

```rust
specialist_feature_bits: usize,  // reduced feature width for specialists (e.g., 1024)
```

Memory: 256 specialists × 256 classes × 1,024 bits × 2 bytes = 128 MB for weights + 128 MB for cached = 256 MB total.

With K=64 specialists: 64 × 256 × 1,024 × (2+8) bytes = 160 MB.

This task implements the practical tradeoff: `--ngram-specialists K` where K is the number of specialist slots (mapped to top-K frequent bytes), and specialists use reduced feature width.

**Implementation details in code:**

1. In `train()`, during the initial bigram counting pass, compute byte frequencies
2. Sort bytes by frequency, map top-K to specialist slots
3. Specialists extract only the first `specialist_feature_bits` from the feature vector (the position one-hot block)
4. This naturally gives position-dependent per-byte models

**Step 1**: Implement byte frequency counting and mapping
**Step 2**: Implement reduced-width specialist scoring (just position features)
**Step 3**: Build, test, verify memory is manageable
**Step 4**: Commit

```bash
git add src/binary_ngram_perceptron.rs src/main.rs
git commit -m "feat(ngram-pcp): memory-efficient specialists with reduced feature width"
```

---

## Phase D: Combined Evaluation and Tuning

### Task 9: Run combined experiments

Run the best configuration from each phase together:

```bash
# All three: specialists + conjunctions + gates
./target/release/rust_bitai --lm --lm-arch ngram-pcp \
    --ngram-positions 16 --ngram-trigram-bits 8192 \
    --ngram-specialists 64 --ngram-conjunctions 4096 --ngram-gates 6 \
    --seeds 3 --epochs 15 -v --generate 300
```

Compare against:
1. Baseline (plain ngram-pcp): ~54.5%
2. Specialists only
3. Conjunctions only
4. Gates only
5. All three combined

### Task 10: Generation quality evaluation

With the best model, generate longer text samples with different seeds and temperatures:

```bash
./target/release/rust_bitai --lm --lm-arch ngram-pcp \
    --ngram-positions 16 --ngram-trigram-bits 8192 \
    --ngram-specialists 64 --ngram-conjunctions 4096 --ngram-gates 6 \
    --seeds 1 --epochs 15 --generate 500 --sample-k 3 \
    --generate-seed "Once upon a time" -v
```

Try different seeds: "The president", "In the beginning", "Dear Sir,"

---

## Expected Results

| Configuration | Top-1 | Top-5 | Memory |
|---|---|---|---|
| Baseline (ngram-pcp, 18.5K bits) | 54.5% | 83.4% | 90 MB |
| + Specialists (K=64) | 60-65% | 86-90% | +160 MB |
| + Conjunctions (4096 bits) | 58-62% | 85-88% | +10 MB |
| + Gated (6 bits = 64 tables) | 58-63% | 85-89% | +600 MB |
| All combined | 65-75% | 88-94% | ~900 MB |

Memory is significant but manageable for a research workstation. The key insight is that we're trading memory for nonlinear capacity — each specialist/gate table is a separate linear classifier, and their combination is deeply nonlinear.

## Risk Assessment

| Change | Risk | Mitigation |
|--------|------|------------|
| Specialists (Phase A) | **Medium** — memory could be excessive | Start with K=32, reduce feature width if needed |
| Conjunctions (Phase B) | **Low** — purely additive features | Easy to disable, zero impact on existing features |
| Gated weights (Phase C) | **Medium** — 64 tables may undertrain | Each table sees 1/64 of data; may need more epochs |
| Combined | **Low** — each component independent | A/B test each independently first |

## Critical Files

| File | Role |
|------|------|
| `src/binary_ngram_perceptron.rs` | ALL changes go here (struct, constructor, features, scoring, training) |
| `src/main.rs` | CLI flags only (3 new flags: --ngram-specialists, --ngram-conjunctions, --ngram-gates) |
