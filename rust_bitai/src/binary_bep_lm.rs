/// Phase 13b: Binary Error Propagation (BEP) Multi-Layer Language Model
///
/// BinaryBepLm: Two-layer BEP model with learned embeddings.
///
/// Architecture:
///   128 context bytes
///     → Learned byte embeddings (position-embedded, context_len × embed_words u64)
///     → BepLayer 1: input_words → hidden1 neurons (trainable via BEP)
///     → Pack h1 to binary: hidden1 bits → hidden1/64 u64 words
///     → BepLayer 2: hidden1/64 input_words → hidden2 neurons (trainable via BEP)
///     → Output perceptron: hidden2 → 256 classes (averaged, i16 weights)
///
/// Key innovation: Multi-layer binary training using ONLY XNOR, POPCOUNT,
/// and integer counters. No floating point at any stage — not even for gradients.
///
/// BEP backward formula:
///   error_in[bit_i] = sign(Σ_j error_out[j] × (2×weight[j][i] - 1))
///
/// All integer: for each input u64 word, iterate neurons, accumulate ±1 per bit
/// based on error_out[j] sign and weight[j] bit value, then pack signs.

use crate::rng::Rng;
use crate::simd;
use crate::stats;

// ═══════════════════════════════════════════════════════════════════
// Utility functions
// ═══════════════════════════════════════════════════════════════════

fn argmax(scores: &[i32]) -> usize {
    let mut best_idx = 0;
    let mut best_val = scores[0];
    for (i, &v) in scores.iter().enumerate().skip(1) {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

fn in_top_k(scores: &[i32], target: usize, k: usize) -> bool {
    let target_score = scores[target];
    let mut count_above = 0usize;
    for &s in scores {
        if s > target_score {
            count_above += 1;
            if count_above >= k {
                return false;
            }
        }
    }
    true
}

// ═══════════════════════════════════════════════════════════════════
// BepLayer: A single trainable binary layer with BEP learning
// ═══════════════════════════════════════════════════════════════════

struct BepLayer {
    input_words: usize,         // number of u64 words per input vector
    output_dim: usize,          // number of binary neurons

    weights: Vec<u64>,          // [output_dim × input_words] packed binary weights
    thresholds: Vec<i32>,       // [output_dim] per-neuron thresholds

    counters: Vec<i8>,          // [output_dim × input_words × 64] automaton states
    counter_clip: i8,           // clip range for counters (default: 31)

    // Stochastic update rate: number of AND masks to apply (more = lower rate)
    // 2 masks → ~25%, 3 masks → ~12.5%
    update_masks: usize,

    // Re-threshold interval (in update calls)
    rethreshold_interval: usize,
    update_count: usize,
}

impl BepLayer {
    fn new(
        input_words: usize,
        output_dim: usize,
        counter_clip: i8,
        update_masks: usize,
        rethreshold_interval: usize,
        rng: &mut Rng,
    ) -> Self {
        // Random binary weights
        let weights: Vec<u64> = (0..output_dim * input_words)
            .map(|_| rng.next_u64())
            .collect();

        // Random thresholds centered near 0
        let input_bits = input_words * 64;
        let thresh_range = (input_bits / 8) as i32;
        let thresholds: Vec<i32> = (0..output_dim)
            .map(|_| rng.next_i32_range(-thresh_range, thresh_range))
            .collect();

        // Initialize counters from random weights
        let n_counter_bits = output_dim * input_words * 64;
        let mut counters = vec![0i8; n_counter_bits];
        let init_val = (counter_clip / 2).max(1);
        for j in 0..output_dim {
            for w in 0..input_words {
                let word = weights[j * input_words + w];
                for bit in 0..64 {
                    let idx = j * input_words * 64 + w * 64 + bit;
                    counters[idx] = if (word >> bit) & 1 == 1 { init_val } else { -init_val };
                }
            }
        }

        BepLayer {
            input_words,
            output_dim,
            weights,
            thresholds,
            counters,
            counter_clip,
            update_masks,
            rethreshold_interval,
            update_count: 0,
        }
    }

    /// Forward pass: XNOR+POPCOUNT → threshold → {-1, +1} activations.
    /// Writes into pre-allocated output buffer (avoids allocation per call).
    fn forward_into(&self, input: &[u64], output: &mut [i8]) {
        debug_assert!(input.len() >= self.input_words);
        debug_assert!(output.len() >= self.output_dim);
        let iw = self.input_words;
        let ib = (iw * 64) as u32;
        for j in 0..self.output_dim {
            let w_base = j * iw;
            let popcount = simd::xnor_popcount_wide(
                &input[..iw],
                &self.weights[w_base..w_base + iw],
            );
            let dot = 2 * popcount as i32 - ib as i32;
            output[j] = if dot >= self.thresholds[j] { 1 } else { -1 };
        }
    }

    /// Word-level backward pass: fast approximate binary error propagation.
    ///
    /// Instead of per-bit error signals (O(neurons × words × 64) = 33.6M ops for L1),
    /// computes per-word error using POPCOUNT (O(neurons × words) = 524K ops for L1).
    /// All 64 bits in a word get the same error direction — coarser but 64× faster.
    ///
    /// For each input word w:
    ///   word_accum[w] = Σ_j error_out[j] × (2 × popcount(weight[j][w]) - 64)
    /// error_packed[w] = if word_accum[w] >= 0 { ALL_ONES } else { 0 }
    fn backward(&self, error_out: &[i8]) -> Vec<u64> {
        debug_assert_eq!(error_out.len(), self.output_dim);
        let iw = self.input_words;

        let mut word_accum = vec![0i32; iw];

        for j in 0..self.output_dim {
            let e = error_out[j] as i32;
            if e == 0 { continue; }

            let w_base = j * iw;
            for w in 0..iw {
                let ones = self.weights[w_base + w].count_ones() as i32;
                // Net contribution: e × (2×ones - 64)
                word_accum[w] += e * (2 * ones - 64);
            }
        }

        // Pack: positive → all-ones, negative → all-zeros
        let mut error_packed = vec![0u64; iw];
        for w in 0..iw {
            error_packed[w] = if word_accum[w] >= 0 { u64::MAX } else { 0 };
        }

        error_packed
    }

    /// Update weights using BEP rule: where error contradicts output,
    /// nudge weight counters toward/away from input with stochastic masking.
    fn update(
        &mut self,
        input: &[u64],
        activations: &[i8],
        error_out: &[i8],
        rng_block: &[u64],
        rng_idx: &mut usize,
    ) {
        let iw = self.input_words;
        let clip = self.counter_clip;
        let block_mask = rng_block.len() - 1;

        for j in 0..self.output_dim {
            let e = error_out[j] as i32;
            let a = activations[j] as i32;

            // Only update when error signal disagrees with activation
            // (neuron was wrong in the direction indicated by error)
            if e == 0 || e * a > 0 { continue; }

            // Determine update direction: if error says +1 but neuron output -1,
            // we want to make the neuron fire → move weights toward input.
            // If error says -1 but neuron output +1, move away from input.
            let toward_input = e > 0; // true: make weights agree with input

            for w_idx in 0..iw {
                let input_word = input[w_idx];
                let weight_word = self.weights[j * iw + w_idx];
                let counter_base = j * iw * 64 + w_idx * 64;

                // Stochastic mask
                let mut stoch = rng_block[*rng_idx & block_mask]; *rng_idx += 1;
                for _ in 1..self.update_masks {
                    stoch &= rng_block[*rng_idx & block_mask]; *rng_idx += 1;
                }

                if toward_input {
                    // Move weights toward input: where input and weight disagree, flip
                    let disagreements = input_word ^ weight_word;
                    let to_flip = disagreements & stoch;

                    // For bits where input=1 and weight=0: increment counter (toward 1)
                    let inc_bits = to_flip & input_word;
                    if inc_bits != 0 {
                        simd::apply_counter_updates_i8(
                            &mut self.counters[counter_base..counter_base + 64],
                            inc_bits, 1, clip,
                        );
                    }
                    // For bits where input=0 and weight=1: decrement counter (toward 0)
                    let dec_bits = to_flip & !input_word;
                    if dec_bits != 0 {
                        simd::apply_counter_updates_i8(
                            &mut self.counters[counter_base..counter_base + 64],
                            dec_bits, -1, clip,
                        );
                    }
                } else {
                    // Move weights away from input: where they agree, push apart
                    let agreements = !(input_word ^ weight_word);
                    let to_flip = agreements & stoch;

                    // For bits where input=1 and weight=1: decrement (make weight 0)
                    let dec_bits = to_flip & input_word;
                    if dec_bits != 0 {
                        simd::apply_counter_updates_i8(
                            &mut self.counters[counter_base..counter_base + 64],
                            dec_bits, -1, clip,
                        );
                    }
                    // For bits where input=0 and weight=0: increment (make weight 1)
                    let inc_bits = to_flip & !input_word;
                    if inc_bits != 0 {
                        simd::apply_counter_updates_i8(
                            &mut self.counters[counter_base..counter_base + 64],
                            inc_bits, 1, clip,
                        );
                    }
                }
            }
        }

        self.update_count += 1;
        if self.update_count >= self.rethreshold_interval {
            self.rethreshold();
            self.update_count = 0;
        }
    }

    /// Re-threshold counters to binary weights.
    fn rethreshold(&mut self) {
        let iw = self.input_words;
        for j in 0..self.output_dim {
            for w in 0..iw {
                let counter_base = j * iw * 64 + w * 64;
                self.weights[j * iw + w] = simd::threshold_i8_to_u64(
                    &self.counters[counter_base..counter_base + 64],
                );
            }
        }
    }

    /// Memory footprint in bytes.
    fn memory_bytes(&self) -> usize {
        let weights = self.output_dim * self.input_words * 8;    // u64
        let thresholds = self.output_dim * 4;                     // i32
        let counters = self.output_dim * self.input_words * 64;   // i8
        weights + thresholds + counters
    }

    /// Parameter count (binary weight bits + thresholds).
    fn param_count(&self) -> usize {
        self.output_dim * self.input_words * 64 + self.output_dim
    }
}

// ═══════════════════════════════════════════════════════════════════
// OutputHead: An auxiliary prediction head for multibyte prediction
// ═══════════════════════════════════════════════════════════════════

/// An auxiliary output head that predicts a byte at a specific offset
/// beyond the primary prediction (+1). Used for multibyte prediction
/// where heads predict bytes at offsets +2, +4, +8.
struct OutputHead {
    /// Offset into train_targets array relative to current sample index.
    /// For predicting byte at offset +2: target_offset = 1
    /// For +4: target_offset = 3, for +8: target_offset = 7
    target_offset: usize,

    hidden_dim: usize,
    vocab_size: usize,

    weights: Vec<i16>,      // [vocab_size × hidden_dim]
    sum_weights: Vec<i32>,  // [vocab_size × hidden_dim] for averaging
    avg_weights: Vec<i16>,  // [vocab_size × hidden_dim] averaged
    n_steps: i32,
    weight_clip: i16,
}

impl OutputHead {
    fn new(target_offset: usize, hidden_dim: usize, vocab_size: usize, weight_clip: i16) -> Self {
        let total = vocab_size * hidden_dim;
        OutputHead {
            target_offset,
            hidden_dim,
            vocab_size,
            weights: vec![0i16; total],
            sum_weights: vec![0i32; total],
            avg_weights: vec![0i16; total],
            n_steps: 0,
            weight_clip,
        }
    }

    fn score_current_into(&self, hidden: &[i8], scores: &mut [i32]) {
        for c in 0..self.vocab_size {
            let start = c * self.hidden_dim;
            scores[c] = simd::dot_i8_i16(hidden, &self.weights[start..start + self.hidden_dim]);
        }
    }

    fn recompute_avg_weights(&mut self) {
        if self.n_steps > 0 {
            let ns = self.n_steps as i32;
            for i in 0..self.avg_weights.len() {
                self.avg_weights[i] = (self.sum_weights[i] / ns) as i16;
            }
        }
    }

    fn accumulate(&mut self) {
        for c in 0..self.vocab_size {
            let start = c * self.hidden_dim;
            simd::accumulate_i16_to_i32(
                &self.weights[start..start + self.hidden_dim],
                &mut self.sum_weights[start..start + self.hidden_dim],
            );
        }
        self.n_steps += 1;
        self.recompute_avg_weights();
    }

    /// Compute error signal for this head. Returns per-hidden-neuron error
    /// signal as i8 {-1, 0, +1} based on target vs predicted class.
    #[allow(dead_code)]
    fn compute_error(&self, target: usize, pred: usize) -> Vec<i8> {
        let mut error = vec![0i8; self.hidden_dim];
        for j in 0..self.hidden_dim {
            let t_w = self.avg_weights[target * self.hidden_dim + j] as i32;
            let p_w = self.avg_weights[pred * self.hidden_dim + j] as i32;
            let diff = t_w - p_w;
            error[j] = if diff > 0 { 1 } else if diff < 0 { -1 } else { 0 };
        }
        error
    }

    fn memory_bytes(&self) -> usize {
        let weights = self.vocab_size * self.hidden_dim * 2;    // i16
        let sum = self.vocab_size * self.hidden_dim * 4;        // i32
        let avg = self.vocab_size * self.hidden_dim * 2;        // i16
        weights + sum + avg
    }
}

// ═══════════════════════════════════════════════════════════════════
// BinaryBepLm: Two-layer BEP language model
// ═══════════════════════════════════════════════════════════════════

pub struct BinaryBepLm {
    // Architecture
    context_len: usize,
    vocab_size: usize,          // 256
    embed_dim: usize,           // bits per byte embedding (256)
    embed_words: usize,         // embed_dim / 64

    // Learned byte embeddings
    byte_counters: Vec<i8>,     // [256 × embed_dim] automaton states
    byte_binary: Vec<u64>,      // [256 × embed_words] current binary
    pos_embed: Vec<u64>,        // [context_len × embed_words] frozen position embeddings

    // Feature layout: position embeddings only (simpler/faster than Phase 12)
    feature_words: usize,       // context_len × embed_words

    // Two BEP layers
    layer1: BepLayer,           // feature_words → hidden1
    hidden1_dim: usize,
    layer2: BepLayer,           // hidden1/64 → hidden2
    hidden2_dim: usize,

    // Trained output perceptron (averaged, like existing models)
    output_flat: Vec<i16>,      // [256 × hidden2_dim]
    output_sum_flat: Vec<i32>,  // [256 × hidden2_dim] for averaging
    avg_weights: Vec<i16>,      // [256 × hidden2_dim] averaged weights
    n_steps: i32,
    weight_clip: i16,

    // Embedding learning
    embed_counter_clip: i8,

    // Multibyte prediction: auxiliary heads for offsets +2, +4, +8
    aux_heads: Vec<OutputHead>,

    // Binary output weights for fast training scoring (XNOR+POPCOUNT instead of i16×i8)
    // Refreshed periodically (every BINARY_REFRESH_INTERVAL samples)
    output_binary: Vec<u64>,       // [256 × hidden2_words] sign bits of output_flat

    // BEP backward subsampling: only run expensive backward+update every Nth error
    // Output perceptron still updates on EVERY error (it's cheap)
    bep_update_every: usize,

    // Quantized inference weights (populated by quantize())
    weight_bits: usize,                // 16 (default), 8, 4, or 1
    avg_weights_i4: Vec<u8>,           // [256 × hidden2_dim/2] packed int4
    avg_weights_binary: Vec<u64>,      // [256 × (hidden2_dim/64)] packed binary

    // N-gram interpolation for generation
    bigram_counts: Vec<u32>,
    interpolate_lambda: i32,
}

impl BinaryBepLm {
    pub fn new(
        context_len: usize,
        embed_dim: usize,
        hidden1_dim: usize,
        hidden2_dim: usize,
        weight_clip: i16,
        counter_clip: i8,
        rethreshold_interval: usize,
        interpolate_lambda: i32,
        n_heads: usize,
        bep_update_every: usize,
        rng: &mut Rng,
    ) -> Self {
        let vocab_size = 256;
        let embed_words = embed_dim / 64;
        assert!(embed_dim % 64 == 0, "embed_dim must be multiple of 64");
        assert!(hidden1_dim % 64 == 0, "hidden1_dim must be multiple of 64");

        // Initialize byte embeddings
        let embed_counter_clip: i8 = 16;
        let mut byte_counters = vec![0i8; vocab_size * embed_dim];
        for c in byte_counters.iter_mut() {
            *c = (rng.next_u64() % 33) as i8 - 16;
        }

        let mut byte_binary = vec![0u64; vocab_size * embed_words];
        for b in 0..vocab_size {
            for w in 0..embed_words {
                byte_binary[b * embed_words + w] = simd::threshold_i8_to_u64(
                    &byte_counters[b * embed_dim + w * 64..b * embed_dim + (w + 1) * 64],
                );
            }
        }

        // Frozen position embeddings
        let pos_embed: Vec<u64> = (0..context_len * embed_words)
            .map(|_| rng.next_u64())
            .collect();

        // Feature layout: position embeddings only (simpler than Phase 12 multi-channel)
        let feature_words = context_len * embed_words;

        // Layer 1: features → hidden1 (slow adaptation: 3 masks = ~12.5%)
        let layer1 = BepLayer::new(
            feature_words, hidden1_dim, counter_clip,
            3, // update_masks: ~12.5% update rate
            rethreshold_interval, rng,
        );

        // Layer 2: packed hidden1 → hidden2 (moderate adaptation: 3 masks = ~12.5%)
        // Use a large rethreshold interval (1M) to disable within-epoch rethresholds.
        // L2 is rethresholded once per epoch at the epoch boundary instead, so the
        // output perceptron trains against completely stable L2 features within each epoch.
        let l2_input_words = hidden1_dim / 64;
        let layer2 = BepLayer::new(
            l2_input_words, hidden2_dim, counter_clip,
            3, // update_masks: ~12.5% update rate
            1_000_000, // rethreshold only at epoch boundary, never within-epoch
            rng,
        );

        // Output perceptron (primary head: predicts byte at offset +1)
        let total_out = vocab_size * hidden2_dim;
        let output_flat = vec![0i16; total_out];
        let output_sum_flat = vec![0i32; total_out];
        let avg_weights = vec![0i16; total_out];

        // Auxiliary heads for multibyte prediction
        // n_heads=1: only primary head (offset +1)
        // n_heads=2: +1, +2  (target_offsets: [1])
        // n_heads=3: +1, +2, +4  (target_offsets: [1, 3])
        // n_heads=4: +1, +2, +4, +8  (target_offsets: [1, 3, 7])
        let head_offsets = [1usize, 3, 7]; // offsets for heads 2,3,4
        let n_aux = if n_heads > 1 { (n_heads - 1).min(3) } else { 0 };
        let aux_heads: Vec<OutputHead> = (0..n_aux)
            .map(|i| OutputHead::new(head_offsets[i], hidden2_dim, vocab_size, weight_clip))
            .collect();

        BinaryBepLm {
            context_len,
            vocab_size,
            embed_dim,
            embed_words,
            byte_counters,
            byte_binary,
            pos_embed,
            feature_words,
            layer1,
            hidden1_dim,
            layer2,
            hidden2_dim,
            output_flat,
            output_sum_flat,
            avg_weights,
            n_steps: 0,
            weight_clip,
            embed_counter_clip,
            output_binary: vec![0u64; vocab_size * (hidden2_dim / 64)],
            aux_heads,
            bep_update_every: bep_update_every.max(1),
            weight_bits: 16,
            avg_weights_i4: Vec::new(),
            avg_weights_binary: Vec::new(),
            bigram_counts: vec![0u32; 256 * 256],
            interpolate_lambda,
        }
    }

    // ─── Feature construction ────────────────────────────────────

    /// Construct position-embedded features from context bytes.
    /// Simpler than Phase 12: only position channel (byte_embed XOR pos_embed).
    fn construct_features(&self, context: &[u8], features: &mut [u64]) {
        let d = self.embed_words;
        for pos in 0..self.context_len {
            let byte_val = context[pos] as usize;
            let be_base = byte_val * d;
            let pe_base = pos * d;
            let out_base = pos * d;
            for w in 0..d {
                features[out_base + w] = self.byte_binary[be_base + w] ^ self.pos_embed[pe_base + w];
            }
        }
    }

    // ─── Embedding learning ──────────────────────────────────────

    /// Re-threshold byte embedding counters to binary.
    fn threshold_embeddings(&mut self) {
        for b in 0..self.vocab_size {
            for w in 0..self.embed_words {
                self.byte_binary[b * self.embed_words + w] = simd::threshold_i8_to_u64(
                    &self.byte_counters[b * self.embed_dim + w * 64..b * self.embed_dim + (w + 1) * 64],
                );
            }
        }
    }

    /// Update byte embeddings using error signal from layer 1 backward pass.
    /// The error_packed contains the binary error signal for each input position.
    fn update_embeddings(
        &mut self,
        context: &[u8],
        error_packed: &[u64],
        rng_block: &[u64],
        rng_idx: &mut usize,
    ) {
        let d = self.embed_words;
        let clip = self.embed_counter_clip;
        let block_mask = rng_block.len() - 1;

        // Update embeddings for last 16 positions (most informative)
        let update_start = if self.context_len > 16 { self.context_len - 16 } else { 0 };

        for pos in update_start..self.context_len {
            let byte_val = context[pos] as usize;
            let counter_base = byte_val * self.embed_dim;
            let err_base = pos * d;

            for w in 0..d {
                let err_word = error_packed[err_base + w];
                let be_word = self.byte_binary[byte_val * d + w];

                // Where error and current embedding disagree, nudge counters
                let disagreements = err_word ^ be_word;

                // Stochastic mask: ~12.5%
                let r0 = rng_block[*rng_idx & block_mask]; *rng_idx += 1;
                let r1 = rng_block[*rng_idx & block_mask]; *rng_idx += 1;
                let r2 = rng_block[*rng_idx & block_mask]; *rng_idx += 1;
                let stoch = r0 & r1 & r2;
                let update_bits = disagreements & stoch;

                if update_bits == 0 { continue; }

                // Bits where error=1: increment toward 1
                let inc = update_bits & err_word;
                if inc != 0 {
                    simd::apply_counter_updates_i8(
                        &mut self.byte_counters[counter_base + w * 64..counter_base + (w + 1) * 64],
                        inc, 1, clip,
                    );
                }
                // Bits where error=0: decrement toward 0
                let dec = update_bits & !err_word;
                if dec != 0 {
                    simd::apply_counter_updates_i8(
                        &mut self.byte_counters[counter_base + w * 64..counter_base + (w + 1) * 64],
                        dec, -1, clip,
                    );
                }
            }
        }
    }

    // ─── Scoring ─────────────────────────────────────────────────

    fn score_current_into(&self, hidden2: &[i8], scores: &mut [i32]) {
        for c in 0..self.vocab_size {
            let start = c * self.hidden2_dim;
            scores[c] = simd::dot_i8_i16(hidden2, &self.output_flat[start..start + self.hidden2_dim]);
        }
    }

    fn score_averaged_into(&self, hidden2: &[i8], scores: &mut [i32]) {
        match self.weight_bits {
            4 => self.score_averaged_i4_into(hidden2, scores),
            1 => self.score_averaged_binary_into(hidden2, scores),
            _ => {
                // Default i16 path (weight_bits 8 or 16)
                if self.n_steps > 0 {
                    for c in 0..self.vocab_size {
                        let start = c * self.hidden2_dim;
                        scores[c] = simd::dot_i8_i16(hidden2, &self.avg_weights[start..start + self.hidden2_dim]);
                    }
                } else {
                    for s in scores.iter_mut() { *s = 0; }
                }
            }
        }
    }

    fn score_averaged_i4_into(&self, hidden2: &[i8], scores: &mut [i32]) {
        let packed_dim = self.hidden2_dim / 2;
        for c in 0..self.vocab_size {
            let start = c * packed_dim;
            scores[c] = simd::dot_i8_i4(hidden2, &self.avg_weights_i4[start..start + packed_dim]);
        }
    }

    fn score_averaged_binary_into(&self, hidden2: &[i8], scores: &mut [i32]) {
        // For binary inference: pack hidden2 to u64, XNOR+POPCOUNT against binary weights
        let words = self.hidden2_dim / 64;
        let mut h2_packed = vec![0u64; words];
        simd::pack_i8_sign_bits(hidden2, &mut h2_packed);

        let ib = self.hidden2_dim as u32;
        for c in 0..self.vocab_size {
            let w_base = c * words;
            let popcount = simd::xnor_popcount_wide(
                &h2_packed,
                &self.avg_weights_binary[w_base..w_base + words],
            );
            // Convert XNOR+POPCOUNT to approximate dot product:
            // dot ≈ 2 * popcount - total_bits
            scores[c] = 2 * popcount as i32 - ib as i32;
        }
    }

    // ─── Quantization ─────────────────────────────────────────────

    /// Quantize averaged output weights to the specified precision.
    /// Call after training, before evaluation/generation.
    /// - bits=4: Pack i16 avg_weights into int4 [-7,7] (2 weights per byte)
    /// - bits=1: Threshold i16 avg_weights to binary (pure XNOR+POPCOUNT inference)
    /// Refresh binary output weights from current i16 output_flat.
    /// Called periodically during training for fast binary scoring.
    fn refresh_output_binary(&mut self) {
        let h2w = self.hidden2_dim / 64;
        for c in 0..self.vocab_size {
            for w in 0..h2w {
                let mut word = 0u64;
                let base = c * self.hidden2_dim + w * 64;
                for bit in 0..64 {
                    if self.output_flat[base + bit] >= 0 {
                        word |= 1u64 << bit;
                    }
                }
                self.output_binary[c * h2w + w] = word;
            }
        }
    }

    /// Fast binary scoring: pack h2 signs → XNOR+POPCOUNT against binary output weights.
    /// ~100× faster than i16×i8 dot product scoring.
    fn score_binary_into(&self, h2: &[i8], scores: &mut [i32]) {
        let h2w = self.hidden2_dim / 64;
        let h2_bits = self.hidden2_dim as u32;
        let mut h2_packed = vec![0u64; h2w];
        simd::pack_i8_sign_bits(h2, &mut h2_packed);
        for c in 0..self.vocab_size {
            let w_base = c * h2w;
            let pop = simd::xnor_popcount_wide(&h2_packed, &self.output_binary[w_base..w_base + h2w]);
            scores[c] = 2 * pop as i32 - h2_bits as i32;
        }
    }

    pub fn quantize(&mut self, bits: usize) {
        self.weight_bits = bits;
        match bits {
            4 => self.quantize_i4(),
            1 => self.quantize_binary(),
            _ => {} // 8 or 16: no quantization needed, use avg_weights directly
        }
    }

    fn quantize_i4(&mut self) {
        // Find max absolute value for scaling
        let max_abs = self.avg_weights.iter()
            .map(|&w| (w as i32).unsigned_abs())
            .max()
            .unwrap_or(1) as f64;

        // Scale factor: map max_abs → 7
        let scale = if max_abs > 0.0 { 7.0 / max_abs } else { 1.0 };

        // Pack two int4 values per byte: low nibble + high nibble
        // int4 stored as biased: value + 7, so [-7,7] → [0,14]
        let packed_dim = self.hidden2_dim / 2;
        self.avg_weights_i4 = vec![0u8; self.vocab_size * packed_dim];

        for c in 0..self.vocab_size {
            for j in 0..packed_dim {
                let w_lo = self.avg_weights[c * self.hidden2_dim + j * 2] as f64;
                let w_hi = self.avg_weights[c * self.hidden2_dim + j * 2 + 1] as f64;

                // Quantize to [-7, 7]
                let q_lo = (w_lo * scale).round().clamp(-7.0, 7.0) as i8;
                let q_hi = (w_hi * scale).round().clamp(-7.0, 7.0) as i8;

                // Pack: low nibble = q_lo + 7, high nibble = q_hi + 7
                self.avg_weights_i4[c * packed_dim + j] =
                    ((q_lo + 7) as u8) | (((q_hi + 7) as u8) << 4);
            }
        }
    }

    fn quantize_binary(&mut self) {
        // Threshold: positive → 1, non-positive → 0
        let words = self.hidden2_dim / 64;
        self.avg_weights_binary = vec![0u64; self.vocab_size * words];

        for c in 0..self.vocab_size {
            for w in 0..words {
                let mut word = 0u64;
                for bit in 0..64 {
                    let idx = c * self.hidden2_dim + w * 64 + bit;
                    if self.avg_weights[idx] > 0 {
                        word |= 1u64 << bit;
                    }
                }
                self.avg_weights_binary[c * words + w] = word;
            }
        }
    }

    fn recompute_avg_weights(&mut self) {
        if self.n_steps > 0 {
            let ns = self.n_steps as i32;
            for i in 0..self.avg_weights.len() {
                self.avg_weights[i] = (self.output_sum_flat[i] / ns) as i16;
            }
        }
    }

    // ─── Full forward pass ───────────────────────────────────────

    /// Full forward pass: features → layer1 → pack → layer2 → hidden2
    /// Forward pass (allocating version, for evaluation/generation paths).
    fn forward_full(&self, features: &[u64]) -> (Vec<i8>, Vec<u64>, Vec<i8>) {
        let mut h1 = vec![0i8; self.hidden1_dim];
        let l2_input_words = self.hidden1_dim / 64;
        let mut h1_packed = vec![0u64; l2_input_words];
        let mut h2 = vec![0i8; self.hidden2_dim];
        self.forward_full_into(features, &mut h1, &mut h1_packed, &mut h2);
        (h1, h1_packed, h2)
    }

    /// Forward pass through both layers, writing into pre-allocated buffers.
    /// Avoids 3 heap allocations per sample (critical for 1.1M samples/epoch).
    fn forward_full_into(
        &self, features: &[u64],
        h1: &mut [i8], h1_packed: &mut [u64], h2: &mut [i8],
    ) {
        // Layer 1: features → h1 activations
        self.layer1.forward_into(features, h1);

        // Pack h1 to binary: i8 {-1,+1} → u64 sign bits
        simd::pack_i8_sign_bits(h1, h1_packed);

        // Layer 2: packed h1 → h2 activations
        self.layer2.forward_into(h1_packed, h2);
    }

    // ─── Training ────────────────────────────────────────────────

    pub fn train(
        &mut self,
        train_contexts: &[Vec<u8>],
        train_targets: &[u8],
        val_contexts: Option<&[Vec<u8>]>,
        val_targets: Option<&[u8]>,
        epochs: usize,
        rng: &mut Rng,
        verbose: bool,
    ) {
        let n = train_contexts.len();
        let has_val = val_contexts.is_some() && val_targets.is_some();

        let n_aux = self.aux_heads.len();

        if verbose {
            println!("    BEP Architecture:");
            println!("      Embed: {} bits ({} words)", self.embed_dim, self.embed_words);
            println!("      Features: {} words (position embeddings)", self.feature_words);
            let l1_rate = 100.0f64 / (1u64 << self.layer1.update_masks) as f64;
            let l2_rate = 100.0f64 / (1u64 << self.layer2.update_masks) as f64;
            println!("      Layer 1: {} → {} neurons (frozen ELM, ~{:.1}% rate unused)",
                     self.feature_words, self.hidden1_dim, l1_rate);
            println!("      Layer 2: {} → {} neurons (BEP trainable, ~{:.1}% update rate)",
                     self.hidden1_dim / 64, self.hidden2_dim, l2_rate);
            println!("      Output: {} → 256 classes (averaged perceptron)", self.hidden2_dim);
            if n_aux > 0 {
                let offsets: Vec<usize> = self.aux_heads.iter().map(|h| h.target_offset + 1).collect();
                println!("      Multi-head: {} heads (primary +1, aux {:?})", n_aux + 1, offsets);
            }
            println!("      Counter clip: {}, rethreshold interval: {}",
                     self.layer1.counter_clip, self.layer1.rethreshold_interval);
            if self.bep_update_every > 1 {
                println!("      BEP backward subsampling: 1/{} errors (~{:.1}% of misclassified samples)",
                         self.bep_update_every, 100.0 / self.bep_update_every as f64);
            }
        }

        // Collect bigram counts for interpolation
        if self.interpolate_lambda > 0 {
            for (ctx, &target) in train_contexts.iter().zip(train_targets.iter()) {
                let prev = *ctx.last().unwrap() as usize;
                self.bigram_counts[prev * 256 + target as usize] += 1;
            }
        }

        // Best-snapshot tracking
        let mut best_avg_weights: Vec<i16> = vec![0i16; self.vocab_size * self.hidden2_dim];
        let mut best_byte_binary: Vec<u64> = self.byte_binary.clone();
        let mut best_byte_counters: Vec<i8> = self.byte_counters.clone();
        let mut best_l1_weights: Vec<u64> = self.layer1.weights.clone();
        let mut best_l2_weights: Vec<u64> = self.layer2.weights.clone();
        let mut best_val_acc = 0.0f64;
        let mut best_epoch = 0usize;

        let mut indices: Vec<usize> = (0..n).collect();
        let mut scores = vec![0i32; self.vocab_size];
        let mut features = vec![0u64; self.feature_words];

        // Margin-based skip: after epoch 1, skip samples correctly classified with high margin
        const MARGIN_THRESHOLD: i32 = 5; // lower threshold for binary scoring (range is smaller)
        let mut skip_flags = vec![false; n];

        // Fast RNG block
        const RNG_BLOCK_SIZE: usize = 65536;
        let mut rng_block = vec![0u64; RNG_BLOCK_SIZE];
        let mut rng_idx: usize;

        // Pre-allocated forward pass buffers (avoid 3.3M allocations/epoch)
        let l2_input_words = self.hidden1_dim / 64;
        let mut h1_buf = vec![0i8; self.hidden1_dim];
        let mut h1_packed_buf = vec![0u64; l2_input_words];
        let mut h2_buf = vec![0i8; self.hidden2_dim];
        let mut combined_error_accum = vec![0i32; self.hidden2_dim];
        let mut aux_scores = vec![0i32; self.vocab_size];
        let mut output_error = vec![0i8; self.hidden2_dim];

        // Pre-allocate h2_packed for binary scoring
        let h2w = self.hidden2_dim / 64;
        let mut h2_packed = vec![0u64; h2w];

        for epoch in 0..epochs {
            rng.shuffle(&mut indices);
            let mut n_errors = 0usize;
            let mut n_skipped = 0usize;
            let enable_embed_learning = epoch >= 1;
            let enable_bep_learning = epoch >= 1; // BEP learns from epoch 1
            let mut bep_counter = 0usize; // subsampling counter for BEP backward

            // When L2 is learning, reset output accumulator each epoch.
            // Averaging across epochs with different L2 features produces biased weights.
            if enable_bep_learning {
                for v in self.output_sum_flat.iter_mut() { *v = 0; }
                self.n_steps = 0;
            }

            // Refill RNG block
            for v in rng_block.iter_mut() { *v = rng.next_u64(); }
            rng_idx = 0;

            for &idx in &indices {
                // Margin-based skip: skip samples that were correct with high confidence
                if skip_flags[idx] {
                    n_skipped += 1;
                    continue;
                }

                self.construct_features(&train_contexts[idx], &mut features);

                // Full forward: features → h1 → pack → h2
                self.forward_full_into(&features, &mut h1_buf, &mut h1_packed_buf, &mut h2_buf);

                // Score with SIMD-accelerated i8×i16 dot product (NEON 32-way unrolled)
                for c in 0..self.vocab_size {
                    let start = c * self.hidden2_dim;
                    scores[c] = simd::dot_i8_i16(
                        &h2_buf[..self.hidden2_dim],
                        &self.output_flat[start..start + self.hidden2_dim],
                    );
                }
                let pred = argmax(&scores) as u8;
                let primary_wrong = pred != train_targets[idx];

                if primary_wrong { n_errors += 1; }

                // Determine if any head is wrong (for BEP backward)
                let mut any_head_wrong = primary_wrong;
                if n_aux > 0 && enable_bep_learning {
                    for head in &self.aux_heads {
                        let aux_target_idx = idx + head.target_offset;
                        if aux_target_idx >= n { continue; }
                        head.score_current_into(&h2_buf, &mut aux_scores);
                        let aux_pred = argmax(&aux_scores) as u8;
                        if aux_pred != train_targets[aux_target_idx] {
                            any_head_wrong = true;
                            break;
                        }
                    }
                }

                if any_head_wrong {
                    // Reset combined error accumulator
                    for v in combined_error_accum.iter_mut() { *v = 0; }
                    let mut n_contributing_heads = 0usize;

                    // 1. Primary head: update output perceptron if wrong
                    if primary_wrong {
                        let target = train_targets[idx] as usize;
                        let pred_c = pred as usize;

                        let t_start = target * self.hidden2_dim;
                        let p_start = pred_c * self.hidden2_dim;
                        simd::update_weights_add_clip(
                            &mut self.output_flat[t_start..t_start + self.hidden2_dim],
                            &h2_buf,
                            self.weight_clip,
                        );
                        simd::update_weights_sub_clip(
                            &mut self.output_flat[p_start..p_start + self.hidden2_dim],
                            &h2_buf,
                            self.weight_clip,
                        );

                        if enable_bep_learning {
                            // Add primary head error to combined error
                            for j in 0..self.hidden2_dim {
                                let t_w = self.avg_weights[target * self.hidden2_dim + j] as i32;
                                let p_w = self.avg_weights[pred_c * self.hidden2_dim + j] as i32;
                                combined_error_accum[j] += t_w - p_w;
                            }
                            n_contributing_heads += 1;
                        }
                    }

                    // 2. Auxiliary heads: update each head that is wrong
                    if n_aux > 0 && enable_bep_learning {
                        for head in &mut self.aux_heads {
                            let aux_target_idx = idx + head.target_offset;
                            if aux_target_idx >= n { continue; }

                            head.score_current_into(&h2_buf, &mut aux_scores);
                            let aux_pred = argmax(&aux_scores) as u8;
                            let aux_target = train_targets[aux_target_idx] as usize;

                            if aux_pred as usize != aux_target {
                                let aux_pred_c = aux_pred as usize;

                                // Update aux head's perceptron weights
                                let t_start = aux_target * head.hidden_dim;
                                let p_start = aux_pred_c * head.hidden_dim;
                                simd::update_weights_add_clip(
                                    &mut head.weights[t_start..t_start + head.hidden_dim],
                                    &h2_buf,
                                    head.weight_clip,
                                );
                                simd::update_weights_sub_clip(
                                    &mut head.weights[p_start..p_start + head.hidden_dim],
                                    &h2_buf,
                                    head.weight_clip,
                                );

                                // Add aux head error to combined error
                                for j in 0..self.hidden2_dim {
                                    let t_w = head.avg_weights[aux_target * head.hidden_dim + j] as i32;
                                    let p_w = head.avg_weights[aux_pred_c * head.hidden_dim + j] as i32;
                                    combined_error_accum[j] += t_w - p_w;
                                }
                                n_contributing_heads += 1;
                            }
                        }
                    }

                    // BEP backward: update Layer 2 with error signal from output perceptron.
                    // L1 stays frozen (ELM-style random projection) — L2 learns to refine features.
                    if enable_bep_learning && n_contributing_heads > 0 {
                        bep_counter += 1;
                        if bep_counter % self.bep_update_every == 0 {
                            // Convert combined error to i8 sign signal
                            for j in 0..self.hidden2_dim {
                                output_error[j] = if combined_error_accum[j] > 0 { 1 }
                                                  else if combined_error_accum[j] < 0 { -1 }
                                                  else { 0 };
                            }
                            // Update L2 weights using BEP rule
                            self.layer2.update(
                                &h1_packed_buf, &h2_buf, &output_error,
                                &rng_block, &mut rng_idx,
                            );
                        }
                    }
                }

                // Update skip flag for next epoch:
                // If primary prediction is correct with high margin, skip next time
                if !primary_wrong {
                    let target_score = scores[train_targets[idx] as usize];
                    // Find second-best score (runner-up)
                    let mut runner_up = i32::MIN;
                    for (c, &s) in scores.iter().enumerate() {
                        if c != train_targets[idx] as usize && s > runner_up {
                            runner_up = s;
                        }
                    }
                    skip_flags[idx] = (target_score - runner_up) > MARGIN_THRESHOLD;
                } else {
                    skip_flags[idx] = false;
                }
            }

            // End-of-epoch: accumulate for averaging (primary head)
            for c in 0..self.vocab_size {
                let start = c * self.hidden2_dim;
                simd::accumulate_i16_to_i32(
                    &self.output_flat[start..start + self.hidden2_dim],
                    &mut self.output_sum_flat[start..start + self.hidden2_dim],
                );
            }
            self.n_steps += 1;
            self.recompute_avg_weights();

            // Accumulate auxiliary heads
            for head in &mut self.aux_heads {
                head.accumulate();
            }

            // Re-threshold embeddings
            if enable_embed_learning {
                self.threshold_embeddings();
            }

            // L1 rethreshold (frozen, no-op but keeps counters aligned)
            self.layer1.rethreshold();
            self.layer1.update_count = 0;

            // Evaluate BEFORE rethresholding L2, so avg_weights and L2 features match.
            // The output perceptron was trained against current L2 features this epoch.

            // Early stopping
            if has_val {
                let val_ctx = val_contexts.unwrap();
                let val_t = val_targets.unwrap();
                let n_val_eval = val_ctx.len().min(5000);
                let mut val_correct = 0usize;
                for i in 0..n_val_eval {
                    self.construct_features(&val_ctx[i], &mut features);
                    let (_, _, h2) = self.forward_full(&features);
                    self.score_averaged_into(&h2, &mut scores);
                    if argmax(&scores) as u8 == val_t[i] {
                        val_correct += 1;
                    }
                }
                let val_acc = val_correct as f64 / n_val_eval as f64;
                if val_acc > best_val_acc {
                    best_val_acc = val_acc;
                    best_epoch = epoch + 1;
                    best_avg_weights.copy_from_slice(&self.avg_weights);
                    best_byte_binary.copy_from_slice(&self.byte_binary);
                    best_byte_counters.copy_from_slice(&self.byte_counters);
                    best_l1_weights.copy_from_slice(&self.layer1.weights);
                    best_l2_weights.copy_from_slice(&self.layer2.weights);
                }
            } else {
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                for i in 0..eval_n {
                    self.construct_features(&train_contexts[i], &mut features);
                    let (_, _, h2) = self.forward_full(&features);
                    self.score_averaged_into(&h2, &mut scores);
                    if argmax(&scores) as u8 == train_targets[i] {
                        correct += 1;
                    }
                }
                let train_acc = correct as f64 / eval_n as f64;
                if train_acc > best_val_acc {
                    best_val_acc = train_acc;
                    best_epoch = epoch + 1;
                    best_avg_weights.copy_from_slice(&self.avg_weights);
                    best_byte_binary.copy_from_slice(&self.byte_binary);
                    best_byte_counters.copy_from_slice(&self.byte_counters);
                    best_l1_weights.copy_from_slice(&self.layer1.weights);
                    best_l2_weights.copy_from_slice(&self.layer2.weights);
                }
            }

            // Verbose output
            let should_eval = verbose && (epoch == 0 || epoch == epochs - 1 || (epoch + 1) % 5 == 0);
            if should_eval {
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                let mut top5_cnt = 0usize;
                for i in 0..eval_n {
                    self.construct_features(&train_contexts[i], &mut features);
                    let (_, _, h2) = self.forward_full(&features);
                    self.score_averaged_into(&h2, &mut scores);
                    if argmax(&scores) as u8 == train_targets[i] {
                        correct += 1;
                    }
                    if in_top_k(&scores, train_targets[i] as usize, 5) {
                        top5_cnt += 1;
                    }
                }
                let acc = correct as f64 / eval_n as f64;
                let top5_acc = top5_cnt as f64 / eval_n as f64;
                let processed = n - n_skipped;
                let err = n_errors as f64 / processed.max(1) as f64;
                let skip_pct = n_skipped as f64 / n as f64 * 100.0;
                println!(
                    "  Epoch {}/{}: top1={:.2}% top5={:.2}% errors={:.1}% skip={:.0}% (best@{}={:.2}%)",
                    epoch + 1, epochs, acc * 100.0, top5_acc * 100.0, err * 100.0,
                    skip_pct, best_epoch, best_val_acc * 100.0,
                );
            }

            // NOW rethreshold L2 for the next epoch (after eval used current features)
            self.layer2.rethreshold();
            self.layer2.update_count = 0;
        }

        // Restore best snapshot
        self.avg_weights.copy_from_slice(&best_avg_weights);
        self.byte_binary.copy_from_slice(&best_byte_binary);
        self.byte_counters.copy_from_slice(&best_byte_counters);
        self.layer1.weights.copy_from_slice(&best_l1_weights);
        self.layer2.weights.copy_from_slice(&best_l2_weights);

        if verbose {
            println!("    Restored best weights from epoch {} (acc={:.2}%)",
                     best_epoch, best_val_acc * 100.0);
        }
    }

    // ─── Inference ───────────────────────────────────────────────

    pub fn predict(&self, context: &[u8]) -> u8 {
        let mut features = vec![0u64; self.feature_words];
        self.construct_features(context, &mut features);
        let (_, _, h2) = self.forward_full(&features);
        let mut scores = vec![0i32; self.vocab_size];
        self.score_averaged_into(&h2, &mut scores);
        argmax(&scores) as u8
    }

    pub fn evaluate(&self, contexts: &[Vec<u8>], targets: &[u8]) -> (f64, f64) {
        let mut correct = 0usize;
        let mut top5 = 0usize;
        let n = contexts.len();
        let mut scores = vec![0i32; self.vocab_size];
        let mut features = vec![0u64; self.feature_words];
        for i in 0..n {
            self.construct_features(&contexts[i], &mut features);
            let (_, _, h2) = self.forward_full(&features);
            self.score_averaged_into(&h2, &mut scores);
            if argmax(&scores) as u8 == targets[i] {
                correct += 1;
            }
            if in_top_k(&scores, targets[i] as usize, 5) {
                top5 += 1;
            }
        }
        (correct as f64 / n as f64, top5 as f64 / n as f64)
    }

    pub fn evaluate_bpb(&self, contexts: &[Vec<u8>], targets: &[u8]) -> f64 {
        let n = contexts.len();
        let mut total_bpb = 0.0f64;
        let mut scores = vec![0i32; self.vocab_size];
        let mut features = vec![0u64; self.feature_words];
        for i in 0..n {
            self.construct_features(&contexts[i], &mut features);
            let (_, _, h2) = self.forward_full(&features);
            self.score_averaged_into(&h2, &mut scores);
            total_bpb += stats::bpb_from_scores(&scores, targets[i] as usize);
        }
        total_bpb / n as f64
    }

    pub fn generate(&self, seed_context: &[u8], n_bytes: usize) -> Vec<u8> {
        let mut context: Vec<u8> = seed_context.to_vec();
        let mut output = Vec::with_capacity(n_bytes);
        let mut features = vec![0u64; self.feature_words];
        let mut scores = vec![0i32; self.vocab_size];
        for _ in 0..n_bytes {
            let ctx_slice = if context.len() >= self.context_len {
                &context[context.len() - self.context_len..]
            } else {
                let mut padded = vec![b' '; self.context_len];
                let start = self.context_len - context.len();
                padded[start..].copy_from_slice(&context);
                self.construct_features(&padded, &mut features);
                let (_, _, h2) = self.forward_full(&features);
                self.score_averaged_into(&h2, &mut scores);
                let next_byte = argmax(&scores) as u8;
                output.push(next_byte);
                context.push(next_byte);
                continue;
            };
            self.construct_features(ctx_slice, &mut features);
            let (_, _, h2) = self.forward_full(&features);
            self.score_averaged_into(&h2, &mut scores);
            let next_byte = argmax(&scores) as u8;
            output.push(next_byte);
            context.push(next_byte);
        }
        output
    }

    pub fn generate_sampled(
        &self, seed_context: &[u8], n_bytes: usize, k: usize, rng: &mut Rng,
    ) -> Vec<u8> {
        let mut context: Vec<u8> = seed_context.to_vec();
        let mut output = Vec::with_capacity(n_bytes);
        let mut features = vec![0u64; self.feature_words];
        let mut scores = vec![0i32; self.vocab_size];
        for _ in 0..n_bytes {
            let ctx_slice = if context.len() >= self.context_len {
                &context[context.len() - self.context_len..]
            } else {
                let mut padded = vec![b' '; self.context_len];
                let start = self.context_len - context.len();
                padded[start..].copy_from_slice(&context);
                self.construct_features(&padded, &mut features);
                let (_, _, h2) = self.forward_full(&features);
                self.score_averaged_into(&h2, &mut scores);
                if self.interpolate_lambda > 0 {
                    self.apply_bigram_interpolation(&padded, &mut scores);
                }
                let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
                output.push(next);
                context.push(next);
                continue;
            };
            self.construct_features(ctx_slice, &mut features);
            let (_, _, h2) = self.forward_full(&features);
            self.score_averaged_into(&h2, &mut scores);
            if self.interpolate_lambda > 0 {
                self.apply_bigram_interpolation(ctx_slice, &mut scores);
            }
            let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
            output.push(next);
            context.push(next);
        }
        output
    }

    fn apply_bigram_interpolation(&self, context: &[u8], scores: &mut [i32]) {
        let prev = *context.last().unwrap() as usize;
        for c in 0..self.vocab_size {
            scores[c] += self.interpolate_lambda * self.bigram_counts[prev * 256 + c] as i32;
        }
    }

    pub fn param_count(&self) -> usize {
        let embed = self.vocab_size * self.embed_dim;
        let pos = self.context_len * self.embed_dim;
        let l1 = self.layer1.param_count();
        let l2 = self.layer2.param_count();
        let output = self.vocab_size * self.hidden2_dim;
        let aux: usize = self.aux_heads.iter().map(|h| h.vocab_size * h.hidden_dim).sum();
        embed + pos + l1 + l2 + output + aux
    }

    pub fn memory_bytes(&self) -> usize {
        let embed_counters = self.vocab_size * self.embed_dim;           // i8
        let embed_binary = self.vocab_size * self.embed_words * 8;       // u64
        let pos = self.context_len * self.embed_words * 8;               // u64
        let l1 = self.layer1.memory_bytes();
        let l2 = self.layer2.memory_bytes();
        let output = self.vocab_size * self.hidden2_dim * 2;             // i16
        let output_sum = self.vocab_size * self.hidden2_dim * 4;         // i32
        let avg = self.vocab_size * self.hidden2_dim * 2;                // i16
        let aux: usize = self.aux_heads.iter().map(|h| h.memory_bytes()).sum();
        let quant = self.avg_weights_i4.len() + self.avg_weights_binary.len() * 8;
        embed_counters + embed_binary + pos + l1 + l2 + output + output_sum + avg + aux + quant
    }

    /// Inference-only memory (excludes training state: counters, sums, etc.)
    pub fn inference_memory_bytes(&self) -> usize {
        let embed_binary = self.vocab_size * self.embed_words * 8;
        let pos = self.context_len * self.embed_words * 8;
        let l1_weights = self.layer1.output_dim * self.layer1.input_words * 8;
        let l1_thresholds = self.layer1.output_dim * 4;
        let l2_weights = self.layer2.output_dim * self.layer2.input_words * 8;
        let l2_thresholds = self.layer2.output_dim * 4;
        let output = match self.weight_bits {
            4 => self.vocab_size * self.hidden2_dim / 2,              // int4: 1 byte per 2 weights
            1 => self.vocab_size * (self.hidden2_dim / 64) * 8,       // binary: u64 packed
            _ => self.vocab_size * self.hidden2_dim * 2,              // i16
        };
        embed_binary + pos + l1_weights + l1_thresholds + l2_weights + l2_thresholds + output
    }
}
