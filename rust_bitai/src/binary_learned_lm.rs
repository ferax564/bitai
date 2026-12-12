/// Phase 12: Learned Binary Features for Meaningful Text Generation
///
/// BinaryLmLearned: Learned byte embeddings + N-gram features + ELM hidden + output perceptron
///
/// Key innovations over existing models:
///   - Learned byte embeddings: i8 automaton counters behind each bit, updated via Hebbian rule
///   - Multi-channel N-gram features: position + bigram + trigram + recency channels
///   - Optional trainable hidden layer (Tsetlin-machine-style automata, Phase 12b)
///   - Optional error-correcting cascade + N-gram interpolation (Phase 12c)
///
/// All training uses integer operations only — no gradients, no floats.

use crate::rng::Rng;
use crate::simd;
use crate::stats;

// ═══════════════════════════════════════════════════════════════════
// Common utilities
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
// BinaryLmLearned — Learned embeddings + N-gram features + ELM
// ═══════════════════════════════════════════════════════════════════

pub struct BinaryLmLearned {
    // Architecture params
    context_len: usize,
    vocab_size: usize,          // 256
    embed_dim: usize,           // D in bits (256)
    embed_words: usize,         // D/64 (4)
    max_ngram: usize,           // 3 (bigrams + trigrams)

    // Learned byte embeddings
    byte_counters: Vec<i8>,     // [256 * embed_dim] automaton states
    byte_binary: Vec<u64>,      // [256 * embed_words] current binary embeddings
    pos_embed: Vec<u64>,        // [context_len * embed_words] frozen position embeddings

    // Pre-rotated byte embeddings (for N-gram construction)
    // rotated_1[byte * embed_words .. (byte+1) * embed_words] = byte_binary[byte] rotated by 1
    rotated_1: Vec<u64>,        // [256 * embed_words]
    rotated_2: Vec<u64>,        // [256 * embed_words] rotated by 2

    // Recency embeddings (wider, for last 4 positions)
    recency_words: usize,       // 8 words = 512 bits
    recency_embed: Vec<u64>,    // [4 * 256 * recency_words] frozen random

    // Feature layout
    feature_words: usize,       // total u64 words in feature vector
    feature_bits: usize,        // feature_words * 64

    // Random hidden layer (frozen, or partially trainable with 12b)
    hidden_dim: usize,          // 1024 default (Phase 13a: reduced from 2048)
    hidden_weights: Vec<u64>,   // [hidden_dim * feature_words] flat
    hidden_thresholds: Vec<i32>,

    // Phase 12b: Trainable hidden neurons
    learn_hidden: bool,
    n_learn_hidden: usize,      // number of neurons to learn (first N)
    hidden_counters: Vec<i8>,   // [n_learn_hidden * feature_words * 64] i8 automata
    hidden_counter_clip: i8,    // default: 16

    // Trained output layer
    output_flat: Vec<i16>,      // [256 * hidden_dim]
    output_sum_flat: Vec<i32>,  // [256 * hidden_dim] for averaging
    avg_weights: Vec<i16>,      // [256 * hidden_dim] averaged weights
    n_steps: i32,
    weight_clip: i16,

    // Training state
    embed_counter_clip: i8,     // clip for embedding counters (default: 16)

    // Phase 12c: Cascade
    learn_cascade: bool,
    cascade_hidden_dim: usize,
    cascade_output_flat: Vec<i16>,
    cascade_output_sum_flat: Vec<i32>,
    cascade_avg_weights: Vec<i16>,
    cascade_n_steps: i32,
    // Error features for cascade: which class was wrongly predicted
    // Stored as the hidden activation + error class encoding

    // Phase 12c: N-gram interpolation
    bigram_counts: Vec<u32>,    // [256 * 256] for interpolation during generation
    interpolate_lambda: i32,

    // Phase 13a: Speed optimizations
    use_trigram: bool,          // whether trigram channel is enabled
    margin_threshold: i32,      // margin threshold for skip (0 = disabled)

    // Phase 13a-6: Hot byte cache
    // Pre-computed byte_embed XOR pos_embed for top-16 frequent bytes at all positions
    hot_bytes: [u8; 16],        // the 16 most frequent byte values
    hot_cache: Vec<u64>,        // [16 * context_len * embed_words]
    hot_byte_set: [bool; 256],  // quick lookup: is this byte in hot_bytes?
    hot_byte_idx: [u8; 256],    // maps byte value -> index in hot_bytes (if hot)
}

impl BinaryLmLearned {
    pub fn new(
        context_len: usize,
        embed_dim: usize,
        max_ngram: usize,
        hidden_dim: usize,
        weight_clip: i16,
        learn_hidden: bool,
        n_learn_hidden: usize,
        learn_cascade: bool,
        interpolate_lambda: i32,
        use_trigram: bool,
        margin_threshold: i32,
        rng: &mut Rng,
    ) -> Self {
        let vocab_size = 256;
        let embed_words = embed_dim / 64;
        assert!(embed_dim % 64 == 0, "embed_dim must be a multiple of 64");
        assert!(max_ngram >= 2, "max_ngram must be at least 2");

        // Initialize byte embeddings: random counters in [-31, 31], threshold to binary
        // Phase 14: Increased from 16 to 31 based on Hebbian analysis (wider dynamic range)
        let embed_counter_clip: i8 = 31;
        let mut byte_counters = vec![0i8; vocab_size * embed_dim];
        for c in byte_counters.iter_mut() {
            let r = (rng.next_u64() % 63) as i8 - 31; // [-31, 31]
            *c = r;
        }

        // Threshold counters to binary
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

        // Pre-rotated byte embeddings
        let mut rotated_1 = vec![0u64; vocab_size * embed_words];
        let mut rotated_2 = vec![0u64; vocab_size * embed_words];
        for b in 0..vocab_size {
            let src = &byte_binary[b * embed_words..(b + 1) * embed_words];
            simd::rotate_vector_left(
                src,
                1,
                &mut rotated_1[b * embed_words..(b + 1) * embed_words],
            );
            if max_ngram >= 3 {
                simd::rotate_vector_left(
                    src,
                    2,
                    &mut rotated_2[b * embed_words..(b + 1) * embed_words],
                );
            }
        }

        // Recency embeddings: wider (8 words = 512 bits) for last 4 positions
        let recency_words = 8;
        let recency_embed: Vec<u64> = (0..4 * vocab_size * recency_words)
            .map(|_| rng.next_u64())
            .collect();

        // Compute feature layout
        // Channel 1: Position embeddings = context_len * embed_words
        // Channel 2: Bigram features = (context_len - 1) * embed_words
        // Channel 3: Trigram features = (context_len - 2) * embed_words (if max_ngram >= 3 AND use_trigram)
        // Channel 4: Recency (last 4) = 4 * recency_words
        let pos_words = context_len * embed_words;
        let bigram_words = (context_len - 1) * embed_words;
        let trigram_words = if max_ngram >= 3 && use_trigram { (context_len - 2) * embed_words } else { 0 };
        let recency_total_words = 4 * recency_words;
        let feature_words = pos_words + bigram_words + trigram_words + recency_total_words;
        let feature_bits = feature_words * 64;

        // Random hidden layer
        let hidden_weights: Vec<u64> = (0..hidden_dim * feature_words)
            .map(|_| rng.next_u64())
            .collect();

        let thresh_range = (feature_bits / 8) as i32;
        let hidden_thresholds: Vec<i32> = (0..hidden_dim)
            .map(|_| rng.next_i32_range(-thresh_range, thresh_range))
            .collect();

        // Phase 12b: Hidden counters for learned neurons
        let n_learn = if learn_hidden { n_learn_hidden.min(hidden_dim) } else { 0 };
        let hidden_counters = if n_learn > 0 {
            // Initialize from the random hidden weights
            let mut counters = vec![0i8; n_learn * feature_words * 64];
            for j in 0..n_learn {
                for w in 0..feature_words {
                    let hw = hidden_weights[j * feature_words + w];
                    for bit in 0..64 {
                        let idx = j * feature_words * 64 + w * 64 + bit;
                        counters[idx] = if (hw >> bit) & 1 == 1 { 8 } else { -8 };
                    }
                }
            }
            counters
        } else {
            Vec::new()
        };

        // Output weights
        let total_out = vocab_size * hidden_dim;
        let output_flat = vec![0i16; total_out];
        let output_sum_flat = vec![0i32; total_out];
        let avg_weights = vec![0i16; total_out];

        // Phase 12c: Cascade (cap to hidden_dim if smaller)
        let cascade_hidden_dim = 512.min(hidden_dim);
        let cascade_out_total = vocab_size * cascade_hidden_dim;
        let (cascade_output_flat, cascade_output_sum_flat, cascade_avg_weights) = if learn_cascade {
            (
                vec![0i16; cascade_out_total],
                vec![0i32; cascade_out_total],
                vec![0i16; cascade_out_total],
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        BinaryLmLearned {
            context_len,
            vocab_size,
            embed_dim,
            embed_words,
            max_ngram,
            byte_counters,
            byte_binary,
            pos_embed,
            rotated_1,
            rotated_2,
            recency_words,
            recency_embed,
            feature_words,
            feature_bits,
            hidden_dim,
            hidden_weights,
            hidden_thresholds,
            learn_hidden,
            n_learn_hidden: n_learn,
            hidden_counters,
            hidden_counter_clip: 16,
            output_flat,
            output_sum_flat,
            avg_weights,
            n_steps: 0,
            weight_clip,
            embed_counter_clip,
            learn_cascade,
            cascade_hidden_dim,
            cascade_output_flat,
            cascade_output_sum_flat,
            cascade_avg_weights,
            cascade_n_steps: 0,
            bigram_counts: vec![0u32; 256 * 256],
            interpolate_lambda,
            use_trigram,
            margin_threshold,
            hot_bytes: [0u8; 16],
            hot_cache: Vec::new(), // populated before each epoch via refresh_hot_cache()
            hot_byte_set: [false; 256],
            hot_byte_idx: [0u8; 256],
        }
    }

    /// Refresh pre-rotated embeddings after counters have been re-thresholded.
    fn refresh_rotated_embeds(&mut self) {
        for b in 0..self.vocab_size {
            let src = &self.byte_binary[b * self.embed_words..(b + 1) * self.embed_words];
            // Can't borrow src and dest from the same struct simultaneously, copy src first
            let src_copy: Vec<u64> = src.to_vec();
            simd::rotate_vector_left(
                &src_copy,
                1,
                &mut self.rotated_1[b * self.embed_words..(b + 1) * self.embed_words],
            );
            if self.max_ngram >= 3 {
                simd::rotate_vector_left(
                    &src_copy,
                    2,
                    &mut self.rotated_2[b * self.embed_words..(b + 1) * self.embed_words],
                );
            }
        }
    }

    /// Phase 13a-6: Refresh the hot byte cache after embeddings change.
    /// Pre-computes byte_embed XOR pos_embed for top-16 frequent bytes at all positions.
    fn refresh_hot_cache(&mut self) {
        let d = self.embed_words;
        self.hot_cache.resize(16 * self.context_len * d, 0u64);
        for (cache_idx, &byte_val) in self.hot_bytes.iter().enumerate() {
            let bv = byte_val as usize;
            let be_base = bv * d;
            for pos in 0..self.context_len {
                let pe_base = pos * d;
                let out_base = (cache_idx * self.context_len + pos) * d;
                for w in 0..d {
                    self.hot_cache[out_base + w] = self.byte_binary[be_base + w] ^ self.pos_embed[pe_base + w];
                }
            }
        }
    }

    /// Phase 13a-6: Initialize hot byte tables from training data byte frequencies.
    fn init_hot_bytes(&mut self, byte_freqs: &[u32; 256]) {
        // Find the 16 most frequent byte values
        let mut freq_pairs: Vec<(u32, u8)> = byte_freqs.iter().enumerate()
            .map(|(i, &f)| (f, i as u8))
            .collect();
        freq_pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0)); // descending by frequency

        self.hot_byte_set = [false; 256];
        self.hot_byte_idx = [0u8; 256];
        for (i, &(_, byte_val)) in freq_pairs.iter().take(16).enumerate() {
            self.hot_bytes[i] = byte_val;
            self.hot_byte_set[byte_val as usize] = true;
            self.hot_byte_idx[byte_val as usize] = i as u8;
        }
        self.refresh_hot_cache();
    }

    /// Construct multi-channel feature vector from context bytes.
    /// Channels: position embeddings, bigram features, trigram features (optional), recency features.
    fn construct_features(&self, context: &[u8], feature_buf: &mut [u64]) {
        let d = self.embed_words;
        let mut offset = 0;

        // Channel 1: Position embeddings (byte_embed XOR pos_embed)
        // Use hot byte cache for frequent bytes
        for pos in 0..self.context_len {
            let byte_val = context[pos] as usize;
            if self.hot_byte_set[byte_val] {
                // Cache hit: pre-computed byte_embed XOR pos_embed
                let cache_idx = self.hot_byte_idx[byte_val] as usize;
                let cache_base = (cache_idx * self.context_len + pos) * d;
                feature_buf[offset..offset + d].copy_from_slice(&self.hot_cache[cache_base..cache_base + d]);
            } else {
                let be_base = byte_val * d;
                let pe_base = pos * d;
                for w in 0..d {
                    feature_buf[offset + w] = self.byte_binary[be_base + w] ^ self.pos_embed[pe_base + w];
                }
            }
            offset += d;
        }

        // Channel 2: Bigram features (byte_embed[prev] XOR rotated_1[cur])
        for pos in 1..self.context_len {
            let b0 = context[pos - 1] as usize;
            let b1 = context[pos] as usize;
            let be0_base = b0 * d;
            let r1_base = b1 * d;
            for w in 0..d {
                feature_buf[offset + w] = self.byte_binary[be0_base + w] ^ self.rotated_1[r1_base + w];
            }
            offset += d;
        }

        // Channel 3: Trigram features (byte_embed[b0] XOR rotated_1[b1] XOR rotated_2[b2])
        if self.max_ngram >= 3 && self.use_trigram {
            for pos in 2..self.context_len {
                let b0 = context[pos - 2] as usize;
                let b1 = context[pos - 1] as usize;
                let b2 = context[pos] as usize;
                let be0_base = b0 * d;
                let r1_base = b1 * d;
                let r2_base = b2 * d;
                for w in 0..d {
                    feature_buf[offset + w] =
                        self.byte_binary[be0_base + w] ^ self.rotated_1[r1_base + w] ^ self.rotated_2[r2_base + w];
                }
                offset += d;
            }
        }

        // Channel 4: Recency features (last 4 positions, wider embeddings)
        let n_recency = 4.min(self.context_len);
        for i in 0..n_recency {
            let pos = self.context_len - 1 - i;
            let byte_val = context[pos] as usize;
            let re_base = i * self.vocab_size * self.recency_words + byte_val * self.recency_words;
            for w in 0..self.recency_words {
                feature_buf[offset + w] = self.recency_embed[re_base + w];
            }
            offset += self.recency_words;
        }
        // If context_len < 4, pad remaining recency with zeros
        for _ in n_recency..4 {
            for w in 0..self.recency_words {
                feature_buf[offset + w] = 0;
            }
            offset += self.recency_words;
        }

        debug_assert_eq!(offset, self.feature_words);
    }

    /// Forward pass through hidden layer.
    fn hidden_forward(&self, features: &[u64]) -> Vec<i8> {
        let fw = self.feature_words;
        let fb = self.feature_bits as u32;
        let mut hidden = vec![0i8; self.hidden_dim];
        for j in 0..self.hidden_dim {
            let hw_base = j * fw;
            let popcount = simd::xnor_popcount_wide(
                features,
                &self.hidden_weights[hw_base..hw_base + fw],
            );
            let dot = 2 * popcount as i32 - fb as i32;
            hidden[j] = if dot >= self.hidden_thresholds[j] { 1 } else { -1 };
        }
        hidden
    }

    /// Phase 13a-4: Partial hidden forward — only processes first `active_words` u64 words
    /// of each neuron's weights. Used for progressive context curriculum.
    fn hidden_forward_partial(&self, features: &[u64], active_words: usize) -> Vec<i8> {
        let fw = self.feature_words;
        let active_bits = (active_words * 64) as u32;
        let mut hidden = vec![0i8; self.hidden_dim];
        for j in 0..self.hidden_dim {
            let hw_base = j * fw;
            let popcount = simd::xnor_popcount_partial(
                features,
                &self.hidden_weights[hw_base..hw_base + fw],
                active_words,
            );
            // Scale threshold proportionally to active_bits vs full feature_bits
            let scaled_thresh = (self.hidden_thresholds[j] as i64 * active_bits as i64
                                 / self.feature_bits as i64) as i32;
            let dot = 2 * popcount as i32 - active_bits as i32;
            hidden[j] = if dot >= scaled_thresh { 1 } else { -1 };
        }
        hidden
    }

    /// Phase 13a-4: Compute feature_words for a given active context length.
    /// Returns (active_feature_words, active_context_len).
    fn feature_words_for_context(&self, active_context: usize) -> usize {
        let d = self.embed_words;
        let pos_words = active_context * d;
        let bigram_words = if active_context > 1 { (active_context - 1) * d } else { 0 };
        let trigram_words = if self.max_ngram >= 3 && self.use_trigram && active_context > 2 {
            (active_context - 2) * d
        } else {
            0
        };
        let recency_words = 4.min(active_context) * self.recency_words
            + (4usize.saturating_sub(active_context)) * self.recency_words; // always 4 slots
        pos_words + bigram_words + trigram_words + recency_words
    }

    /// Phase 13a-4: Construct features for a partial context (first `active_context` bytes used).
    /// The feature buffer must be zeroed; only the first `active_feature_words` are populated.
    fn construct_features_partial(&self, context: &[u8], active_context: usize, feature_buf: &mut [u64]) {
        let d = self.embed_words;
        let mut offset = 0;

        // Channel 1: Position embeddings (only for active context positions)
        for pos in 0..active_context {
            let byte_val = context[pos] as usize;
            if self.hot_byte_set[byte_val] {
                let cache_idx = self.hot_byte_idx[byte_val] as usize;
                let cache_base = (cache_idx * self.context_len + pos) * d;
                feature_buf[offset..offset + d].copy_from_slice(&self.hot_cache[cache_base..cache_base + d]);
            } else {
                let be_base = byte_val * d;
                let pe_base = pos * d;
                for w in 0..d {
                    feature_buf[offset + w] = self.byte_binary[be_base + w] ^ self.pos_embed[pe_base + w];
                }
            }
            offset += d;
        }
        // Zero-pad remaining position slots
        for _ in active_context..self.context_len {
            for w in 0..d {
                feature_buf[offset + w] = 0;
            }
            offset += d;
        }

        // Channel 2: Bigram features
        for pos in 1..active_context {
            let b0 = context[pos - 1] as usize;
            let b1 = context[pos] as usize;
            let be0_base = b0 * d;
            let r1_base = b1 * d;
            for w in 0..d {
                feature_buf[offset + w] = self.byte_binary[be0_base + w] ^ self.rotated_1[r1_base + w];
            }
            offset += d;
        }
        // Zero-pad remaining bigram slots
        for _ in active_context..self.context_len {
            for w in 0..d {
                feature_buf[offset + w] = 0;
            }
            offset += d;
        }

        // Channel 3: Trigram features
        if self.max_ngram >= 3 && self.use_trigram {
            for pos in 2..active_context {
                let b0 = context[pos - 2] as usize;
                let b1 = context[pos - 1] as usize;
                let b2 = context[pos] as usize;
                let be0_base = b0 * d;
                let r1_base = b1 * d;
                let r2_base = b2 * d;
                for w in 0..d {
                    feature_buf[offset + w] =
                        self.byte_binary[be0_base + w] ^ self.rotated_1[r1_base + w] ^ self.rotated_2[r2_base + w];
                }
                offset += d;
            }
            // Zero-pad remaining trigram slots
            for _ in active_context..self.context_len {
                for w in 0..d {
                    feature_buf[offset + w] = 0;
                }
                offset += d;
            }
        }

        // Channel 4: Recency features (from active context)
        let n_recency = 4.min(active_context);
        for i in 0..n_recency {
            let pos = active_context - 1 - i;
            let byte_val = context[pos] as usize;
            let re_base = i * self.vocab_size * self.recency_words + byte_val * self.recency_words;
            for w in 0..self.recency_words {
                feature_buf[offset + w] = self.recency_embed[re_base + w];
            }
            offset += self.recency_words;
        }
        for _ in n_recency..4 {
            for w in 0..self.recency_words {
                feature_buf[offset + w] = 0;
            }
            offset += self.recency_words;
        }
    }

    /// Score all classes using current output weights.
    #[inline]
    fn score_current_into(&self, hidden: &[i8], scores: &mut [i32]) {
        for c in 0..self.vocab_size {
            let start = c * self.hidden_dim;
            scores[c] = simd::dot_i8_i16(hidden, &self.output_flat[start..start + self.hidden_dim]);
        }
    }

    /// Score all classes using averaged output weights.
    #[inline]
    fn score_averaged_into(&self, hidden: &[i8], scores: &mut [i32]) {
        if self.n_steps > 0 {
            for c in 0..self.vocab_size {
                let start = c * self.hidden_dim;
                scores[c] = simd::dot_i8_i16(hidden, &self.avg_weights[start..start + self.hidden_dim]);
            }
        } else {
            for s in scores.iter_mut() {
                *s = 0;
            }
        }
    }

    /// Recompute averaged weights from output_sum / n_steps.
    fn recompute_avg_weights(&mut self) {
        if self.n_steps > 0 {
            let ns = self.n_steps as i32;
            for i in 0..self.avg_weights.len() {
                self.avg_weights[i] = (self.output_sum_flat[i] / ns) as i16;
            }
        }
    }

    /// Update byte embeddings via stochastic Hebbian rule.
    /// Called on each misclassified sample (after epoch 1).
    /// Note: Kept for reference; training loop uses update_embeddings_fast (Phase 13a-5).
    #[allow(dead_code)]
    fn update_embeddings(
        &mut self,
        context: &[u8],
        hidden: &[i8],
        target: usize,
        pred: usize,
        rng: &mut Rng,
    ) {
        let hd = self.hidden_dim;
        let ew = self.embed_words;
        let clip = self.embed_counter_clip;

        // Compute error signal: sign(avg_weights[target] - avg_weights[pred]) for each hidden neuron
        // Focus on neurons where the error signal is strong
        // Phase 14: Expanded from 16 to 48 positions (was limiting 87.5% of context)
        let update_start = if self.context_len > 48 { self.context_len - 48 } else { 0 };

        for pos in update_start..self.context_len {
            let byte_val = context[pos] as usize;
            let counter_base = byte_val * self.embed_dim;

            // For each u64 word of this byte's embedding
            for w in 0..ew {
                // Compute aggregate error direction for this word
                // Sample a few hidden neurons to determine which bits to flip
                let mut flip_toward_1 = 0u64; // bits that should become 1
                let mut flip_toward_0 = 0u64; // bits that should become 0

                // Phase 14: Increased from 32 to 64 neurons (better error approximation)
                let step = if hd > 64 { hd / 64 } else { 1 };
                let mut j = 0;
                while j < hd {
                    let t_w = self.avg_weights[target * hd + j];
                    let p_w = self.avg_weights[pred * hd + j];
                    let error_sign = (t_w as i32 - p_w as i32).signum(); // +1 or -1
                    let h_sign = hidden[j] as i32; // +1 or -1

                    // If error_sign * h_sign < 0, this neuron is "wrong"
                    // We need to nudge the input to fix it
                    if error_sign * h_sign < 0 {
                        // Look at the hidden weight for this position's contribution
                        let hw_word_idx = j * self.feature_words + pos * ew + w;
                        let hw_word = self.hidden_weights[hw_word_idx];
                        let be_word = self.byte_binary[byte_val * ew + w];
                        let disagreements = be_word ^ hw_word;

                        if error_sign > 0 {
                            // Neuron should fire but didn't → make embedding agree with hidden weights
                            // Where hidden weight bit = 1, embedding should be 1 (and vice versa)
                            flip_toward_1 |= disagreements & hw_word;
                            flip_toward_0 |= disagreements & !hw_word;
                        } else {
                            // Neuron shouldn't fire but did → make embedding disagree
                            flip_toward_1 |= disagreements & !hw_word;
                            flip_toward_0 |= disagreements & hw_word;
                        }
                    }
                    j += step;
                }

                // Stochastic masking: ~12.5% update probability
                let stoch_mask = rng.next_u64() & rng.next_u64() & rng.next_u64();

                // Apply counter increments for bits that should become 1
                let inc_mask = flip_toward_1 & stoch_mask;
                if inc_mask != 0 {
                    simd::apply_counter_updates_i8(
                        &mut self.byte_counters[counter_base + w * 64..counter_base + (w + 1) * 64],
                        inc_mask,
                        1,
                        clip,
                    );
                }

                // Apply counter decrements for bits that should become 0
                let dec_mask = flip_toward_0 & stoch_mask;
                if dec_mask != 0 {
                    simd::apply_counter_updates_i8(
                        &mut self.byte_counters[counter_base + w * 64..counter_base + (w + 1) * 64],
                        dec_mask,
                        -1,
                        clip,
                    );
                }
            }
        }
    }

    /// Phase 13a-5: Update byte embeddings using pre-computed RNG block.
    /// Same logic as update_embeddings but reads from rng_block instead of calling rng.next_u64().
    fn update_embeddings_fast(
        &mut self,
        context: &[u8],
        hidden: &[i8],
        target: usize,
        pred: usize,
        rng_block: &[u64],
        rng_idx: &mut usize,
    ) {
        let hd = self.hidden_dim;
        let ew = self.embed_words;
        let clip = self.embed_counter_clip;
        let block_mask = rng_block.len() - 1; // assumes power of 2

        // Phase 14: Expanded from 16 to 48 positions (was limiting 87.5% of context)
        let update_start = if self.context_len > 48 { self.context_len - 48 } else { 0 };

        for pos in update_start..self.context_len {
            let byte_val = context[pos] as usize;
            let counter_base = byte_val * self.embed_dim;

            for w in 0..ew {
                let mut flip_toward_1 = 0u64;
                let mut flip_toward_0 = 0u64;

                // Phase 14: Increased from 32 to 64 neurons (better error approximation)
                let step = if hd > 64 { hd / 64 } else { 1 };
                let mut j = 0;
                while j < hd {
                    let t_w = self.avg_weights[target * hd + j];
                    let p_w = self.avg_weights[pred * hd + j];
                    let error_sign = (t_w as i32 - p_w as i32).signum();
                    let h_sign = hidden[j] as i32;

                    if error_sign * h_sign < 0 {
                        let hw_word_idx = j * self.feature_words + pos * ew + w;
                        let hw_word = self.hidden_weights[hw_word_idx];
                        let be_word = self.byte_binary[byte_val * ew + w];
                        let disagreements = be_word ^ hw_word;

                        if error_sign > 0 {
                            flip_toward_1 |= disagreements & hw_word;
                            flip_toward_0 |= disagreements & !hw_word;
                        } else {
                            flip_toward_1 |= disagreements & !hw_word;
                            flip_toward_0 |= disagreements & hw_word;
                        }
                    }
                    j += step;
                }

                // Phase 14: Increased from 12.5% to 25% update probability (2 masks instead of 3)
                let r0 = rng_block[*rng_idx & block_mask]; *rng_idx += 1;
                let r1 = rng_block[*rng_idx & block_mask]; *rng_idx += 1;
                let stoch_mask = r0 & r1;

                let inc_mask = flip_toward_1 & stoch_mask;
                if inc_mask != 0 {
                    simd::apply_counter_updates_i8(
                        &mut self.byte_counters[counter_base + w * 64..counter_base + (w + 1) * 64],
                        inc_mask,
                        1,
                        clip,
                    );
                }

                let dec_mask = flip_toward_0 & stoch_mask;
                if dec_mask != 0 {
                    simd::apply_counter_updates_i8(
                        &mut self.byte_counters[counter_base + w * 64..counter_base + (w + 1) * 64],
                        dec_mask,
                        -1,
                        clip,
                    );
                }
            }
        }
    }

    /// Phase 13a-5: Update hidden weights using pre-computed RNG block.
    fn update_hidden_weights_fast(
        &mut self,
        features: &[u64],
        hidden: &[i8],
        target: usize,
        pred: usize,
        rng_block: &[u64],
        rng_idx: &mut usize,
    ) {
        let fw = self.feature_words;
        let hd = self.hidden_dim;
        let clip = self.hidden_counter_clip;
        let n_learn = self.n_learn_hidden;
        let block_mask = rng_block.len() - 1;

        for j in 0..n_learn {
            let t_w = self.avg_weights[target * hd + j];
            let p_w = self.avg_weights[pred * hd + j];
            let relevance = (t_w as i32 - p_w as i32).signum();

            if relevance > 0 {
                if hidden[j] == 1 {
                    for w_idx in 0..fw {
                        let feat_word = features[w_idx];
                        let hw_word = self.hidden_weights[j * fw + w_idx];
                        let agreements = !(feat_word ^ hw_word);
                        let disagreements = feat_word ^ hw_word;

                        let r0 = rng_block[*rng_idx & block_mask]; *rng_idx += 1;
                        let r1 = rng_block[*rng_idx & block_mask]; *rng_idx += 1;
                        let mask_r = r0 & r1;
                        let reinforce = agreements & mask_r;
                        if reinforce != 0 {
                            simd::apply_counter_updates_i8(
                                &mut self.hidden_counters[j * fw * 64 + w_idx * 64..j * fw * 64 + (w_idx + 1) * 64],
                                reinforce,
                                1,
                                clip,
                            );
                        }

                        let r2 = rng_block[*rng_idx & block_mask]; *rng_idx += 1;
                        let mask_p = mask_r & r2;
                        let penalize = disagreements & mask_p;
                        if penalize != 0 {
                            simd::apply_counter_updates_i8(
                                &mut self.hidden_counters[j * fw * 64 + w_idx * 64..j * fw * 64 + (w_idx + 1) * 64],
                                penalize,
                                -1,
                                clip,
                            );
                        }
                    }
                } else {
                    for w_idx in 0..fw {
                        let feat_word = features[w_idx];
                        let r0 = rng_block[*rng_idx & block_mask]; *rng_idx += 1;
                        let r1 = rng_block[*rng_idx & block_mask]; *rng_idx += 1;
                        let r2 = rng_block[*rng_idx & block_mask]; *rng_idx += 1;
                        let r3 = rng_block[*rng_idx & block_mask]; *rng_idx += 1;
                        let mask_i = r0 & r1 & r2 & r3;
                        if mask_i != 0 {
                            let inc = feat_word & mask_i;
                            if inc != 0 {
                                simd::apply_counter_updates_i8(
                                    &mut self.hidden_counters[j * fw * 64 + w_idx * 64..j * fw * 64 + (w_idx + 1) * 64],
                                    inc,
                                    1,
                                    clip,
                                );
                            }
                            let dec = !feat_word & mask_i;
                            if dec != 0 {
                                simd::apply_counter_updates_i8(
                                    &mut self.hidden_counters[j * fw * 64 + w_idx * 64..j * fw * 64 + (w_idx + 1) * 64],
                                    dec,
                                    -1,
                                    clip,
                                );
                            }
                        }
                    }
                }
            }

            if self.avg_weights[pred * hd + j] > 0 && hidden[j] == 1 {
                for w_idx in 0..fw {
                    let feat_word = features[w_idx];
                    let hw_word = self.hidden_weights[j * fw + w_idx];
                    let agreements = !(feat_word ^ hw_word);

                    let r0 = rng_block[*rng_idx & block_mask]; *rng_idx += 1;
                    let r1 = rng_block[*rng_idx & block_mask]; *rng_idx += 1;
                    let mask = r0 & r1;
                    let weaken = agreements & mask;
                    if weaken != 0 {
                        simd::apply_counter_updates_i8(
                            &mut self.hidden_counters[j * fw * 64 + w_idx * 64..j * fw * 64 + (w_idx + 1) * 64],
                            weaken,
                            -1,
                            clip,
                        );
                    }
                }
            }
        }
    }

    /// Re-threshold all byte embedding counters to binary and refresh rotations.
    fn threshold_embeddings(&mut self) {
        for b in 0..self.vocab_size {
            for w in 0..self.embed_words {
                self.byte_binary[b * self.embed_words + w] = simd::threshold_i8_to_u64(
                    &self.byte_counters[b * self.embed_dim + w * 64..b * self.embed_dim + (w + 1) * 64],
                );
            }
        }
        self.refresh_rotated_embeds();
    }

    /// Phase 12b: Update hidden weights using Tsetlin-machine-style feedback.
    /// Note: Kept for reference; training loop uses update_hidden_weights_fast (Phase 13a-5).
    #[allow(dead_code)]
    fn update_hidden_weights(
        &mut self,
        features: &[u64],
        hidden: &[i8],
        target: usize,
        pred: usize,
        rng: &mut Rng,
    ) {
        let fw = self.feature_words;
        let hd = self.hidden_dim;
        let clip = self.hidden_counter_clip;
        let n_learn = self.n_learn_hidden;

        for j in 0..n_learn {
            let t_w = self.avg_weights[target * hd + j];
            let p_w = self.avg_weights[pred * hd + j];
            let relevance = (t_w as i32 - p_w as i32).signum();

            // Type I feedback: reinforce target class
            if relevance > 0 {
                if hidden[j] == 1 {
                    // Neuron fired correctly — reinforce matching pattern
                    for w_idx in 0..fw {
                        let feat_word = features[w_idx];
                        let hw_word = self.hidden_weights[j * fw + w_idx];
                        let agreements = !(feat_word ^ hw_word);
                        let disagreements = feat_word ^ hw_word;

                        // Reinforce agreements (~25% stochastic)
                        let mask_r = rng.next_u64() & rng.next_u64();
                        let reinforce = agreements & mask_r;
                        if reinforce != 0 {
                            simd::apply_counter_updates_i8(
                                &mut self.hidden_counters[j * fw * 64 + w_idx * 64..j * fw * 64 + (w_idx + 1) * 64],
                                reinforce,
                                1,
                                clip,
                            );
                        }

                        // Penalize disagreements (~12.5% stochastic)
                        let mask_p = rng.next_u64() & rng.next_u64() & rng.next_u64();
                        let penalize = disagreements & mask_p;
                        if penalize != 0 {
                            simd::apply_counter_updates_i8(
                                &mut self.hidden_counters[j * fw * 64 + w_idx * 64..j * fw * 64 + (w_idx + 1) * 64],
                                penalize,
                                -1,
                                clip,
                            );
                        }
                    }
                } else {
                    // Neuron didn't fire — include new patterns (~6% stochastic)
                    for w_idx in 0..fw {
                        let feat_word = features[w_idx];
                        let mask_i = rng.next_u64() & rng.next_u64() & rng.next_u64() & rng.next_u64();
                        if mask_i != 0 {
                            // Nudge counters toward matching the feature
                            // For set bits in feature: increment counter (toward 1)
                            let inc = feat_word & mask_i;
                            if inc != 0 {
                                simd::apply_counter_updates_i8(
                                    &mut self.hidden_counters[j * fw * 64 + w_idx * 64..j * fw * 64 + (w_idx + 1) * 64],
                                    inc,
                                    1,
                                    clip,
                                );
                            }
                            // For unset bits in feature: decrement counter (toward 0)
                            let dec = !feat_word & mask_i;
                            if dec != 0 {
                                simd::apply_counter_updates_i8(
                                    &mut self.hidden_counters[j * fw * 64 + w_idx * 64..j * fw * 64 + (w_idx + 1) * 64],
                                    dec,
                                    -1,
                                    clip,
                                );
                            }
                        }
                    }
                }
            }

            // Type II feedback: penalize predicted class
            if self.avg_weights[pred * hd + j] > 0 && hidden[j] == 1 {
                // This neuron wrongly supported the predicted class — weaken match
                for w_idx in 0..fw {
                    let feat_word = features[w_idx];
                    let hw_word = self.hidden_weights[j * fw + w_idx];
                    let agreements = !(feat_word ^ hw_word);

                    let mask = rng.next_u64() & rng.next_u64();
                    let weaken = agreements & mask;
                    if weaken != 0 {
                        simd::apply_counter_updates_i8(
                            &mut self.hidden_counters[j * fw * 64 + w_idx * 64..j * fw * 64 + (w_idx + 1) * 64],
                            weaken,
                            -1,
                            clip,
                        );
                    }
                }
            }
        }
    }

    /// Re-threshold hidden counters to binary weights (for learned neurons only).
    fn threshold_hidden_weights(&mut self) {
        let fw = self.feature_words;
        for j in 0..self.n_learn_hidden {
            for w_idx in 0..fw {
                let counter_base = j * fw * 64 + w_idx * 64;
                self.hidden_weights[j * fw + w_idx] = simd::threshold_i8_to_u64(
                    &self.hidden_counters[counter_base..counter_base + 64],
                );
            }
        }
    }

    pub fn predict(&self, context: &[u8]) -> u8 {
        let mut features = vec![0u64; self.feature_words];
        self.construct_features(context, &mut features);
        let hidden = self.hidden_forward(&features);
        let mut scores = vec![0i32; self.vocab_size];
        self.score_full(&hidden, &mut scores);
        argmax(&scores) as u8
    }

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

        if verbose {
            println!("    Embed dim: {} bits ({} words), max N-gram: {}, trigrams: {}",
                     self.embed_dim, self.embed_words, self.max_ngram,
                     if self.use_trigram { "on" } else { "off" });
            println!("    Feature dim: {} bits ({} words), hidden: {}", self.feature_bits, self.feature_words, self.hidden_dim);
            if self.learn_hidden {
                println!("    Learning {} hidden neurons (Tsetlin-style)", self.n_learn_hidden);
            }
            if self.margin_threshold > 0 {
                println!("    Margin skip threshold: {} (Phase 13a)", self.margin_threshold);
            }
            println!("    On-the-fly feature computation (embeddings change during training)");
        }

        // Phase 13a-6: Initialize hot byte cache from training data frequencies
        {
            let mut byte_freqs = [0u32; 256];
            for ctx in train_contexts.iter() {
                for &b in ctx.iter() {
                    byte_freqs[b as usize] += 1;
                }
            }
            self.init_hot_bytes(&byte_freqs);
        }

        // Collect bigram counts for Phase 12c interpolation
        if self.interpolate_lambda > 0 {
            for (ctx, &target) in train_contexts.iter().zip(train_targets.iter()) {
                let prev = *ctx.last().unwrap() as usize;
                self.bigram_counts[prev * 256 + target as usize] += 1;
            }
        }

        // Best-snapshot tracking
        let mut best_avg_weights: Vec<i16> = vec![0i16; self.vocab_size * self.hidden_dim];
        let mut best_byte_binary: Vec<u64> = self.byte_binary.clone();
        let mut best_byte_counters: Vec<i8> = self.byte_counters.clone();
        let mut best_hidden_weights: Vec<u64> = if self.learn_hidden {
            self.hidden_weights.clone()
        } else {
            Vec::new()
        };
        let mut best_val_acc = 0.0f64;
        let mut best_epoch = 0usize;

        let mut indices: Vec<usize> = (0..n).collect();
        let mut scores = vec![0i32; self.vocab_size];
        let mut features = vec![0u64; self.feature_words];

        // Phase 13a-2: Margin-based skip flags
        let use_margin_skip = self.margin_threshold > 0;
        let mut skip_flags: Vec<bool> = vec![false; n];
        let mut n_skipped = 0usize;

        // Phase 13a-5: Pre-computed RNG block (64K entries, power-of-2 for fast masking)
        const RNG_BLOCK_SIZE: usize = 65536;
        let mut rng_block = vec![0u64; RNG_BLOCK_SIZE];
        let mut rng_idx = 0usize;

        // Track how many unique bytes got embedding updates
        let mut hidden_threshold_counter = 0usize;
        let hidden_threshold_interval = 1000;

        for epoch in 0..epochs {
            rng.shuffle(&mut indices);
            let mut n_errors = 0usize;
            n_skipped = 0;
            let enable_embed_learning = epoch >= 1; // let output stabilize first
            let enable_hidden_learning = self.learn_hidden && epoch >= 2;

            // Phase 13a-5: Refill RNG block at epoch start
            for v in rng_block.iter_mut() {
                *v = rng.next_u64();
            }
            rng_idx = 0;

            for &idx in &indices {
                // Phase 13a-2: Skip confidently correct samples from previous epoch
                if use_margin_skip && skip_flags[idx] {
                    n_skipped += 1;
                    continue;
                }

                self.construct_features(&train_contexts[idx], &mut features);
                let hidden = self.hidden_forward(&features);

                self.score_current_into(&hidden, &mut scores);
                let pred = argmax(&scores) as u8;

                if pred != train_targets[idx] {
                    let target = train_targets[idx] as usize;
                    let pred_c = pred as usize;
                    n_errors += 1;

                    // Phase 13a-2: Clear skip flag for misclassified samples
                    if use_margin_skip {
                        skip_flags[idx] = false;
                    }

                    // Update output weights (standard perceptron)
                    let t_start = target * self.hidden_dim;
                    let p_start = pred_c * self.hidden_dim;
                    simd::update_weights_add_clip(
                        &mut self.output_flat[t_start..t_start + self.hidden_dim],
                        &hidden,
                        self.weight_clip,
                    );
                    simd::update_weights_sub_clip(
                        &mut self.output_flat[p_start..p_start + self.hidden_dim],
                        &hidden,
                        self.weight_clip,
                    );

                    // Update byte embeddings (Hebbian, after epoch 1)
                    // Phase 13a-5: Use pre-computed RNG block
                    if enable_embed_learning {
                        self.update_embeddings_fast(
                            &train_contexts[idx],
                            &hidden,
                            target,
                            pred_c,
                            &rng_block,
                            &mut rng_idx,
                        );
                    }

                    // Update hidden weights (Tsetlin-style, after epoch 2)
                    if enable_hidden_learning {
                        self.update_hidden_weights_fast(
                            &features,
                            &hidden,
                            target,
                            pred_c,
                            &rng_block,
                            &mut rng_idx,
                        );

                        // Periodically re-threshold hidden weights
                        hidden_threshold_counter += 1;
                        if hidden_threshold_counter >= hidden_threshold_interval {
                            self.threshold_hidden_weights();
                            hidden_threshold_counter = 0;
                        }
                    }
                } else if use_margin_skip {
                    // Phase 13a-2: Compute margin for correct predictions
                    let target_score = scores[train_targets[idx] as usize];
                    // Find runner-up score
                    let mut runner_up = i32::MIN;
                    for (c, &s) in scores.iter().enumerate() {
                        if c != train_targets[idx] as usize && s > runner_up {
                            runner_up = s;
                        }
                    }
                    let margin = target_score - runner_up;
                    skip_flags[idx] = margin >= self.margin_threshold;
                }
            }

            // Accumulate for averaging
            for c in 0..self.vocab_size {
                let start = c * self.hidden_dim;
                simd::accumulate_i16_to_i32(
                    &self.output_flat[start..start + self.hidden_dim],
                    &mut self.output_sum_flat[start..start + self.hidden_dim],
                );
            }
            self.n_steps += 1;
            self.recompute_avg_weights();

            // Re-threshold embeddings at end of each epoch (if learning enabled)
            if enable_embed_learning {
                self.threshold_embeddings();
                // Phase 13a-6: Refresh hot byte cache after embedding changes
                self.refresh_hot_cache();
            }

            // Re-threshold hidden weights at end of epoch
            if enable_hidden_learning {
                self.threshold_hidden_weights();
                hidden_threshold_counter = 0;
            }

            // Early stopping
            if has_val {
                let val_ctx = val_contexts.unwrap();
                let val_t = val_targets.unwrap();
                let n_val_eval = val_ctx.len().min(5000);
                let mut val_correct = 0usize;
                for i in 0..n_val_eval {
                    self.construct_features(&val_ctx[i], &mut features);
                    let h = self.hidden_forward(&features);
                    self.score_averaged_into(&h, &mut scores);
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
                    if self.learn_hidden {
                        best_hidden_weights.copy_from_slice(&self.hidden_weights);
                    }
                }
            } else {
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                for i in 0..eval_n {
                    self.construct_features(&train_contexts[i], &mut features);
                    let h = self.hidden_forward(&features);
                    self.score_averaged_into(&h, &mut scores);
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
                    if self.learn_hidden {
                        best_hidden_weights.copy_from_slice(&self.hidden_weights);
                    }
                }
            }

            // Verbose evaluation
            let should_eval = verbose && (epoch == 0 || epoch == epochs - 1 || (epoch + 1) % 5 == 0);
            if should_eval {
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                let mut top5_cnt = 0usize;
                for i in 0..eval_n {
                    self.construct_features(&train_contexts[i], &mut features);
                    let h = self.hidden_forward(&features);
                    self.score_averaged_into(&h, &mut scores);
                    if argmax(&scores) as u8 == train_targets[i] {
                        correct += 1;
                    }
                    if in_top_k(&scores, train_targets[i] as usize, 5) {
                        top5_cnt += 1;
                    }
                }
                let acc = correct as f64 / eval_n as f64;
                let top5_acc = top5_cnt as f64 / eval_n as f64;
                let err = n_errors as f64 / n as f64;
                let skip_pct = if use_margin_skip { n_skipped as f64 / n as f64 * 100.0 } else { 0.0 };
                if use_margin_skip {
                    println!(
                        "  Epoch {}/{}: top1={:.2}% top5={:.2}% errors={:.1}% skip={:.1}% (best@{}={:.2}%)",
                        epoch + 1, epochs, acc * 100.0, top5_acc * 100.0, err * 100.0,
                        skip_pct, best_epoch, best_val_acc * 100.0,
                    );
                } else {
                    println!(
                        "  Epoch {}/{}: top1={:.2}% top5={:.2}% errors={:.1}% (best@{}={:.2}%)",
                        epoch + 1, epochs, acc * 100.0, top5_acc * 100.0, err * 100.0,
                        best_epoch, best_val_acc * 100.0,
                    );
                }
            }
        }

        // Restore best snapshot
        self.avg_weights.copy_from_slice(&best_avg_weights);
        self.byte_binary.copy_from_slice(&best_byte_binary);
        self.byte_counters.copy_from_slice(&best_byte_counters);
        if self.learn_hidden {
            self.hidden_weights.copy_from_slice(&best_hidden_weights);
        }
        self.refresh_rotated_embeds();
        self.refresh_hot_cache();

        if verbose {
            println!("    Restored best weights from epoch {} (acc={:.2}%)", best_epoch, best_val_acc * 100.0);
        }

        // Phase 12c: Train cascade stage 2 on errors from stage 1
        if self.learn_cascade {
            self.train_cascade(train_contexts, train_targets, val_contexts, val_targets, epochs.min(10), rng, verbose);
        }
    }

    /// Phase 13a-4: Progressive context curriculum training.
    /// Gradually increases effective context length: 16 → 32 → 64 → full context_len.
    /// Each stage gets epochs/4 training epochs (or 1 minimum).
    pub fn train_progressive(
        &mut self,
        train_contexts: &[Vec<u8>],
        train_targets: &[u8],
        val_contexts: Option<&[Vec<u8>]>,
        val_targets: Option<&[u8]>,
        epochs: usize,
        rng: &mut Rng,
        verbose: bool,
    ) {
        let stages: Vec<usize> = vec![16, 32, 64, self.context_len]
            .into_iter()
            .filter(|&c| c <= self.context_len)
            .collect();
        let n_stages = stages.len();
        let epochs_per_stage = (epochs / n_stages).max(1);

        if verbose {
            println!("    Progressive training: {} stages {:?}, {} epochs each",
                     n_stages, stages, epochs_per_stage);
        }

        let n = train_contexts.len();
        let has_val = val_contexts.is_some() && val_targets.is_some();

        // Initialize hot byte cache
        {
            let mut byte_freqs = [0u32; 256];
            for ctx in train_contexts.iter() {
                for &b in ctx.iter() {
                    byte_freqs[b as usize] += 1;
                }
            }
            self.init_hot_bytes(&byte_freqs);
        }

        // Collect bigram counts for interpolation
        if self.interpolate_lambda > 0 {
            for (ctx, &target) in train_contexts.iter().zip(train_targets.iter()) {
                let prev = *ctx.last().unwrap() as usize;
                self.bigram_counts[prev * 256 + target as usize] += 1;
            }
        }

        // Best-snapshot tracking
        let mut best_avg_weights: Vec<i16> = vec![0i16; self.vocab_size * self.hidden_dim];
        let mut best_byte_binary: Vec<u64> = self.byte_binary.clone();
        let mut best_byte_counters: Vec<i8> = self.byte_counters.clone();
        let mut best_hidden_weights: Vec<u64> = if self.learn_hidden {
            self.hidden_weights.clone()
        } else {
            Vec::new()
        };
        let mut best_val_acc = 0.0f64;
        let mut best_epoch = 0usize;

        let mut indices: Vec<usize> = (0..n).collect();
        let mut scores = vec![0i32; self.vocab_size];
        let mut features = vec![0u64; self.feature_words];

        // Margin-based skip
        let use_margin_skip = self.margin_threshold > 0;
        let mut skip_flags: Vec<bool> = vec![false; n];

        // Fast RNG block
        const RNG_BLOCK_SIZE: usize = 65536;
        let mut rng_block = vec![0u64; RNG_BLOCK_SIZE];
        let mut rng_idx = 0usize;

        let mut hidden_threshold_counter = 0usize;
        let hidden_threshold_interval = 1000;
        let mut global_epoch = 0usize;

        for (stage_idx, &active_ctx) in stages.iter().enumerate() {
            let stage_epochs = if stage_idx == n_stages - 1 {
                // Last stage gets remaining epochs
                epochs - (n_stages - 1) * epochs_per_stage
            } else {
                epochs_per_stage
            };

            if verbose {
                println!("  --- Stage {}/{}: context={}, {} epochs ---",
                         stage_idx + 1, n_stages, active_ctx, stage_epochs);
            }

            // Compute how many feature words are active for this context length
            let active_fw = self.feature_words_for_context(active_ctx);

            for ep in 0..stage_epochs {
                rng.shuffle(&mut indices);
                let mut n_errors = 0usize;
                let mut n_skipped = 0usize;
                let enable_embed_learning = global_epoch >= 1;
                let enable_hidden_learning = self.learn_hidden && global_epoch >= 2;

                // Refill RNG block
                for v in rng_block.iter_mut() {
                    *v = rng.next_u64();
                }
                rng_idx = 0;

                for &idx in &indices {
                    if use_margin_skip && skip_flags[idx] {
                        n_skipped += 1;
                        continue;
                    }

                    // Use partial feature construction for earlier stages
                    if active_ctx < self.context_len {
                        // Zero the feature buffer first
                        for f in features.iter_mut() { *f = 0; }
                        self.construct_features_partial(&train_contexts[idx], active_ctx, &mut features);
                    } else {
                        self.construct_features(&train_contexts[idx], &mut features);
                    }

                    let hidden = if active_ctx < self.context_len {
                        self.hidden_forward_partial(&features, active_fw)
                    } else {
                        self.hidden_forward(&features)
                    };

                    self.score_current_into(&hidden, &mut scores);
                    let pred = argmax(&scores) as u8;

                    if pred != train_targets[idx] {
                        let target = train_targets[idx] as usize;
                        let pred_c = pred as usize;
                        n_errors += 1;

                        if use_margin_skip { skip_flags[idx] = false; }

                        let t_start = target * self.hidden_dim;
                        let p_start = pred_c * self.hidden_dim;
                        simd::update_weights_add_clip(
                            &mut self.output_flat[t_start..t_start + self.hidden_dim],
                            &hidden,
                            self.weight_clip,
                        );
                        simd::update_weights_sub_clip(
                            &mut self.output_flat[p_start..p_start + self.hidden_dim],
                            &hidden,
                            self.weight_clip,
                        );

                        if enable_embed_learning {
                            self.update_embeddings_fast(
                                &train_contexts[idx], &hidden, target, pred_c,
                                &rng_block, &mut rng_idx,
                            );
                        }

                        if enable_hidden_learning {
                            self.update_hidden_weights_fast(
                                &features, &hidden, target, pred_c,
                                &rng_block, &mut rng_idx,
                            );
                            hidden_threshold_counter += 1;
                            if hidden_threshold_counter >= hidden_threshold_interval {
                                self.threshold_hidden_weights();
                                hidden_threshold_counter = 0;
                            }
                        }
                    } else if use_margin_skip {
                        let target_score = scores[train_targets[idx] as usize];
                        let mut runner_up = i32::MIN;
                        for (c, &s) in scores.iter().enumerate() {
                            if c != train_targets[idx] as usize && s > runner_up {
                                runner_up = s;
                            }
                        }
                        skip_flags[idx] = (target_score - runner_up) >= self.margin_threshold;
                    }
                }

                // End-of-epoch bookkeeping
                for c in 0..self.vocab_size {
                    let start = c * self.hidden_dim;
                    simd::accumulate_i16_to_i32(
                        &self.output_flat[start..start + self.hidden_dim],
                        &mut self.output_sum_flat[start..start + self.hidden_dim],
                    );
                }
                self.n_steps += 1;
                self.recompute_avg_weights();

                if enable_embed_learning {
                    self.threshold_embeddings();
                    self.refresh_hot_cache();
                }
                if enable_hidden_learning {
                    self.threshold_hidden_weights();
                    hidden_threshold_counter = 0;
                }

                // Early stopping
                if has_val {
                    let val_ctx = val_contexts.unwrap();
                    let val_t = val_targets.unwrap();
                    let n_val_eval = val_ctx.len().min(5000);
                    let mut val_correct = 0usize;
                    for i in 0..n_val_eval {
                        self.construct_features(&val_ctx[i], &mut features);
                        let h = self.hidden_forward(&features);
                        self.score_averaged_into(&h, &mut scores);
                        if argmax(&scores) as u8 == val_t[i] {
                            val_correct += 1;
                        }
                    }
                    let val_acc = val_correct as f64 / n_val_eval as f64;
                    if val_acc > best_val_acc {
                        best_val_acc = val_acc;
                        best_epoch = global_epoch + 1;
                        best_avg_weights.copy_from_slice(&self.avg_weights);
                        best_byte_binary.copy_from_slice(&self.byte_binary);
                        best_byte_counters.copy_from_slice(&self.byte_counters);
                        if self.learn_hidden {
                            best_hidden_weights.copy_from_slice(&self.hidden_weights);
                        }
                    }
                }

                let should_eval = verbose && (ep == 0 || ep == stage_epochs - 1);
                if should_eval {
                    let eval_n = n.min(5000);
                    let mut correct = 0usize;
                    for i in 0..eval_n {
                        self.construct_features(&train_contexts[i], &mut features);
                        let h = self.hidden_forward(&features);
                        self.score_averaged_into(&h, &mut scores);
                        if argmax(&scores) as u8 == train_targets[i] {
                            correct += 1;
                        }
                    }
                    let acc = correct as f64 / eval_n as f64;
                    let err = n_errors as f64 / n as f64;
                    println!(
                        "    Epoch {}/{} (ctx={}): top1={:.2}% errors={:.1}% skip={} (best@{}={:.2}%)",
                        global_epoch + 1, epochs, active_ctx, acc * 100.0, err * 100.0,
                        n_skipped, best_epoch, best_val_acc * 100.0,
                    );
                }

                global_epoch += 1;
            }

            // Clear skip flags when context changes (features change)
            if stage_idx < n_stages - 1 {
                for f in skip_flags.iter_mut() { *f = false; }
            }
        }

        // Restore best snapshot
        self.avg_weights.copy_from_slice(&best_avg_weights);
        self.byte_binary.copy_from_slice(&best_byte_binary);
        self.byte_counters.copy_from_slice(&best_byte_counters);
        if self.learn_hidden {
            self.hidden_weights.copy_from_slice(&best_hidden_weights);
        }
        self.refresh_rotated_embeds();
        self.refresh_hot_cache();

        if verbose {
            println!("    Progressive training complete. Restored best from epoch {} (acc={:.2}%)",
                     best_epoch, best_val_acc * 100.0);
        }

        if self.learn_cascade {
            self.train_cascade(train_contexts, train_targets, val_contexts, val_targets, epochs.min(10), rng, verbose);
        }
    }

    /// Phase 12c: Train a second-stage cascade model on errors from stage 1.
    fn train_cascade(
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
        let chd = self.cascade_hidden_dim;

        if verbose {
            println!("    Training cascade stage 2 ({} hidden neurons, {} epochs)...", chd, epochs);
        }

        // Collect error patterns: for each training sample, compute hidden activations
        // and check if stage 1 gets it wrong. The cascade sees the same hidden activations
        // but trains a smaller model focused on correcting errors.
        // We reuse the first cascade_hidden_dim neurons from the main hidden layer.

        let mut best_cascade_avg: Vec<i16> = vec![0i16; self.vocab_size * chd];
        let mut best_val_acc = 0.0f64;
        let mut best_epoch = 0usize;

        let mut indices: Vec<usize> = (0..n).collect();
        let mut scores = vec![0i32; self.vocab_size];
        let mut cascade_scores = vec![0i32; self.vocab_size];
        let mut combined = vec![0i32; self.vocab_size];
        let mut features = vec![0u64; self.feature_words];

        for epoch in 0..epochs {
            rng.shuffle(&mut indices);
            let mut n_errors = 0usize;

            for &idx in &indices {
                self.construct_features(&train_contexts[idx], &mut features);
                let hidden = self.hidden_forward(&features);

                // Stage 1 scores
                self.score_averaged_into(&hidden, &mut scores);

                // Stage 2 scores (using first chd neurons)
                for c in 0..self.vocab_size {
                    let start = c * chd;
                    cascade_scores[c] = simd::dot_i8_i16(&hidden[..chd], &self.cascade_output_flat[start..start + chd]);
                }

                // Combined scores
                for c in 0..self.vocab_size {
                    combined[c] = scores[c] + cascade_scores[c];
                }

                let pred = argmax(&combined) as u8;
                if pred != train_targets[idx] {
                    let target = train_targets[idx] as usize;
                    let pred_c = pred as usize;
                    n_errors += 1;

                    // Only update cascade weights
                    let t_start = target * chd;
                    let p_start = pred_c * chd;
                    simd::update_weights_add_clip(
                        &mut self.cascade_output_flat[t_start..t_start + chd],
                        &hidden[..chd],
                        self.weight_clip,
                    );
                    simd::update_weights_sub_clip(
                        &mut self.cascade_output_flat[p_start..p_start + chd],
                        &hidden[..chd],
                        self.weight_clip,
                    );
                }
            }

            // Accumulate for cascade averaging
            for c in 0..self.vocab_size {
                let start = c * chd;
                simd::accumulate_i16_to_i32(
                    &self.cascade_output_flat[start..start + chd],
                    &mut self.cascade_output_sum_flat[start..start + chd],
                );
            }
            self.cascade_n_steps += 1;

            // Recompute cascade averaged weights
            if self.cascade_n_steps > 0 {
                let ns = self.cascade_n_steps as i32;
                for i in 0..self.cascade_avg_weights.len() {
                    self.cascade_avg_weights[i] = (self.cascade_output_sum_flat[i] / ns) as i16;
                }
            }

            // Early stopping on validation
            if val_contexts.is_some() && val_targets.is_some() {
                let val_ctx = val_contexts.unwrap();
                let val_t = val_targets.unwrap();
                let n_val_eval = val_ctx.len().min(5000);
                let mut val_correct = 0usize;
                for i in 0..n_val_eval {
                    self.construct_features(&val_ctx[i], &mut features);
                    let h = self.hidden_forward(&features);
                    self.score_averaged_into(&h, &mut scores);
                    for c in 0..self.vocab_size {
                        let start = c * chd;
                        cascade_scores[c] = simd::dot_i8_i16(&h[..chd], &self.cascade_avg_weights[start..start + chd]);
                    }
                    for c in 0..self.vocab_size {
                        combined[c] = scores[c] + cascade_scores[c];
                    }
                    if argmax(&combined) as u8 == val_t[i] {
                        val_correct += 1;
                    }
                }
                let val_acc = val_correct as f64 / n_val_eval as f64;
                if val_acc > best_val_acc {
                    best_val_acc = val_acc;
                    best_epoch = epoch + 1;
                    best_cascade_avg.copy_from_slice(&self.cascade_avg_weights);
                }
            } else {
                // Use training accuracy
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                for i in 0..eval_n {
                    self.construct_features(&train_contexts[i], &mut features);
                    let h = self.hidden_forward(&features);
                    self.score_averaged_into(&h, &mut scores);
                    for c in 0..self.vocab_size {
                        let start = c * chd;
                        cascade_scores[c] = simd::dot_i8_i16(&h[..chd], &self.cascade_avg_weights[start..start + chd]);
                    }
                    for c in 0..self.vocab_size {
                        combined[c] = scores[c] + cascade_scores[c];
                    }
                    if argmax(&combined) as u8 == train_targets[i] {
                        correct += 1;
                    }
                }
                let train_acc = correct as f64 / eval_n as f64;
                if train_acc > best_val_acc {
                    best_val_acc = train_acc;
                    best_epoch = epoch + 1;
                    best_cascade_avg.copy_from_slice(&self.cascade_avg_weights);
                }
            }

            if verbose && (epoch == 0 || epoch == epochs - 1 || (epoch + 1) % 5 == 0) {
                let err = n_errors as f64 / n as f64;
                println!(
                    "  Cascade {}/{}: errors={:.1}% (best@{}={:.2}%)",
                    epoch + 1, epochs, err * 100.0, best_epoch, best_val_acc * 100.0,
                );
            }
        }

        self.cascade_avg_weights.copy_from_slice(&best_cascade_avg);
        if verbose {
            println!("    Cascade: restored best from epoch {} (acc={:.2}%)", best_epoch, best_val_acc * 100.0);
        }
    }

    /// Score with cascade (stage 1 + stage 2) if enabled.
    fn score_full(&self, hidden: &[i8], scores: &mut [i32]) {
        self.score_averaged_into(hidden, scores);
        if self.learn_cascade && self.cascade_n_steps > 0 {
            let chd = self.cascade_hidden_dim;
            for c in 0..self.vocab_size {
                let start = c * chd;
                scores[c] += simd::dot_i8_i16(&hidden[..chd], &self.cascade_avg_weights[start..start + chd]);
            }
        }
    }

    pub fn evaluate(&self, contexts: &[Vec<u8>], targets: &[u8]) -> (f64, f64) {
        let mut correct = 0usize;
        let mut top5 = 0usize;
        let n = contexts.len();
        let mut scores = vec![0i32; self.vocab_size];
        let mut features = vec![0u64; self.feature_words];
        for i in 0..n {
            self.construct_features(&contexts[i], &mut features);
            let hidden = self.hidden_forward(&features);
            self.score_full(&hidden, &mut scores);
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
            let hidden = self.hidden_forward(&features);
            self.score_full(&hidden, &mut scores);
            total_bpb += stats::bpb_from_scores(&scores, targets[i] as usize);
        }
        total_bpb / n as f64
    }

    pub fn generate(&self, seed_context: &[u8], n_bytes: usize) -> Vec<u8> {
        let mut context: Vec<u8> = seed_context.to_vec();
        let mut output = Vec::with_capacity(n_bytes);
        for _ in 0..n_bytes {
            let ctx_slice = if context.len() >= self.context_len {
                &context[context.len() - self.context_len..]
            } else {
                let mut padded = vec![b' '; self.context_len];
                let start = self.context_len - context.len();
                padded[start..].copy_from_slice(&context);
                output.push(self.predict(&padded));
                context.push(*output.last().unwrap());
                continue;
            };
            let next_byte = self.predict(ctx_slice);
            output.push(next_byte);
            context.push(next_byte);
        }
        output
    }

    pub fn generate_sampled(&self, seed_context: &[u8], n_bytes: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
        let mut context: Vec<u8> = seed_context.to_vec();
        let mut output = Vec::with_capacity(n_bytes);
        let mut scores = vec![0i32; self.vocab_size];
        let mut features = vec![0u64; self.feature_words];
        for _ in 0..n_bytes {
            let ctx_slice = if context.len() >= self.context_len {
                &context[context.len() - self.context_len..]
            } else {
                let mut padded = vec![b' '; self.context_len];
                let start = self.context_len - context.len();
                padded[start..].copy_from_slice(&context);
                self.construct_features(&padded, &mut features);
                let hidden = self.hidden_forward(&features);
                self.score_full(&hidden, &mut scores);
                if self.interpolate_lambda > 0 {
                    self.apply_bigram_interpolation(&padded, &mut scores);
                }
                let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
                output.push(next);
                context.push(next);
                continue;
            };
            self.construct_features(ctx_slice, &mut features);
            let hidden = self.hidden_forward(&features);
            self.score_full(&hidden, &mut scores);
            if self.interpolate_lambda > 0 {
                self.apply_bigram_interpolation(ctx_slice, &mut scores);
            }
            let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
            output.push(next);
            context.push(next);
        }
        output
    }

    /// Apply bigram count interpolation to scores (Phase 12c).
    fn apply_bigram_interpolation(&self, context: &[u8], scores: &mut [i32]) {
        let prev = *context.last().unwrap() as usize;
        for c in 0..self.vocab_size {
            let bigram_score = self.bigram_counts[prev * 256 + c] as i32;
            scores[c] += self.interpolate_lambda * bigram_score;
        }
    }

    pub fn param_count(&self) -> usize {
        let embed = self.vocab_size * self.embed_dim; // i8 counters
        let pos = self.context_len * self.embed_dim; // binary
        let recency = 4 * self.vocab_size * self.recency_words * 64; // binary
        let hidden = self.hidden_dim * self.feature_bits; // binary
        let output = self.vocab_size * self.hidden_dim; // i16
        let cascade = if self.learn_cascade { self.vocab_size * self.cascade_hidden_dim } else { 0 };
        embed + pos + recency + hidden + output + cascade
    }

    pub fn memory_bytes(&self) -> usize {
        let embed_counters = self.vocab_size * self.embed_dim; // i8
        let embed_binary = self.vocab_size * self.embed_words * 8; // u64
        let pos = self.context_len * self.embed_words * 8; // u64
        let rotated = 2 * self.vocab_size * self.embed_words * 8; // 2 rotation tables
        let recency = 4 * self.vocab_size * self.recency_words * 8; // u64
        let hidden_w = self.hidden_dim * self.feature_words * 8; // u64
        let hidden_t = self.hidden_dim * 4; // i32
        let hidden_c = if self.learn_hidden { self.n_learn_hidden * self.feature_words * 64 } else { 0 }; // i8
        let output = self.vocab_size * self.hidden_dim * 2; // i16
        let output_sum = self.vocab_size * self.hidden_dim * 4; // i32
        let cascade = if self.learn_cascade {
            self.vocab_size * self.cascade_hidden_dim * (2 + 4 + 2)
        } else {
            0
        };
        let bigram = if self.interpolate_lambda > 0 { 256 * 256 * 4 } else { 0 };
        embed_counters + embed_binary + pos + rotated + recency + hidden_w + hidden_t + hidden_c + output + output_sum + cascade + bigram
    }
}
