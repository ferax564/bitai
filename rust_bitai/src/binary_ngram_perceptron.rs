/// N-gram Feature Perceptron Language Model (Phase 14)
///
/// Key insight: Replace random binary projections with structured n-gram features.
/// The averaged binary perceptron is a proven integer-only learner — it just needs
/// actual linguistic signal instead of random noise.
///
/// Features (all binary, packed as u64 words):
///   1. Position-dependent byte identity: one-hot encoding of last K context bytes
///      → K × 256 bits (captures position-dependent byte frequencies)
///   2. Hashed bigrams: hash(byte_i, byte_{i+1}) mapped to feature bits
///      → H bits (captures consecutive byte patterns like "th", "he", "in")
///   3. Hashed skip-bigrams: hash(byte_{-1}, byte_{-k}) for various k
///      → H bits (captures longer-range dependencies)
///
/// Per-bit i16 weights: one weight per feature bit per output class.
/// Training: Averaged perceptron — iterate over set bits, promote/demote.
/// All operations: integer compare, add/sub, bit scan — zero floating point.

use crate::rng::Rng;
use crate::stats;

/// Classify a byte into 8 binary features.
/// Bit 0: vowel, Bit 1: consonant, Bit 2: uppercase, Bit 3: lowercase,
/// Bit 4: digit, Bit 5: punctuation, Bit 6: whitespace, Bit 7: alpha
#[inline]
fn char_class(byte: u8) -> u8 {
    let flags;
    match byte {
        b'a'|b'e'|b'i'|b'o'|b'u' => flags = 0x01 | 0x08 | 0x80, // vowel + lowercase + alpha
        b'A'|b'E'|b'I'|b'O'|b'U' => flags = 0x01 | 0x04 | 0x80, // vowel + uppercase + alpha
        b'a'..=b'z' => flags = 0x02 | 0x08 | 0x80,               // consonant + lowercase + alpha
        b'A'..=b'Z' => flags = 0x02 | 0x04 | 0x80,               // consonant + uppercase + alpha
        b'0'..=b'9' => flags = 0x10,                              // digit
        b' ' | b'\t' | b'\n' | b'\r' => flags = 0x40,             // whitespace
        _ => flags = 0x20,                                         // punctuation/other
    }
    flags
}

pub struct NgramPerceptronLm {
    context_len: usize,
    vocab_size: usize,

    // Feature dimensions (configurable via constructor)
    n_positions: usize,     // number of recent positions for one-hot features
    pos_bits: usize,        // n_positions * 256
    bigram_bits: usize,     // hashed bigram feature bits
    skip_bits: usize,       // hashed skip-bigram feature bits
    trigram_bits: usize,    // hashed trigram feature bits (0 = disabled)
    char_class_bits: usize, // character class feature bits (always 64 = 8 pos × 8 classes)
    fourgram_bits: usize,   // hashed 4-gram feature bits (0 = disabled)
    fivegram_bits: usize,   // hashed 5-gram feature bits (0 = disabled)
    conjunction_bits: usize, // hashed cross-channel conjunction features (0 = disabled)
    quad_bits: usize,        // hashed quadratic (position×ngram) cross features (0 = disabled)
    total_bits: usize,      // pos + bigram + skip + trigram + char_class + fourgram + fivegram + conjunction
    total_words: usize,     // total_bits / 64

    // ELM hidden layer (optional, 0 = disabled = pure perceptron)
    hidden_dim: usize,             // number of hidden neurons (e.g., 2048)
    hidden_words: usize,           // hidden_dim / 64
    hidden_weights: Vec<u64>,      // [hidden_dim × total_words] random binary weights
    hidden_thresholds: Vec<u32>,   // [hidden_dim] threshold for each neuron

    // Output perceptron dimensions: hidden_dim when ELM enabled, total_bits otherwise
    output_bits: usize,

    // Per-bit perceptron weights: vocab_size × output_bits i16 values
    weights: Vec<i16>,
    // Counter-weighted delta accumulator for averaged perceptron:
    // cached[c*ob+bit] = Σ (delta_i × step_counter_at_update_i)
    // Averaged weight = w_final - cached / step_counter
    cached: Vec<i64>,
    step_counter: u64,
    // Optional integer-only adaptive scaling state (AdaGrad-like decay via bit shifts).
    adaptive_enable: bool,
    adaptive_shared_by_feature: bool, // true => one accumulator per feature bit (shared across classes/tables)
    adaptive_gain_shift: usize,      // base gain = 2^gain_shift
    adaptive_max_decay_shift: usize, // cap for sqrt-like decay shift
    adaptive_state: Vec<u32>,        // [vocab_size × output_bits]

    // MIRA margin target: 0 = standard perceptron, >0 = MIRA with target margin
    margin_target: i32,

    // Bigram counts for score blending (optional)
    bigram_counts: [[u32; 256]; 256],
    bigram_blend: i32, // 0 = pure neural, >0 = blend strength

    // Best snapshot for early stopping
    best_weights: Vec<i16>,
    best_cached: Vec<i64>,
    best_step_counter: u64,
    best_val_acc: f64,
    best_epoch: usize,

    // PAQ-style context mixing: specialist perceptrons per previous byte
    // Each specialist operates on reduced features (just pos_bits) for memory efficiency
    n_specialists: usize,              // 0 = disabled, up to 256
    specialist_output_bits: usize,     // = pos_bits (reduced feature width for specialists)
    specialist_weights: Vec<i16>,      // [n_specialists × vocab_size × specialist_output_bits]
    specialist_cached: Vec<i64>,       // [n_specialists × vocab_size × specialist_output_bits]
    specialist_step_counters: Vec<u64>,// [n_specialists]
    specialist_best_weights: Vec<i16>,
    specialist_best_cached: Vec<i64>,
    specialist_best_step_counters: Vec<u64>,
    specialist_adaptive_state: Vec<u32>,

    // Gated weight selection: context bits select which weight table to use
    n_gates: usize,                    // number of gating bits (0 = disabled, 4-8 typical)
    gate_tables: usize,                // 2^n_gates (number of weight tables)
    gated_weights: Vec<i16>,           // [gate_tables × vocab_size × output_bits]
    gated_cached: Vec<i64>,            // [gate_tables × vocab_size × output_bits]
    gated_step_counters: Vec<u64>,     // [gate_tables]
    gated_best_weights: Vec<i16>,
    gated_best_cached: Vec<i64>,
    gated_best_step_counters: Vec<u64>,
    gated_adaptive_state: Vec<u32>,

    // Error-correcting cascade: second-stage perceptron on model 1's errors
    // Input = same features + 512 bits (top-1 + top-2 prediction one-hot encoding)
    cascade_enable: bool,
    cascade_output_bits: usize,        // output_bits + 512 (meta-features from model 1)
    cascade_weights: Vec<i16>,         // [vocab_size × cascade_output_bits]
    cascade_cached: Vec<i64>,
    cascade_step_counter: u64,
    cascade_best_weights: Vec<i16>,
    cascade_best_cached: Vec<i64>,
    cascade_best_step_counter: u64,
    cascade_best_val_acc: f64,
    cascade_best_epoch: usize,
    cascade_trained: bool,             // true after train_cascade() completes

    // Bonsai 2.5-inspired Ternary g128 quantized inference weights & fair ColMajor i16 baseline
    quantized_ternary: Option<crate::int_wht::TernaryG128ColumnMatrix>,
    col_major_i16: Option<crate::int_wht::ColMajorI16Matrix>,
}

impl NgramPerceptronLm {
    pub fn new(
        context_len: usize,
        n_positions: usize,       // default 8
        bigram_hash_bits: usize,  // default 4096
        skip_hash_bits: usize,    // default 2048
        trigram_hash_bits: usize, // default 0 (disabled)
        fourgram_hash_bits: usize, // default 0 (disabled)
        fivegram_hash_bits: usize, // default 0 (disabled)
        bigram_blend: i32,
        margin_target: i32,       // 0 = standard perceptron, >0 = MIRA with target margin
        hidden_dim: usize,        // 0 = pure perceptron, >0 = ELM hidden layer
        n_specialists: usize,     // 0 = disabled, up to 256 (PAQ-style context mixing)
        conjunction_bits: usize,  // 0 = disabled, hashed cross-channel conjunction features
        n_gates: usize,          // 0 = disabled, 4-8 = gating bits for piecewise-linear
        adaptive_enable: bool,    // false = perceptron/MIRA as-is, true = integer adaptive scaling
        adaptive_shared_by_feature: bool, // true => reduce state to per-feature accumulators
        adaptive_gain_shift: usize,      // gain = 2^shift (default 1 => 2x at low counts)
        adaptive_max_decay_shift: usize, // cap decay shift from adaptive state (default 6)
        cascade_enable: bool,            // false = no cascade, true = train second-stage error corrector
        quad_bits: usize,                // 0 = disabled, >0 = hashed position×ngram cross features
    ) -> Self {
        let vocab_size = 256;
        let pos_bits = n_positions * 256;
        // Round up to multiples of 64 for u64 packing
        let bigram_bits = (bigram_hash_bits + 63) / 64 * 64;
        let skip_bits = (skip_hash_bits + 63) / 64 * 64;
        let trigram_bits = (trigram_hash_bits + 63) / 64 * 64;
        let fourgram_bits = (fourgram_hash_bits + 63) / 64 * 64;
        let fivegram_bits = (fivegram_hash_bits + 63) / 64 * 64;
        let conjunction_bits = (conjunction_bits + 63) / 64 * 64;
        let quad_bits = (quad_bits + 63) / 64 * 64;
        let char_class_bits = 64; // 8 positions × 8 class bits, always 64 (already multiple of 64)
        let total_bits = pos_bits + bigram_bits + skip_bits + trigram_bits + char_class_bits + fourgram_bits + fivegram_bits + conjunction_bits;
        let total_words = total_bits / 64;

        assert!(total_bits % 64 == 0, "total_bits must be a multiple of 64 (got {})", total_bits);

        // ELM hidden layer: round up to multiple of 64
        let hidden_dim = (hidden_dim + 63) / 64 * 64;
        let hidden_words = if hidden_dim > 0 { hidden_dim / 64 } else { 0 };

        // Generate random hidden weights from a deterministic seed
        let (hidden_weights, hidden_thresholds) = if hidden_dim > 0 {
            let mut rng = Rng::new(0xDEAD_BEEF_CAFE_1234);
            let input_words = total_words;
            let hw: Vec<u64> = (0..hidden_dim * input_words)
                .map(|_| rng.next_u64())
                .collect();
            let base_threshold = (total_bits / 2) as u32;
            let ht: Vec<u32> = (0..hidden_dim)
                .map(|_| {
                    let noise = (rng.next_u64() % 21) as i32 - 10; // [-10, 10]
                    (base_threshold as i32 + noise).max(0) as u32
                })
                .collect();
            (hw, ht)
        } else {
            (Vec::new(), Vec::new())
        };

        // Output perceptron operates on hidden_dim bits (ELM) or total_bits + quad_bits (pure perceptron)
        let output_bits = if hidden_dim > 0 { hidden_dim } else { total_bits + quad_bits };

        // Per-bit weights: one i16 per output bit per output class
        let n_weights = vocab_size * output_bits;

        // PAQ-style specialist perceptrons: one per previous-byte context
        let specialist_output_bits = pos_bits;  // specialists use only position features
        let spec_size = if n_specialists > 0 {
            n_specialists * vocab_size * specialist_output_bits
        } else { 0 };

        // Gated weight selection: context bits select which weight table to use
        let gate_tables = if n_gates > 0 { 1usize << n_gates } else { 0 };
        let gate_size = if gate_tables > 0 {
            gate_tables * vocab_size * output_bits
        } else { 0 };
        let adaptive_size = if adaptive_enable {
            if adaptive_shared_by_feature { output_bits } else { n_weights }
        } else { 0 };
        let specialist_adaptive_size = if adaptive_enable {
            if adaptive_shared_by_feature { specialist_output_bits } else { spec_size }
        } else { 0 };
        let gated_adaptive_size = if adaptive_enable {
            if adaptive_shared_by_feature { output_bits } else { gate_size }
        } else { 0 };

        // Cascade: output_bits + 512 meta-features (top-1 one-hot + top-2 one-hot)
        let cascade_output_bits = if cascade_enable {
            let raw = output_bits + 512;
            (raw + 63) / 64 * 64 // round up to multiple of 64
        } else { 0 };
        let cascade_n_weights = if cascade_enable { vocab_size * cascade_output_bits } else { 0 };

        NgramPerceptronLm {
            context_len,
            vocab_size,
            n_positions,
            pos_bits,
            bigram_bits,
            skip_bits,
            trigram_bits,
            char_class_bits,
            fourgram_bits,
            fivegram_bits,
            conjunction_bits,
            quad_bits,
            total_bits,
            total_words,
            hidden_dim,
            hidden_words,
            hidden_weights,
            hidden_thresholds,
            output_bits,
            weights: vec![0i16; n_weights],
            cached: vec![0i64; n_weights],
            step_counter: 0,
            adaptive_enable,
            adaptive_shared_by_feature,
            adaptive_gain_shift,
            adaptive_max_decay_shift,
            adaptive_state: vec![0u32; adaptive_size],
            margin_target,
            bigram_counts: [[0u32; 256]; 256],
            bigram_blend,
            best_weights: vec![0i16; n_weights],
            best_cached: vec![0i64; n_weights],
            best_step_counter: 0,
            best_val_acc: 0.0,
            best_epoch: 0,
            n_specialists,
            specialist_output_bits,
            specialist_weights: vec![0i16; spec_size],
            specialist_cached: vec![0i64; spec_size],
            specialist_step_counters: vec![0u64; n_specialists],
            specialist_best_weights: vec![0i16; spec_size],
            specialist_best_cached: vec![0i64; spec_size],
            specialist_best_step_counters: vec![0u64; n_specialists],
            specialist_adaptive_state: vec![0u32; specialist_adaptive_size],
            n_gates,
            gate_tables,
            gated_weights: vec![0i16; gate_size],
            gated_cached: vec![0i64; gate_size],
            gated_step_counters: vec![0u64; gate_tables],
            gated_best_weights: vec![0i16; gate_size],
            gated_best_cached: vec![0i64; gate_size],
            gated_best_step_counters: vec![0u64; gate_tables],
            gated_adaptive_state: vec![0u32; gated_adaptive_size],
            cascade_enable,
            cascade_output_bits,
            cascade_weights: vec![0i16; cascade_n_weights],
            cascade_cached: vec![0i64; cascade_n_weights],
            cascade_step_counter: 0,
            cascade_best_weights: vec![0i16; cascade_n_weights],
            cascade_best_cached: vec![0i64; cascade_n_weights],
            cascade_best_step_counter: 0,
            cascade_best_val_acc: 0.0,
            cascade_best_epoch: 0,
            cascade_trained: false,
            quantized_ternary: None,
            col_major_i16: None,
        }
    }

    /// Extract n-gram features from context into a binary vector (packed u64).
    #[inline]
    pub fn extract_features(&self, context: &[u8], features: &mut [u64]) {
        // Clear features
        for w in features.iter_mut() {
            *w = 0;
        }

        let ctx_len = context.len();

        // === Feature 1: Position-dependent byte identity (one-hot) ===
        for p in 0..self.n_positions {
            if p >= ctx_len {
                break;
            }
            let pos_from_end = ctx_len - 1 - p;
            let byte_val = context[pos_from_end] as usize;
            let bit_idx = p * 256 + byte_val;
            let word_idx = bit_idx / 64;
            let bit_off = bit_idx % 64;
            features[word_idx] |= 1u64 << bit_off;
        }

        // === Feature 2: Hashed consecutive bigrams ===
        let bigram_offset = self.pos_bits;
        let n_bigram_positions = 16.min(ctx_len.saturating_sub(1));
        for p in 0..n_bigram_positions {
            let pos = ctx_len - 1 - p;
            if pos == 0 { break; }
            let b1 = context[pos - 1] as u64;
            let b2 = context[pos] as u64;
            let h1 = ((b1.wrapping_mul(257) ^ b2.wrapping_mul(1031))
                       .wrapping_add(p as u64 * 7919)) as usize % self.bigram_bits;
            let h2 = ((b1.wrapping_mul(1999) ^ b2.wrapping_mul(4001))
                       .wrapping_add(p as u64 * 3571)) as usize % self.bigram_bits;
            let bit1 = bigram_offset + h1;
            features[bit1 / 64] |= 1u64 << (bit1 % 64);
            let bit2 = bigram_offset + h2;
            features[bit2 / 64] |= 1u64 << (bit2 % 64);
        }

        // === Feature 3: Hashed skip-bigrams ===
        let skip_offset = bigram_offset + self.bigram_bits;
        let last_byte = context[ctx_len - 1] as u64;
        let skip_distances = [2, 3, 5, 7, 11, 13, 17, 23];
        for &skip in &skip_distances {
            if skip >= ctx_len { continue; }
            let distant_byte = context[ctx_len - 1 - skip] as u64;
            let h = ((last_byte.wrapping_mul(6271) ^ distant_byte.wrapping_mul(8191))
                     .wrapping_add(skip as u64 * 12289)) as usize % self.skip_bits;
            let bit = skip_offset + h;
            features[bit / 64] |= 1u64 << (bit % 64);
        }

        // === Feature 4: Hashed consecutive trigrams ===
        if self.trigram_bits > 0 {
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
                          .wrapping_add(p as u64 * 6271) as usize % self.trigram_bits;
                let h2 = (b0.wrapping_mul(65537) ^ b1.wrapping_mul(2039) ^ b2.wrapping_mul(4099))
                          .wrapping_add(p as u64 * 12289) as usize % self.trigram_bits;
                let bit1 = trigram_offset + h1;
                features[bit1 / 64] |= 1u64 << (bit1 % 64);
                let bit2 = trigram_offset + h2;
                features[bit2 / 64] |= 1u64 << (bit2 % 64);
            }
        }

        // === Feature 5: Character class features (8 positions × 8 class bits = 64 bits) ===
        // Cumulative offset: trigram_bits is 0 when disabled, so this always works
        let char_class_offset = skip_offset + self.skip_bits + self.trigram_bits;
        for p in 0..8.min(ctx_len) {
            let pos = ctx_len - 1 - p;
            let cc = char_class(context[pos]);
            let bit_base = char_class_offset + p * 8;
            for bit in 0..8u8 {
                if cc & (1u8 << bit) != 0 {
                    let idx = bit_base + bit as usize;
                    features[idx / 64] |= 1u64 << (idx % 64);
                }
            }
        }

        // === Feature 6: Hashed 4-grams ===
        if self.fourgram_bits > 0 {
            let fourgram_offset = char_class_offset + self.char_class_bits;
            let n_fourgram = 12.min(ctx_len.saturating_sub(3));
            for p in 0..n_fourgram {
                let pos = ctx_len - 1 - p;
                if pos < 3 { break; }
                let b0 = context[pos - 3] as u64;
                let b1 = context[pos - 2] as u64;
                let b2 = context[pos - 1] as u64;
                let b3 = context[pos] as u64;
                let h = (b0.wrapping_mul(131) ^ b1.wrapping_mul(8191)
                         ^ b2.wrapping_mul(524287) ^ b3.wrapping_mul(6291469))
                        .wrapping_add(p as u64 * 1048583) as usize % self.fourgram_bits;
                let bit = fourgram_offset + h;
                features[bit / 64] |= 1u64 << (bit % 64);
                // Second hash for collision resistance
                let h2 = (b0.wrapping_mul(65537) ^ b1.wrapping_mul(2039)
                          ^ b2.wrapping_mul(4099) ^ b3.wrapping_mul(7340033))
                         .wrapping_add(p as u64 * 3145739) as usize % self.fourgram_bits;
                let bit2 = fourgram_offset + h2;
                features[bit2 / 64] |= 1u64 << (bit2 % 64);
            }
        }

        // === Feature 7: Hashed 5-grams ===
        if self.fivegram_bits > 0 {
            // Cumulative offset: fourgram_bits is 0 when disabled, so this always works
            let fivegram_offset = char_class_offset + self.char_class_bits + self.fourgram_bits;
            let n_fivegram = 8.min(ctx_len.saturating_sub(4));
            for p in 0..n_fivegram {
                let pos = ctx_len - 1 - p;
                if pos < 4 { break; }
                let b0 = context[pos - 4] as u64;
                let b1 = context[pos - 3] as u64;
                let b2 = context[pos - 2] as u64;
                let b3 = context[pos - 1] as u64;
                let b4 = context[pos] as u64;
                let h = (b0.wrapping_mul(131) ^ b1.wrapping_mul(8191)
                         ^ b2.wrapping_mul(524287) ^ b3.wrapping_mul(6291469)
                         ^ b4.wrapping_mul(104729))
                        .wrapping_add(p as u64 * 15485867) as usize % self.fivegram_bits;
                let bit = fivegram_offset + h;
                features[bit / 64] |= 1u64 << (bit % 64);
            }
        }

        // === Feature 8: Byte-value conjunctions ===
        // Hash combinations of (position, byte, byte_at_another_position) to capture
        // pairwise interactions the linear perceptron cannot learn.
        // E.g., "byte 't' at pos -1 AND byte 'h' at pos -2" → specific conjunction bit
        if self.conjunction_bits > 0 {
            let conj_offset = self.total_bits - self.conjunction_bits;

            // Conjunction type 1: (pos_i, byte_i, byte_{i-1}) for last 8 positions
            // This captures "what byte follows what byte at this position"
            let n_conj1 = 8.min(ctx_len.saturating_sub(1));
            for p in 0..n_conj1 {
                let pos = ctx_len - 1 - p;
                if pos == 0 { break; }
                let b0 = context[pos] as u64;
                let b1 = context[pos - 1] as u64;
                let h = (b0.wrapping_mul(257) ^ b1.wrapping_mul(65537) ^ (p as u64).wrapping_mul(131071)) as usize
                    % self.conjunction_bits;
                let bit = conj_offset + h;
                features[bit / 64] |= 1u64 << (bit % 64);
            }

            // Conjunction type 2: (byte_{-1}, byte_{-1-skip}, char_class_{-1})
            // Combines last byte identity with distant byte AND character class
            let last = context[ctx_len - 1] as u64;
            let cc_last = char_class(context[ctx_len - 1]) as u64;
            let skips = [2u64, 3, 5, 8, 13];
            for &skip in &skips {
                if (skip as usize) >= ctx_len { continue; }
                let distant = context[ctx_len - 1 - skip as usize] as u64;
                let h = (last.wrapping_mul(6271) ^ distant.wrapping_mul(524287)
                         ^ cc_last.wrapping_mul(8191) ^ skip.wrapping_mul(131071)) as usize
                    % self.conjunction_bits;
                let bit = conj_offset + h;
                features[bit / 64] |= 1u64 << (bit % 64);
            }

            // Conjunction type 3: (bigram_{-1,-2}, char_class_{-2})
            // What bigram we have AND what type of character preceded it
            if ctx_len >= 3 {
                let b_2 = context[ctx_len - 3] as u64;
                let b_1 = context[ctx_len - 2] as u64;
                let b0 = context[ctx_len - 1] as u64;
                let cc_2 = char_class(context[ctx_len - 3]) as u64;
                let h = (b0.wrapping_mul(257) ^ b_1.wrapping_mul(1031) ^ b_2.wrapping_mul(4099)
                         ^ cc_2.wrapping_mul(65537)) as usize
                    % self.conjunction_bits;
                let bit = conj_offset + h;
                features[bit / 64] |= 1u64 << (bit % 64);
            }
        }
    }

    /// Collect set bits from just the position features (for specialist scoring).
    /// Specialists only use the first `specialist_output_bits` bits of the feature vector.
    #[inline]
    fn collect_specialist_set_bits(features: &[u64], specialist_output_bits: usize, out: &mut Vec<usize>) {
        out.clear();
        let n_words = specialist_output_bits / 64;
        for (w, &word) in features.iter().take(n_words).enumerate() {
            if word == 0 { continue; }
            let base = w * 64;
            let mut bits = word;
            while bits != 0 {
                let lsb = bits.trailing_zeros() as usize;
                out.push(base + lsb);
                bits &= bits - 1;
            }
        }
    }

    /// Compute a gating index from context (K bits -> 2^K tables).
    /// Uses character class info from the last 2 bytes to derive a discriminative index.
    #[inline]
    fn compute_gate_index(&self, context: &[u8]) -> usize {
        if self.n_gates == 0 { return 0; }
        let len = context.len();
        let b0 = if len >= 1 { context[len - 1] } else { b' ' };
        let b1 = if len >= 2 { context[len - 2] } else { b' ' };

        let cc0 = char_class(b0);
        let cc1 = char_class(b1);

        // Extract discriminative bits: vowel(0), consonant(1), whitespace(6)
        let gate0 = ((cc0 & 0x01) | ((cc0 >> 1) & 0x02) | ((cc0 >> 4) & 0x04)) as usize;
        let gate1 = ((cc1 & 0x01) | ((cc1 >> 1) & 0x02) | ((cc1 >> 4) & 0x04)) as usize;

        let raw = gate0 | (gate1 << 3); // 6 bits max
        raw & (self.gate_tables - 1) // mask to actual number of tables
    }

    /// Collect indices of all set bits in the feature vector.
    /// Returns a small vec (typically 20-40 entries for sparse features).
    #[inline]
    fn collect_set_bits(features: &[u64], out: &mut Vec<usize>) {
        out.clear();
        for (w, &word) in features.iter().enumerate() {
            if word == 0 { continue; }
            let base = w * 64;
            let mut bits = word;
            while bits != 0 {
                let lsb = bits.trailing_zeros() as usize;
                out.push(base + lsb);
                bits &= bits - 1; // clear lowest set bit
            }
        }
    }

    /// Append quadratic (position × non-position) cross features to set_bits.
    /// For each active position feature (index < pos_bits) and each active
    /// non-position feature (index >= pos_bits), hash the pair into
    /// [total_bits, total_bits + quad_bits).
    fn add_quad_features(&self, set_bits: &mut Vec<usize>) {
        if self.quad_bits == 0 { return; }
        let n_base = set_bits.len();
        // Position features have indices < pos_bits; set_bits is sorted by
        // collect_set_bits, so position features come first.
        let mut n_pos = 0;
        while n_pos < n_base && set_bits[n_pos] < self.pos_bits {
            n_pos += 1;
        }
        // Cross position features with non-position features
        for i in 0..n_pos {
            let pos_feat = set_bits[i];
            for j in n_pos..n_base {
                let ngram_feat = set_bits[j];
                let h = pos_feat.wrapping_mul(0x9E3779B9) ^ ngram_feat.wrapping_mul(0x517CC1B7);
                let quad_idx = self.total_bits + (h % self.quad_bits);
                set_bits.push(quad_idx);
            }
        }
    }

    /// Integer-only adaptive step scaling.
    /// Approximates tau/sqrt(G) using only shifts:
    ///   G <- G + tau^2
    ///   step <- (tau * 2^gain_shift) >> min(floor(log2(G))/2, max_decay_shift)
    /// This is an AdaGrad-like decay with no floating-point ops.
    #[inline]
    fn adaptive_step_for(
        adaptive_state: &mut u32,
        base_step: i16,
        gain_shift: usize,
        max_decay_shift: usize,
    ) -> i16 {
        let tau = base_step.max(1) as u32;
        let g_inc = tau.saturating_mul(tau);
        *adaptive_state = adaptive_state.saturating_add(g_inc);
        let g = (*adaptive_state).max(1);
        let log2_g = 31 - g.leading_zeros();
        let decay_shift = ((log2_g / 2) as usize).min(max_decay_shift);
        let boosted = tau.checked_shl(gain_shift as u32).unwrap_or(u32::MAX);
        let step = (boosted >> decay_shift).clamp(1, i16::MAX as u32);
        step as i16
    }

    #[inline]
    fn global_step(&mut self, idx: usize, base_step: i16) -> i16 {
        if !self.adaptive_enable {
            return base_step.max(1);
        }
        let state_idx = if self.adaptive_shared_by_feature {
            idx % self.output_bits
        } else {
            idx
        };
        Self::adaptive_step_for(
            &mut self.adaptive_state[state_idx],
            base_step,
            self.adaptive_gain_shift,
            self.adaptive_max_decay_shift,
        )
    }

    #[inline]
    fn specialist_step(&mut self, idx: usize, base_step: i16) -> i16 {
        if !self.adaptive_enable {
            return base_step.max(1);
        }
        let state_idx = if self.adaptive_shared_by_feature {
            idx % self.specialist_output_bits
        } else {
            idx
        };
        Self::adaptive_step_for(
            &mut self.specialist_adaptive_state[state_idx],
            base_step,
            self.adaptive_gain_shift,
            self.adaptive_max_decay_shift,
        )
    }

    #[inline]
    fn gated_step(&mut self, idx: usize, base_step: i16) -> i16 {
        if !self.adaptive_enable {
            return base_step.max(1);
        }
        let state_idx = if self.adaptive_shared_by_feature {
            idx % self.output_bits
        } else {
            idx
        };
        Self::adaptive_step_for(
            &mut self.gated_adaptive_state[state_idx],
            base_step,
            self.adaptive_gain_shift,
            self.adaptive_max_decay_shift,
        )
    }

    /// Project n-gram features through random binary hidden layer.
    /// Returns hidden activations as packed u64.
    /// hidden buffer must have at least hidden_words entries; it is cleared first.
    fn compute_hidden(&self, features: &[u64], hidden: &mut [u64]) {
        // Clear hidden buffer
        for w in hidden.iter_mut() {
            *w = 0;
        }
        let iw = self.total_words;
        for h in 0..self.hidden_dim {
            let w_base = h * iw;
            let mut xor_pop = 0u32;
            for w in 0..iw {
                xor_pop += (features[w] ^ self.hidden_weights[w_base + w]).count_ones();
            }
            // XNOR_POPCOUNT = total_bits - XOR_POPCOUNT
            let xnor_pop = self.total_bits as u32 - xor_pop;
            // Threshold: 1 if xnor_pop > threshold, 0 otherwise
            let bit = if xnor_pop > self.hidden_thresholds[h] { 1u64 } else { 0u64 };
            hidden[h / 64] |= bit << (h % 64);
        }
    }

    /// Quantize trained averaged weights to Bonsai-style Ternary g128 with compact active-class support.
    pub fn quantize_ternary_g128_compact(
        &mut self,
        mode: crate::int_wht::HadamardMode,
        seen_classes: &[usize],
    ) {
        let q = crate::int_wht::TernaryG128ColumnMatrix::from_averaged_perceptron_compact(
            &self.weights,
            &self.cached,
            self.step_counter,
            self.output_bits,
            mode,
            seen_classes,
        );
        self.col_major_i16 = None;
        self.quantized_ternary = Some(q);
    }

    #[allow(dead_code)] // kept for ablation drivers
    pub fn quantize_ternary_g128_mode(&mut self, mode: crate::int_wht::HadamardMode) {
        let q = crate::int_wht::TernaryG128ColumnMatrix::from_averaged_perceptron_mode(
            &self.weights,
            &self.cached,
            self.step_counter,
            self.output_bits,
            mode,
        );
        self.col_major_i16 = None;
        self.quantized_ternary = Some(q);
    }

    #[allow(dead_code)] // kept for ablation drivers
    pub fn quantize_ternary_g128(&mut self, hadamard: bool) {
        let mode = if hadamard {
            crate::int_wht::HadamardMode::RandFull256
        } else {
            crate::int_wht::HadamardMode::None
        };
        self.quantize_ternary_g128_mode(mode);
    }

    /// Build fair column-major pre-averaged i16 scorer over active/seen classes (`2 * |seen|` B/feature).
    pub fn enable_col_major_i16(&mut self, seen_classes: &[usize]) {
        let ci = crate::int_wht::ColMajorI16Matrix::from_averaged_perceptron(
            &self.weights,
            &self.cached,
            self.step_counter,
            self.output_bits,
            seen_classes,
        );
        self.quantized_ternary = None;
        self.col_major_i16 = Some(ci);
    }

    /// Clear quantized / col-major weights to restore full row-major i16 averaged scoring.
    pub fn clear_quantized_ternary(&mut self) {
        self.quantized_ternary = None;
        self.col_major_i16 = None;
    }

    /// Inference weight memory in bytes (active scorer: ternary g128, col-major i16, or full 256-class i16).
    pub fn inference_weight_bytes(&self) -> usize {
        if let Some(ref q) = self.quantized_ternary {
            q.memory_bytes()
        } else if let Some(ref ci) = self.col_major_i16 {
            ci.memory_bytes()
        } else {
            self.vocab_size * self.output_bits * 2
        }
    }

    /// Fraction of exact-zero weights when ternary quantization is active.
    pub fn ternary_sparsity(&self) -> Option<f64> {
        self.quantized_ternary.as_ref().map(|q| q.sparsity())
    }

    /// Number of ternary blocks whose optimal scale clamped at `i16::MAX` (diagnostic).
    pub fn ternary_scale_clamped_blocks(&self) -> usize {
        self.quantized_ternary
            .as_ref()
            .map(|q| q.scale_clamped_blocks)
            .unwrap_or(0)
    }

    /// Score all 256 output classes using averaged weights (or quantized Ternary g128 / ColMajor i16 if active).
    /// avg_w[c][bit] = w[c][bit] - cached[c][bit] / step_counter
    /// score(c) = step_counter × Σ w[c][bit] - Σ cached[c][bit]  (scaled to avoid division)
    fn score_averaged_into(&self, set_bits: &[usize], scores: &mut [i32; 256]) {
        if let Some(ref q) = self.quantized_ternary {
            q.score_sparse_into(set_bits, scores);
            return;
        }
        if let Some(ref ci) = self.col_major_i16 {
            ci.score_sparse_into(set_bits, scores);
            return;
        }
        if self.step_counter == 0 {
            for s in scores.iter_mut() { *s = 0; }
            return;
        }
        let ob = self.output_bits;
        let sc = self.step_counter as i64;
        for c in 0..self.vocab_size {
            let base = c * ob;
            let mut acc = 0i64;
            for &bit in set_bits {
                // avg_w = w - cached/sc, but we compute sc*w - cached to stay integer
                acc += sc * self.weights[base + bit] as i64 - self.cached[base + bit];
            }
            // Scale down to fit i32 (divide by step_counter to get actual average)
            scores[c] = (acc / sc) as i32;
        }
    }

    /// Score using current (non-averaged) weights — faster for training.
    fn score_current_into(&self, set_bits: &[usize], scores: &mut [i32; 256]) {
        let ob = self.output_bits;
        for c in 0..self.vocab_size {
            let base = c * ob;
            let mut acc = 0i32;
            for &bit in set_bits {
                acc += self.weights[base + bit] as i32;
            }
            scores[c] = acc;
        }
    }

    /// Score using specialist weights (current, non-averaged) for a specific previous byte.
    fn score_specialist_current_into(&self, prev_byte: usize, set_bits: &[usize], scores: &mut [i32; 256]) {
        let ob = self.specialist_output_bits;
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
        let ob = self.specialist_output_bits;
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

    /// Score all 256 classes using gated current (non-averaged) weights.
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

    /// Score all 256 classes using gated averaged weights.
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

    /// Train for multiple epochs.
    pub fn train(
        &mut self,
        train_contexts: &[Vec<u8>],
        train_targets: &[u8],
        val_contexts: &[Vec<u8>],
        val_targets: &[u8],
        epochs: usize,
        seed: u64,
        verbose: bool,
    ) {
        let n_train = train_contexts.len();
        let has_val = !val_contexts.is_empty();

        // First pass: count bigrams (for optional blending)
        for (ctx, &target) in train_contexts.iter().zip(train_targets.iter()) {
            let prev = *ctx.last().unwrap() as usize;
            self.bigram_counts[prev][target as usize] += 1;
        }

        let mut features = vec![0u64; self.total_words];
        let mut hidden_buf = vec![0u64; if self.hidden_dim > 0 { self.hidden_words } else { 0 }];
        let mut set_bits = Vec::with_capacity(64);
        let mut scores = [0i32; 256];
        let mut rng = Rng::new(seed);
        let ob = self.output_bits;

        // Specialist scratch buffers
        let mut spec_set_bits = Vec::with_capacity(32);
        let mut spec_scores = [0i32; 256];

        // Gated scratch buffer
        let mut gated_scores = [0i32; 256];

        for epoch in 0..epochs {
            let mut correct = 0usize;
            let mut top5 = 0usize;
            let mut error_updates = 0usize;
            let mut margin_updates = 0usize;

            // Shuffle training order
            let mut indices: Vec<usize> = (0..n_train).collect();
            for i in (1..n_train).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                indices.swap(i, j);
            }

            for &idx in &indices {
                let ctx = &train_contexts[idx];
                let target = train_targets[idx] as usize;

                self.extract_features(ctx, &mut features);
                if self.hidden_dim > 0 {
                    self.compute_hidden(&features, &mut hidden_buf);
                    Self::collect_set_bits(&hidden_buf, &mut set_bits);
                } else {
                    Self::collect_set_bits(&features, &mut set_bits);
                    self.add_quad_features(&mut set_bits);
                }
                self.score_current_into(&set_bits, &mut scores);

                // PAQ-style context mixing: blend specialist scores
                if self.n_specialists > 0 {
                    let prev_byte = ctx[ctx.len() - 1] as usize;
                    if prev_byte < self.n_specialists {
                        Self::collect_specialist_set_bits(&features, self.specialist_output_bits, &mut spec_set_bits);
                        self.score_specialist_current_into(prev_byte, &spec_set_bits, &mut spec_scores);
                        // Additive mixing: global + specialist scores
                        for c in 0..256 {
                            scores[c] += spec_scores[c];
                        }
                    }
                }

                // Gated weight selection: context bits select which weight table
                if self.n_gates > 0 {
                    let gate_idx = self.compute_gate_index(ctx);
                    self.score_gated_current_into(gate_idx, &set_bits, &mut gated_scores);
                    for c in 0..256 {
                        scores[c] += gated_scores[c];
                    }
                }

                // Bigram blend
                if self.bigram_blend > 0 {
                    let prev = *ctx.last().unwrap() as usize;
                    for c in 0..256 {
                        scores[c] += (self.bigram_counts[prev][c] as i32) * self.bigram_blend;
                    }
                }

                // Find prediction
                let mut pred = 0;
                let mut best_score = scores[0];
                for c in 1..256 {
                    if scores[c] > best_score {
                        best_score = scores[c];
                        pred = c;
                    }
                }

                if pred == target { correct += 1; }

                let target_score = scores[target];
                let n_above = scores.iter().filter(|&&s| s > target_score).count();
                if n_above < 5 { top5 += 1; }

                // MIRA update: scale step size by margin violation
                if self.margin_target > 0 {
                    // MIRA mode: update on errors AND correct predictions with insufficient margin
                    let margin = scores[target] - scores[pred];
                    let loss = self.margin_target - margin;
                    if loss > 0 {
                        if pred != target { error_updates += 1; } else { margin_updates += 1; }
                        let n_active = set_bits.len() as i64;
                        let tau_raw = loss as i64 / (2 * n_active + 1);
                        let tau = tau_raw.clamp(1, 127) as i16;

                        let sc = self.step_counter as i64;
                        for &bit in &set_bits {
                            let t_idx = target * ob + bit;
                            let t_step = self.global_step(t_idx, tau);
                            self.cached[t_idx] += t_step as i64 * sc;
                            self.weights[t_idx] = self.weights[t_idx].saturating_add(t_step);
                            let p_idx = pred * ob + bit;
                            let p_step = self.global_step(p_idx, tau);
                            self.cached[p_idx] -= p_step as i64 * sc;
                            self.weights[p_idx] = self.weights[p_idx].saturating_sub(p_step);
                        }
                    }
                } else {
                    // Standard perceptron (margin_target = 0)
                    if pred != target {
                        error_updates += 1;
                        let sc = self.step_counter as i64;
                        for &bit in &set_bits {
                            let t_idx = target * ob + bit;
                            let t_step = self.global_step(t_idx, 1);
                            self.cached[t_idx] += t_step as i64 * sc;
                            self.weights[t_idx] = self.weights[t_idx].saturating_add(t_step);
                            let p_idx = pred * ob + bit;
                            let p_step = self.global_step(p_idx, 1);
                            self.cached[p_idx] -= p_step as i64 * sc;
                            self.weights[p_idx] = self.weights[p_idx].saturating_sub(p_step);
                        }
                    }
                }

                // Update specialist for this previous-byte context
                if self.n_specialists > 0 {
                    let prev_byte = ctx[ctx.len() - 1] as usize;
                    if prev_byte < self.n_specialists {
                        if pred != target {
                            // Re-collect specialist set bits if not already done
                            if spec_set_bits.is_empty() {
                                Self::collect_specialist_set_bits(&features, self.specialist_output_bits, &mut spec_set_bits);
                            }
                            let spec_ob = self.specialist_output_bits;
                            let spec_base = prev_byte * self.vocab_size * spec_ob;
                            let sc = self.specialist_step_counters[prev_byte] as i64;
                            for &bit in &spec_set_bits {
                                let t_idx = spec_base + target * spec_ob + bit;
                                let t_step = self.specialist_step(t_idx, 1);
                                self.specialist_cached[t_idx] += t_step as i64 * sc;
                                self.specialist_weights[t_idx] = self.specialist_weights[t_idx].saturating_add(t_step);
                                let p_idx = spec_base + pred * spec_ob + bit;
                                let p_step = self.specialist_step(p_idx, 1);
                                self.specialist_cached[p_idx] -= p_step as i64 * sc;
                                self.specialist_weights[p_idx] = self.specialist_weights[p_idx].saturating_sub(p_step);
                            }
                        }
                        self.specialist_step_counters[prev_byte] += 1;
                    }
                }

                // Update gated weights for the selected gate
                if self.n_gates > 0 {
                    let gate_idx = self.compute_gate_index(ctx);
                    if pred != target {
                        let ob = self.output_bits;
                        let gate_base = gate_idx * self.vocab_size * ob;
                        let sc = self.gated_step_counters[gate_idx] as i64;
                        for &bit in &set_bits {
                            let t_idx = gate_base + target * ob + bit;
                            let t_step = self.gated_step(t_idx, 1);
                            self.gated_cached[t_idx] += t_step as i64 * sc;
                            self.gated_weights[t_idx] = self.gated_weights[t_idx].saturating_add(t_step);
                            let p_idx = gate_base + pred * ob + bit;
                            let p_step = self.gated_step(p_idx, 1);
                            self.gated_cached[p_idx] -= p_step as i64 * sc;
                            self.gated_weights[p_idx] = self.gated_weights[p_idx].saturating_sub(p_step);
                        }
                    }
                    self.gated_step_counters[gate_idx] += 1;
                }

                self.step_counter += 1;
            }

            // Validation accuracy
            let val_acc = if has_val {
                let (v1, _) = self.evaluate(val_contexts, val_targets);
                v1
            } else {
                correct as f64 / n_train as f64
            };

            if val_acc > self.best_val_acc {
                self.best_val_acc = val_acc;
                self.best_epoch = epoch + 1;
                self.best_weights.copy_from_slice(&self.weights);
                self.best_cached.copy_from_slice(&self.cached);
                self.best_step_counter = self.step_counter;
                if self.n_specialists > 0 {
                    self.specialist_best_weights.copy_from_slice(&self.specialist_weights);
                    self.specialist_best_cached.copy_from_slice(&self.specialist_cached);
                    self.specialist_best_step_counters.copy_from_slice(&self.specialist_step_counters);
                }
                if self.n_gates > 0 {
                    self.gated_best_weights.copy_from_slice(&self.gated_weights);
                    self.gated_best_cached.copy_from_slice(&self.gated_cached);
                    self.gated_best_step_counters.copy_from_slice(&self.gated_step_counters);
                }
            }

            if verbose && (epoch == 0 || (epoch + 1) % 5 == 0 || epoch + 1 == epochs) {
                let train_acc = correct as f64 / n_train as f64 * 100.0;
                let top5_acc = top5 as f64 / n_train as f64 * 100.0;
                if self.margin_target > 0 {
                    println!(
                        "  Epoch {}/{}: top1={:.2}% top5={:.2}% err_upd={} margin_upd={} (best@{}={:.2}%)",
                        epoch + 1, epochs, train_acc, top5_acc,
                        error_updates, margin_updates,
                        self.best_epoch, self.best_val_acc * 100.0,
                    );
                } else {
                    println!(
                        "  Epoch {}/{}: top1={:.2}% top5={:.2}% err_upd={} (best@{}={:.2}%)",
                        epoch + 1, epochs, train_acc, top5_acc,
                        error_updates,
                        self.best_epoch, self.best_val_acc * 100.0,
                    );
                }
            }
        }

        // Restore best weights
        if self.best_epoch > 0 && self.best_epoch < epochs {
            self.weights.copy_from_slice(&self.best_weights);
            self.cached.copy_from_slice(&self.best_cached);
            self.step_counter = self.best_step_counter;
            if self.n_specialists > 0 {
                self.specialist_weights.copy_from_slice(&self.specialist_best_weights);
                self.specialist_cached.copy_from_slice(&self.specialist_best_cached);
                self.specialist_step_counters.copy_from_slice(&self.specialist_best_step_counters);
            }
            if self.n_gates > 0 {
                self.gated_weights.copy_from_slice(&self.gated_best_weights);
                self.gated_cached.copy_from_slice(&self.gated_best_cached);
                self.gated_step_counters.copy_from_slice(&self.gated_best_step_counters);
            }
            if verbose {
                println!("    Restored best weights from epoch {} (acc={:.2}%)",
                         self.best_epoch, self.best_val_acc * 100.0);
            }
        }
    }

    /// Evaluate on test data. Returns (top1_accuracy, top5_accuracy).
    pub fn evaluate(&self, contexts: &[Vec<u8>], targets: &[u8]) -> (f64, f64) {
        let n = contexts.len();
        let mut correct = 0usize;
        let mut top5 = 0usize;
        let mut features = vec![0u64; self.total_words];
        let mut hidden_buf = vec![0u64; if self.hidden_dim > 0 { self.hidden_words } else { 0 }];
        let mut set_bits = Vec::with_capacity(64);
        let mut scores = [0i32; 256];
        let mut spec_set_bits_eval = Vec::with_capacity(32);
        let mut spec_scores_eval = [0i32; 256];
        let mut gated_scores_eval = [0i32; 256];

        for i in 0..n {
            self.extract_features(&contexts[i], &mut features);
            if self.hidden_dim > 0 {
                self.compute_hidden(&features, &mut hidden_buf);
                Self::collect_set_bits(&hidden_buf, &mut set_bits);
            } else {
                Self::collect_set_bits(&features, &mut set_bits);
                self.add_quad_features(&mut set_bits);
            }
            self.score_averaged_into(&set_bits, &mut scores);

            // Mix in specialist averaged scores
            if self.n_specialists > 0 {
                let prev_byte = *contexts[i].last().unwrap() as usize;
                if prev_byte < self.n_specialists {
                    Self::collect_specialist_set_bits(&features, self.specialist_output_bits, &mut spec_set_bits_eval);
                    self.score_specialist_averaged_into(prev_byte, &spec_set_bits_eval, &mut spec_scores_eval);
                    for c in 0..256 {
                        scores[c] += spec_scores_eval[c];
                    }
                }
            }

            // Mix in gated averaged scores
            if self.n_gates > 0 {
                let gate_idx = self.compute_gate_index(&contexts[i]);
                self.score_gated_averaged_into(gate_idx, &set_bits, &mut gated_scores_eval);
                for c in 0..256 {
                    scores[c] += gated_scores_eval[c];
                }
            }

            if self.bigram_blend > 0 {
                let prev = *contexts[i].last().unwrap() as usize;
                for c in 0..256 {
                    scores[c] += (self.bigram_counts[prev][c] as i32) * self.bigram_blend;
                }
            }

            // Cascade correction
            if self.cascade_trained && self.cascade_enable {
                let cascade_scores = self.score_cascade(&set_bits, &scores);
                for c in 0..256 {
                    scores[c] += cascade_scores[c] / 2;
                }
            }

            let target = targets[i] as usize;
            let (is_t1, is_t5) = stats::top1_and_top5_consistent(&scores, target);
            if is_t1 { correct += 1; }
            if is_t5 { top5 += 1; }
        }

        (correct as f64 / n as f64, top5 as f64 / n as f64)
    }

    /// Detailed evaluation with tie-consistent Top-5, validation-fitted masked calibrated BPB,
    /// inference timing (us/tok), and per-sample correctness mask for exact paired McNemar.
    pub fn evaluate_detailed(
        &self,
        val_contexts: &[Vec<u8>],
        val_targets: &[u8],
        test_contexts: &[Vec<u8>],
        test_targets: &[u8],
        seen_classes: &[usize],
    ) -> (f64, f64, f64, f64, f64, Vec<bool>) {
        let mut features = vec![0u64; self.total_words];
        let mut hidden_buf = vec![0u64; if self.hidden_dim > 0 { self.hidden_words } else { 0 }];
        let mut set_bits = Vec::with_capacity(64);
        let mut spec_set_bits_eval = Vec::with_capacity(32);
        let mut spec_scores_eval = [0i32; 256];
        let mut gated_scores_eval = [0i32; 256];

        // Fit scalar temperature on validation slice (up to 20k samples)
        let val_n = val_contexts.len().min(20_000);
        let mut val_scores = Vec::with_capacity(val_n);
        for i in 0..val_n {
            let mut scores = [0i32; 256];
            self.extract_features(&val_contexts[i], &mut features);
            if self.hidden_dim > 0 {
                self.compute_hidden(&features, &mut hidden_buf);
                Self::collect_set_bits(&hidden_buf, &mut set_bits);
            } else {
                Self::collect_set_bits(&features, &mut set_bits);
                self.add_quad_features(&mut set_bits);
            }
            self.score_averaged_into(&set_bits, &mut scores);
            if self.n_specialists > 0 {
                let prev_byte = *val_contexts[i].last().unwrap() as usize;
                if prev_byte < self.n_specialists {
                    Self::collect_specialist_set_bits(&features, self.specialist_output_bits, &mut spec_set_bits_eval);
                    self.score_specialist_averaged_into(prev_byte, &spec_set_bits_eval, &mut spec_scores_eval);
                    for c in 0..256 { scores[c] += spec_scores_eval[c]; }
                }
            }
            if self.n_gates > 0 {
                let gate_idx = self.compute_gate_index(&val_contexts[i]);
                self.score_gated_averaged_into(gate_idx, &set_bits, &mut gated_scores_eval);
                for c in 0..256 { scores[c] += gated_scores_eval[c]; }
            }
            if self.bigram_blend > 0 {
                let prev = *val_contexts[i].last().unwrap() as usize;
                for c in 0..256 { scores[c] += (self.bigram_counts[prev][c] as i32) * self.bigram_blend; }
            }
            val_scores.push(scores);
        }
        let val_temp = stats::fit_validation_temperature(&val_scores, &val_targets[..val_n], seen_classes);

        let n = test_contexts.len();
        let mut correct = 0usize;
        let mut top5 = 0usize;
        let mut total_bpb = 0.0f64;
        let mut correct_mask = vec![false; n];
        let mut scores = [0i32; 256];

        let t0 = std::time::Instant::now();
        for i in 0..n {
            self.extract_features(&test_contexts[i], &mut features);
            if self.hidden_dim > 0 {
                self.compute_hidden(&features, &mut hidden_buf);
                Self::collect_set_bits(&hidden_buf, &mut set_bits);
            } else {
                Self::collect_set_bits(&features, &mut set_bits);
                self.add_quad_features(&mut set_bits);
            }
            self.score_averaged_into(&set_bits, &mut scores);
            if self.n_specialists > 0 {
                let prev_byte = *test_contexts[i].last().unwrap() as usize;
                if prev_byte < self.n_specialists {
                    Self::collect_specialist_set_bits(&features, self.specialist_output_bits, &mut spec_set_bits_eval);
                    self.score_specialist_averaged_into(prev_byte, &spec_set_bits_eval, &mut spec_scores_eval);
                    for c in 0..256 { scores[c] += spec_scores_eval[c]; }
                }
            }
            if self.n_gates > 0 {
                let gate_idx = self.compute_gate_index(&test_contexts[i]);
                self.score_gated_averaged_into(gate_idx, &set_bits, &mut gated_scores_eval);
                for c in 0..256 { scores[c] += gated_scores_eval[c]; }
            }
            if self.bigram_blend > 0 {
                let prev = *test_contexts[i].last().unwrap() as usize;
                for c in 0..256 { scores[c] += (self.bigram_counts[prev][c] as i32) * self.bigram_blend; }
            }
            if self.cascade_trained && self.cascade_enable {
                let cascade_scores = self.score_cascade(&set_bits, &scores);
                for c in 0..256 { scores[c] += cascade_scores[c] / 2; }
            }

            let target = test_targets[i] as usize;
            let (is_t1, is_t5) = stats::top1_and_top5_consistent(&scores, target);
            if is_t1 {
                correct += 1;
                correct_mask[i] = true;
            }
            if is_t5 { top5 += 1; }
            total_bpb += stats::bpb_masked_with_temp(&scores, target, seen_classes, val_temp);
        }
        let eval_us = t0.elapsed().as_secs_f64() / n.max(1) as f64 * 1e6;

        (
            correct as f64 / n.max(1) as f64,
            top5 as f64 / n.max(1) as f64,
            total_bpb / n.max(1) as f64,
            val_temp,
            eval_us,
            correct_mask,
        )
    }

    /// Pure-integer Quantization-Aware Training (QAT) in the loop (Bonsai 2.5 lesson, Fable Step 3):
    ///   - First runs `total_epochs - qat_epochs` normal integer perceptron epochs.
    ///   - For the final `qat_epochs` epochs: predicts through the live Ternary g128 matrix `q`,
    ///     updates latent `i16` weights on errors (exact integer STE), and lazily requantizes any
    ///     dirty feature column every `requant_every` (16) touches.
    ///   - Evaluates both live QAT quantized weights and averaged-latent quantized weights on val
    ///     and activates the best ternary matrix for inference. ZERO floats in training!
    pub fn train_with_qat(
        &mut self,
        train_contexts: &[Vec<u8>],
        train_targets: &[u8],
        val_contexts: &[Vec<u8>],
        val_targets: &[u8],
        total_epochs: usize,
        qat_epochs: usize,
        qat_mode: crate::int_wht::HadamardMode,
        seen_classes: &[usize],
        seed: u64,
        verbose: bool,
    ) {
        let qat_e = qat_epochs.min(total_epochs);
        let base_e = total_epochs - qat_e;
        if base_e > 0 {
            self.train(
                train_contexts,
                train_targets,
                val_contexts,
                val_targets,
                base_e,
                seed,
                verbose,
            );
        }
        if qat_e == 0 {
            self.quantize_ternary_g128_compact(qat_mode, seen_classes);
            return;
        }

        // Initialize latent weights cleanly from the averaged weights of the warmup phase
        // so QAT starts from the strongest integer solution rather than noisy last-step weights.
        if self.step_counter > 0 {
            let sc = self.step_counter as i64;
            for idx in 0..self.weights.len() {
                let avg = (sc * self.weights[idx] as i64 - self.cached[idx]) / sc;
                self.weights[idx] = avg.clamp(i16::MIN as i64, i16::MAX as i64) as i16;
            }
        }
        self.cached.fill(0);
        self.step_counter = 0;

        let n_train = train_contexts.len();
        let ob = self.output_bits;
        let mut features = vec![0u64; self.total_words];
        let mut hidden_buf = vec![0u64; if self.hidden_dim > 0 { self.hidden_words } else { 0 }];
        let mut set_bits = Vec::with_capacity(64);
        let mut scores = [0i32; 256];
        let mut rng = Rng::new(seed.wrapping_add(99991));

        let mut q = crate::int_wht::TernaryG128ColumnMatrix::from_current_weights(
            &self.weights,
            ob,
            qat_mode,
            seen_classes,
        );
        let mut dirty_touches = vec![0u16; ob];
        let requant_every = 16u16;

        let mut best_qat_val = 0.0f64;
        let mut best_qat: Option<crate::int_wht::TernaryG128ColumnMatrix> = None;

        for qe in 0..qat_e {
            let mut indices: Vec<usize> = (0..n_train).collect();
            for i in (1..n_train).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                indices.swap(i, j);
            }

            let mut correct = 0usize;
            let mut requants = 0usize;
            for &idx in &indices {
                let ctx = &train_contexts[idx];
                let target = train_targets[idx] as usize;

                self.extract_features(ctx, &mut features);
                if self.hidden_dim > 0 {
                    self.compute_hidden(&features, &mut hidden_buf);
                    Self::collect_set_bits(&hidden_buf, &mut set_bits);
                } else {
                    Self::collect_set_bits(&features, &mut set_bits);
                    self.add_quad_features(&mut set_bits);
                }

                // Forward pass strictly through the LIVE quantized ternary matrix!
                q.score_sparse_into(&set_bits, &mut scores);

                let mut pred = 0usize;
                let mut best_s = scores[0];
                for c in 1..256 {
                    if scores[c] > best_s {
                        best_s = scores[c];
                        pred = c;
                    }
                }

                if pred == target {
                    correct += 1;
                } else {
                    let sc = self.step_counter as i64;
                    for &bit in &set_bits {
                        let t_idx = target * ob + bit;
                        let t_step = self.global_step(t_idx, 1);
                        self.cached[t_idx] += t_step as i64 * sc;
                        self.weights[t_idx] = self.weights[t_idx].saturating_add(t_step);

                        let p_idx = pred * ob + bit;
                        let p_step = self.global_step(p_idx, 1);
                        self.cached[p_idx] -= p_step as i64 * sc;
                        self.weights[p_idx] = self.weights[p_idx].saturating_sub(p_step);

                        dirty_touches[bit] = dirty_touches[bit].saturating_add(1);
                        if dirty_touches[bit] >= requant_every {
                            q.requantize_column_from_current(&self.weights, bit);
                            dirty_touches[bit] = 0;
                            requants += 1;
                        }
                    }
                }
                self.step_counter += 1;
            }

            // Flush any remaining dirty columns at epoch end
            for bit in 0..ob {
                if dirty_touches[bit] > 0 {
                    q.requantize_column_from_current(&self.weights, bit);
                    dirty_touches[bit] = 0;
                    requants += 1;
                }
            }

            // Evaluate BOTH live QAT ternary matrix AND averaged-latent ternary matrix on validation
            let eval_n = val_contexts.len().min(25_000);
            self.quantized_ternary = Some(q.clone());
            let (v_cur, _) = self.evaluate(&val_contexts[..eval_n], &val_targets[..eval_n]);

            let q_avg = crate::int_wht::TernaryG128ColumnMatrix::from_averaged_perceptron_compact(
                &self.weights,
                &self.cached,
                self.step_counter,
                ob,
                qat_mode,
                seen_classes,
            );
            self.quantized_ternary = Some(q_avg);
            let (v_avg, _) = self.evaluate(&val_contexts[..eval_n], &val_targets[..eval_n]);

            if v_avg >= v_cur && v_avg > best_qat_val {
                best_qat_val = v_avg;
                best_qat = self.quantized_ternary.clone();
            } else if v_cur > best_qat_val {
                best_qat_val = v_cur;
                best_qat = Some(q.clone());
            }

            if verbose {
                println!(
                    "    QAT Epoch {}/{}: train_top1={:.2}%  val_cur={:.2}%  val_avg={:.2}%  requants={}",
                    qe + 1,
                    qat_e,
                    correct as f64 / n_train as f64 * 100.0,
                    v_cur * 100.0,
                    v_avg * 100.0,
                    requants
                );
            }
        }

        self.quantized_ternary = Some(best_qat.unwrap_or(q));
    }

    /// Generate text with top-k sampling.
    pub fn generate_sampled(
        &self,
        seed_context: &[u8],
        n_bytes: usize,
        k: usize,
        rng: &mut Rng,
    ) -> Vec<u8> {
        let mut context: Vec<u8> = seed_context.to_vec();
        let mut output = Vec::with_capacity(n_bytes);
        let mut features = vec![0u64; self.total_words];
        let mut hidden_buf = vec![0u64; if self.hidden_dim > 0 { self.hidden_words } else { 0 }];
        let mut set_bits = Vec::with_capacity(64);
        let mut scores = [0i32; 256];
        let mut spec_set_bits_gen = Vec::with_capacity(32);
        let mut spec_scores_gen = [0i32; 256];
        let mut gated_scores_gen = [0i32; 256];

        for _ in 0..n_bytes {
            let ctx_slice = if context.len() >= self.context_len {
                &context[context.len() - self.context_len..]
            } else {
                let mut padded = vec![b' '; self.context_len];
                let start = self.context_len - context.len();
                padded[start..].copy_from_slice(&context);
                self.extract_features(&padded, &mut features);
                if self.hidden_dim > 0 {
                    self.compute_hidden(&features, &mut hidden_buf);
                    Self::collect_set_bits(&hidden_buf, &mut set_bits);
                } else {
                    Self::collect_set_bits(&features, &mut set_bits);
                    self.add_quad_features(&mut set_bits);
                }
                self.score_averaged_into(&set_bits, &mut scores);
                // Mix in specialist averaged scores (padded path)
                if self.n_specialists > 0 {
                    let prev_byte = *padded.last().unwrap() as usize;
                    if prev_byte < self.n_specialists {
                        Self::collect_specialist_set_bits(&features, self.specialist_output_bits, &mut spec_set_bits_gen);
                        self.score_specialist_averaged_into(prev_byte, &spec_set_bits_gen, &mut spec_scores_gen);
                        for c in 0..256 {
                            scores[c] += spec_scores_gen[c];
                        }
                    }
                }
                // Mix in gated averaged scores (padded path)
                if self.n_gates > 0 {
                    let gate_idx = self.compute_gate_index(&padded);
                    self.score_gated_averaged_into(gate_idx, &set_bits, &mut gated_scores_gen);
                    for c in 0..256 {
                        scores[c] += gated_scores_gen[c];
                    }
                }
                if self.bigram_blend > 0 {
                    let prev = *padded.last().unwrap() as usize;
                    for c in 0..256 {
                        scores[c] += (self.bigram_counts[prev][c] as i32) * self.bigram_blend;
                    }
                }
                let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
                output.push(next);
                context.push(next);
                continue;
            };

            self.extract_features(ctx_slice, &mut features);
            if self.hidden_dim > 0 {
                self.compute_hidden(&features, &mut hidden_buf);
                Self::collect_set_bits(&hidden_buf, &mut set_bits);
            } else {
                Self::collect_set_bits(&features, &mut set_bits);
                self.add_quad_features(&mut set_bits);
            }
            self.score_averaged_into(&set_bits, &mut scores);
            // Mix in specialist averaged scores (normal path)
            if self.n_specialists > 0 {
                let prev_byte = *ctx_slice.last().unwrap() as usize;
                if prev_byte < self.n_specialists {
                    Self::collect_specialist_set_bits(&features, self.specialist_output_bits, &mut spec_set_bits_gen);
                    self.score_specialist_averaged_into(prev_byte, &spec_set_bits_gen, &mut spec_scores_gen);
                    for c in 0..256 {
                        scores[c] += spec_scores_gen[c];
                    }
                }
            }
            // Mix in gated averaged scores (normal path)
            if self.n_gates > 0 {
                let gate_idx = self.compute_gate_index(ctx_slice);
                self.score_gated_averaged_into(gate_idx, &set_bits, &mut gated_scores_gen);
                for c in 0..256 {
                    scores[c] += gated_scores_gen[c];
                }
            }
            if self.bigram_blend > 0 {
                let prev = *ctx_slice.last().unwrap() as usize;
                for c in 0..256 {
                    scores[c] += (self.bigram_counts[prev][c] as i32) * self.bigram_blend;
                }
            }
            let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
            output.push(next);
            context.push(next);
        }
        output
    }

    pub fn param_count(&self) -> usize {
        let global = self.vocab_size * self.output_bits;
        let specialist = self.n_specialists * self.vocab_size * self.specialist_output_bits;
        let gated = self.gate_tables * self.vocab_size * self.output_bits;
        let cascade = if self.cascade_enable { self.vocab_size * self.cascade_output_bits } else { 0 };
        global + specialist + gated + cascade
    }

    pub fn memory_bytes(&self) -> usize {
        // weights (i16) + cached (i64) + best_weights (i16) + best_cached (i64) + bigram_counts (u32)
        let ob = self.output_bits;
        let trainable = self.vocab_size * ob * 2        // weights
            + self.vocab_size * ob * 8                  // cached
            + self.vocab_size * ob * 2                  // best_weights
            + self.vocab_size * ob * 8                  // best_cached
            + self.adaptive_state.len() * 4             // adaptive accumulators (u32)
            + 256 * 256 * 4;                            // bigram_counts
        // Hidden layer weights (u64, random, regenerable from seed but stored in memory)
        let hidden_mem = self.hidden_dim * self.total_words * 8  // hidden_weights
            + self.hidden_dim * 4;                               // hidden_thresholds
        // PAQ-style specialist perceptrons
        let specialist_mem = if self.n_specialists > 0 {
            let spec_size = self.n_specialists * self.vocab_size * self.specialist_output_bits;
            spec_size * 2      // weights i16
            + spec_size * 8    // cached i64
            + spec_size * 2    // best_weights i16
            + spec_size * 8    // best_cached i64
            + self.specialist_adaptive_state.len() * 4 // adaptive accumulators (u32)
            + self.n_specialists * 8 * 2  // step counters (current + best)
        } else { 0 };
        // Gated weight selection
        let gated_mem = if self.gate_tables > 0 {
            let gate_size = self.gate_tables * self.vocab_size * self.output_bits;
            gate_size * 2      // weights i16
            + gate_size * 8    // cached i64
            + gate_size * 2    // best_weights i16
            + gate_size * 8    // best_cached i64
            + self.gated_adaptive_state.len() * 4 // adaptive accumulators (u32)
            + self.gate_tables * 8 * 2  // step counters (current + best)
        } else { 0 };
        // Cascade weights
        let cascade_mem = if self.cascade_enable {
            let c_size = self.vocab_size * self.cascade_output_bits;
            c_size * 2      // weights i16
            + c_size * 8    // cached i64
            + c_size * 2    // best_weights i16
            + c_size * 8    // best_cached i64
        } else { 0 };
        trainable + hidden_mem + specialist_mem + gated_mem + cascade_mem
    }

    /// Number of u64 words in the feature vector (for buffer allocation).
    pub fn feature_words(&self) -> usize {
        self.total_words
    }

    /// Score a single context using the combined model (global + specialist + gated + cascade).
    /// Returns raw integer scores for all 256 classes.
    pub fn score_combined(&self, context: &[u8]) -> [i32; 256] {
        let mut features = vec![0u64; self.total_words];
        let mut hidden_buf = vec![0u64; if self.hidden_dim > 0 { self.hidden_words } else { 0 }];
        let mut set_bits = Vec::with_capacity(64);
        let mut scores = [0i32; 256];

        self.extract_features(context, &mut features);
        if self.hidden_dim > 0 {
            self.compute_hidden(&features, &mut hidden_buf);
            Self::collect_set_bits(&hidden_buf, &mut set_bits);
        } else {
            Self::collect_set_bits(&features, &mut set_bits);
            self.add_quad_features(&mut set_bits);
        }
        self.score_averaged_into(&set_bits, &mut scores);

        // Specialist mixing
        if self.n_specialists > 0 {
            let prev_byte = *context.last().unwrap() as usize;
            if prev_byte < self.n_specialists {
                let mut spec_set_bits = Vec::with_capacity(32);
                let mut spec_scores = [0i32; 256];
                Self::collect_specialist_set_bits(&features, self.specialist_output_bits, &mut spec_set_bits);
                self.score_specialist_averaged_into(prev_byte, &spec_set_bits, &mut spec_scores);
                for c in 0..256 { scores[c] += spec_scores[c]; }
            }
        }

        // Gated mixing
        if self.n_gates > 0 {
            let gate_idx = self.compute_gate_index(context);
            let mut gated_scores = [0i32; 256];
            self.score_gated_averaged_into(gate_idx, &set_bits, &mut gated_scores);
            for c in 0..256 { scores[c] += gated_scores[c]; }
        }

        // Bigram blend
        if self.bigram_blend > 0 {
            let prev = *context.last().unwrap() as usize;
            for c in 0..256 {
                scores[c] += (self.bigram_counts[prev][c] as i32) * self.bigram_blend;
            }
        }

        // Cascade correction
        if self.cascade_trained && self.cascade_enable {
            let cascade_scores = self.score_cascade(&set_bits, &scores);
            for c in 0..256 {
                scores[c] += cascade_scores[c] / 2; // half-weight blend
            }
        }

        scores
    }

    /// Score using cascade perceptron (averaged weights).
    /// Input: base model set_bits + top-2 predictions encoded as one-hot.
    fn score_cascade(&self, base_set_bits: &[usize], base_scores: &[i32; 256]) -> [i32; 256] {
        // Find top-2 predictions from base scores
        let (top1, top2) = {
            let mut best = 0usize;
            let mut best_score = base_scores[0];
            let mut second = 0usize;
            let mut second_score = i32::MIN;
            for c in 1..256 {
                if base_scores[c] > best_score {
                    second = best;
                    second_score = best_score;
                    best = c;
                    best_score = base_scores[c];
                } else if base_scores[c] > second_score {
                    second = c;
                    second_score = base_scores[c];
                }
            }
            (best, second)
        };

        // Build cascade set_bits: base features + one-hot(top1) + one-hot(top2)
        let mut cascade_bits = Vec::with_capacity(base_set_bits.len() + 2);
        for &bit in base_set_bits {
            cascade_bits.push(bit);
        }
        // Meta-feature: top-1 prediction at offset output_bits
        cascade_bits.push(self.output_bits + top1);
        // Meta-feature: top-2 prediction at offset output_bits + 256
        cascade_bits.push(self.output_bits + 256 + top2);

        // Score using cascade weights
        let mut scores = [0i32; 256];
        if self.cascade_step_counter == 0 { return scores; }
        let cob = self.cascade_output_bits;
        let sc = self.cascade_step_counter as i64;
        for c in 0..self.vocab_size {
            let base = c * cob;
            let mut acc = 0i64;
            for &bit in &cascade_bits {
                acc += sc * self.cascade_weights[base + bit] as i64 - self.cascade_cached[base + bit];
            }
            scores[c] = (acc / sc) as i32;
        }
        scores
    }

    /// Train the error-correcting cascade model (called after train()).
    /// The cascade sees the same features + model 1's top-2 predictions encoded as one-hot.
    /// It trains on ALL samples (not just errors), using the combined set_bits.
    pub fn train_cascade(
        &mut self,
        train_contexts: &[Vec<u8>],
        train_targets: &[u8],
        val_contexts: &[Vec<u8>],
        val_targets: &[u8],
        epochs: usize,
        verbose: bool,
    ) {
        if !self.cascade_enable { return; }

        let n_train = train_contexts.len();
        let has_val = !val_contexts.is_empty();
        let cob = self.cascade_output_bits;

        let mut features = vec![0u64; self.total_words];
        let mut hidden_buf = vec![0u64; if self.hidden_dim > 0 { self.hidden_words } else { 0 }];
        let mut set_bits = Vec::with_capacity(64);
        let mut scores = [0i32; 256];

        if verbose {
            println!("  Training cascade model ({} cascade output bits)...", cob);
        }

        for epoch in 0..epochs {
            let mut correct = 0usize;
            let mut top5 = 0usize;

            for i in 0..n_train {
                let ctx = &train_contexts[i];
                let target = train_targets[i] as usize;

                // Get base model features and scores
                self.extract_features(ctx, &mut features);
                if self.hidden_dim > 0 {
                    self.compute_hidden(&features, &mut hidden_buf);
                    Self::collect_set_bits(&hidden_buf, &mut set_bits);
                } else {
                    Self::collect_set_bits(&features, &mut set_bits);
                    self.add_quad_features(&mut set_bits);
                }
                self.score_averaged_into(&set_bits, &mut scores);

                // Add specialist/gated/bigram scores to base
                if self.n_specialists > 0 {
                    let prev_byte = ctx[ctx.len() - 1] as usize;
                    if prev_byte < self.n_specialists {
                        let mut spec_set = Vec::with_capacity(32);
                        let mut spec_sc = [0i32; 256];
                        Self::collect_specialist_set_bits(&features, self.specialist_output_bits, &mut spec_set);
                        self.score_specialist_averaged_into(prev_byte, &spec_set, &mut spec_sc);
                        for c in 0..256 { scores[c] += spec_sc[c]; }
                    }
                }
                if self.n_gates > 0 {
                    let gate_idx = self.compute_gate_index(ctx);
                    let mut gated_sc = [0i32; 256];
                    self.score_gated_averaged_into(gate_idx, &set_bits, &mut gated_sc);
                    for c in 0..256 { scores[c] += gated_sc[c]; }
                }

                // Find top-2 predictions from base model
                let (top1, top2) = {
                    let mut best = 0usize;
                    let mut best_score = scores[0];
                    let mut second = 0usize;
                    let mut second_score = i32::MIN;
                    for c in 1..256 {
                        if scores[c] > best_score {
                            second = best;
                            second_score = best_score;
                            best = c;
                            best_score = scores[c];
                        } else if scores[c] > second_score {
                            second = c;
                            second_score = scores[c];
                        }
                    }
                    (best, second)
                };

                // Build cascade set_bits: base features + top-1 + top-2 one-hot
                let mut cascade_bits = Vec::with_capacity(set_bits.len() + 2);
                for &bit in &set_bits { cascade_bits.push(bit); }
                cascade_bits.push(self.output_bits + top1);
                cascade_bits.push(self.output_bits + 256 + top2);

                // Score cascade model (current weights, not averaged)
                let mut cascade_scores = [0i32; 256];
                for c in 0..self.vocab_size {
                    let base = c * cob;
                    let mut acc = 0i32;
                    for &bit in &cascade_bits {
                        acc += self.cascade_weights[base + bit] as i32;
                    }
                    cascade_scores[c] = acc;
                }

                // Combined prediction for tracking
                let mut combined = [0i32; 256];
                for c in 0..256 {
                    combined[c] = scores[c] + cascade_scores[c] / 2;
                }
                let pred = combined.iter().enumerate().max_by_key(|(_, &v)| v).unwrap().0;
                if pred == target { correct += 1; }
                let target_score = combined[target];
                let n_above = combined.iter().filter(|&&s| s > target_score).count();
                if n_above < 5 { top5 += 1; }

                // Cascade perceptron update (standard perceptron on cascade features)
                let cascade_pred = cascade_scores.iter().enumerate().max_by_key(|(_, &v)| v).unwrap().0;
                if cascade_pred != target {
                    let sc = self.cascade_step_counter as i64;
                    for &bit in &cascade_bits {
                        let t_idx = target * cob + bit;
                        self.cascade_cached[t_idx] += sc;
                        self.cascade_weights[t_idx] = self.cascade_weights[t_idx].saturating_add(1);
                        let p_idx = cascade_pred * cob + bit;
                        self.cascade_cached[p_idx] -= sc;
                        self.cascade_weights[p_idx] = self.cascade_weights[p_idx].saturating_sub(1);
                    }
                }
                self.cascade_step_counter += 1;
            }

            // Validation accuracy with cascade
            let val_acc = if has_val {
                let n_val = val_contexts.len();
                let mut v_correct = 0usize;
                for vi in 0..n_val {
                    let combined = self.score_combined(&val_contexts[vi]);
                    let pred = combined.iter().enumerate().max_by_key(|(_, &v)| v).unwrap().0;
                    if pred == val_targets[vi] as usize { v_correct += 1; }
                }
                v_correct as f64 / n_val as f64
            } else {
                correct as f64 / n_train as f64
            };

            if val_acc > self.cascade_best_val_acc {
                self.cascade_best_val_acc = val_acc;
                self.cascade_best_epoch = epoch + 1;
                self.cascade_best_weights.copy_from_slice(&self.cascade_weights);
                self.cascade_best_cached.copy_from_slice(&self.cascade_cached);
                self.cascade_best_step_counter = self.cascade_step_counter;
            }

            if verbose && (epoch == 0 || (epoch + 1) % 5 == 0 || epoch + 1 == epochs) {
                let train_acc = correct as f64 / n_train as f64 * 100.0;
                let top5_acc = top5 as f64 / n_train as f64 * 100.0;
                println!(
                    "  Cascade {}/{}: combined_top1={:.2}% combined_top5={:.2}% (best@{}={:.2}%)",
                    epoch + 1, epochs, train_acc, top5_acc,
                    self.cascade_best_epoch, self.cascade_best_val_acc * 100.0,
                );
            }
        }

        // Restore best cascade weights
        if self.cascade_best_epoch > 0 && self.cascade_best_epoch < epochs {
            self.cascade_weights.copy_from_slice(&self.cascade_best_weights);
            self.cascade_cached.copy_from_slice(&self.cascade_best_cached);
            self.cascade_step_counter = self.cascade_best_step_counter;
            if verbose {
                println!("    Restored best cascade weights from epoch {} (acc={:.2}%)",
                         self.cascade_best_epoch, self.cascade_best_val_acc * 100.0);
            }
        }
        self.cascade_trained = true;
    }

    /// Evaluate BPB (bits-per-byte) on test data using temperature-calibrated log-softmax.
    /// f64 is used for metrics ONLY (consistent with project philosophy).
    pub fn evaluate_bpb(&self, contexts: &[Vec<u8>], targets: &[u8]) -> f64 {
        let n = contexts.len();
        let mut total_bpb = 0.0f64;
        for i in 0..n {
            let scores = self.score_combined(&contexts[i]);
            total_bpb += stats::bpb_from_scores(&scores, targets[i] as usize);
        }
        total_bpb / n as f64
    }

    /// Generate text with top-k sampling, temperature control, and repetition penalty.
    /// temperature: 100 = neutral, <100 = more greedy, >100 = more random
    /// rep_penalty: 0 = no penalty, >0 = subtract from recently-generated byte scores
    pub fn generate_sampled_enhanced(
        &self,
        seed_context: &[u8],
        n_bytes: usize,
        k: usize,
        temperature: i32,
        rep_penalty: i32,
        rng: &mut crate::rng::Rng,
    ) -> Vec<u8> {
        let mut context: Vec<u8> = seed_context.to_vec();
        let mut output = Vec::with_capacity(n_bytes);
        let mut recent: Vec<u8> = Vec::with_capacity(32);
        let mut padded = vec![b' '; self.context_len];

        for _ in 0..n_bytes {
            let ctx_slice = if context.len() >= self.context_len {
                &context[context.len() - self.context_len..]
            } else {
                for b in padded.iter_mut() { *b = b' '; }
                let start = self.context_len - context.len();
                padded[start..].copy_from_slice(&context);
                &padded
            };

            let mut scores = self.score_combined(ctx_slice);

            // Temperature scaling: score *= 100 / temperature (integer division)
            if temperature != 100 && temperature > 0 {
                for s in scores.iter_mut() {
                    *s = (*s as i64 * 100 / temperature as i64) as i32;
                }
            }

            // Repetition penalty: reduce scores of recently-generated bytes
            if rep_penalty > 0 {
                for &recent_byte in &recent {
                    scores[recent_byte as usize] -= rep_penalty;
                }
            }

            // Word-boundary bias: after 15+ non-space chars, boost space
            let chars_since_space = output.iter().rev().take_while(|&&b| b != b' ').count();
            if chars_since_space > 15 {
                scores[b' ' as usize] += (chars_since_space as i32 - 15) * 2;
            }

            let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
            output.push(next);
            context.push(next);

            // Track recent bytes for repetition penalty (last 32)
            recent.push(next);
            if recent.len() > 32 {
                recent.remove(0);
            }
        }
        output
    }

    pub fn feature_info(&self) -> String {
        let trigram_str = if self.trigram_bits > 0 {
            format!(", trigram_hash={} bits", self.trigram_bits)
        } else {
            String::new()
        };
        let fourgram_str = if self.fourgram_bits > 0 {
            format!(", 4gram_hash={} bits", self.fourgram_bits)
        } else {
            String::new()
        };
        let fivegram_str = if self.fivegram_bits > 0 {
            format!(", 5gram_hash={} bits", self.fivegram_bits)
        } else {
            String::new()
        };
        let hidden_str = if self.hidden_dim > 0 {
            format!(", ELM hidden={} bits ({} words, {:.1} MB random weights)",
                    self.hidden_dim, self.hidden_words,
                    (self.hidden_dim * self.total_words * 8) as f64 / (1024.0 * 1024.0))
        } else {
            String::new()
        };
        let conj_str = if self.conjunction_bits > 0 {
            format!(", conjunctions={} bits", self.conjunction_bits)
        } else {
            String::new()
        };
        let specialist_str = if self.n_specialists > 0 {
            let spec_mem = self.n_specialists * self.vocab_size * self.specialist_output_bits * 2;
            format!(", specialists={} ({}×{} bits each, {:.1} MB weights)",
                    self.n_specialists, self.vocab_size, self.specialist_output_bits,
                    spec_mem as f64 / (1024.0 * 1024.0))
        } else {
            String::new()
        };
        let gate_str = if self.n_gates > 0 {
            format!(", gated={}bits/{}tables ({}x{} bits, {:.1} MB weights)",
                    self.n_gates, self.gate_tables,
                    self.gate_tables, self.output_bits,
                    (self.gate_tables * self.vocab_size * self.output_bits * 2) as f64 / (1024.0 * 1024.0))
        } else { String::new() };
        let adaptive_str = if self.adaptive_enable {
            if self.adaptive_shared_by_feature {
                format!(", adaptive=on/shared-feature (gain=2^{}, max_decay_shift={})",
                        self.adaptive_gain_shift, self.adaptive_max_decay_shift)
            } else {
                format!(", adaptive=on/per-weight (gain=2^{}, max_decay_shift={})",
                        self.adaptive_gain_shift, self.adaptive_max_decay_shift)
            }
        } else {
            String::new()
        };
        let quad_str = if self.quad_bits > 0 {
            format!(", quad_pos×ngram={} bits", self.quad_bits)
        } else {
            String::new()
        };
        let cascade_str = if self.cascade_enable {
            let cascade_params = self.vocab_size * self.cascade_output_bits;
            format!(", cascade=on ({} bits, {} params)",
                    self.cascade_output_bits, cascade_params)
        } else {
            String::new()
        };
        format!(
            "pos={} bits ({} positions x 256), bigram_hash={} bits, skip_hash={} bits{}, char_class={} bits (8 pos x 8 classes){}{}{}{}, total={} bits ({} words){}, output={} per class{}{}{}",
            self.pos_bits, self.n_positions,
            self.bigram_bits, self.skip_bits,
            trigram_str,
            self.char_class_bits,
            fourgram_str, fivegram_str, conj_str, quad_str,
            self.total_bits, self.total_words,
            hidden_str,
            self.output_bits,
            specialist_str,
            gate_str,
            cascade_str,
        ) + &adaptive_str
    }
}
