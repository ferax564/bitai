/// Hyperdimensional Computing (HDC) Language Models — Phase 11
///
/// Three models:
///   1. NgramCountBaseline: Pure frequency counting (bigram/trigram lookup table)
///   2. BinaryLmHdc: HDC N-gram encoding → averaged perceptron on D×2 features
///   3. BinaryLmHdcElm: HDC N-gram encoding → ELM random hidden layer → perceptron
///
/// HDC encodes N-grams using XOR binding + cyclic bit rotation, then bundles via
/// i16 counter accumulation → binary threshold. This creates structured features
/// from random base vectors that capture N-gram co-occurrence patterns.
///
/// All training uses the averaged perceptron update rule — no gradients, no floats.

use crate::rng::Rng;
use crate::simd;
use crate::stats;

// ═══════════════════════════════════════════════════════════════════
// Common utilities (same as binary_lm.rs)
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
// N-gram Count Baseline
// ═══════════════════════════════════════════════════════════════════

pub struct NgramCountBaseline {
    context_len: usize,
    vocab_size: usize,
    /// Bigram counts: bigram_counts[prev * 256 + curr] = count
    bigram_counts: Vec<u32>,
}

impl NgramCountBaseline {
    pub fn new(context_len: usize) -> Self {
        let vocab_size = 256;
        NgramCountBaseline {
            context_len,
            vocab_size,
            bigram_counts: vec![0u32; 256 * 256],
        }
    }

    /// Train: single pass counting over all (prev_byte, target) pairs.
    pub fn train(
        &mut self,
        train_contexts: &[Vec<u8>],
        train_targets: &[u8],
        verbose: bool,
    ) {
        // Count bigrams: last byte of context → target
        for (ctx, &target) in train_contexts.iter().zip(train_targets.iter()) {
            let prev = *ctx.last().unwrap() as usize;
            self.bigram_counts[prev * 256 + target as usize] += 1;
        }

        if verbose {
            // Report coverage
            let non_zero = self.bigram_counts.iter().filter(|&&c| c > 0).count();
            println!("    Bigram counts: {} non-zero entries out of {}", non_zero, 256 * 256);
        }
    }

    /// Predict: argmax of bigram counts for last context byte.
    pub fn predict(&self, context: &[u8]) -> u8 {
        let prev = *context.last().unwrap() as usize;
        let base = prev * 256;
        let mut best_idx = 0usize;
        let mut best_count = self.bigram_counts[base];
        for c in 1..256 {
            if self.bigram_counts[base + c] > best_count {
                best_count = self.bigram_counts[base + c];
                best_idx = c;
            }
        }
        best_idx as u8
    }

    /// Evaluate: returns (top1_accuracy, top5_accuracy).
    pub fn evaluate(&self, contexts: &[Vec<u8>], targets: &[u8]) -> (f64, f64) {
        let mut correct = 0usize;
        let mut top5 = 0usize;
        let n = contexts.len();

        for i in 0..n {
            let prev = *contexts[i].last().unwrap() as usize;
            let base = prev * 256;
            let target = targets[i] as usize;

            // Build scores from counts for top-k check
            let target_count = self.bigram_counts[base + target];

            // Top-1
            let pred = self.predict(&contexts[i]);
            if pred as usize == target {
                correct += 1;
            }

            // Top-5: count how many classes have strictly higher count
            let mut count_above = 0usize;
            for c in 0..256 {
                if self.bigram_counts[base + c] > target_count {
                    count_above += 1;
                    if count_above >= 5 {
                        break;
                    }
                }
            }
            if count_above < 5 {
                top5 += 1;
            }
        }

        (correct as f64 / n as f64, top5 as f64 / n as f64)
    }

    /// Evaluate bits-per-byte on a dataset.
    pub fn evaluate_bpb(&self, contexts: &[Vec<u8>], targets: &[u8]) -> f64 {
        let n = contexts.len();
        let mut total_bpb = 0.0f64;

        for i in 0..n {
            let prev = *contexts[i].last().unwrap() as usize;
            let base = prev * 256;

            // Build i32 scores from counts
            let mut scores = vec![0i32; 256];
            for c in 0..256 {
                scores[c] = self.bigram_counts[base + c] as i32;
            }
            total_bpb += stats::bpb_from_scores(&scores, targets[i] as usize);
        }

        total_bpb / n as f64
    }

    /// Generate text by repeatedly predicting next byte.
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

    /// Generate text with top-k sampling.
    pub fn generate_sampled(&self, seed_context: &[u8], n_bytes: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
        let mut context: Vec<u8> = seed_context.to_vec();
        let mut output = Vec::with_capacity(n_bytes);

        for _ in 0..n_bytes {
            let ctx_slice = if context.len() >= self.context_len {
                &context[context.len() - self.context_len..]
            } else {
                let mut padded = vec![b' '; self.context_len];
                let start = self.context_len - context.len();
                padded[start..].copy_from_slice(&context);
                let prev = *padded.last().unwrap() as usize;
                let base = prev * 256;
                let scores: Vec<i32> = (0..256).map(|c| self.bigram_counts[base + c] as i32).collect();
                let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
                output.push(next);
                context.push(next);
                continue;
            };

            let prev = *ctx_slice.last().unwrap() as usize;
            let base = prev * 256;
            let scores: Vec<i32> = (0..256).map(|c| self.bigram_counts[base + c] as i32).collect();
            let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
            output.push(next);
            context.push(next);
        }
        output
    }

    pub fn param_count(&self) -> usize {
        256 * 256 // bigram table entries
    }

    pub fn memory_bytes(&self) -> usize {
        256 * 256 * 4 // u32 counts
    }
}

// ═══════════════════════════════════════════════════════════════════
// HDC Encoding Engine (shared by Pure HDC and HDC+ELM)
// ═══════════════════════════════════════════════════════════════════

/// Shared HDC encoding logic: base vectors, N-gram computation, bundling.
struct HdcEncoder {
    hdc_dim: usize,       // D in bits (e.g. 4096)
    hdc_words: usize,     // D / 64
    max_ngram: usize,     // max N-gram order (default 3 = bigrams + trigrams)
    vocab_size: usize,    // 256

    /// Random base vectors: one D-bit vector per byte value.
    /// base_vectors[byte * hdc_words .. (byte+1) * hdc_words]
    base_vectors: Vec<u64>,

    /// Pre-rotated base vectors for each rotation amount 1..max_ngram-1.
    /// rotated_bases[rot-1][byte * hdc_words .. (byte+1) * hdc_words]
    /// This avoids recomputing rotations per N-gram (saves ~80% of encoding time).
    rotated_bases: Vec<Vec<u64>>,

    /// Feature dimension = (max_ngram - 1) * hdc_dim
    /// (one D-bit band per N-gram order: bigrams and trigrams)
    feature_dim: usize,
    feature_words: usize,
}

impl HdcEncoder {
    fn new(hdc_dim: usize, max_ngram: usize, rng: &mut Rng) -> Self {
        assert!(hdc_dim % 64 == 0, "hdc_dim must be a multiple of 64");
        assert!(max_ngram >= 2, "max_ngram must be at least 2 (bigrams)");
        let hdc_words = hdc_dim / 64;
        let vocab_size = 256;

        // Generate random D-bit base vectors for each byte value
        let base_vectors: Vec<u64> = (0..vocab_size * hdc_words)
            .map(|_| rng.next_u64())
            .collect();

        // Pre-compute rotated versions for each rotation amount
        let mut rotated_bases = Vec::with_capacity(max_ngram - 1);
        for rot in 1..max_ngram {
            let mut rotated = vec![0u64; vocab_size * hdc_words];
            for byte_val in 0..vocab_size {
                let src_start = byte_val * hdc_words;
                let dst_start = byte_val * hdc_words;
                simd::rotate_vector_left(
                    &base_vectors[src_start..src_start + hdc_words],
                    rot,
                    &mut rotated[dst_start..dst_start + hdc_words],
                );
            }
            rotated_bases.push(rotated);
        }

        let feature_dim = (max_ngram - 1) * hdc_dim;
        let feature_words = feature_dim / 64;

        HdcEncoder {
            hdc_dim,
            hdc_words,
            max_ngram,
            vocab_size,
            base_vectors,
            rotated_bases,
            feature_dim,
            feature_words,
        }
    }

    /// Get base vector for a byte value.
    #[inline]
    fn base(&self, byte_val: u8) -> &[u64] {
        let start = byte_val as usize * self.hdc_words;
        &self.base_vectors[start..start + self.hdc_words]
    }

    /// Get pre-rotated base vector (rotation amount `rot`, 1-indexed).
    #[inline]
    fn rotated_base(&self, byte_val: u8, rot: usize) -> &[u64] {
        debug_assert!(rot >= 1 && rot < self.max_ngram);
        let start = byte_val as usize * self.hdc_words;
        &self.rotated_bases[rot - 1][start..start + self.hdc_words]
    }

    /// Compute a single N-gram vector of given order at position `pos`.
    /// For bigram (order=2) at pos: base[ctx[pos-1]] XOR rotated_base[ctx[pos], 1]
    /// For trigram (order=3) at pos: base[ctx[pos-2]] XOR rotated_base[ctx[pos-1], 1] XOR rotated_base[ctx[pos], 2]
    /// Uses pre-rotated base vectors to avoid per-call rotation computation.
    fn compute_ngram(&self, context: &[u8], pos: usize, order: usize, out: &mut [u64]) {
        debug_assert!(order >= 2);
        debug_assert!(pos + 1 >= order, "Not enough context for this N-gram order");
        debug_assert_eq!(out.len(), self.hdc_words);

        // Start with the leftmost element (no rotation)
        let start_pos = pos + 1 - order;
        out.copy_from_slice(self.base(context[start_pos]));

        for k in 1..order {
            let byte_val = context[start_pos + k];
            let rotated = self.rotated_base(byte_val, k);
            // XOR bind
            for w in 0..self.hdc_words {
                out[w] ^= rotated[w];
            }
        }
    }

    /// Bundle all N-grams of a given order using a windowed approach.
    ///
    /// Instead of counting every N-gram (O(context_len × D) bit operations), we use a
    /// sliding window that focuses on the most recent N-grams (the strongest signal for
    /// next-byte prediction) and XOR-folds older ones. This reduces to O(window × D)
    /// counter ops + O(context_len × D/64) word ops.
    ///
    /// Approach: last `window` N-grams get precise counter-based bundling.
    /// Earlier N-grams are XOR-folded into a single "history" vector and added as one vote.
    fn bundle_ngrams(&self, context: &[u8], order: usize) -> Vec<u64> {
        let ctx_len = context.len();
        debug_assert!(ctx_len >= order);

        let n_ngrams = ctx_len - order + 1;
        let mut ngram_vec = vec![0u64; self.hdc_words];

        // For small N-gram counts, use simple XOR bundling (fast and sufficient)
        if n_ngrams <= 3 {
            let mut result = vec![0u64; self.hdc_words];
            if n_ngrams >= 1 {
                self.compute_ngram(context, order - 1, order, &mut result);
            }
            if n_ngrams >= 2 {
                self.compute_ngram(context, order, order, &mut ngram_vec);
                for w in 0..self.hdc_words { result[w] ^= ngram_vec[w]; }
            }
            if n_ngrams >= 3 {
                self.compute_ngram(context, order + 1, order, &mut ngram_vec);
                for w in 0..self.hdc_words { result[w] ^= ngram_vec[w]; }
            }
            return result;
        }

        // Window size: focus precise counting on last ~16 N-grams
        let window = 16usize.min(n_ngrams);
        let window_start = ctx_len - window; // first position in window (inclusive)

        // Phase 1: XOR-fold all N-grams before the window into a history vector
        let mut history = vec![0u64; self.hdc_words];
        let n_history = n_ngrams - window;
        if n_history > 0 {
            for pos in (order - 1)..window_start {
                self.compute_ngram(context, pos, order, &mut ngram_vec);
                for w in 0..self.hdc_words {
                    history[w] ^= ngram_vec[w];
                }
            }
        }

        // Phase 2: Precise counter-based bundling for the last `window` N-grams
        // Use i8 counters — window ≤ 16 fits comfortably
        let mut counters = vec![0i8; self.hdc_dim];
        for pos in window_start..ctx_len {
            self.compute_ngram(context, pos, order, &mut ngram_vec);
            for w in 0..self.hdc_words {
                let word = ngram_vec[w];
                let base = w * 64;
                for b in 0..64 {
                    if base + b < self.hdc_dim {
                        if (word >> b) & 1 == 1 {
                            counters[base + b] += 1;
                        } else {
                            counters[base + b] -= 1;
                        }
                    }
                }
            }
        }

        // Recency boost: last N-gram gets extra weight
        self.compute_ngram(context, ctx_len - 1, order, &mut ngram_vec);
        for w in 0..self.hdc_words {
            let word = ngram_vec[w];
            let base = w * 64;
            for b in 0..64 {
                if base + b < self.hdc_dim {
                    if (word >> b) & 1 == 1 {
                        counters[base + b] = counters[base + b].saturating_add(1);
                    } else {
                        counters[base + b] = counters[base + b].saturating_sub(1);
                    }
                }
            }
        }

        // Phase 3: Combine history + windowed counters → result
        // Counter >= 0 → bit 1 in result; then XOR with history to incorporate old context
        let mut result = vec![0u64; self.hdc_words];
        for w in 0..self.hdc_words {
            let base = w * 64;
            let mut word = 0u64;
            for b in 0..64 {
                if base + b < self.hdc_dim && counters[base + b] >= 0 {
                    word |= 1u64 << b;
                }
            }
            // XOR with history: incorporates the summary of older N-grams
            result[w] = word ^ history[w];
        }
        result
    }

    /// Full HDC encoding: concat(bundle_bigrams, bundle_trigrams, ...) → packed bits.
    /// Returns (max_ngram - 1) * hdc_words u64 words.
    fn encode_context_packed(&self, context: &[u8]) -> Vec<u64> {
        let mut result = Vec::with_capacity(self.feature_words);

        for order in 2..=self.max_ngram {
            if context.len() >= order {
                let bundled = self.bundle_ngrams(context, order);
                result.extend_from_slice(&bundled);
            } else {
                // Not enough context for this order — zero-fill
                result.extend(std::iter::repeat(0u64).take(self.hdc_words));
            }
        }

        debug_assert_eq!(result.len(), self.feature_words);
        result
    }

    /// HDC encoding to i8 {-1, +1} for perceptron scoring.
    fn encode_context_i8(&self, context: &[u8]) -> Vec<i8> {
        let packed = self.encode_context_packed(context);
        let mut features = vec![-1i8; self.feature_dim];

        for w in 0..packed.len() {
            let word = packed[w];
            let base = w * 64;
            for b in 0..64 {
                if base + b < self.feature_dim {
                    if (word >> b) & 1 == 1 {
                        features[base + b] = 1;
                    }
                }
            }
        }

        features
    }
}

// ═══════════════════════════════════════════════════════════════════
// Pure HDC Language Model
// ═══════════════════════════════════════════════════════════════════

pub struct BinaryLmHdc {
    context_len: usize,
    vocab_size: usize,
    encoder: HdcEncoder,

    /// Trained prototype weights: vocab_size × feature_dim int16 (flat, row-major).
    proto_flat: Vec<i16>,
    /// Running sum for weight averaging.
    proto_sum_flat: Vec<i32>,
    /// Averaged weights for inference.
    avg_proto: Vec<i16>,
    n_steps: i32,
    weight_clip: i16,
}

impl BinaryLmHdc {
    pub fn new(
        context_len: usize,
        hdc_dim: usize,
        max_ngram: usize,
        weight_clip: i16,
        rng: &mut Rng,
    ) -> Self {
        let vocab_size = 256;
        let encoder = HdcEncoder::new(hdc_dim, max_ngram, rng);
        let feature_dim = encoder.feature_dim;

        let total = vocab_size * feature_dim;
        BinaryLmHdc {
            context_len,
            vocab_size,
            encoder,
            proto_flat: vec![0i16; total],
            proto_sum_flat: vec![0i32; total],
            avg_proto: vec![0i16; total],
            n_steps: 0,
            weight_clip,
        }
    }

    fn feature_dim(&self) -> usize {
        self.encoder.feature_dim
    }

    /// Score all classes using current weights.
    #[inline]
    fn score_current_into(&self, features: &[i8], scores: &mut [i32]) {
        let fd = self.feature_dim();
        for c in 0..self.vocab_size {
            let start = c * fd;
            scores[c] = simd::dot_i8_i16(features, &self.proto_flat[start..start + fd]);
        }
    }

    /// Score all classes using averaged weights.
    #[inline]
    fn score_averaged_into(&self, features: &[i8], scores: &mut [i32]) {
        if self.n_steps > 0 {
            let fd = self.feature_dim();
            for c in 0..self.vocab_size {
                let start = c * fd;
                scores[c] = simd::dot_i8_i16(features, &self.avg_proto[start..start + fd]);
            }
        } else {
            for s in scores.iter_mut() { *s = 0; }
        }
    }

    fn recompute_avg_weights(&mut self) {
        if self.n_steps > 0 {
            let ns = self.n_steps as i32;
            for i in 0..self.avg_proto.len() {
                self.avg_proto[i] = (self.proto_sum_flat[i] / ns) as i16;
            }
        }
    }

    pub fn predict(&self, context: &[u8]) -> u8 {
        let features = self.encoder.encode_context_i8(context);
        let mut scores = vec![0i32; self.vocab_size];
        self.score_averaged_into(&features, &mut scores);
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
        let fd = self.feature_dim();
        let has_val = val_contexts.is_some() && val_targets.is_some();

        if verbose {
            println!("    HDC dim: {} bits ({} words), max N-gram: {}, feature dim: {}",
                     self.encoder.hdc_dim, self.encoder.hdc_words, self.encoder.max_ngram, fd);
            println!("    On-the-fly encoding (no precompute)");
        }

        // Best-snapshot tracking for early stopping
        let mut best_avg_weights: Vec<i16> = vec![0i16; self.vocab_size * fd];
        let mut best_val_acc = 0.0f64;
        let mut best_epoch = 0usize;

        let mut indices: Vec<usize> = (0..n).collect();
        let mut scores = vec![0i32; self.vocab_size];

        for epoch in 0..epochs {
            rng.shuffle(&mut indices);
            let mut n_errors = 0usize;

            for &idx in &indices {
                let features = self.encoder.encode_context_i8(&train_contexts[idx]);

                self.score_current_into(&features, &mut scores);
                let pred = argmax(&scores) as u8;

                if pred != train_targets[idx] {
                    let target = train_targets[idx] as usize;
                    let pred_c = pred as usize;
                    n_errors += 1;

                    let t_start = target * fd;
                    let p_start = pred_c * fd;
                    simd::update_weights_add_clip(
                        &mut self.proto_flat[t_start..t_start + fd],
                        &features,
                        self.weight_clip,
                    );
                    simd::update_weights_sub_clip(
                        &mut self.proto_flat[p_start..p_start + fd],
                        &features,
                        self.weight_clip,
                    );
                }
            }

            // Accumulate for averaging
            for c in 0..self.vocab_size {
                let start = c * fd;
                simd::accumulate_i16_to_i32(
                    &self.proto_flat[start..start + fd],
                    &mut self.proto_sum_flat[start..start + fd],
                );
            }
            self.n_steps += 1;

            self.recompute_avg_weights();

            // Early stopping
            if has_val {
                let val_ctx = val_contexts.unwrap();
                let val_t = val_targets.unwrap();
                let n_val_eval = val_ctx.len().min(5000);
                let mut val_correct = 0usize;
                for i in 0..n_val_eval {
                    let feat = self.encoder.encode_context_i8(&val_ctx[i]);
                    self.score_averaged_into(&feat, &mut scores);
                    if argmax(&scores) as u8 == val_t[i] {
                        val_correct += 1;
                    }
                }
                let val_acc = val_correct as f64 / n_val_eval as f64;
                if val_acc > best_val_acc {
                    best_val_acc = val_acc;
                    best_epoch = epoch + 1;
                    best_avg_weights.copy_from_slice(&self.avg_proto);
                }
            } else {
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                for i in 0..eval_n {
                    let feat = self.encoder.encode_context_i8(&train_contexts[i]);
                    self.score_averaged_into(&feat, &mut scores);
                    if argmax(&scores) as u8 == train_targets[i] {
                        correct += 1;
                    }
                }
                let train_acc = correct as f64 / eval_n as f64;
                if train_acc > best_val_acc {
                    best_val_acc = train_acc;
                    best_epoch = epoch + 1;
                    best_avg_weights.copy_from_slice(&self.avg_proto);
                }
            }

            // Verbose output
            let should_eval = verbose && (epoch == 0 || epoch == epochs - 1 || (epoch + 1) % 5 == 0);
            if should_eval {
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                let mut top5_cnt = 0usize;
                for i in 0..eval_n {
                    let feat = self.encoder.encode_context_i8(&train_contexts[i]);
                    self.score_averaged_into(&feat, &mut scores);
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
                println!(
                    "  Epoch {}/{}: top1={:.2}% top5={:.2}% errors={:.1}% (best@{}={:.2}%)",
                    epoch + 1, epochs, acc * 100.0, top5_acc * 100.0, err * 100.0,
                    best_epoch, best_val_acc * 100.0,
                );
            }
        }

        // Restore best snapshot
        self.avg_proto.copy_from_slice(&best_avg_weights);
        if verbose {
            println!("    Restored best weights from epoch {} (acc={:.2}%)", best_epoch, best_val_acc * 100.0);
        }
    }

    pub fn evaluate(&self, contexts: &[Vec<u8>], targets: &[u8]) -> (f64, f64) {
        let mut correct = 0usize;
        let mut top5 = 0usize;
        let n = contexts.len();
        let mut scores = vec![0i32; self.vocab_size];
        for i in 0..n {
            let features = self.encoder.encode_context_i8(&contexts[i]);
            self.score_averaged_into(&features, &mut scores);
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
        for i in 0..n {
            let features = self.encoder.encode_context_i8(&contexts[i]);
            self.score_averaged_into(&features, &mut scores);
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
        for _ in 0..n_bytes {
            let ctx_slice = if context.len() >= self.context_len {
                &context[context.len() - self.context_len..]
            } else {
                let mut padded = vec![b' '; self.context_len];
                let start = self.context_len - context.len();
                padded[start..].copy_from_slice(&context);
                let feat = self.encoder.encode_context_i8(&padded);
                self.score_averaged_into(&feat, &mut scores);
                let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
                output.push(next);
                context.push(next);
                continue;
            };
            let feat = self.encoder.encode_context_i8(ctx_slice);
            self.score_averaged_into(&feat, &mut scores);
            let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
            output.push(next);
            context.push(next);
        }
        output
    }

    pub fn param_count(&self) -> usize {
        let base = self.encoder.vocab_size * self.encoder.hdc_dim; // base vectors (binary)
        let proto = self.vocab_size * self.feature_dim(); // int16 prototypes
        base + proto
    }

    pub fn memory_bytes(&self) -> usize {
        let base = self.encoder.vocab_size * self.encoder.hdc_words * 8; // u64 base vectors
        let proto = self.vocab_size * self.feature_dim() * 2; // i16 prototypes
        base + proto
    }
}

// ═══════════════════════════════════════════════════════════════════
// HDC + ELM Hybrid Language Model
// ═══════════════════════════════════════════════════════════════════

pub struct BinaryLmHdcElm {
    context_len: usize,
    vocab_size: usize,
    hidden_dim: usize,
    encoder: HdcEncoder,

    /// Random binary hidden layer: hidden_dim × feature_words u64.
    hidden_weights: Vec<Vec<u64>>,
    hidden_thresholds: Vec<i32>,

    /// Trained output: vocab_size × hidden_dim int16 weights (flat, row-major).
    output_flat: Vec<i16>,
    output_sum_flat: Vec<i32>,
    avg_weights: Vec<i16>,
    n_steps: i32,
    weight_clip: i16,
}

impl BinaryLmHdcElm {
    pub fn new(
        context_len: usize,
        hdc_dim: usize,
        max_ngram: usize,
        hidden_dim: usize,
        weight_clip: i16,
        rng: &mut Rng,
    ) -> Self {
        let vocab_size = 256;
        let encoder = HdcEncoder::new(hdc_dim, max_ngram, rng);
        let feature_words = encoder.feature_words;
        let feature_bits = encoder.feature_dim;

        // Random hidden layer over HDC features
        let hidden_weights: Vec<Vec<u64>> = (0..hidden_dim)
            .map(|_| (0..feature_words).map(|_| rng.next_u64()).collect())
            .collect();

        let thresh_range = (feature_bits / 8) as i32;
        let hidden_thresholds: Vec<i32> = (0..hidden_dim)
            .map(|_| rng.next_i32_range(-thresh_range, thresh_range))
            .collect();

        let total = vocab_size * hidden_dim;
        BinaryLmHdcElm {
            context_len,
            vocab_size,
            hidden_dim,
            encoder,
            hidden_weights,
            hidden_thresholds,
            output_flat: vec![0i16; total],
            output_sum_flat: vec![0i32; total],
            avg_weights: vec![0i16; total],
            n_steps: 0,
            weight_clip,
        }
    }

    /// Forward pass through random hidden layer on HDC features.
    fn hidden_forward(&self, hdc_packed: &[u64]) -> Vec<i8> {
        let feature_bits = self.encoder.feature_dim as u32;
        let mut hidden = vec![0i8; self.hidden_dim];
        for j in 0..self.hidden_dim {
            let popcount = simd::xnor_popcount_wide(hdc_packed, &self.hidden_weights[j]);
            let dot = 2 * popcount as i32 - feature_bits as i32;
            hidden[j] = if dot >= self.hidden_thresholds[j] { 1 } else { -1 };
        }
        hidden
    }

    #[inline]
    fn score_current_into(&self, hidden: &[i8], scores: &mut [i32]) {
        for c in 0..self.vocab_size {
            let start = c * self.hidden_dim;
            scores[c] = simd::dot_i8_i16(hidden, &self.output_flat[start..start + self.hidden_dim]);
        }
    }

    #[inline]
    fn score_averaged_into(&self, hidden: &[i8], scores: &mut [i32]) {
        if self.n_steps > 0 {
            for c in 0..self.vocab_size {
                let start = c * self.hidden_dim;
                scores[c] = simd::dot_i8_i16(hidden, &self.avg_weights[start..start + self.hidden_dim]);
            }
        } else {
            for s in scores.iter_mut() { *s = 0; }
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

    pub fn predict(&self, context: &[u8]) -> u8 {
        let packed = self.encoder.encode_context_packed(context);
        let hidden = self.hidden_forward(&packed);
        let mut scores = vec![0i32; self.vocab_size];
        self.score_averaged_into(&hidden, &mut scores);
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
            println!("    HDC dim: {} bits, max N-gram: {}, feature dim: {}, hidden: {}",
                     self.encoder.hdc_dim, self.encoder.max_ngram, self.encoder.feature_dim, self.hidden_dim);
            println!("    On-the-fly HDC encoding + hidden computation");
        }

        // Best-snapshot tracking
        let mut best_avg_weights: Vec<i16> = vec![0i16; self.vocab_size * self.hidden_dim];
        let mut best_val_acc = 0.0f64;
        let mut best_epoch = 0usize;

        let mut indices: Vec<usize> = (0..n).collect();
        let mut scores = vec![0i32; self.vocab_size];

        for epoch in 0..epochs {
            rng.shuffle(&mut indices);
            let mut n_errors = 0usize;

            for &idx in &indices {
                let packed = self.encoder.encode_context_packed(&train_contexts[idx]);
                let hidden = self.hidden_forward(&packed);

                self.score_current_into(&hidden, &mut scores);
                let pred = argmax(&scores) as u8;

                if pred != train_targets[idx] {
                    let target = train_targets[idx] as usize;
                    let pred_c = pred as usize;
                    n_errors += 1;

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

            // Early stopping
            if has_val {
                let val_ctx = val_contexts.unwrap();
                let val_t = val_targets.unwrap();
                let n_val_eval = val_ctx.len().min(5000);
                let mut val_correct = 0usize;
                for i in 0..n_val_eval {
                    let p = self.encoder.encode_context_packed(&val_ctx[i]);
                    let h = self.hidden_forward(&p);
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
                }
            } else {
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                for i in 0..eval_n {
                    let p = self.encoder.encode_context_packed(&train_contexts[i]);
                    let h = self.hidden_forward(&p);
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
                }
            }

            // Verbose output
            let should_eval = verbose && (epoch == 0 || epoch == epochs - 1 || (epoch + 1) % 5 == 0);
            if should_eval {
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                let mut top5_cnt = 0usize;
                for i in 0..eval_n {
                    let p = self.encoder.encode_context_packed(&train_contexts[i]);
                    let h = self.hidden_forward(&p);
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
                println!(
                    "  Epoch {}/{}: top1={:.2}% top5={:.2}% errors={:.1}% (best@{}={:.2}%)",
                    epoch + 1, epochs, acc * 100.0, top5_acc * 100.0, err * 100.0,
                    best_epoch, best_val_acc * 100.0,
                );
            }
        }

        // Restore best snapshot
        self.avg_weights.copy_from_slice(&best_avg_weights);
        if verbose {
            println!("    Restored best weights from epoch {} (acc={:.2}%)", best_epoch, best_val_acc * 100.0);
        }
    }

    pub fn evaluate(&self, contexts: &[Vec<u8>], targets: &[u8]) -> (f64, f64) {
        let mut correct = 0usize;
        let mut top5 = 0usize;
        let n = contexts.len();
        let mut scores = vec![0i32; self.vocab_size];
        for i in 0..n {
            let packed = self.encoder.encode_context_packed(&contexts[i]);
            let hidden = self.hidden_forward(&packed);
            self.score_averaged_into(&hidden, &mut scores);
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
        for i in 0..n {
            let packed = self.encoder.encode_context_packed(&contexts[i]);
            let hidden = self.hidden_forward(&packed);
            self.score_averaged_into(&hidden, &mut scores);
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
        for _ in 0..n_bytes {
            let ctx_slice = if context.len() >= self.context_len {
                &context[context.len() - self.context_len..]
            } else {
                let mut padded = vec![b' '; self.context_len];
                let start = self.context_len - context.len();
                padded[start..].copy_from_slice(&context);
                let packed = self.encoder.encode_context_packed(&padded);
                let hidden = self.hidden_forward(&packed);
                self.score_averaged_into(&hidden, &mut scores);
                let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
                output.push(next);
                context.push(next);
                continue;
            };
            let packed = self.encoder.encode_context_packed(ctx_slice);
            let hidden = self.hidden_forward(&packed);
            self.score_averaged_into(&hidden, &mut scores);
            let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
            output.push(next);
            context.push(next);
        }
        output
    }

    pub fn param_count(&self) -> usize {
        let base = self.encoder.vocab_size * self.encoder.hdc_dim; // base vectors (binary)
        let hidden = self.hidden_dim * self.encoder.feature_dim; // hidden layer (binary)
        let output = self.vocab_size * self.hidden_dim; // output (int16)
        base + hidden + output
    }

    pub fn memory_bytes(&self) -> usize {
        let base = self.encoder.vocab_size * self.encoder.hdc_words * 8;
        let hidden_w = self.hidden_dim * self.encoder.feature_words * 8;
        let hidden_t = self.hidden_dim * 4;
        let output = self.vocab_size * self.hidden_dim * 2;
        base + hidden_w + hidden_t + output
    }
}
