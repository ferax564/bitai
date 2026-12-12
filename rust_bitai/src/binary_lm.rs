/// Binary Language Models — next-byte prediction trained natively with integer ops.
///
/// Two variants:
///   1. BinaryLmElm: Random binary embedding + random hidden layer + trained output
///      (the proven ELM approach, scaled to language modeling)
///   2. BinaryLmPerceptron: Random binary embedding + direct trained output
///      (simpler baseline, shows the value of the hidden layer)
///
/// Both train with the averaged perceptron update rule — no gradients, no floats.
/// This addresses BitNet's key limitation: expensive FP training.
///
/// Performance: flat data layouts + SIMD-accelerated scoring/update kernels
/// (ARM64 NEON intrinsics with scalar fallback for other platforms).

use crate::rng::Rng;
use crate::simd;
use crate::stats;

// ═══════════════════════════════════════════════════════════════════
// Common utilities
// ═══════════════════════════════════════════════════════════════════

/// XNOR + POPCOUNT on variable-width packed binary vectors.
/// Delegates to SIMD-accelerated wide kernel (4-way NEON on aarch64).
#[inline]
fn xnor_popcount(a: &[u64], b: &[u64]) -> u32 {
    simd::xnor_popcount_wide(a, b)
}

/// Convert XNOR+POPCOUNT result to signed dot product.
#[inline]
fn popcount_to_dot(popcount: u32, n_bits: u32) -> i32 {
    2 * popcount as i32 - n_bits as i32
}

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

/// Check if target is in top-k predictions.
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
// Binary ELM Language Model
// ═══════════════════════════════════════════════════════════════════

pub struct BinaryLmElm {
    context_len: usize,
    embed_dim: usize,       // bits per token embedding (e.g. 64)
    input_bits: usize,      // embed_words * 64
    input_words: usize,     // embed_words = context_len * words_per_pos
    hidden_dim: usize,
    vocab_size: usize,
    use_bigram: bool,
    words_per_pos: usize,   // 1 (unigram only) or 2 (unigram + bigram)

    /// Random binary embeddings: one u64 per (position, byte) pair.
    /// Indexed as: embeddings[position * 256 + byte_value]
    embeddings: Vec<u64>,

    /// Bigram embedding table: one u64 per (prev_byte, cur_byte) pair.
    /// Position-independent, shared across all positions. 256*256 = 65536 entries.
    bigram_embeds: Vec<u64>,

    /// Random binary hidden layer weights: hidden_dim × input_words u64.
    hidden_weights: Vec<Vec<u64>>,
    hidden_thresholds: Vec<i32>,

    /// Trained output: vocab_size × hidden_dim int16 weights (flat, row-major).
    output_flat: Vec<i16>,
    /// Running sum for weight averaging (flat, row-major).
    output_sum_flat: Vec<i32>,
    /// Precomputed averaged weights for inference (flat, row-major).
    avg_weights: Vec<i16>,
    n_steps: i32,
    /// Weight clipping range [-clip, clip]. Default 127 (int16), 63 for int8 training.
    weight_clip: i16,
}

impl BinaryLmElm {
    pub fn new(
        context_len: usize,
        embed_dim: usize,
        hidden_dim: usize,
        weight_clip: i16,
        rng: &mut Rng,
    ) -> Self {
        Self::new_with_bigram(context_len, embed_dim, hidden_dim, weight_clip, false, rng)
    }

    pub fn new_with_bigram(
        context_len: usize,
        embed_dim: usize,
        hidden_dim: usize,
        weight_clip: i16,
        use_bigram: bool,
        rng: &mut Rng,
    ) -> Self {
        assert_eq!(embed_dim, 64, "embed_dim must be 64 (one u64 per token)");
        let vocab_size = 256;
        let words_per_pos = if use_bigram { 2 } else { 1 };
        let input_words = context_len * words_per_pos;
        let input_bits = input_words * 64;

        // Position-dependent random binary embeddings
        let embeddings: Vec<u64> = (0..context_len * vocab_size)
            .map(|_| rng.next_u64())
            .collect();

        // Bigram embedding table (position-independent)
        let bigram_embeds: Vec<u64> = if use_bigram {
            (0..256 * 256).map(|_| rng.next_u64()).collect()
        } else {
            Vec::new()
        };

        // Random hidden layer (wider when using bigrams)
        let hidden_weights: Vec<Vec<u64>> = (0..hidden_dim)
            .map(|_| (0..input_words).map(|_| rng.next_u64()).collect())
            .collect();

        let thresh_range = (input_bits / 8) as i32;
        let hidden_thresholds: Vec<i32> = (0..hidden_dim)
            .map(|_| rng.next_i32_range(-thresh_range, thresh_range))
            .collect();

        let total = vocab_size * hidden_dim;
        let output_flat = vec![0i16; total];
        let output_sum_flat = vec![0i32; total];
        let avg_weights = vec![0i16; total];

        BinaryLmElm {
            context_len,
            embed_dim,
            input_bits,
            input_words,
            hidden_dim,
            vocab_size,
            use_bigram,
            words_per_pos,
            embeddings,
            bigram_embeds,
            hidden_weights,
            hidden_thresholds,
            output_flat,
            output_sum_flat,
            avg_weights,
            n_steps: 0,
            weight_clip,
        }
    }

    /// Embed context bytes into packed binary vector.
    /// When use_bigram: interleaved [uni_0, bi_0, uni_1, bi_1, ...] = 2*context_len words.
    fn embed_context(&self, context: &[u8]) -> Vec<u64> {
        let mut packed = vec![0u64; self.input_words];
        if self.use_bigram {
            for (pos, &byte_val) in context.iter().enumerate() {
                let uni = self.embeddings[pos * 256 + byte_val as usize];
                let prev = if pos > 0 { context[pos - 1] as usize } else { 0 };
                let bi = self.bigram_embeds[prev * 256 + byte_val as usize];
                packed[pos * 2] = uni;
                packed[pos * 2 + 1] = bi;
            }
        } else {
            for (pos, &byte_val) in context.iter().enumerate() {
                let emb = self.embeddings[pos * 256 + byte_val as usize];
                packed[pos] = emb;
            }
        }
        packed
    }

    /// Forward pass through random hidden layer.
    fn hidden_forward(&self, input: &[u64]) -> Vec<i8> {
        let mut hidden = vec![0i8; self.hidden_dim];
        for j in 0..self.hidden_dim {
            let popcount = xnor_popcount(input, &self.hidden_weights[j]);
            let dot = popcount_to_dot(popcount, self.input_bits as u32);
            hidden[j] = if dot >= self.hidden_thresholds[j] { 1 } else { -1 };
        }
        hidden
    }

    /// Score all classes using current weights with SIMD dot product.
    #[inline]
    fn score_current_into(&self, hidden: &[i8], scores: &mut [i32]) {
        for c in 0..self.vocab_size {
            let start = c * self.hidden_dim;
            scores[c] = simd::dot_i8_i16(hidden, &self.output_flat[start..start + self.hidden_dim]);
        }
    }

    /// Score all classes using precomputed averaged weights.
    #[inline]
    fn score_averaged_into(&self, hidden: &[i8], scores: &mut [i32]) {
        if self.n_steps > 0 {
            for c in 0..self.vocab_size {
                let start = c * self.hidden_dim;
                scores[c] = simd::dot_i8_i16(hidden, &self.avg_weights[start..start + self.hidden_dim]);
            }
        } else {
            self.score_current_into(hidden, scores);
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

    pub fn predict(&self, context: &[u8]) -> u8 {
        let input = self.embed_context(context);
        let hidden = self.hidden_forward(&input);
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
        no_precompute: bool,
    ) {
        let n = train_contexts.len();
        let has_val = val_contexts.is_some() && val_targets.is_some();

        // Pre-compute hidden activations (random layer is fixed) unless no_precompute
        let hidden_all: Option<Vec<Vec<i8>>> = if no_precompute {
            if verbose {
                println!("    On-the-fly mode: skipping pre-computation (saves memory)");
            }
            None
        } else {
            if verbose {
                println!("    Pre-computing hidden activations for {} samples...", n);
            }
            Some(train_contexts
                .iter()
                .map(|ctx| {
                    let input = self.embed_context(ctx);
                    self.hidden_forward(&input)
                })
                .collect())
        };

        // Pre-compute validation hidden activations for early stopping
        let val_hidden_all: Option<Vec<Vec<i8>>> = if has_val && !no_precompute {
            let val_ctx = val_contexts.unwrap();
            let n_val_eval = val_ctx.len().min(5000);
            if verbose {
                println!("    Pre-computing validation activations for {} samples...", n_val_eval);
            }
            Some(val_ctx[..n_val_eval]
                .iter()
                .map(|ctx| {
                    let input = self.embed_context(ctx);
                    self.hidden_forward(&input)
                })
                .collect())
        } else {
            None
        };

        // Best-snapshot tracking for early stopping
        let mut best_avg_weights: Vec<i16> = vec![0i16; self.vocab_size * self.hidden_dim];
        let mut best_val_acc = 0.0f64;
        let mut best_epoch = 0usize;

        let mut indices: Vec<usize> = (0..n).collect();
        let mut scores = vec![0i32; self.vocab_size];

        for epoch in 0..epochs {
            rng.shuffle(&mut indices);
            let mut n_errors = 0usize;

            for &idx in &indices {
                let hidden_owned;
                let hidden: &[i8] = if let Some(ref all) = hidden_all {
                    &all[idx]
                } else {
                    let input = self.embed_context(&train_contexts[idx]);
                    hidden_owned = self.hidden_forward(&input);
                    &hidden_owned
                };
                self.score_current_into(hidden, &mut scores);
                let pred = argmax(&scores) as u8;

                if pred != train_targets[idx] {
                    let target = train_targets[idx] as usize;
                    let pred_c = pred as usize;
                    n_errors += 1;

                    let t_start = target * self.hidden_dim;
                    let p_start = pred_c * self.hidden_dim;
                    simd::update_weights_add_clip(
                        &mut self.output_flat[t_start..t_start + self.hidden_dim],
                        hidden,
                        self.weight_clip,
                    );
                    simd::update_weights_sub_clip(
                        &mut self.output_flat[p_start..p_start + self.hidden_dim],
                        hidden,
                        self.weight_clip,
                    );
                }
            }

            // Accumulate for averaging using SIMD
            for c in 0..self.vocab_size {
                let start = c * self.hidden_dim;
                simd::accumulate_i16_to_i32(
                    &self.output_flat[start..start + self.hidden_dim],
                    &mut self.output_sum_flat[start..start + self.hidden_dim],
                );
            }
            self.n_steps += 1;

            // Recompute averaged weights for early stopping check
            self.recompute_avg_weights();

            // Early stopping: validation-based or training-based snapshot
            if has_val {
                if let Some(ref val_h) = val_hidden_all {
                    let val_t = val_targets.unwrap();
                    let n_val_eval = val_h.len();
                    let mut val_correct = 0usize;
                    for i in 0..n_val_eval {
                        self.score_averaged_into(&val_h[i], &mut scores);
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
                    // no_precompute: evaluate val on-the-fly
                    let val_ctx = val_contexts.unwrap();
                    let val_t = val_targets.unwrap();
                    let n_val_eval = val_ctx.len().min(5000);
                    let mut val_correct = 0usize;
                    for i in 0..n_val_eval {
                        let input = self.embed_context(&val_ctx[i]);
                        let h = self.hidden_forward(&input);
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
                }
            } else {
                // No validation set: use training accuracy for snapshot
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                if let Some(ref all) = hidden_all {
                    for i in 0..eval_n {
                        self.score_averaged_into(&all[i], &mut scores);
                        if argmax(&scores) as u8 == train_targets[i] {
                            correct += 1;
                        }
                    }
                } else {
                    for i in 0..eval_n {
                        let input = self.embed_context(&train_contexts[i]);
                        let h = self.hidden_forward(&input);
                        self.score_averaged_into(&h, &mut scores);
                        if argmax(&scores) as u8 == train_targets[i] {
                            correct += 1;
                        }
                    }
                }
                let train_acc = correct as f64 / eval_n as f64;
                if train_acc > best_val_acc {
                    best_val_acc = train_acc;
                    best_epoch = epoch + 1;
                    best_avg_weights.copy_from_slice(&self.avg_weights);
                }
            }

            // Verbose evaluation: first, last, and every 5th epoch
            let should_eval = verbose && (epoch == 0 || epoch == epochs - 1 || (epoch + 1) % 5 == 0);
            if should_eval {
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                let mut top5 = 0usize;
                if let Some(ref all) = hidden_all {
                    for i in 0..eval_n {
                        self.score_averaged_into(&all[i], &mut scores);
                        if argmax(&scores) as u8 == train_targets[i] {
                            correct += 1;
                        }
                        if in_top_k(&scores, train_targets[i] as usize, 5) {
                            top5 += 1;
                        }
                    }
                } else {
                    for i in 0..eval_n {
                        let input = self.embed_context(&train_contexts[i]);
                        let h = self.hidden_forward(&input);
                        self.score_averaged_into(&h, &mut scores);
                        if argmax(&scores) as u8 == train_targets[i] {
                            correct += 1;
                        }
                        if in_top_k(&scores, train_targets[i] as usize, 5) {
                            top5 += 1;
                        }
                    }
                }
                let acc = correct as f64 / eval_n as f64;
                let top5_acc = top5 as f64 / eval_n as f64;
                let err = n_errors as f64 / n as f64;
                println!(
                    "  Epoch {}/{}: top1={:.2}% top5={:.2}% errors={:.1}% (best@{}={:.2}%)",
                    epoch + 1,
                    epochs,
                    acc * 100.0,
                    top5_acc * 100.0,
                    err * 100.0,
                    best_epoch,
                    best_val_acc * 100.0,
                );
            }
        }

        // Restore best snapshot
        self.avg_weights.copy_from_slice(&best_avg_weights);
        if verbose {
            println!("    Restored best weights from epoch {} (acc={:.2}%)", best_epoch, best_val_acc * 100.0);
        }
    }

    /// Evaluate: returns (top1_accuracy, top5_accuracy).
    pub fn evaluate(&self, contexts: &[Vec<u8>], targets: &[u8]) -> (f64, f64) {
        let mut correct = 0usize;
        let mut top5 = 0usize;
        let n = contexts.len();
        let mut scores = vec![0i32; self.vocab_size];
        for i in 0..n {
            let input = self.embed_context(&contexts[i]);
            let hidden = self.hidden_forward(&input);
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

    pub fn param_count(&self) -> usize {
        let embed = self.context_len * 256; // binary params
        let bigram = if self.use_bigram { 256 * 256 } else { 0 }; // binary params
        let hidden = self.hidden_dim * self.input_words * 64; // binary params
        let output = self.vocab_size * self.hidden_dim; // int16 params
        embed + bigram + hidden + output
    }

    pub fn memory_bytes(&self) -> usize {
        let embed = self.context_len * 256 * 8; // u64 per entry
        let bigram = if self.use_bigram { 256 * 256 * 8 } else { 0 }; // 512KB
        let hidden_w = self.hidden_dim * self.input_words * 8;
        let hidden_t = self.hidden_dim * 4;
        let output = self.vocab_size * self.hidden_dim * 2; // int16
        embed + bigram + hidden_w + hidden_t + output
    }

    /// Generate text by repeatedly predicting next byte.
    pub fn generate(&self, seed_context: &[u8], n_bytes: usize) -> Vec<u8> {
        let mut context: Vec<u8> = seed_context.to_vec();
        let mut output = Vec::with_capacity(n_bytes);

        for _ in 0..n_bytes {
            let ctx_slice = if context.len() >= self.context_len {
                &context[context.len() - self.context_len..]
            } else {
                // Pad with spaces if context is shorter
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

    /// Evaluate bits-per-byte on a dataset. f64 for metrics only.
    pub fn evaluate_bpb(&self, contexts: &[Vec<u8>], targets: &[u8]) -> f64 {
        let n = contexts.len();
        let mut total_bpb = 0.0f64;
        let mut scores = vec![0i32; self.vocab_size];
        for i in 0..n {
            let input = self.embed_context(&contexts[i]);
            let hidden = self.hidden_forward(&input);
            self.score_averaged_into(&hidden, &mut scores);
            total_bpb += stats::bpb_from_scores(&scores, targets[i] as usize);
        }
        total_bpb / n as f64
    }

    /// Generate text with top-k sampling (instead of greedy argmax).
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
                let input = self.embed_context(&padded);
                let hidden = self.hidden_forward(&input);
                self.score_averaged_into(&hidden, &mut scores);
                let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
                output.push(next);
                context.push(next);
                continue;
            };

            let input = self.embed_context(ctx_slice);
            let hidden = self.hidden_forward(&input);
            self.score_averaged_into(&hidden, &mut scores);
            let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
            output.push(next);
            context.push(next);
        }
        output
    }

    /// Quantize averaged weights from i16 to i8 (lossless for values in [-127,127]).
    /// Returns the quantized weights vector.
    pub fn quantize_weights_i8(&self) -> Vec<i8> {
        self.avg_weights.iter().map(|&w| w as i8).collect()
    }

    /// Score all classes using i8 quantized weights with i8×i8 SIMD kernel.
    pub fn score_with_i8_weights(hidden: &[i8], weights_i8: &[i8], hidden_dim: usize, vocab_size: usize, scores: &mut [i32]) {
        for c in 0..vocab_size {
            let start = c * hidden_dim;
            scores[c] = simd::dot_i8_i8(hidden, &weights_i8[start..start + hidden_dim]);
        }
    }

    /// Evaluate using i8 quantized weights. Returns (top1_accuracy, top5_accuracy).
    pub fn evaluate_i8(&self, contexts: &[Vec<u8>], targets: &[u8], weights_i8: &[i8]) -> (f64, f64) {
        let mut correct = 0usize;
        let mut top5 = 0usize;
        let n = contexts.len();
        let mut scores = vec![0i32; self.vocab_size];
        for i in 0..n {
            let input = self.embed_context(&contexts[i]);
            let hidden = self.hidden_forward(&input);
            Self::score_with_i8_weights(&hidden, weights_i8, self.hidden_dim, self.vocab_size, &mut scores);
            if argmax(&scores) as u8 == targets[i] {
                correct += 1;
            }
            if in_top_k(&scores, targets[i] as usize, 5) {
                top5 += 1;
            }
        }
        (correct as f64 / n as f64, top5 as f64 / n as f64)
    }
}

// ═══════════════════════════════════════════════════════════════════
// Binary Perceptron Language Model (no hidden layer — direct baseline)
// ═══════════════════════════════════════════════════════════════════

pub struct BinaryLmPerceptron {
    context_len: usize,
    embed_dim: usize,
    embed_mult: usize, // number of random embeddings per position (default 1)
    input_dim: usize, // context_len * embed_dim * embed_mult
    input_words: usize, // input_dim / 64
    vocab_size: usize,

    /// Random binary embeddings: embed_mult u64 per (position, byte) pair.
    /// Indexed as: embeddings[(pos * embed_mult + k) * 256 + byte_value]
    embeddings: Vec<u64>,

    /// Trained weights: vocab_size × input_dim int16 (flat, row-major).
    h_flat: Vec<i16>,
    /// Running sum for weight averaging (flat, row-major).
    h_sum_flat: Vec<i32>,
    /// Packed sign bits of weights for XNOR+POPCOUNT scoring.
    /// vocab_size × input_words u64.
    w_packed: Vec<u64>,
    /// Precomputed averaged weights for inference (flat, row-major).
    avg_weights: Vec<i16>,
    n_steps: i32,
    weight_clip: i16,
}

impl BinaryLmPerceptron {
    pub fn new(context_len: usize, embed_dim: usize, embed_mult: usize, weight_clip: i16, rng: &mut Rng) -> Self {
        assert_eq!(embed_dim, 64, "embed_dim must be 64");
        assert!(embed_mult >= 1, "embed_mult must be >= 1");
        let vocab_size = 256;
        let input_dim = context_len * embed_dim * embed_mult;
        let input_words = input_dim / 64;

        // Position-dependent random embeddings: embed_mult u64 per (position, byte)
        let embeddings: Vec<u64> = (0..context_len * embed_mult * vocab_size)
            .map(|_| rng.next_u64())
            .collect();

        let total = vocab_size * input_dim;
        let h_flat = vec![0i16; total];
        let h_sum_flat = vec![0i32; total];
        let avg_weights = vec![0i16; total];
        // All weights start at 0 (>= 0), so all sign bits are 1
        let w_packed = vec![!0u64; vocab_size * input_words];

        BinaryLmPerceptron {
            context_len,
            embed_dim,
            embed_mult,
            input_dim,
            input_words,
            vocab_size,
            embeddings,
            h_flat,
            h_sum_flat,
            w_packed,
            avg_weights,
            n_steps: 0,
            weight_clip,
        }
    }

    /// Embed context into packed u64 vector (for XNOR+POPCOUNT scoring).
    fn embed_packed(&self, context: &[u8]) -> Vec<u64> {
        let mut packed = vec![0u64; self.input_words];
        for (pos, &byte_val) in context.iter().enumerate() {
            for k in 0..self.embed_mult {
                let emb = self.embeddings[(pos * self.embed_mult + k) * 256 + byte_val as usize];
                packed[pos * self.embed_mult + k] = emb;
            }
        }
        packed
    }

    /// Embed context and unpack to {-1, +1} for weight updates.
    fn embed_and_unpack(&self, context: &[u8]) -> Vec<i8> {
        let mut x = vec![-1i8; self.input_dim];
        for (pos, &byte_val) in context.iter().enumerate() {
            for k in 0..self.embed_mult {
                let emb = self.embeddings[(pos * self.embed_mult + k) * 256 + byte_val as usize];
                let base = (pos * self.embed_mult + k) * 64;
                for b in 0..64 {
                    if (emb >> b) & 1 == 1 {
                        x[base + b] = 1;
                    }
                }
            }
        }
        x
    }

    /// Repack sign bits for a single class row after weight update.
    #[inline]
    fn repack_row(&mut self, class: usize) {
        let w_start = class * self.input_dim;
        let p_start = class * self.input_words;
        simd::repack_row_sign_bits(
            &self.h_flat[w_start..w_start + self.input_dim],
            &mut self.w_packed[p_start..p_start + self.input_words],
        );
    }

    /// Score all classes using XNOR+POPCOUNT on packed sign bits.
    #[inline]
    fn score_binary_into(&self, x_packed: &[u64], scores: &mut [i32]) {
        let n_bits = self.input_dim as u32;
        for c in 0..self.vocab_size {
            let start = c * self.input_words;
            scores[c] = simd::dot_binary_xnor_popcount(
                x_packed,
                &self.w_packed[start..start + self.input_words],
                n_bits,
            );
        }
    }

    /// Score all classes using precomputed averaged weights (for inference).
    #[inline]
    fn score_averaged_into(&self, x: &[i8], scores: &mut [i32]) {
        if self.n_steps > 0 {
            for c in 0..self.vocab_size {
                let start = c * self.input_dim;
                scores[c] = simd::dot_i8_i16(x, &self.avg_weights[start..start + self.input_dim]);
            }
        } else {
            // Before any training, weights are all zero → scores are all zero
            for s in scores.iter_mut() {
                *s = 0;
            }
        }
    }

    /// Recompute averaged weights from h_sum / n_steps.
    fn recompute_avg_weights(&mut self) {
        if self.n_steps > 0 {
            let ns = self.n_steps as i32;
            for i in 0..self.avg_weights.len() {
                self.avg_weights[i] = (self.h_sum_flat[i] / ns) as i16;
            }
        }
    }

    pub fn predict(&self, context: &[u8]) -> u8 {
        let x = self.embed_and_unpack(context);
        let mut scores = vec![0i32; self.vocab_size];
        self.score_averaged_into(&x, &mut scores);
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

        // Pre-compute both packed (for scoring) and unpacked (for updates) embeddings
        if verbose {
            println!("    Pre-computing embeddings for {} samples...", n);
        }
        let x_packed_all: Vec<Vec<u64>> = train_contexts
            .iter()
            .map(|ctx| self.embed_packed(ctx))
            .collect();
        let x_all: Vec<Vec<i8>> = train_contexts
            .iter()
            .map(|ctx| self.embed_and_unpack(ctx))
            .collect();

        // Pre-compute validation embeddings for early stopping
        let val_x_all: Option<Vec<Vec<i8>>> = if has_val {
            let val_ctx = val_contexts.unwrap();
            let n_val_eval = val_ctx.len().min(5000);
            if verbose {
                println!("    Pre-computing validation embeddings for {} samples...", n_val_eval);
            }
            Some(val_ctx[..n_val_eval]
                .iter()
                .map(|ctx| self.embed_and_unpack(ctx))
                .collect())
        } else {
            None
        };

        // Best-snapshot tracking for early stopping
        let mut best_avg_weights: Vec<i16> = vec![0i16; self.vocab_size * self.input_dim];
        let mut best_val_acc = 0.0f64;
        let mut best_epoch = 0usize;

        let mut indices: Vec<usize> = (0..n).collect();
        let mut scores = vec![0i32; self.vocab_size];

        for epoch in 0..epochs {
            rng.shuffle(&mut indices);
            let mut n_errors = 0usize;

            for &idx in &indices {
                // Score with XNOR+POPCOUNT on packed sign bits
                self.score_binary_into(&x_packed_all[idx], &mut scores);
                let pred = argmax(&scores) as u8;

                if pred != train_targets[idx] {
                    let target = train_targets[idx] as usize;
                    let pred_c = pred as usize;
                    n_errors += 1;

                    let x = &x_all[idx];
                    let t_start = target * self.input_dim;
                    let p_start = pred_c * self.input_dim;
                    simd::update_weights_add_clip(
                        &mut self.h_flat[t_start..t_start + self.input_dim],
                        x,
                        self.weight_clip,
                    );
                    simd::update_weights_sub_clip(
                        &mut self.h_flat[p_start..p_start + self.input_dim],
                        x,
                        self.weight_clip,
                    );

                    // Repack sign bits for the two modified rows
                    self.repack_row(target);
                    self.repack_row(pred_c);
                }
            }

            // Accumulate for averaging using SIMD
            for c in 0..self.vocab_size {
                let start = c * self.input_dim;
                simd::accumulate_i16_to_i32(
                    &self.h_flat[start..start + self.input_dim],
                    &mut self.h_sum_flat[start..start + self.input_dim],
                );
            }
            self.n_steps += 1;

            // Recompute averaged weights for early stopping
            self.recompute_avg_weights();

            // Early stopping snapshot
            if has_val {
                let val_x = val_x_all.as_ref().unwrap();
                let val_t = val_targets.unwrap();
                let n_val_eval = val_x.len();
                let mut val_correct = 0usize;
                for i in 0..n_val_eval {
                    self.score_averaged_into(&val_x[i], &mut scores);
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
                    self.score_averaged_into(&x_all[i], &mut scores);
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

            // Verbose evaluation: first, last, and every 5th epoch
            let should_eval = verbose && (epoch == 0 || epoch == epochs - 1 || (epoch + 1) % 5 == 0);
            if should_eval {
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                let mut top5 = 0usize;
                for i in 0..eval_n {
                    self.score_averaged_into(&x_all[i], &mut scores);
                    if argmax(&scores) as u8 == train_targets[i] {
                        correct += 1;
                    }
                    if in_top_k(&scores, train_targets[i] as usize, 5) {
                        top5 += 1;
                    }
                }
                let acc = correct as f64 / eval_n as f64;
                let top5_acc = top5 as f64 / eval_n as f64;
                let err = n_errors as f64 / n as f64;
                println!(
                    "  Epoch {}/{}: top1={:.2}% top5={:.2}% errors={:.1}% (best@{}={:.2}%)",
                    epoch + 1,
                    epochs,
                    acc * 100.0,
                    top5_acc * 100.0,
                    err * 100.0,
                    best_epoch,
                    best_val_acc * 100.0,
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
            let x = self.embed_and_unpack(&contexts[i]);
            self.score_averaged_into(&x, &mut scores);
            if argmax(&scores) as u8 == targets[i] {
                correct += 1;
            }
            if in_top_k(&scores, targets[i] as usize, 5) {
                top5 += 1;
            }
        }
        (correct as f64 / n as f64, top5 as f64 / n as f64)
    }

    pub fn param_count(&self) -> usize {
        let embed = self.context_len * 256; // binary params
        let weights = self.vocab_size * self.input_dim; // int16 params
        embed + weights
    }

    pub fn memory_bytes(&self) -> usize {
        let embed = self.context_len * 256 * 8;
        let weights = self.vocab_size * self.input_dim * 2;
        embed + weights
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

    /// Evaluate bits-per-byte on a dataset.
    pub fn evaluate_bpb(&self, contexts: &[Vec<u8>], targets: &[u8]) -> f64 {
        let n = contexts.len();
        let mut total_bpb = 0.0f64;
        let mut scores = vec![0i32; self.vocab_size];
        for i in 0..n {
            let x = self.embed_and_unpack(&contexts[i]);
            self.score_averaged_into(&x, &mut scores);
            total_bpb += stats::bpb_from_scores(&scores, targets[i] as usize);
        }
        total_bpb / n as f64
    }

    /// Generate text with top-k sampling.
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
                let x = self.embed_and_unpack(&padded);
                self.score_averaged_into(&x, &mut scores);
                let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
                output.push(next);
                context.push(next);
                continue;
            };

            let x = self.embed_and_unpack(ctx_slice);
            self.score_averaged_into(&x, &mut scores);
            let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
            output.push(next);
            context.push(next);
        }
        output
    }

    /// Quantize averaged weights from i16 to i8.
    pub fn quantize_weights_i8(&self) -> Vec<i8> {
        self.avg_weights.iter().map(|&w| w as i8).collect()
    }

    /// Evaluate using i8 quantized weights. Returns (top1_accuracy, top5_accuracy).
    pub fn evaluate_i8(&self, contexts: &[Vec<u8>], targets: &[u8], weights_i8: &[i8]) -> (f64, f64) {
        let mut correct = 0usize;
        let mut top5 = 0usize;
        let n = contexts.len();
        let mut scores = vec![0i32; self.vocab_size];
        for i in 0..n {
            let x = self.embed_and_unpack(&contexts[i]);
            for c in 0..self.vocab_size {
                let start = c * self.input_dim;
                scores[c] = simd::dot_i8_i8(&x, &weights_i8[start..start + self.input_dim]);
            }
            if argmax(&scores) as u8 == targets[i] {
                correct += 1;
            }
            if in_top_k(&scores, targets[i] as usize, 5) {
                top5 += 1;
            }
        }
        (correct as f64 / n as f64, top5 as f64 / n as f64)
    }
}

// ═══════════════════════════════════════════════════════════════════
// Stacked 2-Layer Binary ELM Language Model
// ═══════════════════════════════════════════════════════════════════

/// Stacked 2-layer ELM: greedy layer-wise training, no inter-layer gradients.
///
/// Architecture:
///   Layer 1: input (context_len×64 bits) → hidden1_dim random hidden → 256-class perceptron
///   Layer 2: packed L1 hidden (hidden1_dim bits) → hidden2_dim random hidden → 256-class perceptron
///   Final: ensemble L1 avg scores + L2 avg scores → argmax
pub struct BinaryLmStackedElm {
    context_len: usize,
    embed_dim: usize,
    input_bits: usize,
    input_words: usize,
    hidden1_dim: usize,
    hidden2_dim: usize,
    hidden1_words: usize, // ceil(hidden1_dim / 64) — packed L1 output width
    vocab_size: usize,

    // Embeddings (shared with single-layer ELM)
    embeddings: Vec<u64>,

    // Layer 1: random projection
    hidden1_weights: Vec<Vec<u64>>,
    hidden1_thresholds: Vec<i32>,
    // Layer 1: trained output perceptron
    output1_flat: Vec<i16>,
    output1_sum_flat: Vec<i32>,
    avg_weights1: Vec<i16>,
    n_steps1: i32,

    // Layer 2: random projection from packed L1 hidden
    hidden2_weights: Vec<Vec<u64>>,
    hidden2_thresholds: Vec<i32>,
    // Layer 2: trained output perceptron
    output2_flat: Vec<i16>,
    output2_sum_flat: Vec<i32>,
    avg_weights2: Vec<i16>,
    n_steps2: i32,
    weight_clip: i16,
}

impl BinaryLmStackedElm {
    pub fn new(
        context_len: usize,
        embed_dim: usize,
        hidden1_dim: usize,
        hidden2_dim: usize,
        weight_clip: i16,
        rng: &mut Rng,
    ) -> Self {
        assert_eq!(embed_dim, 64, "embed_dim must be 64 (one u64 per token)");
        let vocab_size = 256;
        let input_bits = context_len * embed_dim;
        let input_words = input_bits / 64;
        let hidden1_words = (hidden1_dim + 63) / 64;

        // Position-dependent random binary embeddings
        let embeddings: Vec<u64> = (0..context_len * vocab_size)
            .map(|_| rng.next_u64())
            .collect();

        // Layer 1: random hidden weights
        let hidden1_weights: Vec<Vec<u64>> = (0..hidden1_dim)
            .map(|_| (0..input_words).map(|_| rng.next_u64()).collect())
            .collect();
        let thresh1_range = (input_bits / 8) as i32;
        let hidden1_thresholds: Vec<i32> = (0..hidden1_dim)
            .map(|_| rng.next_i32_range(-thresh1_range, thresh1_range))
            .collect();

        // Layer 2: random hidden weights (input is packed L1 hidden)
        let hidden2_weights: Vec<Vec<u64>> = (0..hidden2_dim)
            .map(|_| (0..hidden1_words).map(|_| rng.next_u64()).collect())
            .collect();
        let hidden1_bits = hidden1_dim; // 1 bit per hidden neuron
        let thresh2_range = (hidden1_bits / 8) as i32;
        let hidden2_thresholds: Vec<i32> = (0..hidden2_dim)
            .map(|_| rng.next_i32_range(-thresh2_range, thresh2_range))
            .collect();

        // Output perceptrons
        let total1 = vocab_size * hidden1_dim;
        let total2 = vocab_size * hidden2_dim;

        BinaryLmStackedElm {
            context_len,
            embed_dim,
            input_bits,
            input_words,
            hidden1_dim,
            hidden2_dim,
            hidden1_words,
            vocab_size,
            embeddings,
            hidden1_weights,
            hidden1_thresholds,
            output1_flat: vec![0i16; total1],
            output1_sum_flat: vec![0i32; total1],
            avg_weights1: vec![0i16; total1],
            n_steps1: 0,
            hidden2_weights,
            hidden2_thresholds,
            output2_flat: vec![0i16; total2],
            output2_sum_flat: vec![0i32; total2],
            avg_weights2: vec![0i16; total2],
            n_steps2: 0,
            weight_clip,
        }
    }

    /// Embed context bytes into packed binary vector.
    fn embed_context(&self, context: &[u8]) -> Vec<u64> {
        let mut packed = vec![0u64; self.input_words];
        for (pos, &byte_val) in context.iter().enumerate() {
            packed[pos] = self.embeddings[pos * 256 + byte_val as usize];
        }
        packed
    }

    /// Forward pass through Layer 1 random hidden layer.
    fn hidden1_forward(&self, input: &[u64]) -> Vec<i8> {
        let mut hidden = vec![0i8; self.hidden1_dim];
        for j in 0..self.hidden1_dim {
            let popcount = xnor_popcount(input, &self.hidden1_weights[j]);
            let dot = popcount_to_dot(popcount, self.input_bits as u32);
            hidden[j] = if dot >= self.hidden1_thresholds[j] { 1 } else { -1 };
        }
        hidden
    }

    /// Pack Layer 1 hidden activations ({-1,+1}) into u64 sign-bit words.
    fn pack_hidden1(&self, hidden1: &[i8]) -> Vec<u64> {
        let mut packed = vec![0u64; self.hidden1_words];
        simd::pack_i8_sign_bits(hidden1, &mut packed);
        packed
    }

    /// Forward pass through Layer 2 random hidden layer (input = packed L1 hidden).
    fn hidden2_forward(&self, packed_h1: &[u64]) -> Vec<i8> {
        let mut hidden = vec![0i8; self.hidden2_dim];
        let n_bits = self.hidden1_dim as u32;
        for j in 0..self.hidden2_dim {
            let popcount = xnor_popcount(packed_h1, &self.hidden2_weights[j]);
            let dot = popcount_to_dot(popcount, n_bits);
            hidden[j] = if dot >= self.hidden2_thresholds[j] { 1 } else { -1 };
        }
        hidden
    }

    /// Score using Layer 1 current weights.
    #[inline]
    fn score_current1_into(&self, hidden: &[i8], scores: &mut [i32]) {
        for c in 0..self.vocab_size {
            let start = c * self.hidden1_dim;
            scores[c] = simd::dot_i8_i16(hidden, &self.output1_flat[start..start + self.hidden1_dim]);
        }
    }

    /// Score using Layer 1 averaged weights.
    #[inline]
    fn score_averaged1_into(&self, hidden: &[i8], scores: &mut [i32]) {
        if self.n_steps1 > 0 {
            for c in 0..self.vocab_size {
                let start = c * self.hidden1_dim;
                scores[c] = simd::dot_i8_i16(hidden, &self.avg_weights1[start..start + self.hidden1_dim]);
            }
        } else {
            self.score_current1_into(hidden, scores);
        }
    }

    /// Score using Layer 2 current weights.
    #[inline]
    fn score_current2_into(&self, hidden: &[i8], scores: &mut [i32]) {
        for c in 0..self.vocab_size {
            let start = c * self.hidden2_dim;
            scores[c] = simd::dot_i8_i16(hidden, &self.output2_flat[start..start + self.hidden2_dim]);
        }
    }

    /// Score using Layer 2 averaged weights.
    #[inline]
    fn score_averaged2_into(&self, hidden: &[i8], scores: &mut [i32]) {
        if self.n_steps2 > 0 {
            for c in 0..self.vocab_size {
                let start = c * self.hidden2_dim;
                scores[c] = simd::dot_i8_i16(hidden, &self.avg_weights2[start..start + self.hidden2_dim]);
            }
        } else {
            self.score_current2_into(hidden, scores);
        }
    }

    fn recompute_avg_weights1(&mut self) {
        if self.n_steps1 > 0 {
            let ns = self.n_steps1 as i32;
            for i in 0..self.avg_weights1.len() {
                self.avg_weights1[i] = (self.output1_sum_flat[i] / ns) as i16;
            }
        }
    }

    fn recompute_avg_weights2(&mut self) {
        if self.n_steps2 > 0 {
            let ns = self.n_steps2 as i32;
            for i in 0..self.avg_weights2.len() {
                self.avg_weights2[i] = (self.output2_sum_flat[i] / ns) as i16;
            }
        }
    }

    /// Ensemble scoring: L1 avg scores + L2 avg scores.
    fn score_ensemble_into(&self, hidden1: &[i8], hidden2: &[i8], scores: &mut [i32]) {
        let mut scores1 = vec![0i32; self.vocab_size];
        self.score_averaged1_into(hidden1, &mut scores1);
        self.score_averaged2_into(hidden2, scores);
        for c in 0..self.vocab_size {
            scores[c] += scores1[c];
        }
    }

    /// Full forward pass: embed → L1 hidden → pack → L2 hidden.
    fn full_forward(&self, context: &[u8]) -> (Vec<i8>, Vec<i8>) {
        let input = self.embed_context(context);
        let h1 = self.hidden1_forward(&input);
        let packed_h1 = self.pack_hidden1(&h1);
        let h2 = self.hidden2_forward(&packed_h1);
        (h1, h2)
    }

    pub fn predict(&self, context: &[u8]) -> u8 {
        let (h1, h2) = self.full_forward(context);
        let mut scores = vec![0i32; self.vocab_size];
        self.score_ensemble_into(&h1, &h2, &mut scores);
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

        // ── Phase 1: Pre-compute Layer 1 hidden activations ──
        if verbose {
            println!("    Pre-computing Layer 1 hidden activations for {} samples...", n);
        }
        let hidden1_all: Vec<Vec<i8>> = train_contexts
            .iter()
            .map(|ctx| {
                let input = self.embed_context(ctx);
                self.hidden1_forward(&input)
            })
            .collect();

        // ── Phase 2: Train Layer 1 output perceptron ──
        if verbose {
            println!("    Training Layer 1 perceptron ({} hidden → {} output)...", self.hidden1_dim, self.vocab_size);
        }

        // Best-snapshot for L1
        let mut best_avg_weights1: Vec<i16> = vec![0i16; self.vocab_size * self.hidden1_dim];
        let mut best_l1_acc = 0.0f64;
        let mut best_l1_epoch = 0usize;

        // Pre-compute val L1 hidden
        let val_hidden1_all: Option<Vec<Vec<i8>>> = if has_val {
            let val_ctx = val_contexts.unwrap();
            let n_val_eval = val_ctx.len().min(5000);
            Some(val_ctx[..n_val_eval]
                .iter()
                .map(|ctx| {
                    let input = self.embed_context(ctx);
                    self.hidden1_forward(&input)
                })
                .collect())
        } else {
            None
        };

        let mut indices: Vec<usize> = (0..n).collect();
        let mut scores = vec![0i32; self.vocab_size];

        for epoch in 0..epochs {
            rng.shuffle(&mut indices);
            let mut n_errors = 0usize;

            for &idx in &indices {
                let hidden = &hidden1_all[idx];
                self.score_current1_into(hidden, &mut scores);
                let pred = argmax(&scores) as u8;

                if pred != train_targets[idx] {
                    let target = train_targets[idx] as usize;
                    let pred_c = pred as usize;
                    n_errors += 1;

                    let t_start = target * self.hidden1_dim;
                    let p_start = pred_c * self.hidden1_dim;
                    simd::update_weights_add_clip(
                        &mut self.output1_flat[t_start..t_start + self.hidden1_dim],
                        hidden,
                        self.weight_clip,
                    );
                    simd::update_weights_sub_clip(
                        &mut self.output1_flat[p_start..p_start + self.hidden1_dim],
                        hidden,
                        self.weight_clip,
                    );
                }
            }

            for c in 0..self.vocab_size {
                let start = c * self.hidden1_dim;
                simd::accumulate_i16_to_i32(
                    &self.output1_flat[start..start + self.hidden1_dim],
                    &mut self.output1_sum_flat[start..start + self.hidden1_dim],
                );
            }
            self.n_steps1 += 1;

            self.recompute_avg_weights1();

            // L1 early stopping
            if has_val {
                let val_h1 = val_hidden1_all.as_ref().unwrap();
                let val_t = val_targets.unwrap();
                let mut val_correct = 0usize;
                for i in 0..val_h1.len() {
                    self.score_averaged1_into(&val_h1[i], &mut scores);
                    if argmax(&scores) as u8 == val_t[i] { val_correct += 1; }
                }
                let val_acc = val_correct as f64 / val_h1.len() as f64;
                if val_acc > best_l1_acc { best_l1_acc = val_acc; best_l1_epoch = epoch + 1; best_avg_weights1.copy_from_slice(&self.avg_weights1); }
            } else {
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                for i in 0..eval_n {
                    self.score_averaged1_into(&hidden1_all[i], &mut scores);
                    if argmax(&scores) as u8 == train_targets[i] { correct += 1; }
                }
                let acc = correct as f64 / eval_n as f64;
                if acc > best_l1_acc { best_l1_acc = acc; best_l1_epoch = epoch + 1; best_avg_weights1.copy_from_slice(&self.avg_weights1); }
            }

            let should_eval = verbose && (epoch == 0 || epoch == epochs - 1 || (epoch + 1) % 5 == 0);
            if should_eval {
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                for i in 0..eval_n {
                    self.score_averaged1_into(&hidden1_all[i], &mut scores);
                    if argmax(&scores) as u8 == train_targets[i] {
                        correct += 1;
                    }
                }
                let acc = correct as f64 / eval_n as f64;
                let err = n_errors as f64 / n as f64;
                println!(
                    "  L1 Epoch {}/{}: top1={:.2}% errors={:.1}% (best@{}={:.2}%)",
                    epoch + 1, epochs, acc * 100.0, err * 100.0, best_l1_epoch, best_l1_acc * 100.0
                );
            }
        }
        // Restore best L1 weights
        self.avg_weights1.copy_from_slice(&best_avg_weights1);
        if verbose {
            println!("    L1: Restored best weights from epoch {} (acc={:.2}%)", best_l1_epoch, best_l1_acc * 100.0);
        }

        // ── Phase 3: Pack Layer 1 hidden activations ──
        if verbose {
            println!("    Packing Layer 1 hidden → {} u64 words per sample...", self.hidden1_words);
        }
        let packed_h1_all: Vec<Vec<u64>> = hidden1_all
            .iter()
            .map(|h1| self.pack_hidden1(h1))
            .collect();

        // ── Phase 4: Compute Layer 2 hidden activations ──
        if verbose {
            println!("    Computing Layer 2 hidden activations ({} hidden)...", self.hidden2_dim);
        }
        let hidden2_all: Vec<Vec<i8>> = packed_h1_all
            .iter()
            .map(|packed| self.hidden2_forward(packed))
            .collect();

        // Pre-compute val L2 hidden
        let val_hidden2_all: Option<Vec<Vec<i8>>> = if has_val {
            let val_h1 = val_hidden1_all.as_ref().unwrap();
            Some(val_h1.iter()
                .map(|h1| {
                    let packed = self.pack_hidden1(h1);
                    self.hidden2_forward(&packed)
                })
                .collect())
        } else {
            None
        };

        // ── Phase 5: Train Layer 2 output perceptron ──
        if verbose {
            println!("    Training Layer 2 perceptron ({} hidden → {} output)...", self.hidden2_dim, self.vocab_size);
        }

        // Best-snapshot for L2
        let mut best_avg_weights2: Vec<i16> = vec![0i16; self.vocab_size * self.hidden2_dim];
        let mut best_l2_acc = 0.0f64;
        let mut best_l2_epoch = 0usize;

        for epoch in 0..epochs {
            rng.shuffle(&mut indices);
            let mut n_errors = 0usize;

            for &idx in &indices {
                let hidden = &hidden2_all[idx];
                self.score_current2_into(hidden, &mut scores);
                let pred = argmax(&scores) as u8;

                if pred != train_targets[idx] {
                    let target = train_targets[idx] as usize;
                    let pred_c = pred as usize;
                    n_errors += 1;

                    let t_start = target * self.hidden2_dim;
                    let p_start = pred_c * self.hidden2_dim;
                    simd::update_weights_add_clip(
                        &mut self.output2_flat[t_start..t_start + self.hidden2_dim],
                        hidden,
                        self.weight_clip,
                    );
                    simd::update_weights_sub_clip(
                        &mut self.output2_flat[p_start..p_start + self.hidden2_dim],
                        hidden,
                        self.weight_clip,
                    );
                }
            }

            for c in 0..self.vocab_size {
                let start = c * self.hidden2_dim;
                simd::accumulate_i16_to_i32(
                    &self.output2_flat[start..start + self.hidden2_dim],
                    &mut self.output2_sum_flat[start..start + self.hidden2_dim],
                );
            }
            self.n_steps2 += 1;

            self.recompute_avg_weights2();

            // L2 early stopping (ensemble accuracy on val)
            if has_val {
                let val_h1 = val_hidden1_all.as_ref().unwrap();
                let val_h2 = val_hidden2_all.as_ref().unwrap();
                let val_t = val_targets.unwrap();
                let mut val_correct = 0usize;
                for i in 0..val_h1.len() {
                    self.score_ensemble_into(&val_h1[i], &val_h2[i], &mut scores);
                    if argmax(&scores) as u8 == val_t[i] { val_correct += 1; }
                }
                let val_acc = val_correct as f64 / val_h1.len() as f64;
                if val_acc > best_l2_acc { best_l2_acc = val_acc; best_l2_epoch = epoch + 1; best_avg_weights2.copy_from_slice(&self.avg_weights2); }
            } else {
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                for i in 0..eval_n {
                    self.score_ensemble_into(&hidden1_all[i], &hidden2_all[i], &mut scores);
                    if argmax(&scores) as u8 == train_targets[i] { correct += 1; }
                }
                let acc = correct as f64 / eval_n as f64;
                if acc > best_l2_acc { best_l2_acc = acc; best_l2_epoch = epoch + 1; best_avg_weights2.copy_from_slice(&self.avg_weights2); }
            }

            let should_eval = verbose && (epoch == 0 || epoch == epochs - 1 || (epoch + 1) % 5 == 0);
            if should_eval {
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                let mut correct_ensemble = 0usize;
                for i in 0..eval_n {
                    self.score_averaged2_into(&hidden2_all[i], &mut scores);
                    if argmax(&scores) as u8 == train_targets[i] {
                        correct += 1;
                    }
                    self.score_ensemble_into(&hidden1_all[i], &hidden2_all[i], &mut scores);
                    if argmax(&scores) as u8 == train_targets[i] {
                        correct_ensemble += 1;
                    }
                }
                let acc = correct as f64 / eval_n as f64;
                let acc_ens = correct_ensemble as f64 / eval_n as f64;
                let err = n_errors as f64 / n as f64;
                println!(
                    "  L2 Epoch {}/{}: L2_top1={:.2}% ensemble={:.2}% errors={:.1}% (best@{}={:.2}%)",
                    epoch + 1, epochs, acc * 100.0, acc_ens * 100.0, err * 100.0,
                    best_l2_epoch, best_l2_acc * 100.0
                );
            }
        }
        // Restore best L2 weights
        self.avg_weights2.copy_from_slice(&best_avg_weights2);
        if verbose {
            println!("    L2: Restored best weights from epoch {} (ensemble acc={:.2}%)", best_l2_epoch, best_l2_acc * 100.0);
        }
    }

    /// Evaluate: returns (top1_accuracy, top5_accuracy) using ensemble scoring.
    pub fn evaluate(&self, contexts: &[Vec<u8>], targets: &[u8]) -> (f64, f64) {
        let mut correct = 0usize;
        let mut top5 = 0usize;
        let n = contexts.len();
        let mut scores = vec![0i32; self.vocab_size];
        for i in 0..n {
            let (h1, h2) = self.full_forward(&contexts[i]);
            self.score_ensemble_into(&h1, &h2, &mut scores);
            if argmax(&scores) as u8 == targets[i] {
                correct += 1;
            }
            if in_top_k(&scores, targets[i] as usize, 5) {
                top5 += 1;
            }
        }
        (correct as f64 / n as f64, top5 as f64 / n as f64)
    }

    pub fn param_count(&self) -> usize {
        let embed = self.context_len * 256;
        let hidden1 = self.hidden1_dim * self.input_words * 64;
        let output1 = self.vocab_size * self.hidden1_dim;
        let hidden2 = self.hidden2_dim * self.hidden1_words * 64;
        let output2 = self.vocab_size * self.hidden2_dim;
        embed + hidden1 + output1 + hidden2 + output2
    }

    pub fn trainable_param_count(&self) -> usize {
        self.vocab_size * self.hidden1_dim + self.vocab_size * self.hidden2_dim
    }

    pub fn memory_bytes(&self) -> usize {
        let embed = self.context_len * 256 * 8;
        let h1_w = self.hidden1_dim * self.input_words * 8;
        let h1_t = self.hidden1_dim * 4;
        let out1 = self.vocab_size * self.hidden1_dim * 2;
        let h2_w = self.hidden2_dim * self.hidden1_words * 8;
        let h2_t = self.hidden2_dim * 4;
        let out2 = self.vocab_size * self.hidden2_dim * 2;
        embed + h1_w + h1_t + out1 + h2_w + h2_t + out2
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

    /// Evaluate bits-per-byte using ensemble scoring.
    pub fn evaluate_bpb(&self, contexts: &[Vec<u8>], targets: &[u8]) -> f64 {
        let n = contexts.len();
        let mut total_bpb = 0.0f64;
        let mut scores = vec![0i32; self.vocab_size];
        for i in 0..n {
            let (h1, h2) = self.full_forward(&contexts[i]);
            self.score_ensemble_into(&h1, &h2, &mut scores);
            total_bpb += stats::bpb_from_scores(&scores, targets[i] as usize);
        }
        total_bpb / n as f64
    }

    /// Generate text with top-k sampling using ensemble scoring.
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
                let (h1, h2) = self.full_forward(&padded);
                self.score_ensemble_into(&h1, &h2, &mut scores);
                let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
                output.push(next);
                context.push(next);
                continue;
            };

            let (h1, h2) = self.full_forward(ctx_slice);
            self.score_ensemble_into(&h1, &h2, &mut scores);
            let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
            output.push(next);
            context.push(next);
        }
        output
    }

    /// Quantize both layers' averaged weights from i16 to i8.
    /// Returns (layer1_weights_i8, layer2_weights_i8).
    pub fn quantize_weights_i8(&self) -> (Vec<i8>, Vec<i8>) {
        let w1: Vec<i8> = self.avg_weights1.iter().map(|&w| w as i8).collect();
        let w2: Vec<i8> = self.avg_weights2.iter().map(|&w| w as i8).collect();
        (w1, w2)
    }

    /// Evaluate using i8 quantized weights. Returns (top1_accuracy, top5_accuracy).
    pub fn evaluate_i8(&self, contexts: &[Vec<u8>], targets: &[u8], weights1_i8: &[i8], weights2_i8: &[i8]) -> (f64, f64) {
        let mut correct = 0usize;
        let mut top5 = 0usize;
        let n = contexts.len();
        let mut scores = vec![0i32; self.vocab_size];
        let mut scores1 = vec![0i32; self.vocab_size];
        for i in 0..n {
            let (h1, h2) = self.full_forward(&contexts[i]);
            // Score with i8 weights for both layers, then ensemble
            for c in 0..self.vocab_size {
                let s1 = c * self.hidden1_dim;
                scores1[c] = simd::dot_i8_i8(&h1, &weights1_i8[s1..s1 + self.hidden1_dim]);
                let s2 = c * self.hidden2_dim;
                scores[c] = simd::dot_i8_i8(&h2, &weights2_i8[s2..s2 + self.hidden2_dim]);
                scores[c] += scores1[c];
            }
            if argmax(&scores) as u8 == targets[i] {
                correct += 1;
            }
            if in_top_k(&scores, targets[i] as usize, 5) {
                top5 += 1;
            }
        }
        (correct as f64 / n as f64, top5 as f64 / n as f64)
    }
}
