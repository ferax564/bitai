/// Binary Hamming Attention Language Model — content-based addressing with integer ops.
///
/// Architecture:
///   1. Embed: position-dependent random binary embeddings (same as BinaryLmElm)
///   2. Multi-head Hamming Attention:
///      - For each head: XOR-aggregate query, Hamming similarity per position, hard top-K
///      - Concatenate selected embeddings across heads → attended input (H*K u64 words)
///   3. Hidden layer: XNOR+POPCOUNT on attended input (same mechanism as ELM)
///   4. Output: averaged perceptron (256-class, trained)
///
/// The key insight: attention acts as content-dependent *reordering/selection* of positions.
/// Instead of every position contributing equally to each hidden neuron's XNOR+POPCOUNT,
/// irrelevant positions are replaced with duplicates of relevant ones, boosting signal-to-noise.
///
/// All operations are integer: XNOR, POPCOUNT, XOR, compare, integer add/sub — no gradients.

use crate::rng::Rng;
use crate::simd;
use crate::stats;

// ═══════════════════════════════════════════════════════════════════
// Common utilities (same as binary_lm.rs)
// ═══════════════════════════════════════════════════════════════════

#[inline]
fn xnor_popcount(a: &[u64], b: &[u64]) -> u32 {
    simd::xnor_popcount_wide(a, b)
}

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

/// Find top-K indices by repeated argmax with masking.
/// O(context_len * K) — simple and sufficient for K=32, context=128.
fn top_k_indices(sim: &[u32], k: usize) -> Vec<usize> {
    let n = sim.len();
    let mut selected = Vec::with_capacity(k);
    let mut used = vec![false; n];

    for _ in 0..k {
        let mut best_idx = 0;
        let mut best_val = 0u32;
        let mut found = false;
        for j in 0..n {
            if !used[j] && (!found || sim[j] > best_val) {
                best_val = sim[j];
                best_idx = j;
                found = true;
            }
        }
        selected.push(best_idx);
        used[best_idx] = true;
    }

    selected
}

// ═══════════════════════════════════════════════════════════════════
// Binary Hamming Attention ELM Language Model
// ═══════════════════════════════════════════════════════════════════

pub struct BinaryLmAttentionElm {
    context_len: usize,
    embed_dim: usize,         // 64 bits per position
    n_heads: usize,           // H (default 4)
    top_k: usize,             // K per head (default 32)
    attended_words: usize,    // H * K * words_per_pos (total selected words)
    attended_bits: usize,     // attended_words * 64
    hidden_dim: usize,
    vocab_size: usize,
    use_bigram: bool,
    words_per_pos: usize,     // 1 (unigram only) or 2 (unigram + bigram)

    /// Random binary embeddings: one u64 per (position, byte) pair.
    /// Indexed as: embeddings[position * 256 + byte_value]
    embeddings: Vec<u64>,

    /// Bigram embedding table (position-independent, 256×256 entries).
    bigram_embeds: Vec<u64>,

    /// Per-head XOR bias masks: n_heads u64 values.
    head_masks: Vec<u64>,

    /// Per-head query position masks: which positions contribute to the query.
    head_query_positions: Vec<Vec<bool>>,

    /// Per-head include/invert mask for query positions.
    head_pos_include: Vec<Vec<bool>>,

    /// Random binary hidden layer weights: hidden_dim × attended_words u64.
    hidden_weights: Vec<Vec<u64>>,
    hidden_thresholds: Vec<i32>,

    /// Trained output: vocab_size × hidden_dim int16 weights (flat, row-major).
    output_flat: Vec<i16>,
    /// Running sum for weight averaging (flat, row-major).
    output_sum_flat: Vec<i32>,
    /// Precomputed averaged weights for inference (flat, row-major).
    avg_weights: Vec<i16>,
    n_steps: i32,
    weight_clip: i16,
}

impl BinaryLmAttentionElm {
    pub fn new(
        context_len: usize,
        embed_dim: usize,
        n_heads: usize,
        top_k: usize,
        hidden_dim: usize,
        weight_clip: i16,
        rng: &mut Rng,
    ) -> Self {
        Self::new_with_bigram(context_len, embed_dim, n_heads, top_k, hidden_dim, weight_clip, false, rng)
    }

    pub fn new_with_bigram(
        context_len: usize,
        embed_dim: usize,
        n_heads: usize,
        top_k: usize,
        hidden_dim: usize,
        weight_clip: i16,
        use_bigram: bool,
        rng: &mut Rng,
    ) -> Self {
        assert_eq!(embed_dim, 64, "embed_dim must be 64 (one u64 per token)");
        assert!(n_heads > 0, "n_heads must be > 0");
        assert!(top_k > 0 && top_k <= context_len, "top_k must be in [1, context_len]");
        let vocab_size = 256;
        let words_per_pos = if use_bigram { 2 } else { 1 };
        let attended_words = n_heads * top_k * words_per_pos;
        let attended_bits = attended_words * 64;

        // Position-dependent random binary embeddings
        let embeddings: Vec<u64> = (0..context_len * vocab_size)
            .map(|_| rng.next_u64())
            .collect();

        // Bigram table
        let bigram_embeds: Vec<u64> = if use_bigram {
            (0..256 * 256).map(|_| rng.next_u64()).collect()
        } else {
            Vec::new()
        };

        // Per-head XOR bias masks
        let head_masks: Vec<u64> = (0..n_heads)
            .map(|_| rng.next_u64())
            .collect();

        // Per-head query position masks with recency bias.
        let recency_boundary = context_len - context_len / 4;
        let head_query_positions: Vec<Vec<bool>> = (0..n_heads)
            .map(|_| {
                (0..context_len)
                    .map(|pos| {
                        if pos >= recency_boundary {
                            (rng.next_u64() & 3) == 0
                        } else {
                            (rng.next_u64() & 15) == 0
                        }
                    })
                    .collect()
            })
            .collect();

        // Per-head include/invert mask
        let head_pos_include: Vec<Vec<bool>> = (0..n_heads)
            .map(|_| {
                (0..context_len)
                    .map(|_| rng.next_u64() & 1 == 1)
                    .collect()
            })
            .collect();

        // Hidden layer weights operate on attended input
        let hidden_weights: Vec<Vec<u64>> = (0..hidden_dim)
            .map(|_| (0..attended_words).map(|_| rng.next_u64()).collect())
            .collect();

        let thresh_range = (attended_bits / 8) as i32;
        let hidden_thresholds: Vec<i32> = (0..hidden_dim)
            .map(|_| rng.next_i32_range(-thresh_range, thresh_range))
            .collect();

        let total = vocab_size * hidden_dim;
        let output_flat = vec![0i16; total];
        let output_sum_flat = vec![0i32; total];
        let avg_weights = vec![0i16; total];

        BinaryLmAttentionElm {
            context_len,
            embed_dim,
            n_heads,
            top_k,
            attended_words,
            attended_bits,
            hidden_dim,
            vocab_size,
            use_bigram,
            words_per_pos,
            embeddings,
            bigram_embeds,
            head_masks,
            head_query_positions,
            head_pos_include,
            hidden_weights,
            hidden_thresholds,
            output_flat,
            output_sum_flat,
            avg_weights,
            n_steps: 0,
            weight_clip,
        }
    }

    /// Embed context bytes into per-position u64 values (unigram only, for attention queries).
    fn embed_positions_uni(&self, context: &[u8]) -> Vec<u64> {
        let mut values = vec![0u64; self.context_len];
        for (pos, &byte_val) in context.iter().enumerate() {
            values[pos] = self.embeddings[pos * 256 + byte_val as usize];
        }
        values
    }

    /// Embed context with optional bigram: returns per-position data.
    /// For bigram mode, also returns bigram embeddings for each position.
    fn embed_bigrams(&self, context: &[u8]) -> Vec<u64> {
        let mut bigrams = vec![0u64; self.context_len];
        for (pos, &byte_val) in context.iter().enumerate() {
            let prev = if pos > 0 { context[pos - 1] as usize } else { 0 };
            bigrams[pos] = self.bigram_embeds[prev * 256 + byte_val as usize];
        }
        bigrams
    }

    /// Multi-head Hamming attention: content-dependent position selection.
    ///
    /// Attention queries use unigram embeddings only (for Hamming similarity).
    /// When bigrams are enabled, the gathered output includes both unigram and bigram
    /// words for each selected position.
    fn attend(&self, uni_values: &[u64], bi_values: Option<&[u64]>) -> Vec<u64> {
        let mut attended = vec![0u64; self.attended_words];
        let mut sim = vec![0u32; self.context_len];

        for h in 0..self.n_heads {
            // Build query from unigram embeddings
            let mut query = 0u64;
            for pos in 0..self.context_len {
                if self.head_query_positions[h][pos] {
                    if self.head_pos_include[h][pos] {
                        query ^= uni_values[pos];
                    } else {
                        query ^= !uni_values[pos];
                    }
                }
            }
            query ^= self.head_masks[h];

            // Hamming similarity (on unigrams)
            for pos in 0..self.context_len {
                sim[pos] = (!(query ^ uni_values[pos])).count_ones();
            }

            // Hard top-K selection
            let selected = top_k_indices(&sim, self.top_k);

            // Gather selected position embeddings
            if self.use_bigram {
                let bi = bi_values.unwrap();
                let out_base = h * self.top_k * 2;
                for (k, &sel_pos) in selected.iter().enumerate() {
                    attended[out_base + k * 2] = uni_values[sel_pos];
                    attended[out_base + k * 2 + 1] = bi[sel_pos];
                }
            } else {
                let out_base = h * self.top_k;
                for (k, &sel_pos) in selected.iter().enumerate() {
                    attended[out_base + k] = uni_values[sel_pos];
                }
            }
        }

        attended
    }

    /// Forward pass through random hidden layer (operates on attended input).
    fn hidden_forward(&self, attended: &[u64]) -> Vec<i8> {
        let mut hidden = vec![0i8; self.hidden_dim];
        for j in 0..self.hidden_dim {
            let popcount = xnor_popcount(attended, &self.hidden_weights[j]);
            let dot = popcount_to_dot(popcount, self.attended_bits as u32);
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

    /// Full embed+attend helper for this model.
    fn embed_and_attend(&self, context: &[u8]) -> Vec<u64> {
        let uni = self.embed_positions_uni(context);
        if self.use_bigram {
            let bi = self.embed_bigrams(context);
            self.attend(&uni, Some(&bi))
        } else {
            self.attend(&uni, None)
        }
    }

    pub fn predict(&self, context: &[u8]) -> u8 {
        let attended = self.embed_and_attend(context);
        let hidden = self.hidden_forward(&attended);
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

        // Pre-compute embed → attend → hidden for all training samples.
        // All layers are frozen random, so these are deterministic.
        if verbose {
            println!("    Pre-computing attention + hidden activations for {} samples...", n);
        }
        let hidden_all: Vec<Vec<i8>> = train_contexts
            .iter()
            .map(|ctx| {
                let attended = self.embed_and_attend(ctx);
                self.hidden_forward(&attended)
            })
            .collect();

        // Pre-compute validation hidden activations for early stopping
        let val_hidden_all: Option<Vec<Vec<i8>>> = if has_val {
            let val_ctx = val_contexts.unwrap();
            let n_val_eval = val_ctx.len().min(5000);
            if verbose {
                println!("    Pre-computing validation activations for {} samples...", n_val_eval);
            }
            Some(val_ctx[..n_val_eval]
                .iter()
                .map(|ctx| {
                    let attended = self.embed_and_attend(ctx);
                    self.hidden_forward(&attended)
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
                let hidden = &hidden_all[idx];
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

            // Evaluate every epoch for early stopping (cheap: pre-computed activations)
            self.recompute_avg_weights();

            // Validation-based early stopping: snapshot best weights
            if has_val {
                let val_h = val_hidden_all.as_ref().unwrap();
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
                // No validation set: use training accuracy for snapshot
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                for i in 0..eval_n {
                    self.score_averaged_into(&hidden_all[i], &mut scores);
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

            // Verbose: first, last, and every 5th epoch
            let should_print = verbose && (epoch == 0 || epoch == epochs - 1 || (epoch + 1) % 5 == 0);
            if should_print {
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                let mut top5 = 0usize;
                for i in 0..eval_n {
                    self.score_averaged_into(&hidden_all[i], &mut scores);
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

    /// Evaluate: returns (top1_accuracy, top5_accuracy).
    pub fn evaluate(&self, contexts: &[Vec<u8>], targets: &[u8]) -> (f64, f64) {
        let mut correct = 0usize;
        let mut top5 = 0usize;
        let n = contexts.len();
        let mut scores = vec![0i32; self.vocab_size];
        for i in 0..n {
            let attended = self.embed_and_attend(&contexts[i]);
            let hidden = self.hidden_forward(&attended);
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
        let embed = self.context_len * 256; // binary params (frozen)
        let bigram = if self.use_bigram { 256 * 256 } else { 0 };
        let attention = self.n_heads + self.n_heads * self.context_len; // head masks + pos include
        let hidden = self.hidden_dim * self.attended_words * 64; // binary params (frozen)
        let output = self.vocab_size * self.hidden_dim; // int16 params (trained)
        embed + bigram + attention + hidden + output
    }

    pub fn memory_bytes(&self) -> usize {
        let embed = self.context_len * 256 * 8; // u64 per entry
        let bigram = if self.use_bigram { 256 * 256 * 8 } else { 0 };
        let head_masks = self.n_heads * 8; // u64 per head
        let head_query_pos = self.n_heads * self.context_len; // 1 byte per bool
        let head_pos = self.n_heads * self.context_len; // 1 byte per bool
        let hidden_w = self.hidden_dim * self.attended_words * 8; // u64 per weight word
        let hidden_t = self.hidden_dim * 4; // i32 per threshold
        let output = self.vocab_size * self.hidden_dim * 2; // i16 per weight
        embed + bigram + head_masks + head_query_pos + head_pos + hidden_w + hidden_t + output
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

    /// Evaluate bits-per-byte on a dataset.
    pub fn evaluate_bpb(&self, contexts: &[Vec<u8>], targets: &[u8]) -> f64 {
        let n = contexts.len();
        let mut total_bpb = 0.0f64;
        let mut scores = vec![0i32; self.vocab_size];
        for i in 0..n {
            let attended = self.embed_and_attend(&contexts[i]);
            let hidden = self.hidden_forward(&attended);
            self.score_averaged_into(&hidden, &mut scores);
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
                let attended = self.embed_and_attend(&padded);
                let hidden = self.hidden_forward(&attended);
                self.score_averaged_into(&hidden, &mut scores);
                let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
                output.push(next);
                context.push(next);
                continue;
            };

            let attended = self.embed_and_attend(ctx_slice);
            let hidden = self.hidden_forward(&attended);
            self.score_averaged_into(&hidden, &mut scores);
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
            let attended = self.embed_and_attend(&contexts[i]);
            let hidden = self.hidden_forward(&attended);
            for c in 0..self.vocab_size {
                let start = c * self.hidden_dim;
                scores[c] = simd::dot_i8_i8(&hidden, &weights_i8[start..start + self.hidden_dim]);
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
