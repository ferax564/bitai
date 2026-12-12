/// Binary Echo State Network Language Model — recurrent reservoir with integer accumulators.
///
/// Architecture:
///   For each byte t in context:
///     embed_t = embedding[byte[t]]                (64 bits)
///     input_t = concat(embed_t, state_t)          (64 + state_dim bits)
///     For each reservoir neuron j:
///       dot_j = XNOR_POP(input_t & mask[j], W_res[j] & mask[j]) - threshold[j]
///       accumulator[j] = clip(accumulator[j] + sign(dot_j), -127, 127)
///       state[j] = sign(accumulator[j])
///
///   final_state = state[context_len-1]            (state_dim {-1,+1} values)
///   scores = dot_i8_i16(final_state, output_weights)
///
/// Training: averaged perceptron on final state (no gradients through time).
/// The reservoir weights and masks are fixed random — only the output layer trains.

use crate::rng::Rng;
use crate::simd;
use crate::stats;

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

pub struct BinaryLmEsn {
    context_len: usize,
    embed_dim: usize,       // 64 (one u64 per byte value)
    state_dim: usize,       // e.g. 2048
    input_words: usize,     // (embed_dim + state_dim) / 64
    input_bits: usize,      // embed_dim + state_dim
    vocab_size: usize,

    /// Position-independent embeddings: one u64 per byte value (256 entries).
    embeddings: Vec<u64>,

    /// Pre-masked reservoir weights: reservoir_weights[j][w] = weights[j][w] & mask[j][w].
    /// This avoids redundant per-timestep masking of weights.
    reservoir_masked_weights: Vec<Vec<u64>>,
    /// Reservoir thresholds: state_dim i32s.
    reservoir_thresholds: Vec<i32>,
    /// Sparse connectivity masks: state_dim × input_words u64s.
    reservoir_masks: Vec<Vec<u64>>,
    /// Number of set bits per mask (for correct dot product scaling).
    mask_popcounts: Vec<u32>,

    /// Trained output perceptron: vocab_size × state_dim i16 (flat, row-major).
    output_flat: Vec<i16>,
    /// Running sum for weight averaging (flat, row-major).
    output_sum_flat: Vec<i32>,
    /// Precomputed averaged weights for inference (flat, row-major).
    avg_weights: Vec<i16>,
    n_steps: i32,
    weight_clip: i16,
}

impl BinaryLmEsn {
    pub fn new(
        context_len: usize,
        state_dim: usize,
        weight_clip: i16,
        rng: &mut Rng,
    ) -> Self {
        let embed_dim = 64;
        let vocab_size = 256;
        let input_bits = embed_dim + state_dim;
        let input_words = (input_bits + 63) / 64;

        // Position-independent random embeddings (one u64 per byte value)
        let embeddings: Vec<u64> = (0..vocab_size)
            .map(|_| rng.next_u64())
            .collect();

        // Reservoir weights, masks, and pre-masked weights
        let mut reservoir_masked_weights = Vec::with_capacity(state_dim);
        let mut reservoir_masks = Vec::with_capacity(state_dim);
        let mut mask_popcounts = Vec::with_capacity(state_dim);

        for _ in 0..state_dim {
            let weights: Vec<u64> = (0..input_words).map(|_| rng.next_u64()).collect();
            // Sparse mask: ~10% connectivity
            // Each bit is set with probability ~10% (26/256 ≈ 10.2%)
            let mask: Vec<u64> = (0..input_words)
                .map(|_| {
                    let mut m = 0u64;
                    for bit in 0..64 {
                        let r = (rng.next_u64() & 0xFF) as u8;
                        if r < 26 {
                            m |= 1u64 << bit;
                        }
                    }
                    m
                })
                .collect();
            let popcount: u32 = mask.iter().map(|&w| w.count_ones()).sum();
            // Pre-compute masked weights: weights & mask
            let masked: Vec<u64> = weights.iter().zip(mask.iter())
                .map(|(&w, &m)| w & m)
                .collect();
            reservoir_masked_weights.push(masked);
            reservoir_masks.push(mask);
            mask_popcounts.push(popcount);
        }

        // Reservoir thresholds (proportional to expected active bits)
        let reservoir_thresholds: Vec<i32> = (0..state_dim)
            .map(|j| {
                let active_bits = mask_popcounts[j] as i32;
                let range = (active_bits / 4).max(1);
                rng.next_i32_range(-range, range)
            })
            .collect();

        let total = vocab_size * state_dim;

        BinaryLmEsn {
            context_len,
            embed_dim,
            state_dim,
            input_words,
            input_bits,
            vocab_size,
            embeddings,
            reservoir_masked_weights,
            reservoir_thresholds,
            reservoir_masks,
            mask_popcounts,
            output_flat: vec![0i16; total],
            output_sum_flat: vec![0i32; total],
            avg_weights: vec![0i16; total],
            n_steps: 0,
            weight_clip,
        }
    }

    /// Run the reservoir forward on a context, returning the final state.
    fn esn_forward(&self, context: &[u8]) -> Vec<i8> {
        let mut accumulator = vec![0i32; self.state_dim];
        let mut state = vec![0i8; self.state_dim];
        let state_words = (self.state_dim + 63) / 64;
        let mut state_packed = vec![0u64; state_words];
        // Reusable input buffer: concat(embed, state_packed), pre-masked per neuron
        let mut masked_input = vec![0u64; self.input_words];

        for &byte_val in context.iter() {
            let embed = self.embeddings[byte_val as usize];

            // Update each reservoir neuron
            for j in 0..self.state_dim {
                let active_bits = self.mask_popcounts[j];
                if active_bits == 0 {
                    continue;
                }

                let mask = &self.reservoir_masks[j];
                let masked_weights = &self.reservoir_masked_weights[j];

                // Build masked input inline: (input & mask)
                // input[0] = embed, input[1..] = state_packed
                masked_input[0] = embed & mask[0];
                for w in 1..self.input_words {
                    let sp_idx = w - 1;
                    let sp = if sp_idx < state_words { state_packed[sp_idx] } else { 0 };
                    masked_input[w] = sp & mask[w];
                }

                // XNOR+POPCOUNT: count matching bits where mask is 1
                // XNOR(masked_input, masked_weights) where both are already masked
                // = !(masked_input ^ masked_weights) & mask
                // But since both sides are already ANDed with mask, we can simplify:
                // For bits where mask=0: masked_input=0, masked_weights=0, XNOR=1, but we
                // don't want to count those. So we still need to AND with mask.
                let mut popcount = 0u32;
                for w in 0..self.input_words {
                    popcount += (!(masked_input[w] ^ masked_weights[w]) & mask[w]).count_ones();
                }

                let dot = popcount_to_dot(popcount, active_bits);
                let sign = if dot >= self.reservoir_thresholds[j] { 1 } else { -1 };

                accumulator[j] = (accumulator[j] + sign).max(-127).min(127);
                state[j] = if accumulator[j] >= 0 { 1 } else { -1 };
            }

            // Repack state for next timestep
            simd::pack_i8_sign_bits(&state, &mut state_packed);
        }

        state
    }

    /// Score all classes using current weights.
    #[inline]
    fn score_current_into(&self, state: &[i8], scores: &mut [i32]) {
        for c in 0..self.vocab_size {
            let start = c * self.state_dim;
            scores[c] = simd::dot_i8_i16(state, &self.output_flat[start..start + self.state_dim]);
        }
    }

    /// Score all classes using precomputed averaged weights.
    #[inline]
    fn score_averaged_into(&self, state: &[i8], scores: &mut [i32]) {
        if self.n_steps > 0 {
            for c in 0..self.vocab_size {
                let start = c * self.state_dim;
                scores[c] = simd::dot_i8_i16(state, &self.avg_weights[start..start + self.state_dim]);
            }
        } else {
            self.score_current_into(state, scores);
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
        let state = self.esn_forward(context);
        let mut scores = vec![0i32; self.vocab_size];
        self.score_averaged_into(&state, &mut scores);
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

        // Pre-compute all ESN final states — the reservoir is fixed random,
        // so final states are deterministic and don't change between epochs.
        if verbose {
            println!("    Pre-computing ESN final states for {} samples...", n);
        }
        let states_all: Vec<Vec<i8>> = train_contexts
            .iter()
            .map(|ctx| self.esn_forward(ctx))
            .collect();

        // Pre-compute validation states for early stopping
        let val_states_all: Option<Vec<Vec<i8>>> = if has_val {
            let val_ctx = val_contexts.unwrap();
            let n_val_eval = val_ctx.len().min(5000);
            if verbose {
                println!("    Pre-computing ESN validation states for {} samples...", n_val_eval);
            }
            Some(val_ctx[..n_val_eval]
                .iter()
                .map(|ctx| self.esn_forward(ctx))
                .collect())
        } else {
            None
        };

        // Best-snapshot tracking
        let mut best_avg_weights: Vec<i16> = vec![0i16; self.vocab_size * self.state_dim];
        let mut best_val_acc = 0.0f64;
        let mut best_epoch = 0usize;

        let mut indices: Vec<usize> = (0..n).collect();
        let mut scores = vec![0i32; self.vocab_size];

        for epoch in 0..epochs {
            rng.shuffle(&mut indices);
            let mut n_errors = 0usize;

            for &idx in &indices {
                let state = &states_all[idx];
                self.score_current_into(state, &mut scores);
                let pred = argmax(&scores) as u8;

                if pred != train_targets[idx] {
                    let target = train_targets[idx] as usize;
                    let pred_c = pred as usize;
                    n_errors += 1;

                    let t_start = target * self.state_dim;
                    let p_start = pred_c * self.state_dim;
                    simd::update_weights_add_clip(
                        &mut self.output_flat[t_start..t_start + self.state_dim],
                        state,
                        self.weight_clip,
                    );
                    simd::update_weights_sub_clip(
                        &mut self.output_flat[p_start..p_start + self.state_dim],
                        state,
                        self.weight_clip,
                    );
                }
            }

            // Accumulate for averaging
            for c in 0..self.vocab_size {
                let start = c * self.state_dim;
                simd::accumulate_i16_to_i32(
                    &self.output_flat[start..start + self.state_dim],
                    &mut self.output_sum_flat[start..start + self.state_dim],
                );
            }
            self.n_steps += 1;

            self.recompute_avg_weights();

            // Early stopping snapshot
            if has_val {
                let val_s = val_states_all.as_ref().unwrap();
                let val_t = val_targets.unwrap();
                let mut val_correct = 0usize;
                for i in 0..val_s.len() {
                    self.score_averaged_into(&val_s[i], &mut scores);
                    if argmax(&scores) as u8 == val_t[i] { val_correct += 1; }
                }
                let val_acc = val_correct as f64 / val_s.len() as f64;
                if val_acc > best_val_acc { best_val_acc = val_acc; best_epoch = epoch + 1; best_avg_weights.copy_from_slice(&self.avg_weights); }
            } else {
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                for i in 0..eval_n {
                    self.score_averaged_into(&states_all[i], &mut scores);
                    if argmax(&scores) as u8 == train_targets[i] { correct += 1; }
                }
                let acc = correct as f64 / eval_n as f64;
                if acc > best_val_acc { best_val_acc = acc; best_epoch = epoch + 1; best_avg_weights.copy_from_slice(&self.avg_weights); }
            }

            let should_eval = verbose && (epoch == 0 || epoch == epochs - 1 || (epoch + 1) % 5 == 0);
            if should_eval {
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                let mut top5 = 0usize;
                for i in 0..eval_n {
                    self.score_averaged_into(&states_all[i], &mut scores);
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
            let state = self.esn_forward(&contexts[i]);
            self.score_averaged_into(&state, &mut scores);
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
        let embed = 256; // binary params (position-independent)
        let reservoir = self.state_dim * self.input_words * 64; // binary (frozen, pre-masked)
        let masks = self.state_dim * self.input_words * 64; // binary (frozen)
        let output = self.vocab_size * self.state_dim; // int16 (trained)
        embed + reservoir + masks + output
    }

    pub fn memory_bytes(&self) -> usize {
        let embed = 256 * 8; // u64 per byte value
        let res_mw = self.state_dim * self.input_words * 8; // u64 pre-masked weights
        let res_m = self.state_dim * self.input_words * 8; // u64 masks
        let res_t = self.state_dim * 4; // i32 thresholds
        let res_mp = self.state_dim * 4; // u32 mask popcounts
        let output = self.vocab_size * self.state_dim * 2; // i16
        embed + res_mw + res_m + res_t + res_mp + output
    }

    pub fn generate(&self, seed_context: &[u8], n_bytes: usize) -> Vec<u8> {
        let mut context: Vec<u8> = seed_context.to_vec();
        let mut output = Vec::with_capacity(n_bytes);

        for _ in 0..n_bytes {
            let ctx_slice = if context.len() >= self.context_len {
                &context[context.len() - self.context_len..]
            } else {
                // Use what we have (ESN can handle variable-length input)
                &context[..]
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
            let state = self.esn_forward(&contexts[i]);
            self.score_averaged_into(&state, &mut scores);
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
                &context[..]
            };

            let state = self.esn_forward(ctx_slice);
            self.score_averaged_into(&state, &mut scores);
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
            let state = self.esn_forward(&contexts[i]);
            for c in 0..self.vocab_size {
                let start = c * self.state_dim;
                scores[c] = simd::dot_i8_i8(&state, &weights_i8[start..start + self.state_dim]);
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
