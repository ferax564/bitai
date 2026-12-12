/// N-gram Baselines for Language Model Benchmark
///
/// This module implements simple count-based n-gram models to establish
/// accuracy ceilings for the binary neural network approaches.
///
/// Two models:
///   1. BigramBaseline: P(next | prev) using a 256x256 frequency table
///   2. TrigramBaseline: P(next | prev2, prev1) with backoff to bigram
///
/// These are the simplest possible statistical language models. They serve
/// as upper bounds on what frequency-based prediction can achieve.

use crate::rng::Rng;
use crate::stats;

// ═══════════════════════════════════════════════════════════════════
// Common utilities
// ═══════════════════════════════════════════════════════════════════

fn argmax_u32(scores: &[u32]) -> usize {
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

fn in_top_k_u32(scores: &[u32], target: usize, k: usize) -> bool {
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
// Bigram Baseline
// ═══════════════════════════════════════════════════════════════════

/// Bigram frequency baseline: P(next | prev_byte)
///
/// Uses a 256x256 count table (256 KB). Training is a single pass
/// counting (prev, next) byte pairs. Prediction returns the most
/// frequent next byte given the last byte of context.
pub struct BigramBaseline {
    context_len: usize,
    /// Bigram counts: counts[prev][next] = frequency
    counts: [[u32; 256]; 256],
    /// Unigram counts for backoff: unigram[byte] = frequency
    unigram: [u32; 256],
    /// Total training samples seen
    n_samples: usize,
}

impl BigramBaseline {
    pub fn new(context_len: usize) -> Self {
        BigramBaseline {
            context_len,
            counts: [[0u32; 256]; 256],
            unigram: [0u32; 256],
            n_samples: 0,
        }
    }

    /// Train by counting byte pairs in training data.
    /// Single pass, O(n) time.
    pub fn train(
        &mut self,
        train_contexts: &[Vec<u8>],
        train_targets: &[u8],
        verbose: bool,
    ) {
        for (ctx, &target) in train_contexts.iter().zip(train_targets.iter()) {
            let prev = *ctx.last().unwrap() as usize;
            self.counts[prev][target as usize] += 1;
            self.unigram[target as usize] += 1;
            self.n_samples += 1;
        }

        if verbose {
            // Report coverage statistics
            let mut non_zero_bigrams = 0usize;
            for prev in 0..256 {
                for next in 0..256 {
                    if self.counts[prev][next] > 0 {
                        non_zero_bigrams += 1;
                    }
                }
            }
            let non_zero_unigrams = self.unigram.iter().filter(|&&c| c > 0).count();
            println!("    Bigram coverage: {} / {} ({:.1}%)",
                     non_zero_bigrams, 256 * 256,
                     non_zero_bigrams as f64 / (256.0 * 256.0) * 100.0);
            println!("    Unigram coverage: {} / 256 byte values seen", non_zero_unigrams);

            // Find most common bigrams
            let mut top_bigrams: Vec<(usize, usize, u32)> = Vec::new();
            for prev in 0..256 {
                for next in 0..256 {
                    if self.counts[prev][next] > 0 {
                        top_bigrams.push((prev, next, self.counts[prev][next]));
                    }
                }
            }
            top_bigrams.sort_by(|a, b| b.2.cmp(&a.2));
            println!("    Top 5 bigrams:");
            for &(prev, next, count) in top_bigrams.iter().take(5) {
                let prev_char = if (32..127).contains(&prev) { prev as u8 as char } else { '?' };
                let next_char = if (32..127).contains(&next) { next as u8 as char } else { '?' };
                println!("      '{}{}' (0x{:02x}{:02x}): {} occurrences",
                         prev_char, next_char, prev, next, count);
            }
        }
    }

    /// Predict the most likely next byte given context.
    pub fn predict(&self, context: &[u8]) -> u8 {
        let prev = *context.last().unwrap() as usize;
        argmax_u32(&self.counts[prev]) as u8
    }

    /// Score all 256 possible next bytes into the provided array.
    /// Scores are raw counts (higher = more likely).
    pub fn score_into(&self, context: &[u8], scores: &mut [i32; 256]) {
        let prev = *context.last().unwrap() as usize;
        for next in 0..256 {
            scores[next] = self.counts[prev][next] as i32;
        }
    }

    /// Evaluate on test data. Returns (top1_accuracy, top5_accuracy).
    pub fn evaluate(&self, contexts: &[Vec<u8>], targets: &[u8]) -> (f64, f64) {
        let mut correct = 0usize;
        let mut top5 = 0usize;
        let n = contexts.len();

        for i in 0..n {
            let prev = *contexts[i].last().unwrap() as usize;
            let target = targets[i] as usize;

            // Top-1
            if argmax_u32(&self.counts[prev]) == target {
                correct += 1;
            }

            // Top-5
            if in_top_k_u32(&self.counts[prev], target, 5) {
                top5 += 1;
            }
        }

        (correct as f64 / n as f64, top5 as f64 / n as f64)
    }

    /// Evaluate bits-per-byte on test data.
    pub fn evaluate_bpb(&self, contexts: &[Vec<u8>], targets: &[u8]) -> f64 {
        let n = contexts.len();
        let mut total_bpb = 0.0f64;

        for i in 0..n {
            let prev = *contexts[i].last().unwrap() as usize;
            let mut scores = [0i32; 256];
            for next in 0..256 {
                scores[next] = self.counts[prev][next] as i32;
            }
            total_bpb += stats::bpb_from_scores(&scores, targets[i] as usize);
        }

        total_bpb / n as f64
    }

    /// Generate text by repeatedly predicting next byte (greedy argmax).
    pub fn generate(&self, seed_context: &[u8], n_bytes: usize) -> Vec<u8> {
        let mut context: Vec<u8> = seed_context.to_vec();
        let mut output = Vec::with_capacity(n_bytes);

        for _ in 0..n_bytes {
            let ctx_slice = if context.len() >= self.context_len {
                &context[context.len() - self.context_len..]
            } else {
                // Pad with spaces if context too short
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
    pub fn generate_sampled(
        &self,
        seed_context: &[u8],
        n_bytes: usize,
        k: usize,
        rng: &mut Rng,
    ) -> Vec<u8> {
        let mut context: Vec<u8> = seed_context.to_vec();
        let mut output = Vec::with_capacity(n_bytes);
        let mut scores = [0i32; 256];

        for _ in 0..n_bytes {
            let ctx_slice = if context.len() >= self.context_len {
                &context[context.len() - self.context_len..]
            } else {
                let mut padded = vec![b' '; self.context_len];
                let start = self.context_len - context.len();
                padded[start..].copy_from_slice(&context);
                self.score_into(&padded, &mut scores);
                let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
                output.push(next);
                context.push(next);
                continue;
            };

            self.score_into(ctx_slice, &mut scores);
            let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
            output.push(next);
            context.push(next);
        }
        output
    }

    pub fn param_count(&self) -> usize {
        256 * 256 + 256 // bigram table + unigram table
    }

    pub fn memory_bytes(&self) -> usize {
        256 * 256 * 4 + 256 * 4 // u32 counts
    }
}

// ═══════════════════════════════════════════════════════════════════
// Trigram Baseline with Backoff
// ═══════════════════════════════════════════════════════════════════

/// Trigram frequency baseline with backoff to bigram.
///
/// Uses a sparse hash map for trigrams (since 256^3 = 16M entries would
/// be too large). When a trigram is unseen, falls back to bigram counts.
///
/// P(next | prev2, prev1) = trigram_count / bigram_context_count
/// with backoff to bigram when trigram unseen.
pub struct TrigramBaseline {
    context_len: usize,
    /// Trigram counts: HashMap<(prev2, prev1, next), count>
    /// Key encoding: (prev2 << 16) | (prev1 << 8) | next
    trigram_counts: std::collections::HashMap<u32, u32>,
    /// Bigram context counts: how many times we saw (prev2, prev1) as a context
    bigram_context: [[u32; 256]; 256],
    /// Bigram baseline for backoff
    bigram: BigramBaseline,
    /// Interpolation weight for bigram (0.0 = pure trigram, 1.0 = pure bigram)
    lambda: f64,
    n_samples: usize,
}

impl TrigramBaseline {
    pub fn new(context_len: usize) -> Self {
        TrigramBaseline {
            context_len,
            trigram_counts: std::collections::HashMap::new(),
            bigram_context: [[0u32; 256]; 256],
            bigram: BigramBaseline::new(context_len),
            lambda: 0.3, // default interpolation weight
            n_samples: 0,
        }
    }

    /// Create with custom interpolation weight.
    pub fn with_lambda(context_len: usize, lambda: f64) -> Self {
        let mut model = Self::new(context_len);
        model.lambda = lambda;
        model
    }

    /// Encode (prev2, prev1, next) as a single u32 key.
    #[inline]
    fn encode_trigram(prev2: u8, prev1: u8, next: u8) -> u32 {
        ((prev2 as u32) << 16) | ((prev1 as u32) << 8) | (next as u32)
    }

    /// Train by counting trigrams and bigrams.
    pub fn train(
        &mut self,
        train_contexts: &[Vec<u8>],
        train_targets: &[u8],
        verbose: bool,
    ) {
        // First train the bigram model for backoff
        self.bigram.train(train_contexts, train_targets, false);

        // Count trigrams
        for (ctx, &target) in train_contexts.iter().zip(train_targets.iter()) {
            if ctx.len() >= 2 {
                let prev2 = ctx[ctx.len() - 2];
                let prev1 = ctx[ctx.len() - 1];
                let key = Self::encode_trigram(prev2, prev1, target);
                *self.trigram_counts.entry(key).or_insert(0) += 1;
                self.bigram_context[prev2 as usize][prev1 as usize] += 1;
            }
            self.n_samples += 1;
        }

        if verbose {
            let n_trigrams = self.trigram_counts.len();
            let n_bigram_contexts = self.bigram_context.iter()
                .flat_map(|row| row.iter())
                .filter(|&&c| c > 0)
                .count();
            println!("    Trigram types: {} (sparse hash map)", n_trigrams);
            println!("    Bigram context types: {}", n_bigram_contexts);
            println!("    Memory: {:.1} KB (trigrams) + {:.1} KB (bigram)",
                     (n_trigrams * 8) as f64 / 1024.0,  // rough estimate
                     self.bigram.memory_bytes() as f64 / 1024.0);

            // Find most common trigrams
            let mut top_trigrams: Vec<(u32, u32)> = self.trigram_counts.iter()
                .map(|(&k, &v)| (k, v))
                .collect();
            top_trigrams.sort_by(|a, b| b.1.cmp(&a.1));
            println!("    Top 5 trigrams:");
            for &(key, count) in top_trigrams.iter().take(5) {
                let prev2 = ((key >> 16) & 0xFF) as u8;
                let prev1 = ((key >> 8) & 0xFF) as u8;
                let next = (key & 0xFF) as u8;
                let p2_char = if (32..127).contains(&(prev2 as usize)) { prev2 as char } else { '?' };
                let p1_char = if (32..127).contains(&(prev1 as usize)) { prev1 as char } else { '?' };
                let n_char = if (32..127).contains(&(next as usize)) { next as char } else { '?' };
                println!("      '{}{}{}': {} occurrences", p2_char, p1_char, n_char, count);
            }
        }
    }

    /// Score all 256 next bytes using trigram counts with bigram backoff.
    pub fn score_into(&self, context: &[u8], scores: &mut [i32; 256]) {
        if context.len() < 2 {
            // Fall back to pure bigram
            self.bigram.score_into(context, scores);
            return;
        }

        let prev2 = context[context.len() - 2];
        let prev1 = context[context.len() - 1];
        let context_count = self.bigram_context[prev2 as usize][prev1 as usize];

        for next in 0u8..=255u8 {
            let key = Self::encode_trigram(prev2, prev1, next);
            let trigram_count = *self.trigram_counts.get(&key).unwrap_or(&0);
            let bigram_count = self.bigram.counts[prev1 as usize][next as usize];

            // Interpolation: (1-lambda) * P_trigram + lambda * P_bigram
            // We use scaled integer scores to avoid floating point
            // Score = trigram_count * 1000 / context_count + lambda * bigram_count
            let trigram_score = if context_count > 0 {
                (trigram_count as i64 * 1000 / context_count as i64) as i32
            } else {
                0
            };
            let bigram_score = (bigram_count as f64 * self.lambda * 1000.0) as i32;
            scores[next as usize] = trigram_score + bigram_score;
        }
    }

    /// Predict the most likely next byte.
    pub fn predict(&self, context: &[u8]) -> u8 {
        let mut scores = [0i32; 256];
        self.score_into(context, &mut scores);
        let mut best_idx = 0;
        let mut best_val = scores[0];
        for (i, &v) in scores.iter().enumerate().skip(1) {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        best_idx as u8
    }

    /// Evaluate on test data. Returns (top1_accuracy, top5_accuracy).
    pub fn evaluate(&self, contexts: &[Vec<u8>], targets: &[u8]) -> (f64, f64) {
        let mut correct = 0usize;
        let mut top5 = 0usize;
        let n = contexts.len();
        let mut scores = [0i32; 256];

        for i in 0..n {
            self.score_into(&contexts[i], &mut scores);
            let target = targets[i] as usize;

            // Top-1
            let pred = scores.iter().enumerate().max_by_key(|(_, &v)| v).unwrap().0;
            if pred == target {
                correct += 1;
            }

            // Top-5
            let target_score = scores[target];
            let count_above = scores.iter().filter(|&&s| s > target_score).count();
            if count_above < 5 {
                top5 += 1;
            }
        }

        (correct as f64 / n as f64, top5 as f64 / n as f64)
    }

    /// Evaluate bits-per-byte on test data.
    pub fn evaluate_bpb(&self, contexts: &[Vec<u8>], targets: &[u8]) -> f64 {
        let n = contexts.len();
        let mut total_bpb = 0.0f64;
        let mut scores = [0i32; 256];

        for i in 0..n {
            self.score_into(&contexts[i], &mut scores);
            total_bpb += stats::bpb_from_scores(&scores, targets[i] as usize);
        }

        total_bpb / n as f64
    }

    /// Generate text by repeatedly predicting next byte (greedy argmax).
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
    pub fn generate_sampled(
        &self,
        seed_context: &[u8],
        n_bytes: usize,
        k: usize,
        rng: &mut Rng,
    ) -> Vec<u8> {
        let mut context: Vec<u8> = seed_context.to_vec();
        let mut output = Vec::with_capacity(n_bytes);
        let mut scores = [0i32; 256];

        for _ in 0..n_bytes {
            let ctx_slice = if context.len() >= self.context_len {
                &context[context.len() - self.context_len..]
            } else {
                let mut padded = vec![b' '; self.context_len];
                let start = self.context_len - context.len();
                padded[start..].copy_from_slice(&context);
                self.score_into(&padded, &mut scores);
                let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
                output.push(next);
                context.push(next);
                continue;
            };

            self.score_into(ctx_slice, &mut scores);
            let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
            output.push(next);
            context.push(next);
        }
        output
    }

    pub fn param_count(&self) -> usize {
        // Trigram entries + bigram context + bigram model
        self.trigram_counts.len() + 256 * 256 + self.bigram.param_count()
    }

    pub fn memory_bytes(&self) -> usize {
        // HashMap overhead: ~48 bytes per entry + key(4) + value(4)
        let trigram_mem = self.trigram_counts.len() * 56;
        let bigram_context_mem = 256 * 256 * 4;
        trigram_mem + bigram_context_mem + self.bigram.memory_bytes()
    }

    /// Get the number of unique trigrams observed.
    pub fn trigram_count(&self) -> usize {
        self.trigram_counts.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bigram_basic() {
        let mut model = BigramBaseline::new(16);

        // Simple training data: "ab" repeated
        let contexts = vec![
            vec![b'a'],
            vec![b'b'],
            vec![b'a'],
            vec![b'b'],
        ];
        let targets = vec![b'b', b'a', b'b', b'a'];

        model.train(&contexts, &targets, false);

        // After 'a', should predict 'b'
        assert_eq!(model.predict(&[b'a']), b'b');
        // After 'b', should predict 'a'
        assert_eq!(model.predict(&[b'b']), b'a');
    }

    #[test]
    fn test_trigram_backoff() {
        let mut model = TrigramBaseline::new(16);

        // Training data with trigram pattern
        let contexts = vec![
            vec![b'a', b'b'],
            vec![b'b', b'c'],
            vec![b'a', b'b'],
        ];
        let targets = vec![b'c', b'a', b'c'];

        model.train(&contexts, &targets, false);

        // After "ab", should predict 'c' (trigram "abc" seen twice)
        assert_eq!(model.predict(&[b'a', b'b']), b'c');
    }
}
