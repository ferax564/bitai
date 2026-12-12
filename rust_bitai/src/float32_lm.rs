/// Float32 MLP Language Model — standard backprop + SGD baseline.
///
/// Architecture (matching ~1M params):
///   Input: 16 context bytes
///     -> Learned byte embedding (256 × 32)
///     -> Concatenate (512-dim)
///     -> ReLU hidden layer (1290 neurons)
///     -> Softmax output (256 classes, cross-entropy loss)
///     -> SGD with backpropagation
///
/// This is the traditional floating-point approach for comparison with
/// the binary integer-only models. All layers are trainable.

use crate::rng::Rng;
use crate::stats;

pub struct Float32Lm {
    context_len: usize,
    vocab_size: usize,
    embed_dim: usize,
    hidden_dim: usize,
    input_dim: usize, // context_len * embed_dim
    lr: f32,

    // Parameters (row-major flat vectors)
    embedding: Vec<f32>,  // vocab_size × embed_dim
    w1: Vec<f32>,         // input_dim × hidden_dim
    b1: Vec<f32>,         // hidden_dim
    w2: Vec<f32>,         // hidden_dim × vocab_size
    b2: Vec<f32>,         // vocab_size

    // Cached activations for backward pass (per batch)
    cache_contexts: Vec<Vec<u8>>,
    cache_x: Vec<f32>,     // batch × input_dim
    cache_z1: Vec<f32>,    // batch × hidden_dim
    cache_h1: Vec<f32>,    // batch × hidden_dim
    cache_probs: Vec<f32>, // batch × vocab_size
    cache_batch: usize,
}

impl Float32Lm {
    pub fn new(
        context_len: usize,
        embed_dim: usize,
        hidden_dim: usize,
        lr: f32,
        rng: &mut Rng,
    ) -> Self {
        let vocab_size = 256;
        let input_dim = context_len * embed_dim;

        // He initialization
        let embedding = he_init(rng, vocab_size * embed_dim, embed_dim);
        let w1 = he_init(rng, input_dim * hidden_dim, input_dim);
        let b1 = vec![0.0f32; hidden_dim];
        let w2 = he_init(rng, hidden_dim * vocab_size, hidden_dim);
        let b2 = vec![0.0f32; vocab_size];

        Float32Lm {
            context_len,
            vocab_size,
            embed_dim,
            hidden_dim,
            input_dim,
            lr,
            embedding,
            w1,
            b1,
            w2,
            b2,
            cache_contexts: Vec::new(),
            cache_x: Vec::new(),
            cache_z1: Vec::new(),
            cache_h1: Vec::new(),
            cache_probs: Vec::new(),
            cache_batch: 0,
        }
    }

    /// Forward pass for a batch. Returns softmax probabilities.
    pub fn forward(&mut self, contexts: &[Vec<u8>]) -> &[f32] {
        let batch = contexts.len();
        self.cache_batch = batch;
        self.cache_contexts = contexts.to_vec();

        // Embedding lookup + concatenate
        self.cache_x.resize(batch * self.input_dim, 0.0);
        for (i, ctx) in contexts.iter().enumerate() {
            for (pos, &byte_val) in ctx.iter().enumerate() {
                let src = byte_val as usize * self.embed_dim;
                let dst = i * self.input_dim + pos * self.embed_dim;
                self.cache_x[dst..dst + self.embed_dim]
                    .copy_from_slice(&self.embedding[src..src + self.embed_dim]);
            }
        }

        // Hidden layer: z1 = x @ W1 + b1
        self.cache_z1.resize(batch * self.hidden_dim, 0.0);
        matmul(
            &self.cache_x,
            &self.w1,
            &mut self.cache_z1,
            batch,
            self.input_dim,
            self.hidden_dim,
        );
        // Add bias
        for i in 0..batch {
            for j in 0..self.hidden_dim {
                self.cache_z1[i * self.hidden_dim + j] += self.b1[j];
            }
        }

        // ReLU: h1 = max(0, z1)
        self.cache_h1.resize(batch * self.hidden_dim, 0.0);
        for i in 0..self.cache_z1.len() {
            self.cache_h1[i] = if self.cache_z1[i] > 0.0 {
                self.cache_z1[i]
            } else {
                0.0
            };
        }

        // Output: z2 = h1 @ W2 + b2
        self.cache_probs.resize(batch * self.vocab_size, 0.0);
        matmul(
            &self.cache_h1,
            &self.w2,
            &mut self.cache_probs,
            batch,
            self.hidden_dim,
            self.vocab_size,
        );
        for i in 0..batch {
            for j in 0..self.vocab_size {
                self.cache_probs[i * self.vocab_size + j] += self.b2[j];
            }
        }

        // Softmax (in-place)
        for i in 0..batch {
            let row = &mut self.cache_probs
                [i * self.vocab_size..(i + 1) * self.vocab_size];
            let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for v in row.iter_mut() {
                *v = (*v - max).exp();
                sum += *v;
            }
            let inv_sum = 1.0 / sum;
            for v in row.iter_mut() {
                *v *= inv_sum;
            }
        }

        &self.cache_probs
    }

    /// Backward pass + SGD update.
    fn backward(&mut self, targets: &[u8]) {
        let batch = self.cache_batch;
        let inv_batch = 1.0 / batch as f32;

        // dz2 = probs - one_hot(targets)  (softmax + cross-entropy gradient)
        let mut dz2 = self.cache_probs.clone();
        for i in 0..batch {
            dz2[i * self.vocab_size + targets[i] as usize] -= 1.0;
        }
        // Scale by 1/batch
        for v in dz2.iter_mut() {
            *v *= inv_batch;
        }

        // dW2 = h1^T @ dz2  (hidden_dim × vocab_size)
        // db2 = sum(dz2, axis=0)  (vocab_size)
        let mut dw2 = vec![0.0f32; self.hidden_dim * self.vocab_size];
        matmul_atb(
            &self.cache_h1,
            &dz2,
            &mut dw2,
            batch,
            self.hidden_dim,
            self.vocab_size,
        );
        let mut db2 = vec![0.0f32; self.vocab_size];
        for i in 0..batch {
            for j in 0..self.vocab_size {
                db2[j] += dz2[i * self.vocab_size + j];
            }
        }

        // dh1 = dz2 @ W2^T  (batch × hidden_dim)
        let mut dh1 = vec![0.0f32; batch * self.hidden_dim];
        matmul_abt(
            &dz2,
            &self.w2,
            &mut dh1,
            batch,
            self.vocab_size,
            self.hidden_dim,
        );

        // dz1 = dh1 * (z1 > 0)  (ReLU derivative)
        for i in 0..dh1.len() {
            if self.cache_z1[i] <= 0.0 {
                dh1[i] = 0.0;
            }
        }

        // dW1 = x^T @ dz1  (input_dim × hidden_dim)
        let mut dw1 = vec![0.0f32; self.input_dim * self.hidden_dim];
        matmul_atb(
            &self.cache_x,
            &dh1,
            &mut dw1,
            batch,
            self.input_dim,
            self.hidden_dim,
        );
        let mut db1 = vec![0.0f32; self.hidden_dim];
        for i in 0..batch {
            for j in 0..self.hidden_dim {
                db1[j] += dh1[i * self.hidden_dim + j];
            }
        }

        // dx = dz1 @ W1^T  (batch × input_dim)  -- for embedding gradient
        let mut dx = vec![0.0f32; batch * self.input_dim];
        matmul_abt(
            &dh1,
            &self.w1,
            &mut dx,
            batch,
            self.hidden_dim,
            self.input_dim,
        );

        // SGD updates
        let lr = self.lr;
        for i in 0..self.w2.len() {
            self.w2[i] -= lr * dw2[i];
        }
        for i in 0..self.b2.len() {
            self.b2[i] -= lr * db2[i];
        }
        for i in 0..self.w1.len() {
            self.w1[i] -= lr * dw1[i];
        }
        for i in 0..self.b1.len() {
            self.b1[i] -= lr * db1[i];
        }

        // Embedding gradient (scatter update)
        for i in 0..batch {
            for (pos, &byte_val) in self.cache_contexts[i].iter().enumerate() {
                let dx_off = i * self.input_dim + pos * self.embed_dim;
                let emb_off = byte_val as usize * self.embed_dim;
                for e in 0..self.embed_dim {
                    self.embedding[emb_off + e] -=
                        lr * dx[dx_off + e];
                }
            }
        }
    }

    /// Predict next byte for a single context.
    pub fn predict(&mut self, context: &[u8]) -> u8 {
        let contexts = vec![context.to_vec()];
        self.forward(&contexts);
        let probs = &self.cache_probs[..self.vocab_size];
        let mut best = 0;
        let mut best_val = probs[0];
        for (i, &v) in probs.iter().enumerate().skip(1) {
            if v > best_val {
                best_val = v;
                best = i;
            }
        }
        best as u8
    }

    /// Train on the dataset.
    pub fn train(
        &mut self,
        train_contexts: &[Vec<u8>],
        train_targets: &[u8],
        epochs: usize,
        batch_size: usize,
        rng: &mut Rng,
        verbose: bool,
    ) {
        let n = train_contexts.len();
        let mut indices: Vec<usize> = (0..n).collect();

        for epoch in 0..epochs {
            rng.shuffle_vec(&mut indices);
            let mut epoch_loss = 0.0f64;
            let mut n_batches = 0usize;

            let mut start = 0;
            while start < n {
                let end = (start + batch_size).min(n);
                let batch_ctx: Vec<Vec<u8>> = indices[start..end]
                    .iter()
                    .map(|&i| train_contexts[i].clone())
                    .collect();
                let batch_tgt: Vec<u8> = indices[start..end]
                    .iter()
                    .map(|&i| train_targets[i])
                    .collect();

                self.forward(&batch_ctx);

                // Compute cross-entropy loss
                let bs = batch_ctx.len();
                let mut loss = 0.0f64;
                for i in 0..bs {
                    let p = self.cache_probs
                        [i * self.vocab_size + batch_tgt[i] as usize]
                        as f64;
                    loss -= (p + 1e-10).ln();
                }
                epoch_loss += loss / bs as f64;
                n_batches += 1;

                self.backward(&batch_tgt);
                start = end;
            }

            if verbose {
                // Quick eval on first 5000 samples
                let eval_n = n.min(5000);
                let mut correct = 0usize;
                let eval_batch = 512;
                let mut s = 0;
                while s < eval_n {
                    let e = (s + eval_batch).min(eval_n);
                    let ctx: Vec<Vec<u8>> = (s..e)
                        .map(|i| train_contexts[i].clone())
                        .collect();
                    self.forward(&ctx);
                    for i in 0..ctx.len() {
                        let row = &self.cache_probs
                            [i * self.vocab_size..(i + 1) * self.vocab_size];
                        let pred = row
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                            .unwrap()
                            .0;
                        if pred as u8 == train_targets[s + i] {
                            correct += 1;
                        }
                    }
                    s = e;
                }
                let acc = correct as f64 / eval_n as f64;
                println!(
                    "  Epoch {}/{}: loss={:.4} train_acc={:.2}%",
                    epoch + 1,
                    epochs,
                    epoch_loss / n_batches as f64,
                    acc * 100.0
                );
            }
        }
    }

    /// Evaluate top-1 and top-5 accuracy.
    pub fn evaluate(
        &mut self,
        contexts: &[Vec<u8>],
        targets: &[u8],
    ) -> (f64, f64) {
        let n = contexts.len();
        let mut correct_top1 = 0usize;
        let mut correct_top5 = 0usize;
        let batch_size = 512;

        let mut start = 0;
        while start < n {
            let end = (start + batch_size).min(n);
            let batch_ctx: Vec<Vec<u8>> = (start..end)
                .map(|i| contexts[i].clone())
                .collect();

            self.forward(&batch_ctx);

            let bs = batch_ctx.len();
            for i in 0..bs {
                let row = &self.cache_probs
                    [i * self.vocab_size..(i + 1) * self.vocab_size];
                let target = targets[start + i] as usize;

                // Top-1
                let pred = row
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .unwrap()
                    .0;
                if pred == target {
                    correct_top1 += 1;
                }

                // Top-5
                let target_prob = row[target];
                let mut count_above = 0usize;
                for &p in row {
                    if p > target_prob {
                        count_above += 1;
                    }
                }
                if count_above < 5 {
                    correct_top5 += 1;
                }
            }
            start = end;
        }

        (
            correct_top1 as f64 / n as f64,
            correct_top5 as f64 / n as f64,
        )
    }

    /// Generate text by repeated prediction.
    pub fn generate(&mut self, seed_context: &[u8], n_bytes: usize) -> Vec<u8> {
        let mut context: Vec<u8> = seed_context.to_vec();
        let mut output = Vec::with_capacity(n_bytes);

        for _ in 0..n_bytes {
            let ctx = if context.len() >= self.context_len {
                context[context.len() - self.context_len..].to_vec()
            } else {
                let mut padded = vec![b' '; self.context_len];
                let start = self.context_len - context.len();
                padded[start..].copy_from_slice(&context);
                padded
            };

            let next_byte = self.predict(&ctx);
            output.push(next_byte);
            context.push(next_byte);
        }
        output
    }

    /// Evaluate bits-per-byte on a dataset.
    /// Uses softmax probabilities directly (no log-sum-exp on integer scores needed).
    pub fn evaluate_bpb(
        &mut self,
        contexts: &[Vec<u8>],
        targets: &[u8],
    ) -> f64 {
        let n = contexts.len();
        let mut total_bpb = 0.0f64;
        let batch_size = 512;

        let mut start = 0;
        while start < n {
            let end = (start + batch_size).min(n);
            let batch_ctx: Vec<Vec<u8>> = (start..end)
                .map(|i| contexts[i].clone())
                .collect();

            self.forward(&batch_ctx);

            let bs = batch_ctx.len();
            for i in 0..bs {
                let prob = self.cache_probs
                    [i * self.vocab_size + targets[start + i] as usize] as f64;
                total_bpb += stats::bpb_from_prob(prob);
            }
            start = end;
        }
        total_bpb / n as f64
    }

    /// Generate text with top-k sampling using softmax probabilities.
    pub fn generate_sampled(&mut self, seed_context: &[u8], n_bytes: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
        let mut context: Vec<u8> = seed_context.to_vec();
        let mut output = Vec::with_capacity(n_bytes);

        for _ in 0..n_bytes {
            let ctx = if context.len() >= self.context_len {
                context[context.len() - self.context_len..].to_vec()
            } else {
                let mut padded = vec![b' '; self.context_len];
                let start = self.context_len - context.len();
                padded[start..].copy_from_slice(&context);
                padded
            };

            // Forward pass to get softmax probs
            self.forward(&[ctx]);
            let probs = &self.cache_probs[..self.vocab_size];

            // Convert probs to integer scores for sample_top_k
            // Scale to [0, 10000] range for integer sampling
            let scores: Vec<i32> = probs.iter().map(|&p| (p * 10000.0) as i32).collect();
            let next = stats::sample_top_k(&scores, k, rng.next_u64()) as u8;
            output.push(next);
            context.push(next);
        }
        output
    }

    pub fn param_count(&self) -> usize {
        self.embedding.len()
            + self.w1.len()
            + self.b1.len()
            + self.w2.len()
            + self.b2.len()
    }

    pub fn memory_bytes(&self) -> usize {
        // All parameters stored as f32 (4 bytes each)
        self.param_count() * 4
    }

    pub fn training_memory_bytes(&self) -> usize {
        let params = self.memory_bytes();
        let grads = params; // one gradient per parameter
        // Activations for batch of 128
        let batch = 128;
        let acts = (batch * self.input_dim
            + batch * self.hidden_dim
            + batch * self.hidden_dim
            + batch * self.vocab_size
            + batch * self.vocab_size)
            * 4;
        params + grads + acts
    }
}

// ═══════════════════════════════════════════════════════════════════
// Matrix operations (no external crates)
// ═══════════════════════════════════════════════════════════════════

/// C = A × B where A is (m,k), B is (k,n), C is (m,n). Row-major.
fn matmul(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    // Zero output
    for v in c.iter_mut() {
        *v = 0.0;
    }
    // ikj loop order for cache-friendly access on B
    for i in 0..m {
        for p in 0..k {
            let a_val = a[i * k + p];
            if a_val == 0.0 {
                continue;
            }
            let c_row = i * n;
            let b_row = p * n;
            for j in 0..n {
                c[c_row + j] += a_val * b[b_row + j];
            }
        }
    }
}

/// C = A^T × B where A is (m,k), B is (m,n), C is (k,n). Row-major.
fn matmul_atb(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    for v in c.iter_mut() {
        *v = 0.0;
    }
    for i in 0..m {
        for p in 0..k {
            let a_val = a[i * k + p];
            if a_val == 0.0 {
                continue;
            }
            let c_row = p * n;
            let b_row = i * n;
            for j in 0..n {
                c[c_row + j] += a_val * b[b_row + j];
            }
        }
    }
}

/// C = A × B^T where A is (m,k), B is (n,k), C is (m,n). Row-major.
fn matmul_abt(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    for v in c.iter_mut() {
        *v = 0.0;
    }
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            let a_row = i * k;
            let b_row = j * k;
            for p in 0..k {
                sum += a[a_row + p] * b[b_row + p];
            }
            c[i * n + j] = sum;
        }
    }
}

/// He initialization: normal distribution scaled by sqrt(2/fan_in).
fn he_init(rng: &mut Rng, size: usize, fan_in: usize) -> Vec<f32> {
    let scale = (2.0 / fan_in as f64).sqrt();
    let mut weights = Vec::with_capacity(size);
    let pairs = size / 2;
    for _ in 0..pairs {
        let (z0, z1) = rng.next_normal_pair();
        weights.push((z0 * scale) as f32);
        weights.push((z1 * scale) as f32);
    }
    if size % 2 == 1 {
        let (z0, _) = rng.next_normal_pair();
        weights.push((z0 * scale) as f32);
    }
    weights
}
