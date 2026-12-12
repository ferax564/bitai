#![allow(dead_code)]
/// Binary Extreme Learning Machine (Binary ELM).
///
/// Architecture:
///   Layer 1 (FIXED): Random binary projection → XNOR + POPCOUNT → sign activation
///   Layer 2 (TRAINED): Averaged multiclass perceptron with metaplastic int16 weights
///
/// The random layer acts as a nonlinear feature extractor (kernel trick with binary kernel).
/// Only the output layer is trained — making this very fast.

use crate::bitops::{Packed256, xnor_popcount_256, popcount_to_dot};
use crate::rng::Rng;

pub struct BinaryElm {
    pub hidden_dim: usize,
    pub n_classes: usize,
    pub input_bits: usize,

    /// Fixed random binary projection weights (packed 256-bit vectors).
    w_random: Vec<Packed256>,
    /// Random thresholds for hidden neurons.
    thresholds: Vec<i32>,

    /// Trainable output layer: n_classes × hidden_dim, int16 metaplastic weights.
    h_out: Vec<Vec<i16>>,
    /// Running sum for weight averaging.
    h_out_sum: Vec<Vec<i32>>,
    /// Best weights (pocket algorithm).
    h_out_best: Vec<Vec<i16>>,
    best_acc: f64,
    n_steps: i32,
}

impl BinaryElm {
    pub fn new(input_bits: usize, hidden_dim: usize, n_classes: usize, rng: &mut Rng) -> Self {
        assert_eq!(input_bits, 256, "Currently supports 256-bit inputs only");

        // Generate random packed binary weights for hidden layer
        let mut w_random = Vec::with_capacity(hidden_dim);
        for _ in 0..hidden_dim {
            let packed: Packed256 = [
                rng.next_packed_bits(),
                rng.next_packed_bits(),
                rng.next_packed_bits(),
                rng.next_packed_bits(),
            ];
            w_random.push(packed);
        }

        // Random thresholds in [-input_bits/4, input_bits/4]
        let thresh_range = (input_bits / 4) as i32;
        let thresholds: Vec<i32> = (0..hidden_dim)
            .map(|_| rng.next_i32_range(-thresh_range, thresh_range))
            .collect();

        // Initialize output weights to zero
        let h_out = vec![vec![0i16; hidden_dim]; n_classes];
        let h_out_sum = vec![vec![0i32; hidden_dim]; n_classes];
        let h_out_best = vec![vec![0i16; hidden_dim]; n_classes];

        BinaryElm {
            hidden_dim,
            n_classes,
            input_bits,
            w_random,
            thresholds,
            h_out,
            h_out_sum,
            h_out_best,
            best_acc: 0.0,
            n_steps: 0,
        }
    }

    /// Compute hidden activations for a single input.
    /// Returns Vec<i8> of {-1, +1} values (one per hidden neuron).
    fn random_projection_single(&self, x: &Packed256) -> Vec<i8> {
        let mut hidden = vec![0i8; self.hidden_dim];
        for j in 0..self.hidden_dim {
            // XNOR + POPCOUNT → dot product in {-1,+1} space
            let popcount = xnor_popcount_256(x, &self.w_random[j]);
            let dot = popcount_to_dot(popcount, self.input_bits as u32);
            // Sign activation with threshold
            hidden[j] = if dot >= self.thresholds[j] { 1 } else { -1 };
        }
        hidden
    }

    /// Compute hidden activations for all samples (pre-computation).
    fn random_projection_batch(&self, data: &[Packed256]) -> Vec<Vec<i8>> {
        data.iter().map(|x| self.random_projection_single(x)).collect()
    }

    /// Score each class using output weights.
    /// Returns class scores as i32 values (argmax = prediction).
    fn score_with_weights(&self, hidden: &[i8], weights: &[Vec<i16>]) -> Vec<i32> {
        let mut scores = vec![0i32; self.n_classes];
        for c in 0..self.n_classes {
            let mut s = 0i32;
            for j in 0..self.hidden_dim {
                s += hidden[j] as i32 * weights[c][j] as i32;
            }
            scores[c] = s;
        }
        scores
    }

    /// Score using averaged weights (for inference).
    fn score_averaged(&self, hidden: &[i8]) -> Vec<i32> {
        if self.n_steps > 0 {
            let mut scores = vec![0i32; self.n_classes];
            for c in 0..self.n_classes {
                let mut s = 0i32;
                for j in 0..self.hidden_dim {
                    let avg_w = self.h_out_sum[c][j] / self.n_steps as i32;
                    s += hidden[j] as i32 * avg_w;
                }
                scores[c] = s;
            }
            scores
        } else {
            self.score_with_weights(hidden, &self.h_out)
        }
    }

    /// Predict class for a single packed input.
    pub fn predict_single(&self, x: &Packed256) -> u8 {
        let hidden = self.random_projection_single(x);
        let scores = self.score_averaged(&hidden);
        argmax(&scores) as u8
    }

    /// Predict classes for a batch of packed inputs.
    pub fn predict_batch(&self, data: &[Packed256]) -> Vec<u8> {
        data.iter().map(|x| self.predict_single(x)).collect()
    }

    /// Evaluate test accuracy.
    pub fn evaluate(&self, test_x: &[Packed256], test_y: &[u8]) -> f64 {
        let preds = self.predict_batch(test_x);
        let correct = preds
            .iter()
            .zip(test_y.iter())
            .filter(|(&p, &y)| p == y)
            .count();
        correct as f64 / test_y.len() as f64
    }

    /// Train the output perceptron layer.
    /// The random projection layer is fixed and pre-computed.
    pub fn train(
        &mut self,
        train_x: &[Packed256],
        train_y: &[u8],
        epochs: usize,
        rng: &mut Rng,
        verbose: bool,
    ) {
        let n = train_x.len();

        // Pre-compute random projections (fixed layer)
        if verbose {
            println!("    Computing random projection ({} neurons)...", self.hidden_dim);
        }
        let hidden_all = self.random_projection_batch(train_x);

        let mut indices: Vec<usize> = (0..n).collect();

        for epoch in 0..epochs {
            rng.shuffle(&mut indices);
            let mut n_errors = 0usize;

            for &idx in &indices {
                let hidden = &hidden_all[idx];

                // Score with current weights
                let scores = self.score_with_weights(hidden, &self.h_out);
                let pred = argmax(&scores) as u8;

                if pred != train_y[idx] {
                    let target = train_y[idx] as usize;
                    let pred_c = pred as usize;
                    n_errors += 1;

                    // Perceptron update: strengthen correct, weaken wrong
                    for j in 0..self.hidden_dim {
                        let h = hidden[j] as i32;
                        // Update target class (strengthen)
                        let new_t = (self.h_out[target][j] as i32 + h).max(-127).min(127);
                        self.h_out[target][j] = new_t as i16;
                        // Update predicted class (weaken)
                        let new_p = (self.h_out[pred_c][j] as i32 - h).max(-127).min(127);
                        self.h_out[pred_c][j] = new_p as i16;
                    }
                }
            }

            // Accumulate for averaging
            for c in 0..self.n_classes {
                for j in 0..self.hidden_dim {
                    self.h_out_sum[c][j] += self.h_out[c][j] as i32;
                }
            }
            self.n_steps += 1;

            if verbose {
                // Quick eval on a subset
                let eval_n = n.min(2000);
                let mut correct = 0usize;
                for i in 0..eval_n {
                    let scores = self.score_averaged(&hidden_all[i]);
                    if argmax(&scores) as u8 == train_y[i] {
                        correct += 1;
                    }
                }
                let acc = correct as f64 / eval_n as f64;
                if acc > self.best_acc {
                    self.best_acc = acc;
                    for c in 0..self.n_classes {
                        self.h_out_best[c] = self.h_out[c].clone();
                    }
                }
                let error_rate = n_errors as f64 / n as f64;
                println!(
                    "  Epoch {}/{}: train_acc={:.4} best={:.4} errors={:.2}%",
                    epoch + 1,
                    epochs,
                    acc,
                    self.best_acc,
                    error_rate * 100.0
                );
            }
        }
    }

    /// Memory usage of trainable weights only (output layer).
    pub fn memory_bytes(&self) -> usize {
        // h_out: n_classes × hidden_dim × 2 bytes (i16)
        self.n_classes * self.hidden_dim * 2
    }
}

/// Return index of maximum element.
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
