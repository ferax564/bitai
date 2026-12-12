#![allow(dead_code)]
/// Averaged Binary Perceptron — multiclass perceptron with metaplastic int16 weights.
///
/// Architecture: 10 weight vectors (one per class), int16 counters.
/// Training: standard multiclass perceptron update with averaging and pocket.
/// Inference: averaged weights for better generalization.
///
/// The simplest binary classifier with proven convergence guarantees.

use crate::rng::Rng;

pub struct BinaryPerceptron {
    pub n_classes: usize,
    pub input_dim: usize,

    /// Metaplastic int16 weight counters: n_classes × input_dim.
    h: Vec<Vec<i16>>,
    /// Running sum for averaged perceptron.
    h_sum: Vec<Vec<i32>>,
    /// Best weights (pocket algorithm).
    best_h: Vec<Vec<i16>>,
    best_acc: f64,
    n_steps: i32,
}

impl BinaryPerceptron {
    pub fn new(input_dim: usize, n_classes: usize) -> Self {
        let h = vec![vec![0i16; input_dim]; n_classes];
        let h_sum = vec![vec![0i32; input_dim]; n_classes];
        let best_h = vec![vec![0i16; input_dim]; n_classes];

        BinaryPerceptron {
            n_classes,
            input_dim,
            h,
            h_sum,
            best_h,
            best_acc: 0.0,
            n_steps: 0,
        }
    }

    /// Compute binary weights: sign(H).
    fn binary_weights(&self) -> Vec<Vec<i8>> {
        self.h
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&w| if w >= 0 { 1i8 } else { -1i8 })
                    .collect()
            })
            .collect()
    }

    /// Score classes for a single sample using given weights.
    fn score_single(&self, x: &[i8], weights: &[Vec<i8>]) -> Vec<i32> {
        let mut scores = vec![0i32; self.n_classes];
        for c in 0..self.n_classes {
            let mut s = 0i32;
            for j in 0..self.input_dim {
                s += x[j] as i32 * weights[c][j] as i32;
            }
            scores[c] = s;
        }
        scores
    }

    /// Score using averaged weights (for inference).
    fn score_averaged(&self, x: &[i8]) -> Vec<i32> {
        let mut scores = vec![0i32; self.n_classes];
        if self.n_steps > 0 {
            for c in 0..self.n_classes {
                let mut s = 0i32;
                for j in 0..self.input_dim {
                    let avg_w = self.h_sum[c][j] / self.n_steps as i32;
                    s += x[j] as i32 * avg_w;
                }
                scores[c] = s;
            }
        } else {
            for c in 0..self.n_classes {
                let mut s = 0i32;
                for j in 0..self.input_dim {
                    s += x[j] as i32 * self.h[c][j] as i32;
                }
                scores[c] = s;
            }
        }
        scores
    }

    /// Predict class for a single sample (using averaged weights).
    pub fn predict_single(&self, x: &[i8]) -> u8 {
        let scores = self.score_averaged(x);
        argmax(&scores) as u8
    }

    /// Predict classes for a batch.
    pub fn predict_batch(&self, data: &[Vec<i8>]) -> Vec<u8> {
        data.iter().map(|x| self.predict_single(x)).collect()
    }

    /// Evaluate test accuracy.
    pub fn evaluate(&self, test_x: &[Vec<i8>], test_y: &[u8]) -> f64 {
        let preds = self.predict_batch(test_x);
        let correct = preds
            .iter()
            .zip(test_y.iter())
            .filter(|(&p, &y)| p == y)
            .count();
        correct as f64 / test_y.len() as f64
    }

    /// Train the perceptron.
    pub fn train(
        &mut self,
        train_x: &[Vec<i8>],
        train_y: &[u8],
        epochs: usize,
        batch_size: usize,
        rng: &mut Rng,
        verbose: bool,
    ) {
        let n = train_x.len();
        let mut indices: Vec<usize> = (0..n).collect();

        for epoch in 0..epochs {
            rng.shuffle(&mut indices);
            let mut n_errors = 0usize;
            let mut n_total = 0usize;

            // Process in mini-batches (online updates within each batch)
            for start in (0..n).step_by(batch_size) {
                let end = (start + batch_size).min(n);

                // Get binary weights for scoring
                let bin_weights = self.binary_weights();

                for i in start..end {
                    let idx = indices[i];
                    let x = &train_x[idx];
                    let label = train_y[idx];
                    n_total += 1;

                    // Score with binary weights
                    let scores = self.score_single(x, &bin_weights);
                    let pred = argmax(&scores) as u8;

                    if pred == label {
                        continue;
                    }

                    n_errors += 1;
                    let target = label as usize;
                    let pred_c = pred as usize;

                    // Perceptron update: strengthen correct, weaken wrong
                    for j in 0..self.input_dim {
                        let xj = x[j] as i32;
                        // Strengthen target class
                        let new_t = (self.h[target][j] as i32 + xj).max(-127).min(127);
                        self.h[target][j] = new_t as i16;
                        // Weaken predicted class
                        let new_p = (self.h[pred_c][j] as i32 - xj).max(-127).min(127);
                        self.h[pred_c][j] = new_p as i16;
                    }
                }
            }

            // Accumulate for averaged perceptron
            for c in 0..self.n_classes {
                for j in 0..self.input_dim {
                    self.h_sum[c][j] += self.h[c][j] as i32;
                }
            }
            self.n_steps += 1;

            if verbose {
                let eval_n = n.min(2000);
                let mut correct = 0usize;
                for i in 0..eval_n {
                    let pred = self.predict_single(&train_x[i]);
                    if pred == train_y[i] {
                        correct += 1;
                    }
                }
                let acc = correct as f64 / eval_n as f64;
                if acc > self.best_acc {
                    self.best_acc = acc;
                    for c in 0..self.n_classes {
                        self.best_h[c] = self.h[c].clone();
                    }
                }
                let error_rate = n_errors as f64 / n_total.max(1) as f64;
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

    /// Memory usage of trainable weights.
    pub fn memory_bytes(&self) -> usize {
        // H: n_classes × input_dim × 2 bytes (i16)
        self.n_classes * self.input_dim * 2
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
