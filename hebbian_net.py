"""
Approach 4: Multiclass Binary Perceptron with Metaplastic Weights

The simplest possible binary classifier that provably works:
- One weight vector per class (10 classes = 10 vectors)
- Integer confidence counters per weight (metaplastic weights)
- Binary weight = sign(counter)
- Standard multiclass perceptron update rule
- Convergence guaranteed for linearly separable problems

With thermometer encoding, the expanded binary feature space makes
many problems approximately linearly separable.

Operations: XNOR + POPCOUNT (for dot product), increment/decrement, comparison.
All operations map to 1-3 CPU cycles on commodity hardware.
"""
import numpy as np
import time


class BinaryPerceptronEnsemble:
    def __init__(self, input_dim, n_classes=10, n_perceptrons_per_class=1):
        """
        Multiclass binary perceptron.

        Parameters:
        - input_dim: binary feature dimension
        - n_classes: number of classes
        - n_perceptrons_per_class: perceptrons per class (1 = classic perceptron)
        """
        self.name = "Binary Perceptron Ensemble"
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.n_per_class = n_perceptrons_per_class
        self.total = n_classes * n_perceptrons_per_class

        # Metaplastic weights: int16 counters
        # Initialize near zero for quick convergence
        self.H = np.zeros((self.total, input_dim), dtype=np.int16)

        # Class assignment
        self.class_ranges = []
        for c in range(n_classes):
            s = c * n_perceptrons_per_class
            self.class_ranges.append((s, s + n_perceptrons_per_class))

        # Pocket: remember best weights
        self.best_H = self.H.copy()
        self.best_acc = 0.0

        # Averaged weights: running sum for averaged perceptron
        self.H_sum = np.zeros_like(self.H, dtype=np.int32)
        self.n_steps = 0

    def _binary_weights(self):
        return np.where(self.H >= 0, 1, -1).astype(np.int8)

    def _compute_class_scores(self, X_bin, use_best=False):
        """
        Class scores using metaplastic weights directly (integer dot product).
        For final inference: use averaged or best pocket weights.
        For training: use current weights.

        Note: In deployed inference, only binary weights are needed (XNOR+POPCOUNT).
        The integer scoring is used during training for stability.
        """
        X = (2 * X_bin.astype(np.int32) - 1)

        if use_best:
            # Use averaged weights for best generalization
            if self.n_steps > 0:
                W = (self.H_sum // max(1, self.n_steps)).astype(np.int32)
            else:
                W = self.best_H.astype(np.int32)
        else:
            W = self.H.astype(np.int32)

        all_scores = X @ W.T  # (n_samples, total)

        n_samples = X_bin.shape[0]
        class_scores = np.zeros((n_samples, self.n_classes), dtype=np.int32)
        for c in range(self.n_classes):
            s, e = self.class_ranges[c]
            class_scores[:, c] = all_scores[:, s:e].sum(axis=1)
        return class_scores

    def predict(self, X_bin):
        return np.argmax(self._compute_class_scores(X_bin, use_best=True), axis=1)

    def predict_binary(self, X_bin):
        """Pure binary inference: XNOR + POPCOUNT only. For deployment."""
        X = (2 * X_bin.astype(np.int32) - 1)
        W = np.where(self.best_H >= 0, 1, -1).astype(np.int32)
        all_scores = X @ W.T
        n_samples = X_bin.shape[0]
        class_scores = np.zeros((n_samples, self.n_classes), dtype=np.int32)
        for c in range(self.n_classes):
            s, e = self.class_ranges[c]
            class_scores[:, c] = all_scores[:, s:e].sum(axis=1)
        return np.argmax(class_scores, axis=1)

    def train(self, X_train, y_train, epochs=10, batch_size=1):
        """
        Multiclass perceptron training rule:
        For each misclassified sample:
          H[target_class] += x   (strengthen correct)
          H[predicted_class] -= x  (weaken wrong)

        With averaging: accumulate updates over mini-batch then apply.
        """
        n = X_train.shape[0]
        history = []

        for epoch in range(epochs):
            t0 = time.time()
            indices = np.random.permutation(n)
            n_updates = 0
            n_total = 0

            # Process samples in small batches for vectorized scoring
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                idx = indices[start:end]
                X_batch = (2 * X_train[idx].astype(np.int16) - 1)
                y_batch = y_train[idx]

                # Compute class scores
                W = self._binary_weights().astype(np.int32)
                all_scores = X_batch.astype(np.int32) @ W.T
                class_scores = np.zeros((len(y_batch), self.n_classes), dtype=np.int32)
                for c in range(self.n_classes):
                    s, e = self.class_ranges[c]
                    class_scores[:, c] = all_scores[:, s:e].sum(axis=1)

                preds = np.argmax(class_scores, axis=1)

                # Update only misclassified samples
                for i in range(len(y_batch)):
                    n_total += 1
                    if preds[i] == y_batch[i]:
                        continue
                    n_updates += 1

                    target = y_batch[i]
                    pred = preds[i]
                    x = X_batch[i]

                    # Strengthen correct class weights
                    s, e = self.class_ranges[target]
                    for j in range(s, e):
                        self.H[j] = np.clip(
                            self.H[j] + x, -127, 127
                        ).astype(np.int16)

                    # Weaken predicted (wrong) class weights
                    s, e = self.class_ranges[pred]
                    for j in range(s, e):
                        self.H[j] = np.clip(
                            self.H[j] - x, -127, 127
                        ).astype(np.int16)

            # Accumulate for averaged perceptron
            self.H_sum += self.H.astype(np.int32)
            self.n_steps += 1

            elapsed = time.time() - t0
            error_rate = n_updates / max(n_total, 1)

            eval_size = min(2000, n)
            eval_idx = np.random.choice(n, eval_size, replace=False)
            acc = (self.predict(X_train[eval_idx]) == y_train[eval_idx]).mean()

            # Pocket: remember best weights
            if acc > self.best_acc:
                self.best_acc = acc
                self.best_H = self.H.copy()

            history.append(acc)
            print(f"  Epoch {epoch+1}/{epochs}: train_acc={acc:.4f} "
                  f"best={self.best_acc:.4f} errors={error_rate:.2%} "
                  f"time={elapsed:.1f}s")

        return history

    def memory_bytes(self):
        return self.H.nbytes
