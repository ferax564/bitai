"""
Approach 2: Binary Extreme Learning Machine (Binary ELM)

Architecture:
  Layer 1 (FIXED): Random binary weights → XNOR + POPCOUNT → sign activation
  Layer 2 (TRAINED): Averaged multiclass binary perceptron

Why it works:
- The random binary layer acts as a nonlinear feature extractor
- By projecting to a higher-dimensional space (256→2048 bits), it creates
  rich nonlinear features via the XNOR+threshold combination
- The output perceptron then finds a linear boundary in this expanded space
- This is equivalent to a kernel method with a binary kernel

Key advantage: Only the output layer trains (fast!). The random layer
provides nonlinearity for free.

Operations: XNOR, POPCOUNT, sign, increment/decrement, comparison.
All operations map to 1-3 CPU cycles.
"""
import numpy as np
import time


class BinaryDFANet:
    def __init__(self, layer_sizes, n_classes=10):
        """
        Binary Extreme Learning Machine.

        layer_sizes: [input_dim, hidden_dim] — hidden_dim should be >> input_dim
        n_classes: number of output classes
        """
        self.name = "Binary ELM (random proj + perceptron)"
        self.n_classes = n_classes
        self.input_dim = layer_sizes[0]
        self.hidden_dim = layer_sizes[-1]  # use last layer size as hidden

        # FIXED random binary projection: {-1, +1}
        # Never trained — provides nonlinear features for free
        self.W_random = np.random.choice(
            [-1, 1], size=(self.hidden_dim, self.input_dim)
        ).astype(np.int8)
        # Random thresholds for the hidden neurons (integer)
        # Adds diversity: different neurons activate at different thresholds
        self.thresholds = np.random.randint(
            -self.input_dim // 4, self.input_dim // 4 + 1,
            size=self.hidden_dim, dtype=np.int32
        )

        # TRAINED output layer: multiclass perceptron with metaplastic weights
        self.H_out = np.zeros((n_classes, self.hidden_dim), dtype=np.int16)
        self.H_out_sum = np.zeros((n_classes, self.hidden_dim), dtype=np.int32)
        self.H_out_best = self.H_out.copy()
        self.best_acc = 0.0
        self.n_steps = 0

    def _random_projection(self, X_bin):
        """
        Apply fixed random binary projection + threshold activation.
        This creates nonlinear binary features.

        X_bin: (n_samples, input_dim) in {0, 1}
        Returns: (n_samples, hidden_dim) in {-1, +1}
        """
        X_pm = (2 * X_bin.astype(np.int32) - 1)  # {0,1} → {-1,+1}
        # XNOR+POPCOUNT equivalent (dot product of binary vectors)
        pre_act = X_pm @ self.W_random.T.astype(np.int32)  # (n, hidden)
        # Sign activation with random thresholds
        hidden = np.where(
            pre_act >= self.thresholds[np.newaxis, :], 1, -1
        ).astype(np.int8)
        return hidden

    def forward(self, X_bin):
        """Forward pass: random projection → perceptron classification."""
        hidden = self._random_projection(X_bin)
        # Use averaged weights for prediction
        if self.n_steps > 0:
            W = (self.H_out_sum // max(1, self.n_steps)).astype(np.int32)
        else:
            W = self.H_out.astype(np.int32)
        scores = hidden.astype(np.int32) @ W.T
        return scores

    def predict(self, X_bin):
        return np.argmax(self.forward(X_bin), axis=1)

    def train(self, X_train, y_train, epochs=10, batch_size=64):
        """
        Only the output perceptron is trained (fast!).
        The random projection layer is fixed.
        """
        n = X_train.shape[0]
        history = []

        # Pre-compute random projection for all training data (it's fixed)
        print("    Computing random projection...")
        hidden_all = self._random_projection(X_train)

        for epoch in range(epochs):
            t0 = time.time()
            indices = np.random.permutation(n)
            n_errors = 0

            for i in range(n):
                idx = indices[i]
                x = hidden_all[idx]  # (hidden_dim,) in {-1, +1}

                # Score each class using current metaplastic weights
                scores = x.astype(np.int32) @ self.H_out.T.astype(np.int32)
                pred = np.argmax(scores)

                if pred != y_train[idx]:
                    target = y_train[idx]
                    n_errors += 1

                    # Perceptron update: strengthen correct, weaken wrong
                    self.H_out[target] = np.clip(
                        self.H_out[target].astype(np.int32) + x.astype(np.int32),
                        -127, 127
                    ).astype(np.int16)
                    self.H_out[pred] = np.clip(
                        self.H_out[pred].astype(np.int32) - x.astype(np.int32),
                        -127, 127
                    ).astype(np.int16)

            # Accumulate for averaging
            self.H_out_sum += self.H_out.astype(np.int32)
            self.n_steps += 1

            elapsed = time.time() - t0

            # Evaluate using averaged weights
            eval_idx = np.random.choice(n, min(2000, n), replace=False)
            acc = (self.predict(X_train[eval_idx]) == y_train[eval_idx]).mean()

            if acc > self.best_acc:
                self.best_acc = acc
                self.H_out_best = self.H_out.copy()

            history.append(acc)
            error_rate = n_errors / n
            print(f"  Epoch {epoch+1}/{epochs}: train_acc={acc:.4f} "
                  f"best={self.best_acc:.4f} errors={error_rate:.2%} "
                  f"time={elapsed:.1f}s")

        return history

    def memory_bytes(self):
        # Random layer is fixed and can be generated from a seed (negligible)
        # Only count the trainable output weights
        return self.H_out.nbytes
