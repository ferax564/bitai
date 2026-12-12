"""
Approach 3: Binary Neural Network with Perturbation-Based Learning

Core idea: Estimate gradient direction by perturbing weights and observing loss change.
No backpropagation needed — just forward passes and bit flips.

Algorithm:
1. Evaluate current loss L0
2. Randomly flip a set of weight bits
3. Evaluate new loss L1
4. If L1 < L0: keep the flip (accept)
5. If L1 >= L0: revert (reject) or accept with probability based on temperature

This is essentially a discrete analog of simultaneous perturbation (SPSA)
adapted for binary weights. Enhanced with:
- Batch evaluation for efficiency
- Adaptive perturbation rate
- Momentum via "flip resistance" counters
"""
import numpy as np
import time


class PerturbationBinaryNet:
    def __init__(self, layer_sizes, n_classes=10, flip_rate=0.01, temperature=1.0):
        """
        Parameters:
        - layer_sizes: e.g. [3136, 512, 256]
        - n_classes: number of output classes
        - flip_rate: fraction of bits to flip per perturbation
        - temperature: controls acceptance of worse solutions (simulated annealing)
        """
        self.name = "Perturbation Binary Net"
        self.layer_sizes = layer_sizes
        self.n_classes = n_classes
        self.flip_rate = flip_rate
        self.temperature = temperature
        self.n_layers = len(layer_sizes) - 1

        # Binary weights in {0, 1} representation
        self.W = []
        # Thresholds for each neuron (integer)
        self.thresholds = []
        # Flip resistance: how many times each bit has been stable
        self.resistance = []

        for l in range(self.n_layers):
            fan_in = layer_sizes[l]
            fan_out = layer_sizes[l + 1]
            w = np.random.randint(0, 2, size=(fan_out, fan_in), dtype=np.uint8)
            self.W.append(w)
            # Threshold = half of fan_in (majority rule)
            self.thresholds.append(np.full(fan_out, fan_in // 2, dtype=np.int32))
            self.resistance.append(np.zeros((fan_out, fan_in), dtype=np.int16))

        # Output layer: one-hot target neurons per class
        out_size = layer_sizes[-1]
        # Simple voting: assign neurons to classes
        self.class_neurons = np.zeros((n_classes, out_size), dtype=np.uint8)
        neurons_per_class = out_size // n_classes
        for c in range(n_classes):
            start = c * neurons_per_class
            end = start + neurons_per_class
            self.class_neurons[c, start:end] = 1

    def _forward_layer(self, X, layer_idx):
        """
        Binary forward pass: XNOR + POPCOUNT + threshold.
        X: (n_samples, fan_in) in {0, 1}
        Returns: (n_samples, fan_out) in {0, 1}
        """
        W = self.W[layer_idx]
        th = self.thresholds[layer_idx]

        # XNOR: count matching bits between each sample and each weight row
        # match_count[i,j] = popcount(X[i] XNOR W[j])
        # = sum(X[i] == W[j]) = sum(X[i]*W[j] + (1-X[i])*(1-W[j]))
        # = X @ W.T + (1-X) @ (1-W).T
        match_count = (
            X.astype(np.int32) @ W.T.astype(np.int32) +
            (1 - X.astype(np.int32)) @ (1 - W.T.astype(np.int32))
        )

        # Threshold activation
        return (match_count >= th[np.newaxis, :]).astype(np.uint8)

    def forward(self, X):
        """Full forward pass."""
        a = X.copy()
        for l in range(self.n_layers):
            a = self._forward_layer(a, l)
        return a

    def predict(self, X):
        """Predict class by counting matching output neurons."""
        output = self.forward(X)
        # Score each class by how many of its assigned neurons are active
        scores = output.astype(np.int32) @ self.class_neurons.T.astype(np.int32)
        return np.argmax(scores, axis=1)

    def _compute_loss(self, X, y):
        """
        Integer loss: count of mismatched output neurons.
        For correct class: want neurons ON → penalize OFF neurons.
        For wrong classes: want neurons OFF → penalize ON neurons.
        """
        output = self.forward(X)
        n_samples = X.shape[0]
        loss = 0

        for i in range(n_samples):
            target_mask = self.class_neurons[y[i]]
            # Mismatches: neurons that should be on but aren't, or shouldn't be on but are
            loss += np.sum(output[i] != target_mask)

        return loss

    def _perturb_layer(self, layer_idx, flip_rate):
        """
        Generate a random perturbation mask for a layer.
        Bits with lower resistance are more likely to be flipped.
        """
        fan_out, fan_in = self.W[layer_idx].shape

        # Base flip probability, modulated by resistance
        base_prob = flip_rate
        resistance = self.resistance[layer_idx].astype(np.float32)
        # Higher resistance → lower flip probability
        flip_prob = base_prob / (1.0 + 0.1 * resistance)

        mask = (np.random.random((fan_out, fan_in)) < flip_prob).astype(np.uint8)
        return mask

    def train(self, X_train, y_train, epochs=10, batch_size=256,
              perturbations_per_epoch=200):
        """
        Train using perturbation-based learning.
        For each perturbation:
          1. Sample a mini-batch
          2. Flip some bits
          3. If accuracy improves, keep; otherwise revert
        """
        n = X_train.shape[0]
        history = []

        for epoch in range(epochs):
            t0 = time.time()
            accepted = 0
            total = 0

            for _ in range(perturbations_per_epoch):
                # Sample mini-batch
                idx = np.random.choice(n, min(batch_size, n), replace=False)
                X_batch = X_train[idx]
                y_batch = y_train[idx]

                # Current loss
                loss_before = self._compute_loss(X_batch, y_batch)

                # Pick a random layer to perturb
                layer = np.random.randint(0, self.n_layers)
                mask = self._perturb_layer(layer, self.flip_rate)

                # Apply perturbation (XOR flips bits)
                self.W[layer] ^= mask

                # New loss
                loss_after = self._compute_loss(X_batch, y_batch)

                total += 1
                if loss_after < loss_before:
                    # Accept: update resistance (reset flipped bits, increase stable bits)
                    self.resistance[layer] = np.where(
                        mask == 1, 0, self.resistance[layer] + 1
                    ).astype(np.int16)
                    accepted += 1
                elif loss_after == loss_before:
                    # Neutral: accept with 50% probability
                    if np.random.random() < 0.5:
                        accepted += 1
                    else:
                        self.W[layer] ^= mask  # Revert
                else:
                    # Worse: accept with temperature-dependent probability
                    delta = loss_after - loss_before
                    accept_prob = np.exp(-delta / (self.temperature * batch_size))
                    if np.random.random() < accept_prob:
                        accepted += 1
                    else:
                        self.W[layer] ^= mask  # Revert

            # Cool temperature
            self.temperature *= 0.98

            elapsed = time.time() - t0
            accept_rate = accepted / max(total, 1)

            # Evaluate
            eval_idx = np.random.choice(n, min(5000, n), replace=False)
            acc = (self.predict(X_train[eval_idx]) == y_train[eval_idx]).mean()
            history.append(acc)
            print(f"  Epoch {epoch+1}/{epochs}: train_acc={acc:.4f} "
                  f"accept_rate={accept_rate:.2f} temp={self.temperature:.3f} "
                  f"time={elapsed:.1f}s")

        return history

    def memory_bytes(self):
        total = 0
        for w in self.W:
            total += w.nbytes
        for t in self.thresholds:
            total += t.nbytes
        for r in self.resistance:
            total += r.nbytes
        return total
