"""
Approach 0: Standard Float32 Neural Network (Baseline)
Uses numpy-only implementation with backpropagation.
This is our accuracy/speed reference point.
"""
import numpy as np
import time


class StandardNN:
    """Simple 2-layer MLP with ReLU, trained with SGD + backprop."""

    def __init__(self, input_dim, hidden_dim=256, output_dim=10, lr=0.01):
        self.name = "Standard NN (float32 + backprop)"
        scale1 = np.sqrt(2.0 / input_dim)
        scale2 = np.sqrt(2.0 / hidden_dim)
        self.W1 = np.random.randn(input_dim, hidden_dim).astype(np.float32) * scale1
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = np.random.randn(hidden_dim, output_dim).astype(np.float32) * scale2
        self.b2 = np.zeros(output_dim, dtype=np.float32)
        self.lr = lr

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = np.maximum(0, self.z1)  # ReLU
        self.z2 = self.a1 @ self.W2 + self.b2
        # Softmax
        exp_z = np.exp(self.z2 - self.z2.max(axis=1, keepdims=True))
        self.probs = exp_z / exp_z.sum(axis=1, keepdims=True)
        return self.probs

    def predict(self, X):
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

    def train_step(self, X, y):
        batch_size = X.shape[0]
        probs = self.forward(X)

        # Cross-entropy gradient
        dz2 = probs.copy()
        dz2[np.arange(batch_size), y] -= 1
        dz2 /= batch_size

        dW2 = self.a1.T @ dz2
        db2 = dz2.sum(axis=0)

        da1 = dz2 @ self.W2.T
        dz1 = da1 * (self.z1 > 0).astype(np.float32)

        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0)

        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2

    def train(self, X_train, y_train, epochs=10, batch_size=128):
        n = X_train.shape[0]
        history = []
        for epoch in range(epochs):
            t0 = time.time()
            indices = np.random.permutation(n)
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                idx = indices[start:end]
                self.train_step(X_train[idx].astype(np.float32), y_train[idx])
            elapsed = time.time() - t0
            acc = (self.predict(X_train[:5000].astype(np.float32)) == y_train[:5000]).mean()
            history.append(acc)
            print(f"  Epoch {epoch+1}/{epochs}: train_acc={acc:.4f} time={elapsed:.1f}s")
        return history

    def memory_bytes(self):
        return (self.W1.nbytes + self.b1.nbytes +
                self.W2.nbytes + self.b2.nbytes)
