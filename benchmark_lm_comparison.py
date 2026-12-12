#!/usr/bin/env python3
"""
Float32 vs Binary LLM Comparison Benchmark

Compares three language model architectures on next-byte prediction:
  1. Float32 MLP (backprop + SGD)       — ~1M params, all trainable
  2. Binary ELM LM (integer-only)       — ~1.31M params, only output trained
  3. Binary Perceptron LM (integer-only) — ~266K params, only output trained

All models use the same text_sequences.bin data (16-byte context -> predict next byte).

Usage:
  python benchmark_lm_comparison.py                    # 3 seeds, 30 epochs
  python benchmark_lm_comparison.py --seeds 5 --epochs 50
  python benchmark_lm_comparison.py --verbose           # Per-epoch progress
"""
import numpy as np
import struct
import time
import os
import sys
import tracemalloc


# ═══════════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════════

def load_text_data(path="text_sequences.bin"):
    """Load text sequences from binary file (same format as Rust)."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run: python export_text_data.py")

    with open(path, 'rb') as f:
        n_train, n_test, context_len, vocab_size = struct.unpack('<IIII', f.read(16))

        train_contexts = np.frombuffer(f.read(n_train * context_len), dtype=np.uint8)
        train_contexts = train_contexts.reshape(n_train, context_len).copy()

        train_targets = np.frombuffer(f.read(n_train), dtype=np.uint8).copy()

        test_contexts = np.frombuffer(f.read(n_test * context_len), dtype=np.uint8)
        test_contexts = test_contexts.reshape(n_test, context_len).copy()

        test_targets = np.frombuffer(f.read(n_test), dtype=np.uint8).copy()

    return {
        'train_contexts': train_contexts,
        'train_targets': train_targets,
        'test_contexts': test_contexts,
        'test_targets': test_targets,
        'n_train': n_train,
        'n_test': n_test,
        'context_len': context_len,
        'vocab_size': vocab_size,
    }


# ═══════════════════════════════════════════════════════════════════════
# Utility: numpy uint64 popcount (Hamming weight)
# ═══════════════════════════════════════════════════════════════════════

def popcount_u64(x):
    """Parallel bit count for uint64 arrays (Hamming weight algorithm)."""
    x = x.astype(np.uint64)
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + \
        ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    x = (x * np.uint64(0x0101010101010101)) >> np.uint64(56)
    return x.astype(np.int32)


# ═══════════════════════════════════════════════════════════════════════
# Model 1: Float32 MLP Language Model (backprop + SGD)
# ═══════════════════════════════════════════════════════════════════════

class Float32LM:
    """Standard float32 MLP with learned embeddings, trained with backprop."""

    def __init__(self, context_len=16, vocab_size=256, embed_dim=32,
                 hidden_dim=1290, lr=0.01):
        self.context_len = context_len
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.input_dim = context_len * embed_dim

        # He initialization for all layers
        self.embedding = (np.random.randn(vocab_size, embed_dim).astype(np.float32)
                          * np.sqrt(2.0 / embed_dim))
        self.W1 = (np.random.randn(self.input_dim, hidden_dim).astype(np.float32)
                   * np.sqrt(2.0 / self.input_dim))
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = (np.random.randn(hidden_dim, vocab_size).astype(np.float32)
                   * np.sqrt(2.0 / hidden_dim))
        self.b2 = np.zeros(vocab_size, dtype=np.float32)

    def forward(self, contexts):
        """Forward pass. contexts: (batch, context_len) uint8."""
        batch_size = contexts.shape[0]

        # Embedding lookup + flatten
        self._contexts = contexts
        embedded = self.embedding[contexts]  # (batch, context_len, embed_dim)
        self._x = embedded.reshape(batch_size, -1)  # (batch, input_dim)

        # Hidden layer with ReLU
        self._z1 = self._x @ self.W1 + self.b1
        self._h1 = np.maximum(0, self._z1)

        # Output layer
        self._z2 = self._h1 @ self.W2 + self.b2

        # Numerically stable softmax
        z_max = self._z2.max(axis=1, keepdims=True)
        exp_z = np.exp(self._z2 - z_max)
        self._probs = exp_z / exp_z.sum(axis=1, keepdims=True)

        return self._probs

    def backward(self, targets):
        """Backward pass with SGD weight update."""
        batch_size = len(targets)

        # Softmax + cross-entropy gradient
        dz2 = self._probs.copy()
        dz2[np.arange(batch_size), targets] -= 1
        dz2 /= batch_size

        # Output layer
        dW2 = self._h1.T @ dz2
        db2 = dz2.sum(axis=0)

        # Hidden layer (through ReLU)
        dh1 = dz2 @ self.W2.T
        dz1 = dh1 * (self._z1 > 0).astype(np.float32)

        # Input layer
        dW1 = self._x.T @ dz1
        db1 = dz1.sum(axis=0)

        # Embedding gradient
        dx = dz1 @ self.W1.T  # (batch, input_dim)
        dx = dx.reshape(batch_size, self.context_len, self.embed_dim)

        # SGD updates
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        np.add.at(self.embedding, self._contexts, -self.lr * dx)

    def predict_batch(self, contexts):
        probs = self.forward(contexts)
        return np.argmax(probs, axis=1).astype(np.uint8)

    def predict_single(self, context):
        """Single-sample prediction (for inference timing)."""
        ctx = context.reshape(1, -1)
        probs = self.forward(ctx)
        return int(np.argmax(probs[0]))

    def train(self, train_contexts, train_targets, epochs=30,
              batch_size=128, verbose=False):
        n = len(train_targets)
        for epoch in range(epochs):
            indices = np.random.permutation(n)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                idx = indices[start:end]

                probs = self.forward(train_contexts[idx])
                batch_t = train_targets[idx]
                loss = -np.log(
                    probs[np.arange(len(batch_t)), batch_t] + 1e-10).mean()
                epoch_loss += loss
                n_batches += 1

                self.backward(batch_t)

            if verbose:
                eval_n = min(n, 5000)
                preds = self.predict_batch(train_contexts[:eval_n])
                acc = (preds == train_targets[:eval_n]).mean()
                print(f"  Epoch {epoch+1}/{epochs}: "
                      f"loss={epoch_loss/n_batches:.4f} "
                      f"train_acc={acc*100:.2f}%")

    def evaluate(self, contexts, targets, batch_size=1024):
        """Returns (top1_accuracy, top5_accuracy)."""
        n = len(targets)
        correct_top1 = 0
        correct_top5 = 0

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            probs = self.forward(contexts[start:end])
            batch_t = targets[start:end]

            preds = np.argmax(probs, axis=1)
            correct_top1 += (preds == batch_t).sum()

            top5 = np.argsort(probs, axis=1)[:, -5:]
            for i, t in enumerate(batch_t):
                if t in top5[i]:
                    correct_top5 += 1

        return correct_top1 / n, correct_top5 / n

    def generate(self, seed_context, n_bytes=100):
        context = list(seed_context)
        output = []
        for _ in range(n_bytes):
            if len(context) >= self.context_len:
                ctx = np.array(context[-self.context_len:],
                               dtype=np.uint8).reshape(1, -1)
            else:
                pad = [32] * (self.context_len - len(context))
                ctx = np.array(pad + context,
                               dtype=np.uint8).reshape(1, -1)

            probs = self.forward(ctx)
            next_byte = int(np.argmax(probs[0]))
            output.append(next_byte)
            context.append(next_byte)
        return bytes(output)

    def param_count(self):
        return (self.embedding.size + self.W1.size + self.b1.size +
                self.W2.size + self.b2.size)

    def memory_bytes(self):
        """Parameter memory only (excludes activations/gradients)."""
        return (self.embedding.nbytes + self.W1.nbytes + self.b1.nbytes +
                self.W2.nbytes + self.b2.nbytes)

    def training_memory_bytes(self):
        """Estimated peak training memory (params + grads + activations)."""
        params = self.memory_bytes()
        grads = params  # one gradient per parameter
        # Activations for one batch of 128
        batch = 128
        acts = (batch * self.input_dim * 4 +   # x
                batch * self.hidden_dim * 4 +   # z1
                batch * self.hidden_dim * 4 +   # h1
                batch * self.vocab_size * 4 +   # z2
                batch * self.vocab_size * 4)    # probs
        return params + grads + acts


# ═══════════════════════════════════════════════════════════════════════
# Model 2: Binary ELM Language Model (integer-only training)
# ═══════════════════════════════════════════════════════════════════════

class BinaryElmLM:
    """Binary ELM LM — random binary embedding + hidden, trained output.
    Matches the Rust implementation in binary_lm.rs."""

    def __init__(self, context_len=16, embed_dim=64, hidden_dim=1024, seed=42):
        self.context_len = context_len
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = 256
        self.input_bits = context_len * embed_dim
        self.input_words = context_len  # when embed_dim=64, one u64 per position

        rng = np.random.RandomState(seed)

        # Position-dependent random binary embeddings
        self.embeddings = np.zeros((context_len, 256), dtype=np.uint64)
        for i in range(context_len * 256):
            # Generate full u64 from two 32-bit randoms
            lo = int(rng.randint(0, 2**32))
            hi = int(rng.randint(0, 2**32))
            self.embeddings[i // 256, i % 256] = np.uint64(lo | (hi << 32))

        # Random hidden layer weights
        self.hidden_weights = np.zeros((hidden_dim, context_len), dtype=np.uint64)
        for i in range(hidden_dim * context_len):
            lo = int(rng.randint(0, 2**32))
            hi = int(rng.randint(0, 2**32))
            self.hidden_weights[i // context_len, i % context_len] = \
                np.uint64(lo | (hi << 32))

        thresh_range = self.input_bits // 8
        self.hidden_thresholds = rng.randint(
            -thresh_range, thresh_range, size=hidden_dim).astype(np.int32)

        # Trained output layer
        self.output = np.zeros((256, hidden_dim), dtype=np.int16)
        self.output_sum = np.zeros((256, hidden_dim), dtype=np.int32)
        self.n_steps = 0

    def embed_context(self, context):
        packed = np.zeros(self.input_words, dtype=np.uint64)
        for pos in range(self.context_len):
            packed[pos] = self.embeddings[pos, context[pos]]
        return packed

    def hidden_forward_single(self, input_packed):
        """Forward through random hidden layer for a single sample."""
        hidden = np.zeros(self.hidden_dim, dtype=np.int8)
        for j in range(self.hidden_dim):
            xnor = ~(input_packed ^ self.hidden_weights[j])
            pc = 0
            for w in range(self.input_words):
                pc += bin(int(xnor[w]) & 0xFFFFFFFFFFFFFFFF).count('1')
            dot = 2 * pc - self.input_bits
            hidden[j] = 1 if dot >= self.hidden_thresholds[j] else -1
        return hidden

    def hidden_forward_vectorized(self, input_packed):
        """Vectorized hidden forward using numpy popcount."""
        # input_packed: (input_words,) or (n, input_words)
        if input_packed.ndim == 1:
            input_packed = input_packed.reshape(1, -1)

        n = input_packed.shape[0]
        hidden = np.zeros((n, self.hidden_dim), dtype=np.int8)

        for j in range(self.hidden_dim):
            xnor = ~(input_packed ^ self.hidden_weights[j])
            pc = popcount_u64(xnor).sum(axis=1)
            dots = 2 * pc - self.input_bits
            hidden[:, j] = np.where(
                dots >= self.hidden_thresholds[j], 1, -1)

        return hidden

    def predict(self, context):
        inp = self.embed_context(context)
        hidden = self.hidden_forward_single(inp)
        if self.n_steps > 0:
            avg_w = self.output_sum // self.n_steps
            scores = hidden.astype(np.int32) @ avg_w.T
        else:
            scores = hidden.astype(np.int32) @ self.output.astype(np.int32).T
        return int(np.argmax(scores))

    def train(self, train_contexts, train_targets, epochs=30, verbose=False):
        n = len(train_targets)

        # Pre-compute hidden activations (random layer is fixed)
        if verbose:
            print(f"    Pre-computing hidden activations for {n} samples...")

        t_pre = time.time()
        # Batch embed all contexts
        all_packed = np.zeros((n, self.input_words), dtype=np.uint64)
        for i in range(n):
            all_packed[i] = self.embed_context(train_contexts[i])

        # Vectorized hidden forward (process in chunks to save memory)
        chunk_size = 1000
        hidden_all = np.zeros((n, self.hidden_dim), dtype=np.int8)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            hidden_all[start:end] = self.hidden_forward_vectorized(
                all_packed[start:end])

        if verbose:
            print(f"    Pre-computation done in {time.time()-t_pre:.1f}s")

        indices = np.arange(n)

        for epoch in range(epochs):
            np.random.shuffle(indices)
            n_errors = 0

            for idx in indices:
                hidden = hidden_all[idx]
                scores = hidden.astype(np.int32) @ \
                    self.output.astype(np.int32).T
                pred = int(np.argmax(scores))

                if pred != train_targets[idx]:
                    target = int(train_targets[idx])
                    n_errors += 1
                    h32 = hidden.astype(np.int32)
                    self.output[target] = np.clip(
                        self.output[target].astype(np.int32) + h32,
                        -127, 127).astype(np.int16)
                    self.output[pred] = np.clip(
                        self.output[pred].astype(np.int32) - h32,
                        -127, 127).astype(np.int16)

            self.output_sum += self.output.astype(np.int32)
            self.n_steps += 1

            if verbose:
                eval_n = min(n, 5000)
                avg_w = self.output_sum // self.n_steps
                scores = hidden_all[:eval_n].astype(np.int32) @ avg_w.T
                preds = np.argmax(scores, axis=1)
                acc = (preds == train_targets[:eval_n]).mean()
                err = n_errors / n
                print(f"  Epoch {epoch+1}/{epochs}: "
                      f"top1={acc*100:.2f}% errors={err*100:.1f}%")

    def evaluate(self, contexts, targets):
        n = len(targets)
        correct_top1 = 0
        correct_top5 = 0
        for i in range(n):
            inp = self.embed_context(contexts[i])
            hidden = self.hidden_forward_single(inp)
            if self.n_steps > 0:
                avg_w = self.output_sum // self.n_steps
                scores = hidden.astype(np.int32) @ avg_w.T
            else:
                scores = hidden.astype(np.int32) @ \
                    self.output.astype(np.int32).T
            if int(np.argmax(scores)) == targets[i]:
                correct_top1 += 1
            top5 = np.argsort(scores)[-5:]
            if targets[i] in top5:
                correct_top5 += 1
        return correct_top1 / n, correct_top5 / n

    def generate(self, seed_context, n_bytes=100):
        context = list(seed_context)
        output = []
        for _ in range(n_bytes):
            if len(context) >= self.context_len:
                ctx = context[-self.context_len:]
            else:
                ctx = [32] * (self.context_len - len(context)) + context
            next_byte = self.predict(ctx)
            output.append(next_byte)
            context.append(next_byte)
        return bytes(output)

    def param_count(self):
        embed = self.context_len * 256
        hidden = self.hidden_dim * self.input_words * 64
        output = self.vocab_size * self.hidden_dim
        return embed + hidden + output

    def memory_bytes(self):
        embed = self.context_len * 256 * 8
        hidden_w = self.hidden_dim * self.input_words * 8
        hidden_t = self.hidden_dim * 4
        output = self.vocab_size * self.hidden_dim * 2
        return embed + hidden_w + hidden_t + output

    def training_memory_bytes(self):
        """Binary ELM training memory: params + averaging buffer + hidden cache."""
        params = self.memory_bytes()
        avg_buf = self.vocab_size * self.hidden_dim * 4  # output_sum (int32)
        return params + avg_buf


# ═══════════════════════════════════════════════════════════════════════
# Model 3: Binary Perceptron Language Model (no hidden layer)
# ═══════════════════════════════════════════════════════════════════════

class BinaryPerceptronLM:
    """Binary Perceptron LM — random embedding + direct trained output.
    Matches the Rust implementation."""

    def __init__(self, context_len=16, embed_dim=64, seed=42):
        self.context_len = context_len
        self.embed_dim = embed_dim
        self.input_dim = context_len * embed_dim
        self.vocab_size = 256

        rng = np.random.RandomState(seed)

        # Position-dependent random embeddings
        self.embeddings = np.zeros((context_len, 256), dtype=np.uint64)
        for i in range(context_len * 256):
            lo = int(rng.randint(0, 2**32))
            hi = int(rng.randint(0, 2**32))
            self.embeddings[i // 256, i % 256] = np.uint64(lo | (hi << 32))

        # Trained weights
        self.h = np.zeros((256, self.input_dim), dtype=np.int16)
        self.h_sum = np.zeros((256, self.input_dim), dtype=np.int32)
        self.n_steps = 0

    def embed_and_unpack(self, context):
        """Embed context and unpack to {-1, +1}."""
        x = np.full(self.input_dim, -1, dtype=np.int8)
        for pos in range(self.context_len):
            emb = int(self.embeddings[pos, context[pos]])
            base = pos * 64
            for b in range(64):
                if (emb >> b) & 1:
                    x[base + b] = 1
        return x

    def predict(self, context):
        x = self.embed_and_unpack(context)
        if self.n_steps > 0:
            avg_w = self.h_sum // self.n_steps
            scores = x.astype(np.int32) @ avg_w.T
        else:
            scores = x.astype(np.int32) @ self.h.astype(np.int32).T
        return int(np.argmax(scores))

    def train(self, train_contexts, train_targets, epochs=30, verbose=False):
        n = len(train_targets)

        # Pre-compute unpacked embeddings
        if verbose:
            print(f"    Pre-computing embeddings for {n} samples...")
        t_pre = time.time()
        x_all = np.zeros((n, self.input_dim), dtype=np.int8)
        for i in range(n):
            x_all[i] = self.embed_and_unpack(train_contexts[i])
        if verbose:
            print(f"    Pre-computation done in {time.time()-t_pre:.1f}s")

        indices = np.arange(n)

        for epoch in range(epochs):
            np.random.shuffle(indices)
            n_errors = 0

            for idx in indices:
                x = x_all[idx]
                # Score with sign(H) weights (binary)
                binary_w = np.where(self.h >= 0, 1, -1).astype(np.int32)
                scores = x.astype(np.int32) @ binary_w.T
                pred = int(np.argmax(scores))

                if pred != train_targets[idx]:
                    target = int(train_targets[idx])
                    n_errors += 1
                    x32 = x.astype(np.int32)
                    self.h[target] = np.clip(
                        self.h[target].astype(np.int32) + x32,
                        -127, 127).astype(np.int16)
                    self.h[pred] = np.clip(
                        self.h[pred].astype(np.int32) - x32,
                        -127, 127).astype(np.int16)

            self.h_sum += self.h.astype(np.int32)
            self.n_steps += 1

            if verbose:
                eval_n = min(n, 5000)
                avg_w = self.h_sum // self.n_steps
                scores = x_all[:eval_n].astype(np.int32) @ avg_w.T
                preds = np.argmax(scores, axis=1)
                acc = (preds == train_targets[:eval_n]).mean()
                err = n_errors / n
                print(f"  Epoch {epoch+1}/{epochs}: "
                      f"top1={acc*100:.2f}% errors={err*100:.1f}%")

    def evaluate(self, contexts, targets):
        n = len(targets)
        correct_top1 = 0
        correct_top5 = 0
        for i in range(n):
            x = self.embed_and_unpack(contexts[i])
            if self.n_steps > 0:
                avg_w = self.h_sum // self.n_steps
                scores = x.astype(np.int32) @ avg_w.T
            else:
                scores = x.astype(np.int32) @ self.h.astype(np.int32).T
            if int(np.argmax(scores)) == targets[i]:
                correct_top1 += 1
            top5 = np.argsort(scores)[-5:]
            if targets[i] in top5:
                correct_top5 += 1
        return correct_top1 / n, correct_top5 / n

    def generate(self, seed_context, n_bytes=100):
        context = list(seed_context)
        output = []
        for _ in range(n_bytes):
            if len(context) >= self.context_len:
                ctx = context[-self.context_len:]
            else:
                ctx = [32] * (self.context_len - len(context)) + context
            next_byte = self.predict(ctx)
            output.append(next_byte)
            context.append(next_byte)
        return bytes(output)

    def param_count(self):
        embed = self.context_len * 256
        weights = self.vocab_size * self.input_dim
        return embed + weights

    def memory_bytes(self):
        embed = self.context_len * 256 * 8
        weights = self.vocab_size * self.input_dim * 2
        return embed + weights

    def training_memory_bytes(self):
        params = self.memory_bytes()
        avg_buf = self.vocab_size * self.input_dim * 4  # h_sum
        return params + avg_buf


# ═══════════════════════════════════════════════════════════════════════
# Statistics
# ═══════════════════════════════════════════════════════════════════════

def compute_stats(values):
    """Compute mean, std, 95% CI."""
    arr = np.array(values)
    mean = arr.mean()
    if len(arr) > 1:
        std = arr.std(ddof=1)
        ci = 1.96 * std / np.sqrt(len(arr))
    else:
        std = 0.0
        ci = 0.0
    return {'mean': mean, 'std': std, 'ci': ci,
            'ci_low': mean - ci, 'ci_high': mean + ci}


def format_bytes(n):
    if n < 1024:
        return f"{n} B"
    elif n < 1024 * 1024:
        return f"{n/1024:.1f} KB"
    else:
        return f"{n/(1024*1024):.2f} MB"


def safe_str(b):
    """Convert bytes to printable string."""
    return ''.join(chr(x) if 32 <= x < 127 else '?' for x in b)


# ═══════════════════════════════════════════════════════════════════════
# Benchmark Runner
# ═══════════════════════════════════════════════════════════════════════

def measure_inference_time(predict_fn, test_contexts, n_iters=3):
    """Measure per-sample inference time."""
    n_test = len(test_contexts)
    t0 = time.time()
    for _ in range(n_iters):
        for i in range(n_test):
            predict_fn(test_contexts[i])
    total = time.time() - t0
    return total / (n_test * n_iters)


def measure_inference_time_batch(model, test_contexts, n_iters=10):
    """Measure batched inference time (for float32)."""
    n_test = len(test_contexts)
    t0 = time.time()
    for _ in range(n_iters):
        model.predict_batch(test_contexts)
    total = time.time() - t0
    return total / (n_test * n_iters)


def run_benchmark(n_seeds=3, epochs=30, verbose=False, approach="all"):
    """Run the comparison benchmark."""
    print("=" * 70)
    print("  Float32 vs Binary LLM — Head-to-Head Comparison")
    print(f"  Seeds: {n_seeds} | Epochs: {epochs} | Approach: {approach}")
    print("=" * 70)
    print()
    sys.stdout.flush()

    run_f32 = approach in ("float32", "all")
    run_elm = approach in ("elm", "binary", "all")
    run_pcp = approach in ("perceptron", "binary", "all")

    # Load data
    data = load_text_data()
    print(f"Loaded: {data['n_train']} train, {data['n_test']} test "
          f"(context_len={data['context_len']}, vocab={data['vocab_size']})")

    byte_freq = np.bincount(data['train_targets'], minlength=256)
    most_common_byte = np.argmax(byte_freq)
    unigram_acc = byte_freq[most_common_byte] / data['n_train']
    random_acc = 1.0 / 256
    print(f"Baselines: random={random_acc*100:.2f}%, "
          f"unigram={unigram_acc*100:.2f}%")
    print()
    sys.stdout.flush()

    results = {}
    seed_text = b"the binary neur"

    # ── Float32 MLP ─────────────────────────────────────────────
    if run_f32:
        print("-" * 70)
        print("FLOAT32 MLP LANGUAGE MODEL (backprop + SGD)")
        print(f"  Architecture: {data['context_len']} bytes -> embed(32) -> "
              f"flatten(512) -> ReLU(1290) -> softmax(256)")
        print("-" * 70)
        sys.stdout.flush()

        f32_top1s, f32_top5s, f32_trains, f32_infers = [], [], [], []
        f32_batch_infers = []

        for seed in range(n_seeds):
            np.random.seed(seed * 77777 + 1)
            model = Float32LM(
                context_len=data['context_len'],
                hidden_dim=1290, embed_dim=32, lr=0.01)

            t0 = time.time()
            model.train(data['train_contexts'], data['train_targets'],
                        epochs=epochs, batch_size=128, verbose=verbose)
            train_time = time.time() - t0

            top1, top5 = model.evaluate(
                data['test_contexts'], data['test_targets'])

            infer_time = measure_inference_time(
                lambda ctx: model.predict_single(ctx),
                data['test_contexts'], n_iters=3)

            batch_infer = measure_inference_time_batch(
                model, data['test_contexts'], n_iters=10)

            f32_top1s.append(top1)
            f32_top5s.append(top5)
            f32_trains.append(train_time)
            f32_infers.append(infer_time)
            f32_batch_infers.append(batch_infer)

            print(f"  Seed {seed+1}: top1={top1*100:.2f}%  top5={top5*100:.2f}%  "
                  f"train={train_time:.2f}s  infer={infer_time*1e6:.1f}us/tok "
                  f"(batch: {batch_infer*1e6:.1f}us/tok)")
            sys.stdout.flush()

        gen = model.generate(seed_text, 100)
        results['float32'] = {
            'top1': compute_stats(f32_top1s),
            'top5': compute_stats(f32_top5s),
            'train_time': compute_stats(f32_trains),
            'infer_time': compute_stats(f32_infers),
            'batch_infer': compute_stats(f32_batch_infers),
            'params': model.param_count(),
            'memory': model.memory_bytes(),
            'train_memory': model.training_memory_bytes(),
            'generated': safe_str(gen),
        }

        print()
        s = results['float32']
        print(f"=== Float32 MLP LM ({n_seeds} seeds, {epochs} epochs) ===")
        print(f"Params:          {s['params']:,} (~{s['params']/1e6:.2f}M)")
        print(f"Param memory:    {format_bytes(s['memory'])}")
        print(f"Training memory: ~{format_bytes(s['train_memory'])} "
              f"(params + grads + activations)")
        print(f"Top-1 accuracy:  {s['top1']['mean']*100:.2f}% "
              f"+/- {s['top1']['std']*100:.2f}%")
        print(f"Top-5 accuracy:  {s['top5']['mean']*100:.2f}% "
              f"+/- {s['top5']['std']*100:.2f}%")
        print(f"Train time:      {s['train_time']['mean']:.2f}s "
              f"+/- {s['train_time']['std']:.2f}s")
        print(f"Inference:       {s['infer_time']['mean']*1e6:.1f}us/tok (single) | "
              f"{s['batch_infer']['mean']*1e6:.1f}us/tok (batched)")
        print(f"Training ops:    float32 matmul, softmax, cross-entropy, backprop")
        print(f"Generation:      \"{seed_text.decode()}{s['generated']}\"")
        print()
        sys.stdout.flush()

    # ── Binary ELM LM ──────────────────────────────────────────
    if run_elm:
        print("-" * 70)
        print("BINARY ELM LANGUAGE MODEL (integer-only training)")
        print(f"  Architecture: {data['context_len']} bytes -> "
              f"64-bit random embed -> 1024 random hidden -> 256 output")
        print("-" * 70)
        sys.stdout.flush()

        elm_top1s, elm_top5s, elm_trains, elm_infers = [], [], [], []

        for seed in range(n_seeds):
            seed_val = (seed + 1) * 77777
            model = BinaryElmLM(
                context_len=data['context_len'],
                hidden_dim=1024, seed=seed_val)

            t0 = time.time()
            model.train(data['train_contexts'], data['train_targets'],
                        epochs=epochs, verbose=verbose)
            train_time = time.time() - t0

            top1, top5 = model.evaluate(
                data['test_contexts'], data['test_targets'])

            infer_time = measure_inference_time(
                model.predict, data['test_contexts'], n_iters=1)

            elm_top1s.append(top1)
            elm_top5s.append(top5)
            elm_trains.append(train_time)
            elm_infers.append(infer_time)

            print(f"  Seed {seed+1}: top1={top1*100:.2f}%  top5={top5*100:.2f}%  "
                  f"train={train_time:.1f}s  infer={infer_time*1e6:.1f}us/tok")
            sys.stdout.flush()

        gen = model.generate(seed_text, 100)
        results['binary_elm'] = {
            'top1': compute_stats(elm_top1s),
            'top5': compute_stats(elm_top5s),
            'train_time': compute_stats(elm_trains),
            'infer_time': compute_stats(elm_infers),
            'params': model.param_count(),
            'memory': model.memory_bytes(),
            'train_memory': model.training_memory_bytes(),
            'generated': safe_str(gen),
        }

        print()
        s = results['binary_elm']
        print(f"=== Binary ELM LM ({n_seeds} seeds, {epochs} epochs) ===")
        print(f"Params:          {s['params']:,} (~{s['params']/1e6:.2f}M)")
        print(f"Param memory:    {format_bytes(s['memory'])}")
        print(f"Training memory: ~{format_bytes(s['train_memory'])} "
              f"(params + averaging buffer)")
        print(f"Top-1 accuracy:  {s['top1']['mean']*100:.2f}% "
              f"+/- {s['top1']['std']*100:.2f}%")
        print(f"Top-5 accuracy:  {s['top5']['mean']*100:.2f}% "
              f"+/- {s['top5']['std']*100:.2f}%")
        print(f"Train time:      {s['train_time']['mean']:.1f}s "
              f"+/- {s['train_time']['std']:.1f}s")
        print(f"Inference:       {s['infer_time']['mean']*1e6:.1f}us/tok")
        print(f"Training ops:    XNOR, POPCOUNT, integer add/sub — no gradients")
        print(f"Generation:      \"{seed_text.decode()}{s['generated']}\"")
        print()
        sys.stdout.flush()

    # ── Binary Perceptron LM ───────────────────────────────────
    if run_pcp:
        print("-" * 70)
        print("BINARY PERCEPTRON LANGUAGE MODEL (no hidden layer)")
        print(f"  Architecture: {data['context_len']} bytes -> "
              f"64-bit random embed -> 256 output (direct)")
        print("-" * 70)
        sys.stdout.flush()

        pcp_top1s, pcp_top5s, pcp_trains, pcp_infers = [], [], [], []

        for seed in range(n_seeds):
            seed_val = (seed + 1) * 88888
            model = BinaryPerceptronLM(
                context_len=data['context_len'], seed=seed_val)

            t0 = time.time()
            model.train(data['train_contexts'], data['train_targets'],
                        epochs=epochs, verbose=verbose)
            train_time = time.time() - t0

            top1, top5 = model.evaluate(
                data['test_contexts'], data['test_targets'])

            infer_time = measure_inference_time(
                model.predict, data['test_contexts'], n_iters=1)

            pcp_top1s.append(top1)
            pcp_top5s.append(top5)
            pcp_trains.append(train_time)
            pcp_infers.append(infer_time)

            print(f"  Seed {seed+1}: top1={top1*100:.2f}%  top5={top5*100:.2f}%  "
                  f"train={train_time:.1f}s  infer={infer_time*1e6:.1f}us/tok")
            sys.stdout.flush()

        gen = model.generate(seed_text, 100)
        results['binary_perceptron'] = {
            'top1': compute_stats(pcp_top1s),
            'top5': compute_stats(pcp_top5s),
            'train_time': compute_stats(pcp_trains),
            'infer_time': compute_stats(pcp_infers),
            'params': model.param_count(),
            'memory': model.memory_bytes(),
            'train_memory': model.training_memory_bytes(),
            'generated': safe_str(gen),
        }

        print()
        s = results['binary_perceptron']
        print(f"=== Binary Perceptron LM ({n_seeds} seeds, {epochs} epochs) ===")
        print(f"Params:          {s['params']:,} (~{s['params']/1e6:.2f}M)")
        print(f"Param memory:    {format_bytes(s['memory'])}")
        print(f"Training memory: ~{format_bytes(s['train_memory'])} "
              f"(params + averaging buffer)")
        print(f"Top-1 accuracy:  {s['top1']['mean']*100:.2f}% "
              f"+/- {s['top1']['std']*100:.2f}%")
        print(f"Top-5 accuracy:  {s['top5']['mean']*100:.2f}% "
              f"+/- {s['top5']['std']*100:.2f}%")
        print(f"Train time:      {s['train_time']['mean']:.1f}s "
              f"+/- {s['train_time']['std']:.1f}s")
        print(f"Inference:       {s['infer_time']['mean']*1e6:.1f}us/tok")
        print(f"Training ops:    sign(weight)·x, integer add/sub — no gradients")
        print(f"Generation:      \"{seed_text.decode()}{s['generated']}\"")
        print()
        sys.stdout.flush()

    # ═══════════════════════════════════════════════════════════════
    # Comparison Summary (only if multiple models ran)
    # ═══════════════════════════════════════════════════════════════
    if len(results) > 1:
        print("=" * 70)
        print("  COMPARISON SUMMARY")
        print("=" * 70)
        print()

        fmt = "  {:<24s}" + " {:>16s}" * len(results)
        headers = ["Metric"] + [
            {"float32": "Float32 MLP", "binary_elm": "Binary ELM",
             "binary_perceptron": "Binary Percept."}.get(k, k)
            for k in results]
        print(fmt.format(*headers))
        print("  " + "-" * (24 + 17 * len(results)))

        def row(label, key_fn):
            vals = [key_fn(r) for r in results.values()]
            print(fmt.format(label, *vals))

        row("Top-1 Accuracy",
            lambda r: f"{r['top1']['mean']*100:.2f}%")
        row("Top-5 Accuracy",
            lambda r: f"{r['top5']['mean']*100:.2f}%")
        row("Parameters",
            lambda r: f"{r['params']:,}")
        row("Param Memory",
            lambda r: format_bytes(r['memory']))
        row("Training Memory",
            lambda r: f"~{format_bytes(r['train_memory'])}")
        row("Train Time",
            lambda r: f"{r['train_time']['mean']:.1f}s")
        row("Inference/tok",
            lambda r: f"{r['infer_time']['mean']*1e6:.1f}us")
        if 'float32' in results and 'batch_infer' in results['float32']:
            row("Batch Infer/tok",
                lambda r: f"{r['batch_infer']['mean']*1e6:.1f}us"
                if 'batch_infer' in r else "N/A")
        row("Training Ops",
            lambda r: "FP32 backprop" if r is results.get('float32')
            else "Integer only")
        row("Requires FPU?",
            lambda r: "Yes" if r is results.get('float32') else "No")
        print()

        if 'float32' in results and 'binary_elm' in results:
            f, e = results['float32'], results['binary_elm']
            print("  Key Ratios:")
            print(f"    Float32 uses {f['memory']/e['memory']:.1f}x "
                  f"more parameter memory than Binary ELM")
            print(f"    Float32 uses ~{f['train_memory']/e['train_memory']:.1f}x "
                  f"more training memory than Binary ELM")
            acc_diff = (f['top1']['mean'] - e['top1']['mean']) * 100
            print(f"    Float32 top-1 is {acc_diff:+.2f} pp vs Binary ELM")
        if 'binary_elm' in results and 'binary_perceptron' in results:
            e, p = results['binary_elm'], results['binary_perceptron']
            adv = (e['top1']['mean'] - p['top1']['mean']) * 100
            print(f"    ELM hidden layer adds +{adv:.1f} pp over Perceptron")
        print()

    # Parseable output
    print()
    for name, r in results.items():
        prefix = f"lm_{name}"
        print(f"[PARSEABLE] {prefix}_top1_mean={r['top1']['mean']:.6f}")
        print(f"[PARSEABLE] {prefix}_top5_mean={r['top5']['mean']:.6f}")
        print(f"[PARSEABLE] {prefix}_train_mean={r['train_time']['mean']:.6f}")
        print(f"[PARSEABLE] {prefix}_params={r['params']}")
        print(f"[PARSEABLE] {prefix}_memory_kb={r['memory']/1024:.1f}")

    return results


if __name__ == '__main__':
    n_seeds = 3
    epochs = 30
    verbose = False
    approach = "all"

    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == '--seeds':
            i += 1
            n_seeds = int(sys.argv[i])
        elif sys.argv[i] == '--epochs':
            i += 1
            epochs = int(sys.argv[i])
        elif sys.argv[i] in ('--verbose', '-v'):
            verbose = True
        elif sys.argv[i] == '--approach':
            i += 1
            approach = sys.argv[i]
        else:
            print(f"Unknown arg: {sys.argv[i]}")
            sys.exit(1)
        i += 1

    run_benchmark(n_seeds=n_seeds, epochs=epochs, verbose=verbose,
                  approach=approach)
