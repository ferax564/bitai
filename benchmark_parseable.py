#!/usr/bin/env python3
"""
BitAi Python Benchmark with machine-readable output.
Runs Binary ELM and Averaged Binary Perceptron with multiple seeds,
matching the Rust benchmark for cross-language comparison.

Usage: python benchmark_parseable.py [--seeds N] [--epochs N] [--approach elm|perceptron|both]
"""
import numpy as np
import time
import sys
import argparse

from binary_utils import load_mnist_binary
from binary_local_error import BinaryDFANet
from hebbian_net import BinaryPerceptronEnsemble


def evaluate_test(model, X_test, y_test):
    """Evaluate test accuracy in batches."""
    n = len(X_test)
    batch_size = 500
    correct = 0
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        preds = model.predict(X_test[start:end])
        correct += (preds == y_test[start:end]).sum()
    return correct / n


def measure_inference_time(model, X_test, n_iters=3):
    """Measure average inference time per sample."""
    _ = model.predict(X_test[:10])  # warmup
    t0 = time.time()
    for _ in range(n_iters):
        _ = model.predict(X_test)
    elapsed = time.time() - t0
    return elapsed / (len(X_test) * n_iters)


def compute_stats(samples):
    """Compute mean, std, 95% CI."""
    arr = np.array(samples)
    n = len(arr)
    mean = arr.mean()
    std = arr.std(ddof=1) if n > 1 else 0.0

    # t-critical for 95% CI
    t_table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    }
    df = n - 1
    t_crit = t_table.get(df, 1.96)
    margin = t_crit * std / np.sqrt(n) if n > 1 else 0.0

    return {
        'mean': mean, 'std': std,
        'ci_low': mean - margin, 'ci_high': mean + margin,
        'min': arr.min(), 'max': arr.max(), 'n': n
    }


def format_accuracy(s):
    return f"{s['mean']:.4f} ± {s['std']:.4f}  [95% CI: {s['ci_low']:.4f} – {s['ci_high']:.4f}]"


def format_time_s(s):
    return f"{s['mean']:.4f}s ± {s['std']:.4f}s"


def format_time_us(s):
    return f"{s['mean']*1e6:.2f}μs ± {s['std']*1e6:.2f}μs"


def main():
    parser = argparse.ArgumentParser(description='BitAi Python Benchmark (parseable)')
    parser.add_argument('--seeds', type=int, default=10, help='Number of seeds')
    parser.add_argument('--epochs', type=int, default=30, help='Training epochs')
    parser.add_argument('--approach', type=str, default='both',
                        choices=['elm', 'perceptron', 'both'],
                        help='Which approach to benchmark')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    args = parser.parse_args()

    print("=" * 70)
    print("  BitAi Python Benchmark: Binary Neural Networks")
    print(f"  Seeds: {args.seeds} | Epochs: {args.epochs} | Approach: {args.approach}")
    print("=" * 70)
    print()

    # Load data
    X_train_bin, y_train, X_test_bin, y_test, _, _ = load_mnist_binary(n_bits=4)
    input_dim = X_train_bin.shape[1]
    n_classes = 10
    print()

    # ── Binary ELM ─────────────────────────────────────────────────
    if args.approach in ('elm', 'both'):
        print("-" * 70)
        print("BINARY ELM (random projection + averaged perceptron)")
        print("-" * 70)

        hidden_dim = 2048
        accuracies, train_times, infer_times = [], [], []

        for seed in range(args.seeds):
            seed_val = (seed + 1) * 12345
            np.random.seed(seed_val)

            model = BinaryDFANet(
                layer_sizes=[input_dim, hidden_dim],
                n_classes=n_classes,
            )

            t0 = time.time()
            if args.verbose:
                model.train(X_train_bin, y_train, epochs=args.epochs, batch_size=64)
            else:
                # Suppress per-epoch output
                import io, contextlib
                with contextlib.redirect_stdout(io.StringIO()):
                    model.train(X_train_bin, y_train, epochs=args.epochs, batch_size=64)
            train_time = time.time() - t0

            acc = evaluate_test(model, X_test_bin, y_test)
            infer_per_sample = measure_inference_time(model, X_test_bin, n_iters=3)

            accuracies.append(acc)
            train_times.append(train_time)
            infer_times.append(infer_per_sample)

            print(f"  Seed {seed+1:2d}: acc={acc:.4f}  train={train_time:.3f}s  "
                  f"infer={infer_per_sample*1e6:.2f}μs/sample")

        acc_s = compute_stats(accuracies)
        time_s = compute_stats(train_times)
        infer_s = compute_stats(infer_times)
        mem_bytes = n_classes * hidden_dim * 2

        print()
        print(f"=== Binary ELM ({args.seeds} seeds, {args.epochs} epochs) ===")
        print(f"Test accuracy:  {format_accuracy(acc_s)}")
        print(f"Train time:     {format_time_s(time_s)}")
        print(f"Inference:      {format_time_us(infer_s)} per sample")
        print(f"Memory:         {mem_bytes / 1024:.1f} KB (output weights only)")
        print(f"Ops: XNOR, POPCOUNT, sign, inc/dec — all integer")
        print()
        print(f"[PARSEABLE] py_elm_acc_mean={acc_s['mean']:.6f}")
        print(f"[PARSEABLE] py_elm_acc_std={acc_s['std']:.6f}")
        print(f"[PARSEABLE] py_elm_train_mean={time_s['mean']:.6f}")
        print(f"[PARSEABLE] py_elm_train_std={time_s['std']:.6f}")
        print(f"[PARSEABLE] py_elm_infer_us_mean={infer_s['mean']*1e6:.4f}")
        print(f"[PARSEABLE] py_elm_infer_us_std={infer_s['std']*1e6:.4f}")
        print(f"[PARSEABLE] py_elm_memory_kb={mem_bytes / 1024:.1f}")
        print()

    # ── Averaged Binary Perceptron ─────────────────────────────────
    if args.approach in ('perceptron', 'both'):
        print("-" * 70)
        print("AVERAGED BINARY PERCEPTRON")
        print("-" * 70)

        batch_size = 32
        accuracies, train_times, infer_times = [], [], []

        for seed in range(args.seeds):
            seed_val = (seed + 1) * 54321
            np.random.seed(seed_val)

            model = BinaryPerceptronEnsemble(
                input_dim=input_dim,
                n_classes=n_classes,
                n_perceptrons_per_class=1,
            )

            t0 = time.time()
            if args.verbose:
                model.train(X_train_bin, y_train, epochs=args.epochs, batch_size=batch_size)
            else:
                import io, contextlib
                with contextlib.redirect_stdout(io.StringIO()):
                    model.train(X_train_bin, y_train, epochs=args.epochs, batch_size=batch_size)
            train_time = time.time() - t0

            acc = evaluate_test(model, X_test_bin, y_test)
            infer_per_sample = measure_inference_time(model, X_test_bin, n_iters=10)

            accuracies.append(acc)
            train_times.append(train_time)
            infer_times.append(infer_per_sample)

            print(f"  Seed {seed+1:2d}: acc={acc:.4f}  train={train_time:.3f}s  "
                  f"infer={infer_per_sample*1e6:.2f}μs/sample")

        acc_s = compute_stats(accuracies)
        time_s = compute_stats(train_times)
        infer_s = compute_stats(infer_times)
        mem_bytes = n_classes * input_dim * 2

        print()
        print(f"=== Averaged Binary Perceptron ({args.seeds} seeds, {args.epochs} epochs) ===")
        print(f"Test accuracy:  {format_accuracy(acc_s)}")
        print(f"Train time:     {format_time_s(time_s)}")
        print(f"Inference:      {format_time_us(infer_s)} per sample")
        print(f"Memory:         {mem_bytes / 1024:.1f} KB")
        print(f"Ops: sign(weight)·x dot product, inc/dec — all integer")
        print()
        print(f"[PARSEABLE] py_perceptron_acc_mean={acc_s['mean']:.6f}")
        print(f"[PARSEABLE] py_perceptron_acc_std={acc_s['std']:.6f}")
        print(f"[PARSEABLE] py_perceptron_train_mean={time_s['mean']:.6f}")
        print(f"[PARSEABLE] py_perceptron_train_std={time_s['std']:.6f}")
        print(f"[PARSEABLE] py_perceptron_infer_us_mean={infer_s['mean']*1e6:.4f}")
        print(f"[PARSEABLE] py_perceptron_infer_us_std={infer_s['std']*1e6:.4f}")
        print(f"[PARSEABLE] py_perceptron_memory_kb={mem_bytes / 1024:.1f}")
        print()

    print("=" * 70)
    print("  Python benchmark complete.")
    print("=" * 70)


if __name__ == '__main__':
    main()
