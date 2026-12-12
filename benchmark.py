#!/usr/bin/env python3
"""
BitAi Benchmark: Compare binary/bit neural network training approaches.

Tests all approaches on MNIST with consistent evaluation:
- Accuracy (train and test)
- Training time
- Inference time (per sample)
- Model memory usage
- Operations type (bit-only vs mixed)

Run: python benchmark.py [--quick] [--approach N]
"""
import numpy as np
import time
import sys
import argparse

from binary_utils import load_mnist_binary, binarize_input, thermometer_encode
from baseline_nn import StandardNN
from tsetlin_machine import TsetlinMachine
from binary_local_error import BinaryDFANet
from perturbation_net import PerturbationBinaryNet
from hebbian_net import BinaryPerceptronEnsemble


def measure_inference_time(model, X_test, n_samples=1000):
    """Measure average inference time per sample."""
    idx = np.random.choice(len(X_test), min(n_samples, len(X_test)), replace=False)
    X = X_test[idx]

    # Warmup
    _ = model.predict(X[:10])

    # Measure
    t0 = time.time()
    for i in range(0, len(X), 100):
        _ = model.predict(X[i:i+100])
    elapsed = time.time() - t0
    return elapsed / len(X)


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


def run_benchmark(quick=False, approach=None):
    """Run the full benchmark suite."""
    # Parameters
    n_bits = 4  # thermometer encoding bits
    epochs_quick = 10
    epochs_full = 30

    epochs = epochs_quick if quick else epochs_full
    print("=" * 70)
    print("  BitAi BENCHMARK: Binary Neural Network Training Methods")
    print(f"  Mode: {'QUICK' if quick else 'FULL'} | Epochs: {epochs}")
    print("=" * 70)

    # Load data
    X_train_bin, y_train, X_test_bin, y_test, X_train_float, X_test_float = \
        load_mnist_binary(n_bits=n_bits)

    input_dim = X_train_bin.shape[1]  # binary feature count
    float_dim = X_train_float.shape[1]  # original float feature count
    n_classes = 10

    print(f"\nDataset: Digits")
    print(f"  Train: {X_train_bin.shape[0]} samples, {input_dim} binary features "
          f"({float_dim} float features)")
    print(f"  Test:  {X_test_bin.shape[0]} samples")
    print()

    results = {}

    # ──────────────────────────────────────────────────────────────
    # APPROACH 0: Standard Float32 NN (Baseline)
    # ──────────────────────────────────────────────────────────────
    if approach is None or approach == 0:
        print("─" * 70)
        print("APPROACH 0: Standard NN (float32 + backprop) — BASELINE")
        print("─" * 70)
        model = StandardNN(float_dim, hidden_dim=256, output_dim=n_classes, lr=0.05)

        t0 = time.time()
        history = model.train(X_train_float, y_train, epochs=epochs, batch_size=64)
        train_time = time.time() - t0

        test_acc = evaluate_test(model, X_test_float, y_test)
        infer_time = measure_inference_time(model, X_test_float)
        mem = model.memory_bytes()

        results['Standard NN'] = {
            'test_acc': test_acc,
            'best_train_acc': max(history),
            'train_time': train_time,
            'inference_us': infer_time * 1e6,
            'memory_kb': mem / 1024,
            'ops_type': 'float32 multiply-add',
            'gradient_free': False,
        }
        print(f"  → Test accuracy: {test_acc:.4f}")
        print(f"  → Memory: {mem/1024:.1f} KB")
        print()

    # ──────────────────────────────────────────────────────────────
    # APPROACH 1: Tsetlin Machine
    # ──────────────────────────────────────────────────────────────
    if approach is None or approach == 1:
        print("─" * 70)
        print("APPROACH 1: Tsetlin Machine (automata + bit ops)")
        print("─" * 70)
        model = TsetlinMachine(
            n_features=input_dim,
            n_clauses=50,       # clauses per class (reduced for speed in Python)
            n_classes=n_classes,
            threshold=15,
            s=3.9,
            n_states=100
        )

        t0 = time.time()
        history = model.train(X_train_bin, y_train, epochs=epochs)
        train_time = time.time() - t0

        test_acc = evaluate_test(model, X_test_bin, y_test)
        infer_time = measure_inference_time(model, X_test_bin)
        mem = model.memory_bytes()

        results['Tsetlin Machine'] = {
            'test_acc': test_acc,
            'best_train_acc': max(history),
            'train_time': train_time,
            'inference_us': infer_time * 1e6,
            'memory_kb': mem / 1024,
            'ops_type': 'AND, OR, NOT + integer counter',
            'gradient_free': True,
        }
        print(f"  → Test accuracy: {test_acc:.4f}")
        print(f"  → Memory: {mem/1024:.1f} KB")
        print()

    # ──────────────────────────────────────────────────────────────
    # APPROACH 2: Binary DFA Net (metaplastic + Direct Feedback Alignment)
    # ──────────────────────────────────────────────────────────────
    if approach is None or approach == 2:
        print("─" * 70)
        print("APPROACH 2: Binary ELM (random projection + averaged perceptron)")
        print("─" * 70)
        model = BinaryDFANet(
            layer_sizes=[input_dim, 2048],  # large random projection for nonlinear features
            n_classes=n_classes,
        )

        t0 = time.time()
        history = model.train(X_train_bin, y_train, epochs=epochs, batch_size=64)
        train_time = time.time() - t0

        test_acc = evaluate_test(model, X_test_bin, y_test)
        infer_time = measure_inference_time(model, X_test_bin)
        mem = model.memory_bytes()

        results['Binary ELM'] = {
            'test_acc': test_acc,
            'best_train_acc': max(history),
            'train_time': train_time,
            'inference_us': infer_time * 1e6,
            'memory_kb': mem / 1024,
            'ops_type': 'XNOR, POPCOUNT, sign, inc/dec',
            'gradient_free': True,
        }
        print(f"  → Test accuracy: {test_acc:.4f}")
        print(f"  → Memory: {mem/1024:.1f} KB")
        print()

    # ──────────────────────────────────────────────────────────────
    # APPROACH 3: Perturbation Binary Net
    # ──────────────────────────────────────────────────────────────
    if approach is None or approach == 3:
        print("─" * 70)
        print("APPROACH 3: Perturbation-Based Binary Net")
        print("─" * 70)
        model = PerturbationBinaryNet(
            layer_sizes=[input_dim, 512, 256],
            n_classes=n_classes,
            flip_rate=0.005,
            temperature=2.0
        )

        t0 = time.time()
        history = model.train(
            X_train_bin, y_train, epochs=epochs,
            batch_size=256, perturbations_per_epoch=300
        )
        train_time = time.time() - t0

        test_acc = evaluate_test(model, X_test_bin, y_test)
        infer_time = measure_inference_time(model, X_test_bin)
        mem = model.memory_bytes()

        results['Perturbation Binary'] = {
            'test_acc': test_acc,
            'best_train_acc': max(history),
            'train_time': train_time,
            'inference_us': infer_time * 1e6,
            'memory_kb': mem / 1024,
            'ops_type': 'XNOR, POPCOUNT, XOR flip',
            'gradient_free': True,
        }
        print(f"  → Test accuracy: {test_acc:.4f}")
        print(f"  → Memory: {mem/1024:.1f} KB")
        print()

    # ──────────────────────────────────────────────────────────────
    # APPROACH 4: Binary Perceptron Ensemble
    # ──────────────────────────────────────────────────────────────
    if approach is None or approach == 4:
        print("─" * 70)
        print("APPROACH 4: Binary Perceptron Ensemble")
        print("─" * 70)
        model = BinaryPerceptronEnsemble(
            input_dim=input_dim,
            n_classes=n_classes,
            n_perceptrons_per_class=1,
        )

        t0 = time.time()
        history = model.train(X_train_bin, y_train, epochs=epochs, batch_size=32)
        train_time = time.time() - t0

        test_acc = evaluate_test(model, X_test_bin, y_test)
        infer_time = measure_inference_time(model, X_test_bin)
        mem = model.memory_bytes()

        results['Binary Perceptron'] = {
            'test_acc': test_acc,
            'best_train_acc': max(history),
            'train_time': train_time,
            'inference_us': infer_time * 1e6,
            'memory_kb': mem / 1024,
            'ops_type': 'XNOR, POPCOUNT, inc/dec',
            'gradient_free': True,
        }
        print(f"  → Test accuracy: {test_acc:.4f}")
        print(f"  → Memory: {mem/1024:.1f} KB")
        print()

    # ──────────────────────────────────────────────────────────────
    # RESULTS COMPARISON
    # ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  RESULTS COMPARISON")
    print("=" * 70)

    if not results:
        print("No results to compare.")
        return

    # Header
    print(f"\n{'Method':<28} {'Test Acc':>10} {'Train Time':>12} "
          f"{'Infer (μs)':>12} {'Memory':>10} {'Grad-Free':>10}")
    print("─" * 82)

    # Sort by test accuracy
    sorted_results = sorted(results.items(), key=lambda x: x[1]['test_acc'], reverse=True)

    for name, r in sorted_results:
        print(f"{name:<28} {r['test_acc']:>10.4f} {r['train_time']:>10.1f}s "
              f"{r['inference_us']:>10.1f}μs {r['memory_kb']:>8.1f}KB "
              f"{'  YES' if r['gradient_free'] else '   NO':>10}")

    # Analysis
    print("\n" + "─" * 70)
    print("ANALYSIS")
    print("─" * 70)

    if 'Standard NN' in results:
        baseline_acc = results['Standard NN']['test_acc']
        baseline_mem = results['Standard NN']['memory_kb']
        baseline_infer = results['Standard NN']['inference_us']

        print(f"\nBaseline (Standard NN): {baseline_acc:.4f} accuracy, "
              f"{baseline_mem:.1f} KB memory")
        print()

        for name, r in sorted_results:
            if name == 'Standard NN':
                continue
            acc_diff = r['test_acc'] - baseline_acc
            mem_ratio = baseline_mem / max(r['memory_kb'], 0.01)
            sign = '+' if acc_diff >= 0 else ''
            print(f"  {name}:")
            print(f"    Accuracy: {sign}{acc_diff:.4f} vs baseline")
            print(f"    Memory:   {mem_ratio:.1f}x {'smaller' if mem_ratio > 1 else 'larger'}")
            print(f"    Ops:      {r['ops_type']}")
            print()

    # Winner
    best_binary = [(n, r) for n, r in sorted_results if r['gradient_free']]
    if best_binary:
        winner_name, winner = best_binary[0]
        print(f"★ BEST BINARY APPROACH: {winner_name}")
        print(f"  Test accuracy: {winner['test_acc']:.4f}")
        print(f"  Operations: {winner['ops_type']}")
        print(f"  Memory: {winner['memory_kb']:.1f} KB")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='BitAi Benchmark')
    parser.add_argument('--quick', action='store_true', help='Quick mode (fewer epochs)')
    parser.add_argument('--approach', type=int, default=None,
                        help='Run only this approach (0-4)')
    args = parser.parse_args()

    results = run_benchmark(quick=args.quick, approach=args.approach)
