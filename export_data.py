#!/usr/bin/env python3
"""
Export sklearn digits dataset to binary file format for Rust consumption.

Binary format (digits_256.bin):
  [4B n_train][4B n_test][4B n_features][4B n_classes]
  [n_train × 32B packed features (256 bits = 4×u64)]
  [n_train × 1B labels]
  [n_test × 32B packed features]
  [n_test × 1B labels]

Also exports an unpacked version (digits_256_unpacked.bin) for the perceptron:
  [4B n_train][4B n_test][4B n_features][4B n_classes]
  [n_train × 256B unpacked features (one byte per bit)]
  [n_train × 1B labels]
  [n_test × 256B unpacked features]
  [n_test × 1B labels]
"""
import numpy as np
import struct
import os

from binary_utils import thermometer_encode


def pack_bits_to_u64s(binary_array):
    """Pack binary array (n_samples, 256) into (n_samples, 4) uint64 words."""
    n_samples, n_features = binary_array.shape
    assert n_features == 256, f"Expected 256 features, got {n_features}"
    n_words = 4  # 256 / 64
    packed = np.zeros((n_samples, n_words), dtype=np.uint64)
    for w in range(n_words):
        for b in range(64):
            col = w * 64 + b
            packed[:, w] |= binary_array[:, col].astype(np.uint64) << np.uint64(b)
    return packed


def export_data(output_dir="."):
    """Export digits dataset in binary format."""
    from sklearn.datasets import load_digits

    digits = load_digits()
    X = digits.data.astype(np.float32) / 16.0  # digits are 0-16
    y = digits.target.astype(np.int32)

    # Deterministic split (same as binary_utils.py)
    n = len(X)
    split = int(n * 0.8)
    idx = np.random.RandomState(42).permutation(n)
    X_train, X_test = X[idx[:split]], X[idx[split:]]
    y_train, y_test = y[idx[:split]], y[idx[split:]]

    # Thermometer encode with 4 bits/feature → 64×4 = 256 binary features
    n_bits = 4
    X_train_bin = thermometer_encode(X_train, n_bits=n_bits)
    X_test_bin = thermometer_encode(X_test, n_bits=n_bits)

    n_train = len(X_train_bin)
    n_test = len(X_test_bin)
    n_features = X_train_bin.shape[1]
    n_classes = 10

    print(f"Dataset: {n_train} train, {n_test} test, {n_features} features, {n_classes} classes")

    # === Packed binary file ===
    packed_train = pack_bits_to_u64s(X_train_bin)
    packed_test = pack_bits_to_u64s(X_test_bin)

    packed_path = os.path.join(output_dir, "digits_256.bin")
    with open(packed_path, "wb") as f:
        # Header: 4 uint32 values
        f.write(struct.pack("<IIII", n_train, n_test, n_features, n_classes))
        # Packed train features: n_train × 4 × 8 bytes
        for i in range(n_train):
            for w in range(4):
                f.write(struct.pack("<Q", int(packed_train[i, w])))
        # Train labels
        f.write(y_train[:n_train].astype(np.uint8).tobytes())
        # Packed test features
        for i in range(n_test):
            for w in range(4):
                f.write(struct.pack("<Q", int(packed_test[i, w])))
        # Test labels
        f.write(y_test[:n_test].astype(np.uint8).tobytes())

    file_size = os.path.getsize(packed_path)
    print(f"Wrote packed:   {packed_path} ({file_size} bytes)")

    # === Unpacked binary file ===
    unpacked_path = os.path.join(output_dir, "digits_256_unpacked.bin")
    with open(unpacked_path, "wb") as f:
        f.write(struct.pack("<IIII", n_train, n_test, n_features, n_classes))
        f.write(X_train_bin.astype(np.uint8).tobytes())
        f.write(y_train[:n_train].astype(np.uint8).tobytes())
        f.write(X_test_bin.astype(np.uint8).tobytes())
        f.write(y_test[:n_test].astype(np.uint8).tobytes())

    file_size = os.path.getsize(unpacked_path)
    print(f"Wrote unpacked: {unpacked_path} ({file_size} bytes)")

    # Verification
    print("\nVerification:")
    print(f"  Train sample 0 label: {y_train[0]}")
    print(f"  Train sample 0 packed[0]: 0x{int(packed_train[0, 0]):016x}")
    print(f"  Train sample 0 first 16 bits: {X_train_bin[0, :16].tolist()}")
    print(f"  Test sample 0 label: {y_test[0]}")


if __name__ == "__main__":
    export_data()
