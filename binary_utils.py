"""
Utility functions for binary/bit neural network operations.
All core operations use numpy integer arrays to simulate CPU bit operations.
"""
import numpy as np


def binarize_input(X, threshold=0):
    """Convert continuous input to binary {0, 1} representation."""
    return (X > threshold).astype(np.uint8)


def thermometer_encode(X, n_bits=8):
    """
    Thermometer encoding: convert continuous [0,1] values to binary vectors.
    Each value becomes n_bits bits where the number of 1s is proportional to the value.
    This preserves ordering information that simple thresholding loses.
    """
    N, D = X.shape
    thresholds = np.linspace(0, 1, n_bits + 1)[1:]  # exclude 0
    encoded = np.zeros((N, D * n_bits), dtype=np.uint8)
    for i, t in enumerate(thresholds):
        encoded[:, i * D:(i + 1) * D] = (X >= t).astype(np.uint8)
    return encoded


def pack_bits(binary_array, word_size=64):
    """
    Pack a binary array into uint64 words for efficient bitwise operations.
    Input shape: (n_samples, n_features) with values in {0, 1}
    Output shape: (n_samples, n_words) with uint64 values
    """
    n_samples, n_features = binary_array.shape
    n_words = (n_features + word_size - 1) // word_size
    # Pad to multiple of word_size
    padded = np.zeros((n_samples, n_words * word_size), dtype=np.uint8)
    padded[:, :n_features] = binary_array

    packed = np.zeros((n_samples, n_words), dtype=np.uint64)
    for w in range(n_words):
        for b in range(word_size):
            col = w * word_size + b
            packed[:, w] |= padded[:, col].astype(np.uint64) << np.uint64(b)
    return packed


def xnor_popcount(packed_x, packed_w):
    """
    XNOR + POPCOUNT: the core binary neural network operation.
    Counts the number of matching bits between input and weights.

    On real CPUs this maps to:
      - XNOR: 1 cycle per 64 bits
      - POPCOUNT: 1 cycle per 64 bits (hardware instruction)

    packed_x: (n_samples, n_words) uint64
    packed_w: (n_neurons, n_words) uint64
    Returns: (n_samples, n_neurons) int32 - match counts
    """
    n_samples = packed_x.shape[0]
    n_neurons = packed_w.shape[0]
    result = np.zeros((n_samples, n_neurons), dtype=np.int32)

    for j in range(n_neurons):
        xnor_result = ~(packed_x ^ packed_w[j])  # XNOR = NOT XOR
        # Popcount: count set bits in each 64-bit word
        for w in range(packed_x.shape[1]):
            # numpy doesn't have native popcount, simulate it
            bits = xnor_result[:, w]
            # Use the parallel bit counting algorithm
            count = np.zeros(n_samples, dtype=np.int32)
            for bit_pos in range(64):
                count += ((bits >> np.uint64(bit_pos)) & np.uint64(1)).astype(np.int32)
            result[:, j] += count
    return result


def fast_xnor_popcount(packed_x, packed_w):
    """
    Optimized XNOR + POPCOUNT using lookup table approach.
    Processes in 8-bit chunks using a precomputed popcount table.
    """
    popcount_table = np.zeros(256, dtype=np.int32)
    for i in range(256):
        popcount_table[i] = bin(i).count('1')

    n_samples = packed_x.shape[0]
    n_neurons = packed_w.shape[0]
    n_words = packed_x.shape[1]
    result = np.zeros((n_samples, n_neurons), dtype=np.int32)

    for j in range(n_neurons):
        xnor_result = ~(packed_x ^ packed_w[j])  # XNOR
        # Count bits using byte-level lookup
        for w in range(n_words):
            word = xnor_result[:, w]
            for byte_idx in range(8):
                byte_val = ((word >> np.uint64(byte_idx * 8)) & np.uint64(0xFF)).astype(np.int32)
                result[:, j] += popcount_table[byte_val]
    return result


def vectorized_xnor_popcount(packed_x, packed_w):
    """
    Most efficient numpy-based XNOR + POPCOUNT.
    Uses unpackbits for the popcount step.

    packed_x: (n_samples, n_words) uint64
    packed_w: (n_neurons, n_words) uint64
    Returns: (n_samples, n_neurons) int32
    """
    n_samples = packed_x.shape[0]
    n_neurons = packed_w.shape[0]
    n_words = packed_x.shape[1]

    # Convert to bytes for efficient popcount via unpackbits
    result = np.zeros((n_samples, n_neurons), dtype=np.int32)

    for j in range(n_neurons):
        xnor = ~(packed_x ^ packed_w[j])
        # View as bytes and count bits
        xnor_bytes = xnor.view(np.uint8)  # (n_samples, n_words * 8)
        # Unpack each byte to bits and sum
        bits = np.unpackbits(xnor_bytes, axis=1)
        result[:, j] = bits.sum(axis=1)
    return result


def sign_activation(pre_activation, threshold=0):
    """Binary sign activation: output 1 if >= threshold, else 0."""
    return (pre_activation >= threshold).astype(np.uint8)


def load_mnist_binary(n_bits=4):
    """
    Load MNIST (or fallback to sklearn digits) and convert to binary representation.
    Returns binarized train/test data and labels.
    """
    try:
        from sklearn.datasets import fetch_openml
        print("Loading MNIST...")
        mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
        X, y = mnist.data.astype(np.float32) / 255.0, mnist.target.astype(np.int32)
        X_train, X_test = X[:60000], X[60000:]
        y_train, y_test = y[:60000], y[60000:]
    except Exception as e:
        print(f"MNIST download failed ({e}), using sklearn digits dataset...")
        from sklearn.datasets import load_digits
        digits = load_digits()
        X = digits.data.astype(np.float32) / 16.0  # digits are 0-16
        y = digits.target.astype(np.int32)
        # Upscale 8x8 to 28x28-like by repeating pixels for a richer representation
        # and split 80/20
        n = len(X)
        split = int(n * 0.8)
        idx = np.random.RandomState(42).permutation(n)
        X_train, X_test = X[idx[:split]], X[idx[split:]]
        y_train, y_test = y[idx[:split]], y[idx[split:]]
        print(f"  Loaded {len(X_train)} train, {len(X_test)} test samples "
              f"({X.shape[1]} features)")

    # Thermometer encode for richer binary representation
    print(f"Thermometer encoding with {n_bits} bits per feature...")
    X_train_bin = thermometer_encode(X_train, n_bits=n_bits)
    X_test_bin = thermometer_encode(X_test, n_bits=n_bits)

    print(f"Binary input dimensions: {X_train_bin.shape[1]} bits")
    return X_train_bin, y_train, X_test_bin, y_test, X_train, X_test
