#!/usr/bin/env python3
"""
Export text data as binary sequences for the Rust binary language model.

Creates (context → next byte) prediction pairs from text.

Format: text_sequences.bin
  [4B n_train][4B n_test][4B context_len][4B vocab_size=256]
  [n_train × context_len bytes (contexts)]
  [n_train × 1 byte (targets)]
  [n_test × context_len bytes]
  [n_test × 1 byte]

Usage:
  python export_text_data.py                    # Use built-in sample text
  python export_text_data.py myfile.txt         # Use your own text
  python export_text_data.py --context 32       # Custom context length
"""
import struct
import os
import sys
import numpy as np

# A decent-sized sample of English text for training (~10KB).
# Mix of styles to give the model diverse byte patterns to learn.
SAMPLE_TEXT = """\
The quick brown fox jumps over the lazy dog. A binary neural network uses only \
integer operations for both training and inference. The cat sat on the mat while \
the rain fell softly on the old tin roof. In the beginning was the word, and the \
word was with code, and the code was binary. Every bit counts when you are working \
with constrained memory and limited power. The sun rose over the hills, casting \
long shadows across the valley below. She opened the door and stepped into the \
bright morning light. He picked up the book and began to read the first chapter. \
The old clock on the wall ticked steadily, marking the passage of time. A gentle \
breeze rustled the leaves of the oak tree in the garden. The river flowed quietly \
through the meadow, reflecting the blue sky above. Birds sang in the branches, \
their melodies filling the cool morning air. The path wound through the forest, \
dappled with sunlight filtering through the canopy. She smiled and waved as she \
walked down the narrow cobblestone street. The market was bustling with vendors \
selling fresh fruit and vegetables. He ordered a cup of coffee and sat by the \
window, watching the world go by. The train arrived at the station exactly on \
time, its whistle echoing through the valley. She wrote a letter to her friend, \
carefully choosing each word. The fire crackled in the hearth, warming the small \
room on a cold winter night. He played a soft melody on the piano, the notes \
drifting through the open window. The children laughed and ran through the park, \
chasing butterflies in the warm afternoon sun. A dog barked in the distance as \
the evening shadows grew longer. The stars appeared one by one in the darkening \
sky, twinkling like tiny diamonds. She closed her eyes and listened to the sound \
of the ocean waves. The lighthouse beam swept across the dark water, guiding \
ships safely to shore. He finished his work and leaned back in his chair with a \
satisfied sigh. The garden was full of flowers, their colors bright against the \
green grass. A cat stretched lazily in a patch of sunlight on the wooden floor. \
The smell of fresh bread drifted from the bakery on the corner of the street. \
She picked up the phone and dialed the number she knew by heart. The wind howled \
outside, rattling the windows of the old stone house. He pulled his coat tighter \
and hurried through the rain toward the bus stop. The library was quiet, filled \
with the soft rustle of turning pages. She found the book she was looking for on \
the top shelf and carefully pulled it down. The professor began his lecture, \
drawing diagrams on the whiteboard with quick strokes. Students took notes \
furiously, trying to capture every important detail. The experiment produced \
unexpected results that challenged the existing theory. Binary operations are \
the foundation of all digital computation. Every number, every letter, every \
pixel on your screen is ultimately represented as a sequence of ones and zeros. \
The beauty of binary neural networks is their simplicity. Instead of multiplying \
floating point numbers, we simply compare bits. An XNOR operation followed by a \
population count can replace an entire dot product. This makes inference fast, \
memory efficient, and energy friendly. The challenge has always been training. \
How do you learn good binary weights without gradients? The perceptron update \
rule provides one answer. The extreme learning machine provides another. Random \
projections create nonlinear features that make problems separable. Only the \
output layer needs to be trained. This is the key insight that makes binary \
neural networks practical for real world deployment on edge devices and embedded \
systems. The future of artificial intelligence may well be binary. Not because \
binary is better than floating point, but because it is good enough and far more \
efficient. When you can run a language model on a microcontroller, new doors \
open. When inference costs a fraction of a penny, new applications become viable. \
The cat sat on the mat. The dog lay on the rug. The bird sat on the branch. \
The fish swam in the pond. The horse ran across the field. The cow grazed in \
the meadow. Simple patterns, simple words, but enough for a neural network to \
find structure in the chaos of language. Prediction is the essence of intelligence. \
Given the past, what comes next? Given the context, what is the most likely \
continuation? This is what language models do, whether they have billions of \
parameters or merely a million. The difference is in the details, the nuance, \
the subtlety. But the fundamental operation is the same: pattern matching on \
sequences of symbols. And pattern matching is something binary networks excel at. \
"""


def create_sequences(text_bytes, context_len=16, train_ratio=0.9):
    """Create (context, target) pairs from text bytes."""
    n = len(text_bytes)
    if n <= context_len:
        raise ValueError(f"Text too short ({n} bytes) for context_len={context_len}")

    contexts = []
    targets = []
    for i in range(context_len, n):
        ctx = list(text_bytes[i - context_len:i])
        tgt = text_bytes[i]
        contexts.append(ctx)
        targets.append(tgt)

    # Shuffle and split
    np.random.seed(42)
    indices = np.random.permutation(len(contexts))
    split = int(len(contexts) * train_ratio)

    train_ctx = [contexts[i] for i in indices[:split]]
    train_tgt = [targets[i] for i in indices[:split]]
    test_ctx = [contexts[i] for i in indices[split:]]
    test_tgt = [targets[i] for i in indices[split:]]

    return train_ctx, train_tgt, test_ctx, test_tgt


def export_text_data(text_bytes, output_path="text_sequences.bin", context_len=16):
    """Export text sequences to binary file."""
    # Repeat text to get enough training data (~50K+ sequences)
    min_bytes = 50000
    if len(text_bytes) < min_bytes:
        repeats = (min_bytes // len(text_bytes)) + 1
        text_bytes = (text_bytes * repeats)[:min_bytes + context_len]
        print(f"  Repeated text {repeats}x to get {len(text_bytes)} bytes")

    train_ctx, train_tgt, test_ctx, test_tgt = create_sequences(text_bytes, context_len)

    n_train = len(train_ctx)
    n_test = len(test_ctx)
    vocab_size = 256

    with open(output_path, 'wb') as f:
        # Header
        f.write(struct.pack('<IIII', n_train, n_test, context_len, vocab_size))
        # Train contexts
        for ctx in train_ctx:
            f.write(bytes(ctx))
        # Train targets
        f.write(bytes(train_tgt))
        # Test contexts
        for ctx in test_ctx:
            f.write(bytes(ctx))
        # Test targets
        f.write(bytes(test_tgt))

    file_size = os.path.getsize(output_path)
    print(f"Wrote {output_path}: {n_train} train, {n_test} test sequences "
          f"(context_len={context_len}, {file_size} bytes)")

    # Stats
    from collections import Counter
    byte_freq = Counter(text_bytes)
    most_common = byte_freq.most_common(5)
    print(f"  Most common bytes: {[(chr(b) if 32 <= b < 127 else f'0x{b:02x}', c) for b, c in most_common]}")
    print(f"  Unique bytes used: {len(byte_freq)}/256")


if __name__ == '__main__':
    context_len = 16

    # Parse args
    text_file = None
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == '--context':
            i += 1
            context_len = int(sys.argv[i])
        else:
            text_file = sys.argv[i]
        i += 1

    if text_file:
        print(f"Loading text from {text_file}...")
        with open(text_file, 'rb') as f:
            text_bytes = list(f.read())
    else:
        print("Using built-in sample text...")
        text_bytes = list(SAMPLE_TEXT.encode('utf-8'))

    print(f"  Raw text: {len(text_bytes)} bytes, context_len={context_len}")
    export_text_data(text_bytes, context_len=context_len)
