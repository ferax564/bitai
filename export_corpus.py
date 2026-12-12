#!/usr/bin/env python3
"""
Download and preprocess a real English corpus for binary LM training.

Downloads 3 Project Gutenberg texts (~5MB total), cleans to printable ASCII,
splits at paragraph boundaries into train/val/test, and exports binary sequences.

Format: corpus_sequences.bin (v2)
  [4B magic 0x42495441][4B version=2][4B context_len][4B vocab_size=256]
  [4B n_train][4B n_val][4B n_test]
  [train contexts (n_train x context_len bytes)]
  [train targets  (n_train bytes)]
  [val contexts   (n_val x context_len bytes)]
  [val targets    (n_val bytes)]
  [test contexts  (n_test x context_len bytes)]
  [test targets   (n_test bytes)]

Usage:
  python export_corpus.py                         # Download Gutenberg texts
  python export_corpus.py --file mytext.txt       # Use your own text
  python export_corpus.py --context 128           # Custom context length (default: 128)
"""
import struct
import os
import sys
import urllib.request
import numpy as np

# Project Gutenberg plain text URLs (public domain, ASCII)
GUTENBERG_URLS = [
    # Alice's Adventures in Wonderland — Lewis Carroll
    "https://www.gutenberg.org/cache/epub/11/pg11.txt",
    # Pride and Prejudice — Jane Austen
    "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
    # The Adventures of Sherlock Holmes — Arthur Conan Doyle
    "https://www.gutenberg.org/cache/epub/1661/pg1661.txt",
]

MAGIC = 0x42495441  # "BITA" in ASCII
FORMAT_VERSION = 2


def download_gutenberg_texts():
    """Download Project Gutenberg texts, return combined cleaned text."""
    all_text = []
    for url in GUTENBERG_URLS:
        title = url.split("/")[-1]
        print(f"  Downloading {title}...")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "BitAi/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except Exception as e:
            print(f"    WARNING: Failed to download {url}: {e}")
            continue

        # Strip Gutenberg header/footer (between *** START and *** END markers)
        start_marker = "*** START OF"
        end_marker = "*** END OF"
        start_idx = raw.find(start_marker)
        if start_idx != -1:
            # Skip past the marker line
            start_idx = raw.find("\n", start_idx) + 1
        else:
            start_idx = 0

        end_idx = raw.find(end_marker)
        if end_idx == -1:
            end_idx = len(raw)

        body = raw[start_idx:end_idx]
        all_text.append(body)
        print(f"    Got {len(body)} chars")

    if not all_text:
        print("ERROR: Could not download any texts. Use --file to provide your own.")
        sys.exit(1)

    return "\n\n".join(all_text)


def clean_to_ascii(text):
    """Clean text to printable ASCII (32-126) + newline."""
    cleaned = []
    for ch in text:
        code = ord(ch)
        if 32 <= code <= 126:
            cleaned.append(ch)
        elif ch == '\n':
            cleaned.append('\n')
        elif ch == '\t':
            cleaned.append(' ')
        # Skip non-printable / non-ASCII
    return "".join(cleaned)


def split_paragraphs(text):
    """Split text into paragraphs (blocks separated by blank lines)."""
    paragraphs = []
    current = []
    for line in text.split('\n'):
        stripped = line.strip()
        if stripped == '':
            if current:
                paragraphs.append('\n'.join(current))
                current = []
        else:
            current.append(line)
    if current:
        paragraphs.append('\n'.join(current))
    # Filter out very short paragraphs (likely headers/page numbers)
    return [p for p in paragraphs if len(p) >= 20]


def split_train_val_test(paragraphs, train_ratio=0.8, val_ratio=0.1):
    """Split paragraphs into train/val/test sets (no data leakage)."""
    np.random.seed(42)
    indices = np.random.permutation(len(paragraphs))

    n = len(paragraphs)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_paras = [paragraphs[i] for i in indices[:n_train]]
    val_paras = [paragraphs[i] for i in indices[n_train:n_train + n_val]]
    test_paras = [paragraphs[i] for i in indices[n_train + n_val:]]

    train_text = '\n\n'.join(train_paras)
    val_text = '\n\n'.join(val_paras)
    test_text = '\n\n'.join(test_paras)

    return train_text, val_text, test_text


def create_sequences_from_text(text_bytes, context_len):
    """Create (context, target) pairs from byte sequence."""
    n = len(text_bytes)
    if n <= context_len:
        return [], []

    contexts = []
    targets = []
    for i in range(context_len, n):
        ctx = text_bytes[i - context_len:i]
        tgt = text_bytes[i]
        contexts.append(ctx)
        targets.append(tgt)

    return contexts, targets


def export_corpus(text, output_path="corpus_sequences.bin", context_len=128):
    """Export corpus to v2 binary format with train/val/test splits."""
    print(f"Cleaning text to ASCII...")
    text = clean_to_ascii(text)
    text_bytes = list(text.encode('ascii'))
    print(f"  Cleaned text: {len(text_bytes)} bytes")

    # Count unique bytes
    unique_bytes = len(set(text_bytes))
    print(f"  Unique bytes: {unique_bytes}/256")

    # Split at paragraph boundaries
    print(f"Splitting into paragraphs...")
    paragraphs = split_paragraphs(text)
    print(f"  Found {len(paragraphs)} paragraphs")

    train_text, val_text, test_text = split_train_val_test(paragraphs)
    print(f"  Train: {len(train_text)} bytes, Val: {len(val_text)} bytes, Test: {len(test_text)} bytes")

    # Create sequences for each split
    train_bytes = list(train_text.encode('ascii'))
    val_bytes = list(val_text.encode('ascii'))
    test_bytes = list(test_text.encode('ascii'))

    train_ctx, train_tgt = create_sequences_from_text(train_bytes, context_len)
    val_ctx, val_tgt = create_sequences_from_text(val_bytes, context_len)
    test_ctx, test_tgt = create_sequences_from_text(test_bytes, context_len)

    n_train = len(train_ctx)
    n_val = len(val_ctx)
    n_test = len(test_ctx)
    vocab_size = 256

    print(f"Writing {output_path}...")
    print(f"  Sequences: {n_train} train, {n_val} val, {n_test} test (context_len={context_len})")

    with open(output_path, 'wb') as f:
        # v2 header with magic
        f.write(struct.pack('<I', MAGIC))
        f.write(struct.pack('<I', FORMAT_VERSION))
        f.write(struct.pack('<I', context_len))
        f.write(struct.pack('<I', vocab_size))
        f.write(struct.pack('<I', n_train))
        f.write(struct.pack('<I', n_val))
        f.write(struct.pack('<I', n_test))

        # Train data
        for ctx in train_ctx:
            f.write(bytes(ctx))
        f.write(bytes(train_tgt))

        # Val data
        for ctx in val_ctx:
            f.write(bytes(ctx))
        f.write(bytes(val_tgt))

        # Test data
        for ctx in test_ctx:
            f.write(bytes(ctx))
        f.write(bytes(test_tgt))

    file_size = os.path.getsize(output_path)
    print(f"  File size: {file_size} bytes ({file_size / 1024 / 1024:.2f} MB)")

    # Byte frequency stats
    from collections import Counter
    byte_freq = Counter(train_bytes)
    most_common = byte_freq.most_common(5)
    print(f"  Most common bytes: {[(chr(b) if 32 <= b < 127 else f'0x{b:02x}', c) for b, c in most_common]}")


if __name__ == '__main__':
    context_len = 128
    text_file = None

    # Parse args
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == '--context':
            i += 1
            context_len = int(sys.argv[i])
        elif sys.argv[i] == '--file':
            i += 1
            text_file = sys.argv[i]
        elif sys.argv[i] in ('--help', '-h'):
            print(__doc__)
            sys.exit(0)
        else:
            # Positional arg = file path (backward compat)
            text_file = sys.argv[i]
        i += 1

    if text_file:
        print(f"Loading text from {text_file}...")
        with open(text_file, 'r', encoding='utf-8', errors='replace') as f:
            text = f.read()
        print(f"  Raw text: {len(text)} chars")
    else:
        print("Downloading Project Gutenberg texts...")
        text = download_gutenberg_texts()
        print(f"  Total raw text: {len(text)} chars")

    # Output filename includes context length for non-default values
    if context_len == 128:
        output_path = "corpus_sequences.bin"
    else:
        output_path = f"corpus_sequences_{context_len}.bin"

    export_corpus(text, output_path=output_path, context_len=context_len)
    print("Done.")
