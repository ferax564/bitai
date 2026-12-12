#!/usr/bin/env python3
"""Export a text8 pilot split to the v2 corpus format read by rust_bitai/src/lm_data.rs.

Splits are taken from raw byte offsets BEFORE windowing, so no context window
crosses a split boundary:
  train = text8[0:1_000_000]
  val   = text8[90_000_000:90_100_000]
  test  = text8[95_000_000:95_100_000]
Each split of N bytes yields N - context_len (context, target) pairs, stride 1,
identical to export_corpus.create_sequences_from_text.

Stdlib only. Usage:
  python3 tools/export_text8_pilot.py [--text8 /tmp/text8_dl/text8] [--out text8_pilot_sequences.bin]
"""
import argparse
import hashlib
import os
import struct
import sys
import urllib.request
import zipfile

URL = "http://mattmahoney.net/dc/text8.zip"
MAGIC = 0x42495441  # "BITA", must match lm_data.rs
FORMAT_VERSION = 2
TEXT8_LEN = 100_000_000
ALPHABET = set(b"abcdefghijklmnopqrstuvwxyz ")
SPLITS = {"train": (0, 1_000_000), "val": (90_000_000, 90_100_000), "test": (95_000_000, 95_100_000)}


def load_text8(path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        zpath = path + ".zip"
        print(f"Downloading {URL} -> {zpath}")
        urllib.request.urlretrieve(URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            with z.open("text8") as src, open(path, "wb") as dst:
                dst.write(src.read())
    with open(path, "rb") as f:
        return f.read()


def write_split(f, data, context_len):
    n = len(data) - context_len
    for i in range(context_len, len(data)):
        f.write(data[i - context_len:i])
    f.write(data[context_len:])
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text8", default="/tmp/text8_dl/text8")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                  "text8_pilot_sequences.bin"))
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--expect-sha256", default=None, help="fail if text8 sha256 differs")
    args = ap.parse_args()

    raw = load_text8(args.text8)
    sha = hashlib.sha256(raw).hexdigest()
    md5 = hashlib.md5(raw).hexdigest()
    print(f"text8: {len(raw)} bytes  sha256={sha}  md5={md5}")
    if len(raw) != TEXT8_LEN:
        sys.exit(f"ERROR: expected {TEXT8_LEN} bytes, got {len(raw)}")
    if args.expect_sha256 and sha != args.expect_sha256:
        sys.exit(f"ERROR: sha256 mismatch (expected {args.expect_sha256})")
    syms = set(raw)
    if not syms <= ALPHABET:
        sys.exit(f"ERROR: unexpected bytes {sorted(syms - ALPHABET)}")
    print(f"alphabet: {len(syms)} symbols (lowercase a-z + space)")

    parts = {k: raw[a:b] for k, (a, b) in SPLITS.items()}
    for k, (a, b) in SPLITS.items():
        p = parts[k]
        print(f"  {k:5s}: offset {a:>11,}..{b:>11,}  {len(p):,} bytes  sha256={hashlib.sha256(p).hexdigest()[:16]}"
              f"  syms={len(set(p))}")
    # zero window leakage: split ranges are disjoint and windows built per split
    ranges = sorted(SPLITS.values())
    assert all(ranges[i][1] <= ranges[i + 1][0] for i in range(len(ranges) - 1)), "overlapping splits"
    train_syms = set(parts["train"])
    for k in ("val", "test"):
        oov = set(parts[k][args.context:]) - train_syms
        print(f"  {k} target bytes outside train alphabet: {len(oov)}")

    c = args.context
    n = {k: len(v) - c for k, v in parts.items()}
    with open(args.out, "wb") as f:
        f.write(struct.pack("<7I", MAGIC, FORMAT_VERSION, c, 256, n["train"], n["val"], n["test"]))
        for k in ("train", "val", "test"):
            write_split(f, parts[k], c)
    size = os.path.getsize(args.out)
    expect = 28 + sum(v * (c + 1) for v in n.values())
    assert size == expect, f"size {size} != expected {expect}"
    print(f"wrote {args.out}: {n['train']} train / {n['val']} val / {n['test']} test pairs, "
          f"{size:,} bytes (layout check OK)")

    # self-check: re-read first/last train pair and first test pair from file
    with open(args.out, "rb") as f:
        hdr = struct.unpack("<7I", f.read(28))
        assert hdr == (MAGIC, FORMAT_VERSION, c, 256, n["train"], n["val"], n["test"])
        assert f.read(c) == parts["train"][:c]
        f.seek(28 + n["train"] * c)
        tgts = f.read(n["train"])
        assert tgts == parts["train"][c:]
        test_off = 28 + (n["train"] + n["val"]) * (c + 1)
        f.seek(test_off)
        assert f.read(c) == parts["test"][:c]
    print("readback self-check OK")


if __name__ == "__main__":
    main()
